"""Entry point for the stress test harness.

Loads configuration, initializes the orchestrator and DB pool, runs the
workload, and writes artifacts. Run it with ``python -m eval.stress``.
"""

from __future__ import annotations

import logging
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime

from dotenv import load_dotenv

from eval._utils import configure_run_logging
from eval.config import load_stress_config
from eval.eval_db import open_pool, use_eval_database
from eval.langsmith_target import OrchestrationManager
from eval.langsmith_target._orchestration_utils import wait_for_orchestration_ready
from eval.stress.artifacts import build_summary, write_artifacts
from eval.stress.db import check_invariants, init_branch_and_targets
from eval.stress.reconciliation import reconcile_with_db
from eval.stress.workload import run_workload

load_dotenv()

logger = logging.getLogger(__name__)


async def _start_orchestration(
    *,
    db_url: str,
    ro_db_url: str,
    ready_timeout_s: float,
) -> OrchestrationManager:
    """Start the orchestrator and wait for readiness with a configured timeout.

    ``db_url`` and ``ro_db_url`` are forwarded to :class:`OrchestrationManager`
    so that the booking agent's write pool and reconciliation pool share
    one read-write database, while `search_rooms` reads through the read-only role
    on the same database. These are always the ``PGSQL_RW_EVAL_DB_URL`` /
    ``PGSQL_RO_EVAL_DB_URL`` eval URLs.

    Args:
        db_url: Read-write Postgres connection URL used by the booking agent.
        ro_db_url: Read-only Postgres connection URL used by `search_rooms`.
        ready_timeout_s: Maximum number of seconds to wait for readiness.

    Returns:
        A ready ``OrchestrationManager`` instance.

    Raises:
        TimeoutError: If readiness is not reached within the configured timeout.

    """
    orchestration = OrchestrationManager(
        pgsql_rw_db_url=db_url, pgsql_ro_db_url=ro_db_url,
    )
    await orchestration.start()
    try:
        await wait_for_orchestration_ready(
            orchestration,
            timeout_s=ready_timeout_s,
            manager_name="OrchestrationManager",
            poll_interval_s=0.1,
        )
    except Exception:
        await orchestration.stop()
        raise

    return orchestration


async def run_stress() -> None:
    """Execute a full stress run against the Neon development branch.

    Resets the Neon branch to its parent baseline, initializes the orchestrator
    and database pool, discovers bookable contention targets, runs concurrent
    user workloads, asserts database invariants, and writes JSON artifacts.

    Raises:
        TimeoutError: If the orchestrator does not become ready within the
            configured ``orchestration.ready_timeout_s``.
        RuntimeError: If an eval database URL is missing, or no bookable
            targets can be found after the branch reset.

    """
    stress_cfg = load_stress_config()
    cfg = stress_cfg.stress
    db_url, ro_db_url = use_eval_database(stress_cfg)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_id = f"stress_{ts}"
    configure_run_logging(f"stress_{ts}", cfg.output.log_dir)
    targets: list[dict[str, object]] = []
    hot_targets: list[dict[str, object]] = []
    op_logs: list[dict[str, object]] = []
    user_logs: list[dict[str, object]] = []
    invariants: dict[str, object] = {}
    reconciliation: dict[str, object] = {}
    caught_exc: Exception | None = None

    start_time = time.perf_counter()
    try:
        async with AsyncExitStack() as stack:
            orchestration = await _start_orchestration(
                db_url=db_url,
                ro_db_url=ro_db_url,
                ready_timeout_s=stress_cfg.orchestration.ready_timeout_s,
            )
            stack.push_async_callback(orchestration.stop)

            pool = await open_pool(db_url, max_size=cfg.db.pool_max)
            stack.push_async_callback(pool.close)

            targets, hot_targets = await init_branch_and_targets(
                pool,
                cfg,
                stress_cfg.neon,
                api_key=stress_cfg.neon_api_key,
            )
            op_logs, user_logs = await run_workload(
                orchestration,
                cfg,
                targets,
                hot_targets,
                run_id=run_id,
            )
            invariants = await check_invariants(pool, cfg)
            reconciliation = await reconcile_with_db(pool, op_logs, cfg)
    except Exception as exc:  # noqa: BLE001
        caught_exc = exc

    elapsed_s = max(0.0, time.perf_counter() - start_time)
    summary = build_summary(
        cfg,
        op_logs=op_logs,
        invariants=invariants,
        reconciliation=reconciliation,
        targets=targets,
        hot_targets=hot_targets,
        elapsed_s=elapsed_s,
    )
    if caught_exc is not None:
        summary["error"] = f"{type(caught_exc).__name__}: {caught_exc}"
        summary["status"] = "FAIL"
    write_artifacts(
        cfg,
        run_id=run_id,
        op_logs=op_logs,
        user_logs=user_logs,
        summary=summary,
    )
    if caught_exc is not None:
        raise caught_exc

