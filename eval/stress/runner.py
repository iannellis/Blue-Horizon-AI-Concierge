"""Entry point for the stress test harness.

Loads configuration, initializes the orchestrator and DB pool, runs the
workload, and writes artifacts. Run it with ``python -m eval.stress``.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from dotenv import load_dotenv

from blue_horizon.config import load_app_config
from eval._utils import configure_logging as _configure_logging
from eval.booking_db_manager import open_schema_pool
from eval.config import load_stress_config
from eval.langsmith_target import OrchestrationManager
from eval.langsmith_target._orchestration_utils import wait_for_orchestration_ready
from eval.stress.artifacts import _build_summary, _write_artifacts
from eval.stress.db import _check_invariants, _init_branch_and_targets
from eval.stress.reconciliation import _reconcile_with_db
from eval.stress.workload import _run_workload

if TYPE_CHECKING:
    from eval.config import StressEvalConfig

load_dotenv()

logger = logging.getLogger(__name__)


def _require_eval_urls(stress_config: StressEvalConfig) -> tuple[str, str]:
    """Return the eval database URLs, refusing to run without both.

    There is deliberately no fallback to ``PGSQL_RW_DB_URL`` /
    ``PGSQL_RO_DB_URL``: a local ``.env`` points those at Production, and a
    stress run resets its branch and books rows.

    Args:
        stress_config: The parsed stress configuration, including the eval
            database URLs read from the environment.

    Returns:
        A ``(read_write_url, read_only_url)`` tuple.

    Raises:
        RuntimeError: If ``PGSQL_RW_EVAL_DB_URL`` or ``PGSQL_RO_EVAL_DB_URL``
            is not set.

    """
    db_url = stress_config.pgsql_rw_eval_db_url
    if not db_url:
        msg = "PGSQL_RW_EVAL_DB_URL must be set to run the stress test"
        raise RuntimeError(msg)
    ro_db_url = stress_config.pgsql_ro_eval_db_url
    if not ro_db_url:
        msg = "PGSQL_RO_EVAL_DB_URL must be set to run the stress test"
        raise RuntimeError(msg)
    return db_url, ro_db_url


def _override_db_url(db_url: str, ro_db_url: str) -> None:
    """Write the resolved URLs into the environment and clear the config cache.

    ``OrchestrationResources.__init__`` calls ``load_app_config()`` unconditionally,
    which requires ``PGSQL_RW_DB_URL`` and ``PGSQL_RO_DB_URL`` to be present in the
    environment.  In CI the stress test only receives ``PGSQL_RW_EVAL_DB_URL`` /
    ``PGSQL_RO_EVAL_DB_URL``; this function bridges the gap by copying the
    already-resolved URLs into ``PGSQL_RW_DB_URL`` / ``PGSQL_RO_DB_URL`` before the
    orchestrator is created.

    Args:
        db_url: Resolved read-write database URL to set as ``PGSQL_RW_DB_URL``.
        ro_db_url: Resolved read-only database URL to set as ``PGSQL_RO_DB_URL``.

    """
    os.environ["PGSQL_RW_DB_URL"] = db_url
    os.environ["PGSQL_RO_DB_URL"] = ro_db_url
    load_app_config.cache_clear()
    logger.info(
        "Eval DB URL override applied: PGSQL_RW_DB_URL and PGSQL_RO_DB_URL updated.",
    )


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
    db_url, ro_db_url = _require_eval_urls(stress_cfg)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_id = f"stress_{ts}"
    _configure_logging(f"stress_{ts}", cfg.output.log_dir)
    _override_db_url(db_url, ro_db_url)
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

            pool = await open_schema_pool(db_url, max_size=cfg.db.pool_max)
            stack.push_async_callback(pool.close)

            targets, hot_targets = await _init_branch_and_targets(
                pool,
                cfg,
                stress_cfg.neon,
                api_key=stress_cfg.neon_api_key,
            )
            op_logs, user_logs = await _run_workload(
                orchestration,
                cfg,
                targets,
                hot_targets,
                run_id=run_id,
            )
            invariants = await _check_invariants(pool, cfg)
            reconciliation = await _reconcile_with_db(pool, op_logs, cfg)
    except Exception as exc:  # noqa: BLE001
        caught_exc = exc

    elapsed_s = max(0.0, time.perf_counter() - start_time)
    summary = _build_summary(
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
    _write_artifacts(
        cfg,
        run_id=run_id,
        op_logs=op_logs,
        user_logs=user_logs,
        summary=summary,
    )
    if caught_exc is not None:
        raise caught_exc

