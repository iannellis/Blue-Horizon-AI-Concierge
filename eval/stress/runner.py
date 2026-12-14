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

from eval.core.db import open_pool, use_eval_database
from eval.core.neon import reset_branch
from eval.core.orchestration import start_orchestration
from eval.core.utils import configure_run_logging
from eval.stress.artifacts import build_summary, write_artifacts
from eval.stress.config import load_stress_config
from eval.stress.db import check_invariants, find_targets
from eval.stress.reconciliation import reconcile_with_db
from eval.stress.workload import run_workload

load_dotenv()

logger = logging.getLogger(__name__)


async def run_stress() -> None:
    """Execute a full stress run against the Neon development branch.

    Resets the Neon branch to its parent baseline before opening any connection,
    because a reset under open connections drops them. Then initializes the
    orchestrator and database pool, discovers bookable contention targets, runs
    concurrent user workloads, asserts database invariants, and writes JSON
    artifacts.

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
    configure_run_logging(run_id, cfg.output.log_dir)
    targets: list[dict[str, object]] = []
    hot_targets: list[dict[str, object]] = []
    op_logs: list[dict[str, object]] = []
    user_logs: list[dict[str, object]] = []
    invariants: dict[str, object] = {}
    reconciliation: dict[str, object] = {}
    caught_exc: Exception | None = None

    start_time = time.perf_counter()
    try:
        logger.info(
            "Resetting Neon branch %r in project %r for stress run.",
            stress_cfg.neon.branch_name,
            stress_cfg.neon.project_id,
        )
        await reset_branch(stress_cfg.neon, api_key=stress_cfg.neon_api_key)
        start_time = time.perf_counter()  # exclude the Neon restore from elapsed_s
        async with AsyncExitStack() as stack:
            orchestration = await start_orchestration(
                rw_db_url=db_url,
                ro_db_url=ro_db_url,
                ready_timeout_s=stress_cfg.orchestration.ready_timeout_s,
                poll_interval_s=0.1,
            )
            stack.push_async_callback(orchestration.stop)

            pool = await open_pool(db_url, max_size=cfg.db.pool_max)
            stack.push_async_callback(pool.close)

            targets, hot_targets = await find_targets(pool, cfg)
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

