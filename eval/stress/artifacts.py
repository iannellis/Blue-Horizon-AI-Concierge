"""Artifact writing and summary generation for the stress test harness.

Provides helpers for computing run statistics and writing JSONL/JSON artifacts
for a stress run.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from eval.stress.config import StressConfig

logger = logging.getLogger(__name__)


def build_summary(  # noqa: PLR0913
    cfg: StressConfig,
    *,
    op_logs: list[dict[str, object]],
    invariants: dict[str, object],
    reconciliation: dict[str, object],
    targets: list[dict[str, object]],
    hot_targets: list[dict[str, object]],
    elapsed_s: float,
) -> dict[str, object]:
    """Compute summary statistics and status for the stress run.

    Args:
        cfg: The stress run configuration.
        op_logs: The per-operation logs.
        invariants: The invariant check results.
        reconciliation: The post-hoc log/DB reconciliation results.
        targets: The full target pool.
        hot_targets: The hot contention subset.
        elapsed_s: The total elapsed time in seconds.

    Returns:
        The stress summary dictionary.

    """
    total_ops = len(op_logs)
    ops_per_s = (total_ops / elapsed_s) if elapsed_s > 0 else 0.0

    latencies = [
        float(cast("float", op["latency_ms"])) for op in op_logs if "latency_ms" in op
    ]
    latency_mean = statistics.fmean(latencies) if latencies else 0.0
    latency_median = statistics.median(latencies) if latencies else 0.0
    # Python 3.13+ returns the lone value for a single data point.
    latency_p95 = (
        statistics.quantiles(latencies, n=100, method="inclusive")[94]
        if latencies
        else 0.0
    )

    outcome_counts = Counter(op.get("outcome") for op in op_logs)
    outcomes = {
        name: {
            "count": outcome_counts[name],
            "rate": round(outcome_counts[name] / total_ops, 4) if total_ops else 0.0,
        }
        for name in ("success", "conflict", "error")
    }

    summary: dict[str, object] = {
        "users": cfg.workload.users,
        "ops_per_user": cfg.workload.ops_per_user,
        "max_concurrency": cfg.workload.max_concurrency,
        "total_ops": total_ops,
        "elapsed_s": round(elapsed_s, 3),
        "ops_per_s": round(ops_per_s, 3),
        "latency_ms": {
            "mean": round(latency_mean, 2),
            "median": round(latency_median, 2),
            "p95": round(latency_p95, 2),
        },
        "outcomes": outcomes,
        "invariants": invariants,
        "reconciliation": reconciliation,
        "targets": {
            "total": len(targets),
            "hot_count": len(hot_targets),
            "hot_targets": hot_targets,
        },
    }

    summary["status"] = (
        "PASS"
        if bool(invariants.get("passed")) and bool(reconciliation.get("passed"))
        else "FAIL"
    )
    return summary


def write_artifacts(
    cfg: StressConfig,
    *,
    run_id: str,
    op_logs: list[dict[str, object]],
    user_logs: list[dict[str, object]],
    summary: dict[str, object],
) -> None:
    """Write JSON artifacts for operations, users, summary, and failures.

    Args:
        cfg: The stress run configuration.
        run_id: The unique run identifier, used as the output directory stem so
            artifact paths match the ``run:{run_id}`` LangSmith tag.
        op_logs: The per-operation logs.
        user_logs: The per-user logs.
        summary: The computed summary dictionary.

    """
    run_dir = cfg.output.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    failures = [
        {
            "ts": op.get("ts"),
            "user_idx": op.get("user_idx"),
            "op_idx": op.get("op_idx"),
            "op_type": op.get("op_type"),
            "outcome": op.get("outcome"),
            "user_query": op.get("prompt"),
            "agent_response": op.get("agent_response"),
            "error": op.get("error"),
            "search_calls": op.get("search_calls"),
        }
        for op in op_logs
        if _is_failure_entry(op)
    ]
    jsonl_files = {"stress_ops.jsonl": op_logs, "stress_users.jsonl": user_logs}
    if failures:
        jsonl_files["stress_failures.jsonl"] = failures
    for name, records in jsonl_files.items():
        with (run_dir / name).open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in records)

    with (run_dir / "stress_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)


def _is_failure_entry(op: dict[str, object]) -> bool:
    """Return True when an operation log entry represents a failure worth diagnosing.

    An entry is a failure if it has a Python-level error, an LLM-classified
    "error" outcome, or any ``search_rooms`` call that returned an error from the
    database layer.

    Args:
        op: A per-operation log dictionary.

    Returns:
        ``True`` when the entry should be included in ``stress_failures.jsonl``.

    """
    if op.get("outcome") == "error" or op.get("error"):
        return True
    search_calls = op.get("search_calls")
    if isinstance(search_calls, list):
        return any(
            isinstance(c, dict) and c.get("error") for c in search_calls
        )
    return False


