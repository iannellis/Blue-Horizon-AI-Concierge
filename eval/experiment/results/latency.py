"""Per-route latency quantiles computed from ``results.jsonl``."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pandas as pd

from eval.experiment.results.rows import (
    iter_result_rows,
    load_feedback_value_records,
)

if TYPE_CHECKING:
    from pathlib import Path

_ALL_ROUTES_LATENCY_KEY = "all"


def compute_latency_summary(results_path: Path) -> dict[str, object]:
    """Compute p50/p95/p99 per-route latency quantiles from results.jsonl.

    Reads ``latency_per_turn`` JSON value fields from every row in the file,
    flattens all ``{route, latency_ms}`` records, and computes quantiles
    grouped by orchestration route.

    Args:
        results_path: Path to the ``results.jsonl`` file written by
            ``run_experiment.py``.

    Returns:
        Dict with a single ``"latency_quantiles_ms"`` key whose value is a
        mapping of route name → ``{p50_ms, p95_ms, p99_ms}``, plus an
        ``"all"`` entry computed over every turn regardless of route.
        Returns an empty dict when no latency data is present.

    """
    records: list[dict[str, object]] = []
    for row in iter_result_rows(results_path):
        latency_payload = row.get("evaluators", {}).get("latency_per_turn", {})
        records.extend(load_feedback_value_records(latency_payload.get("value")))

    if not records:
        return {}

    df = pd.DataFrame(records)
    df["route"] = df["route"].fillna("unknown")
    # A single-column selection is always a Series; the stubs also allow a
    # DataFrame to cover list-of-columns selection.
    latencies = cast("pd.Series", df["latency_ms"])
    result: dict[str, object] = {
        str(route): _latency_quantiles(series)
        for route, series in latencies.groupby(df["route"])
    }
    result[_ALL_ROUTES_LATENCY_KEY] = _latency_quantiles(latencies)
    return {"latency_quantiles_ms": result}


def _latency_quantiles(series: pd.Series) -> dict[str, float]:
    """Compute rounded p50/p95/p99 quantiles for a series of latencies.

    Args:
        series: Per-turn latencies in milliseconds.

    Returns:
        Dict with ``p50_ms``, ``p95_ms``, and ``p99_ms`` keys, each rounded
        to one decimal place.

    """
    # Series.quantile() is stubbed to also return a Series, to cover its
    # list-of-quantiles overload -- not the case for the single-float q used
    # here, which always returns one scalar.
    return {
        "p50_ms": round(float(cast("float", series.quantile(0.50))), 1),
        "p95_ms": round(float(cast("float", series.quantile(0.95))), 1),
        "p99_ms": round(float(cast("float", series.quantile(0.99))), 1),
    }


def format_latency_table(latency: dict[str, object]) -> str:
    """Format per-route p50/p95/p99 latency quantiles as a plain-text table.

    Args:
        latency: Dict returned by ``compute_latency_summary``, containing
            a ``"latency_quantiles_ms"`` key with per-route quantile data.

    Returns:
        Multi-line string with a header and one row per route, followed by
        the all-routes row, or an empty string when ``latency`` contains no
        quantile data.

    """
    quantiles = latency.get("latency_quantiles_ms")
    if not isinstance(quantiles, dict) or not quantiles:
        return ""
    header = f"  {'Route':<12} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8}"
    lines = ["\nPer-route latency (ms):", header, "  " + "-" * (len(header) - 2)]
    ordered = sorted(
        quantiles.items(),
        key=lambda item: (item[0] == _ALL_ROUTES_LATENCY_KEY, item[0]),
    )
    for route, stats in ordered:
        if isinstance(stats, dict):
            lines.append(
                f"  {route:<12} {stats['p50_ms']:>8.0f}"
                f" {stats['p95_ms']:>8.0f} {stats['p99_ms']:>8.0f}",
            )
    return "\n".join(lines)
