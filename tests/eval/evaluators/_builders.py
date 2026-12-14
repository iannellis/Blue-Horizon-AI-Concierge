"""Builders shared by the evaluator tests.

Each evaluator reads only `run.outputs` and `example.inputs`, so a
`SimpleNamespace` cast to the LangSmith type stands in for both. The same goes
for the slice of `EvalConfig` the evaluators read.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.experiment.config import EvalConfig


def make_run(turn_outputs: list[dict[str, Any]]) -> Run:
    """Build a run-like object holding per-turn outputs.

    Args:
        turn_outputs: Per-turn output dicts.

    Returns:
        Run: A `SimpleNamespace` with an `outputs` attribute.

    """
    return cast("Run", SimpleNamespace(outputs={"turn_outputs": turn_outputs}))


def make_example(turns: list[dict[str, Any]]) -> Example:
    """Build an example-like object holding the scripted turns.

    Args:
        turns: Turn dicts, each optionally carrying its expectations.

    Returns:
        Example: A `SimpleNamespace` with an `inputs` attribute.

    """
    return cast("Example", SimpleNamespace(inputs={"turns": turns}))


def make_cfg(
    *,
    tripwire_hits_max: int = 100,
    info_filter_failures_max: int = 50,
    search_filter_failures_max: int = 50,
) -> EvalConfig:
    """Build a minimal cfg-like object holding the fields the evaluators read.

    Only the caps a test lowers to exercise truncation are parameters.

    Args:
        tripwire_hits_max: Maximum number of tripwire hits to capture.
        info_filter_failures_max: Maximum info filter failure entries to keep.
        search_filter_failures_max: Maximum search filter failure entries to keep.

    Returns:
        EvalConfig: A `SimpleNamespace` with `evaluator_limits`, `ragas` and
        `judge` attributes, cast to `EvalConfig` since each evaluator only
        reads the attributes it needs.

    """
    limits = SimpleNamespace(
        json_value_max=10_000,
        tripwire_hits_max=tripwire_hits_max,
        info_filter_failures_max=info_filter_failures_max,
        search_filter_failures_max=search_filter_failures_max,
    )
    ragas = SimpleNamespace(reference_chars=2_000)
    judge = SimpleNamespace(model="m")
    return cast(
        "EvalConfig",
        SimpleNamespace(evaluator_limits=limits, ragas=ragas, judge=judge),
    )
