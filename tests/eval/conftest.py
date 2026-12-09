"""Builders shared by the evaluator tests.

Each evaluator reads only `run.outputs` and `example.inputs`, so a
`SimpleNamespace` cast to the LangSmith type stands in for both.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run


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
