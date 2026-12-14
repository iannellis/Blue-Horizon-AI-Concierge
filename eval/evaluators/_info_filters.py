"""Info expected filters evaluator for Blue Horizon hotel agent.

The information agent is a fixed DAG: its parser splits a request into items,
one per topic, and the catalog retrievers filter each item's search by that
item's own constraints. This module compares those per-item constraints, read
from the parser's tool-summary entry, against the per-topic filters a dataset
turn expects.

Items are compared as a set of distinct constraint sets, ignoring search
strings and order. A topic the parser splits in two with the same constraints
('a yoga or pilates class') still matches, so the check scores the
constraints rather than how the parser worded or split the topics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from eval.core.utils import json_detail_metric, truncate
from eval.evaluators._common import get_example_turns, iter_turn_outputs

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.core.models import TurnOutput
    from eval.experiment.config import EvalConfig

# ParsedItem constraint fields (every field but `query`).
_FILTER_KEYS = (
    "booking_required",
    "min_price",
    "max_price",
    "max_notice_hours",
    "min_duration_minutes",
    "max_duration_minutes",
)


def eval_info_expected_filters(
    run: Run,
    example: Example,
    *,
    cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """Evaluate the parser's extracted filters against each turn's expectation.

    A labeled turn passes when the distinct non-null constraint sets of the
    parser's items equal those of the expected topics exactly. A turn the
    agent did not route to the information agent has no parsed items, so it
    passes only when the turn expects no topics.

    Args:
        run: LangSmith run object containing turn outputs.
        example: LangSmith example object containing dataset turns.
        cfg: Evaluation configuration for evaluator limits.

    Returns:
        List of LangSmith feedback dicts for expected filter checks.

    """
    turn_outputs = iter_turn_outputs(run)
    example_turns = get_example_turns(example)
    limits = cfg.evaluator_limits
    per_turn: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx in range(min(len(turn_outputs), len(example_turns))):
        example_turn = example_turns[idx]
        if example_turn.expected_filters is None:
            continue
        expected = _distinct(example_turn.expected_filters)
        actual = _distinct(_parsed_items(turn_outputs[idx]))
        passed = actual == expected
        per_turn.append({"turn_index": idx, "pass_rate": 1.0 if passed else 0.0})
        if not passed and len(failures) < limits.info_filter_failures_max:
            failures.append(
                {
                    "turn_index": idx,
                    "user_snippet": truncate(example_turn.user or "", 160),
                    "route_pred": turn_outputs[idx].route_pred,
                    "expected": _as_lists(expected),
                    "actual": _as_lists(actual),
                },
            )

    if not per_turn:
        return [
            {
                "key": "info_expected_filters_skipped",
                "score": 1.0,
                "comment": "No turns with expected_filters in dataset.",
            },
        ]

    passed_turns = sum(entry["pass_rate"] for entry in per_turn)
    return [
        {
            "key": "info_expected_filters_turns",
            "score": float(len(per_turn)),
        },
        {
            "key": "info_expected_filters_pass_rate",
            "score": passed_turns / len(per_turn),
        },
        json_detail_metric(
            key="info_expected_filters_per_turn",
            data=per_turn,
            max_len=limits.json_value_max,
        ),
        json_detail_metric(
            key="info_expected_filters_failures",
            data=failures,
            max_len=limits.json_value_max,
        ),
    ]


def _distinct(items: list[dict[str, Any]]) -> set[frozenset[tuple[str, Any]]]:
    """Reduce items to their distinct sets of non-null constraints.

    Args:
        items: Expected or parsed items, possibly with null values or
            non-constraint keys such as ``query``.

    Returns:
        One frozenset of (key, value) pairs per distinct constraint set,
        restricted to ``_FILTER_KEYS``.

    """
    return {
        frozenset(
            (key, item[key]) for key in _FILTER_KEYS if item.get(key) is not None
        )
        for item in items
    }


def _as_lists(
    constraint_sets: set[frozenset[tuple[str, Any]]],
) -> list[dict[str, Any]]:
    """Render distinct constraint sets as sorted dicts for the failure detail.

    Args:
        constraint_sets: Output of ``_distinct``.

    Returns:
        One dict per constraint set, in a stable order.

    """
    return sorted(
        (dict(sorted(constraints)) for constraints in constraint_sets),
        key=lambda constraints: sorted(constraints.items(), key=str),
    )


def _parsed_items(turn_output: TurnOutput) -> list[dict[str, Any]]:
    """Read the items the information agent's parser extracted this turn.

    Args:
        turn_output: Parsed run output for one turn.

    Returns:
        The parser's items, or an empty list when the turn has no parser
        entry (it was not routed to the information agent).

    """
    for entry in reversed(turn_output.tool_summary):
        if entry.tool == "parser" and entry.parsed_query is not None:
            return list(entry.parsed_query.get("items") or [])
    return []
