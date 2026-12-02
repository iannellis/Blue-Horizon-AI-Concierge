"""Info expected filters evaluator for Blue Horizon hotel agent.

The information agent is a fixed DAG: its parser extracts amenity/service
constraints per topic, the catalog retrievers filter each topic by its own, and
`merge_items` folds them into one parsed query. This module compares that
merged query's constraints, read from the parser's tool-summary entry, against
the filters a dataset turn expects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from eval._utils import json_detail_metric, truncate
from eval.evaluators._common import _get_example_turns, _iter_turn_outputs

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.config import EvalConfig
    from eval.models import TurnOutput

# ParsedQuery constraint fields (every field but `queries`).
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

    A labeled turn passes when the parser's non-null filters equal the
    expected non-null filters exactly. A turn the agent did not route to the
    information agent has no parsed filters, so it passes only when the turn
    expects none.

    Args:
        run: LangSmith run object containing turn outputs.
        example: LangSmith example object containing dataset turns.
        cfg: Evaluation configuration for evaluator limits.

    Returns:
        List of LangSmith feedback dicts for expected filter checks.

    """
    turn_outputs = _iter_turn_outputs(run)
    example_turns = _get_example_turns(example)
    limits = cfg.evaluator_limits
    per_turn: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx in range(min(len(turn_outputs), len(example_turns))):
        example_turn = example_turns[idx]
        if example_turn.expected_filters is None:
            continue
        expected = _non_null_filters(example_turn.expected_filters)
        actual = _parsed_filters(turn_outputs[idx])
        passed = actual == expected
        per_turn.append({"turn_index": idx, "pass_rate": 1.0 if passed else 0.0})
        if not passed and len(failures) < limits.info_filter_failures_max:
            failures.append(
                {
                    "turn_index": idx,
                    "user_snippet": truncate(example_turn.user or "", 160),
                    "route_pred": turn_outputs[idx].route_pred,
                    "expected": expected,
                    "actual": actual,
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


def _non_null_filters(filters: dict[str, Any]) -> dict[str, Any]:
    """Keep only the filter keys that carry a value.

    Args:
        filters: Expected or parsed filters, possibly with null values or
            non-filter keys such as ``queries``.

    Returns:
        The subset of ``filters`` restricted to ``_FILTER_KEYS`` with
        non-null values.

    """
    return {key: filters[key] for key in _FILTER_KEYS if filters.get(key) is not None}


def _parsed_filters(turn_output: TurnOutput) -> dict[str, Any]:
    """Read the filters the information agent's parser extracted this turn.

    Args:
        turn_output: Parsed run output for one turn.

    Returns:
        The parser's non-null filters, or an empty dict when the turn has no
        parser entry (it was not routed to the information agent).

    """
    for entry in reversed(turn_output.tool_summary):
        if entry.tool == "parser" and entry.parsed_query is not None:
            return _non_null_filters(entry.parsed_query)
    return {}
