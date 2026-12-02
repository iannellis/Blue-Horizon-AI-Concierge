"""Tests for eval/evaluators/_info_filters.py.

Covers eval_info_expected_filters() end-to-end via minimal mock Run/Example
objects (no LangSmith, no network). The filters under test are the parser
entry's ``parsed_query["items"]``, each item's own catalog filters.
"""

# ruff: noqa: S101

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from eval.evaluators._info_filters import eval_info_expected_filters

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.config import EvalConfig

def _make_run(turn_outputs: list[dict[str, Any]]) -> Run:
    """Build a minimal run-like object for testing.

    Args:
        turn_outputs: List of per-turn output dicts.

    Returns:
        Run: A `SimpleNamespace` with an `outputs` attribute, cast to `Run`
        since `eval_info_expected_filters` only ever reads that attribute.

    """
    return cast("Run", SimpleNamespace(outputs={"turn_outputs": turn_outputs}))


def _make_example(turns: list[dict[str, Any]]) -> Example:
    """Build a minimal example-like object for testing.

    Args:
        turns: List of turn dicts, each optionally containing expected_filters.

    Returns:
        Example: A `SimpleNamespace` with an `inputs` attribute, cast to
        `Example` since `eval_info_expected_filters` only ever reads that
        attribute.

    """
    return cast("Example", SimpleNamespace(inputs={"turns": turns}))


def _make_cfg(
    *,
    info_filter_failures_max: int = 50,
    json_value_max: int = 10_000,
) -> EvalConfig:
    """Build a minimal cfg-like object for testing.

    Args:
        info_filter_failures_max: Maximum failure entries to keep.
        json_value_max: Maximum JSON string length.

    Returns:
        EvalConfig: A `SimpleNamespace` with an `evaluator_limits` attribute,
        cast to `EvalConfig` since `eval_info_expected_filters` only ever
        reads that attribute.

    """
    limits = SimpleNamespace(
        info_filter_failures_max=info_filter_failures_max,
        json_value_max=json_value_max,
    )
    return cast("EvalConfig", SimpleNamespace(evaluator_limits=limits))


def _parser_entry(*items: dict[str, Any]) -> dict[str, Any]:
    """Build a parser tool-summary entry as EvalCaptureCallback writes it.

    Args:
        *items: Each item's parsed filter values; ``None`` values are
            dropped, as the callback drops them. No items means one
            unconstrained item.

    Returns:
        A parser entry whose ``parsed_query`` carries ``queries`` and ``items``.

    """
    items = items or ({},)
    return {
        "tool": "parser",
        "status": "ok",
        "parsed_query": {
            "queries": [f"topic {i}" for i in range(len(items))],
            "items": [
                {"query": f"topic {i}"}
                | {k: v for k, v in item.items() if v is not None}
                for i, item in enumerate(items)
            ],
        },
    }


def _scores(
    turn_outputs: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    cfg: EvalConfig | None = None,
) -> dict[str, Any]:
    """Run the evaluator and index its results by key.

    Args:
        turn_outputs: Per-turn run outputs.
        turns: Per-turn dataset inputs.
        cfg: Optional config; defaults to `_make_cfg()`.

    Returns:
        Mapping from metric key to the result's score, or value when it has
        no score.

    """
    results = eval_info_expected_filters(
        _make_run(turn_outputs),
        _make_example(turns),
        cfg=cfg or _make_cfg(),
    )
    return {r["key"]: r.get("score", r.get("value")) for r in results}


class TestEvalInfoExpectedFilters:
    """eval_info_expected_filters() returns correct LangSmith feedback dicts."""

    def test_no_labeled_turns_returns_skipped(self) -> None:
        """No turn has expected_filters -> the skipped result."""
        scores = _scores([{"route_pred": "info"}], [{"user": "checkout time?"}])
        assert "info_expected_filters_skipped" in scores

    def test_matching_filters_pass(self) -> None:
        """Parsed filters equal to the expectation pass; null keys are ignored."""
        scores = _scores(
            [
                {
                    "route_pred": "info",
                    "tool_summary": [_parser_entry({"max_price": 100.0})],
                },
            ],
            [
                {
                    "user": "spa",
                    "expected_filters": [{"max_price": 100, "min_price": None}],
                },
            ],
        )
        assert scores["info_expected_filters_pass_rate"] == 1.0
        assert json.loads(scores["info_expected_filters_failures"]) == []

    def test_extra_parsed_filter_fails(self) -> None:
        """A filter the guest never asked for is a failure."""
        scores = _scores(
            [
                {
                    "route_pred": "info",
                    "tool_summary": [
                        _parser_entry({"max_price": 100, "booking_required": False}),
                    ],
                },
            ],
            [{"user": "spa", "expected_filters": [{"max_price": 100}]}],
        )
        assert scores["info_expected_filters_pass_rate"] == 0.0

    def test_reversed_range_is_a_failure_not_corrected(self) -> None:
        """A parser that swaps min and max fails; the app does not swap it back."""
        scores = _scores(
            [
                {
                    "route_pred": "info",
                    "tool_summary": [
                        _parser_entry({"min_price": 100, "max_price": 20}),
                    ],
                },
            ],
            [
                {
                    "user": "spa",
                    "expected_filters": [{"min_price": 20, "max_price": 100}],
                },
            ],
        )
        assert scores["info_expected_filters_pass_rate"] == 0.0

    def test_constraint_on_the_wrong_topic_fails(self) -> None:
        """A cap the guest put on one topic must not appear on the other too."""
        scores = _scores(
            [
                {
                    "route_pred": "info",
                    "tool_summary": [
                        _parser_entry({"max_price": 20}, {"max_price": 20}),
                    ],
                },
            ],
            [{"user": "snack under $20, and a spa", "expected_filters": [
                {"max_price": 20}, {},
            ]}],
        )
        assert scores["info_expected_filters_pass_rate"] == 0.0

    def test_topic_split_in_two_with_same_constraints_passes(self) -> None:
        """'yoga or pilates' as one item or two scores the same."""
        scores = _scores(
            [
                {
                    "route_pred": "info",
                    "tool_summary": [
                        _parser_entry({"max_price": 50}, {"max_price": 50}, {}),
                    ],
                },
            ],
            [{"user": "yoga or pilates under $50; pool hours?", "expected_filters": [
                {"max_price": 50}, {},
            ]}],
        )
        assert scores["info_expected_filters_pass_rate"] == 1.0

    def test_missing_parser_entry_fails_when_filters_expected(self) -> None:
        """No parser entry (not routed to info) fails an expected filter."""
        scores = _scores(
            [{"route_pred": "booking", "tool_summary": []}],
            [{"user": "spa under $100", "expected_filters": [{"max_price": 100}]}],
        )
        assert scores["info_expected_filters_pass_rate"] == 0.0
        failures = json.loads(scores["info_expected_filters_failures"])
        assert failures[0]["actual"] == []

    def test_no_filters_expected_and_none_parsed_passes(self) -> None:
        """An empty expectation passes when the parser extracted none."""
        scores = _scores(
            [{"route_pred": "info", "tool_summary": [_parser_entry()]}],
            [{"user": "check-in time?", "expected_filters": [{}]}],
        )
        assert scores["info_expected_filters_pass_rate"] == 1.0

    def test_per_turn_and_turn_count(self) -> None:
        """Only labeled turns are counted, each with a 0/1 per-turn pass rate."""
        scores = _scores(
            [
                {
                    "route_pred": "info",
                    "tool_summary": [_parser_entry({"max_price": 1})],
                },
                {"route_pred": "info", "tool_summary": []},
            ],
            [
                {"user": "spa?", "expected_filters": [{"max_price": 1}]},
                {"user": "check-in time?"},
            ],
        )
        assert scores["info_expected_filters_turns"] == 1.0
        assert json.loads(scores["info_expected_filters_per_turn"]) == [
            {"turn_index": 0, "pass_rate": 1.0},
        ]

    def test_failures_max_caps_recorded_failures(self) -> None:
        """info_filter_failures_max limits how many failures are recorded."""
        scores = _scores(
            [{"route_pred": "info", "tool_summary": []} for _ in range(3)],
            [
                {"user": "spa?", "expected_filters": [{"max_price": 1}]}
                for _ in range(3)
            ],
            cfg=_make_cfg(info_filter_failures_max=1),
        )
        assert len(json.loads(scores["info_expected_filters_failures"])) == 1
