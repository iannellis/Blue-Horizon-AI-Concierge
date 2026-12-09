"""Tests for eval/evaluators/_routing.py.

eval_routing_accuracy() had no prior test coverage. Covers it end-to-end via
minimal mock Run/Example objects (no LangSmith, no network).
"""

# ruff: noqa: S101

from __future__ import annotations

from eval.evaluators._routing import eval_routing_accuracy
from tests.eval.conftest import make_example, make_run


class TestEvalRoutingAccuracy:
    """eval_routing_accuracy() scores per-turn route predictions."""

    def test_no_turns_returns_zero_score(self) -> None:
        """An empty run/example produces a 0.0 accuracy, not a crash."""
        results = eval_routing_accuracy(make_run([]), make_example([]))
        scores = {r["key"]: r.get("score") for r in results}
        assert scores["route_accuracy"] == 0.0

    def test_all_correct_scores_one(self) -> None:
        """Every prediction matching its expected route scores 1.0."""
        run = make_run(
            [{"route_pred": "info"}, {"route_pred": "booking"}],
        )
        example = make_example(
            [{"expected_route": "info"}, {"expected_route": "booking"}],
        )
        results = eval_routing_accuracy(run, example)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores["route_accuracy"] == 1.0

    def test_mismatch_lowers_accuracy(self) -> None:
        """One mismatched turn out of two halves the accuracy."""
        run = make_run([{"route_pred": "info"}, {"route_pred": "info"}])
        example = make_example(
            [{"expected_route": "info"}, {"expected_route": "booking"}],
        )
        results = eval_routing_accuracy(run, example)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores["route_accuracy"] == 0.5  # noqa: PLR2004

    def test_missing_output_counts_as_missing_not_a_match(self) -> None:
        """A turn with no run output at all is scored as a miss, not skipped."""
        run = make_run([{"route_pred": "info"}])
        example = make_example(
            [{"expected_route": "info"}, {"expected_route": "booking"}],
        )
        results = eval_routing_accuracy(run, example)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores["route_turns"] == 2.0  # noqa: PLR2004
        assert scores["route_accuracy"] == 0.5  # noqa: PLR2004

    def test_confusions_recorded(self) -> None:
        """route_confusions records the expected->predicted pairing."""
        run = make_run([{"route_pred": "booking"}])
        example = make_example([{"expected_route": "info"}])
        results = eval_routing_accuracy(run, example)
        confusions_entry = next(r for r in results if r["key"] == "route_confusions")
        assert "info->booking" in confusions_entry["value"]

    def test_split_route_in_either_order_counts_as_correct(self) -> None:
        """A split turn matches whatever order its steps come back in."""
        run = make_run([{"route_pred": "info+booking"}, {"route_pred": "info"}])
        example = make_example(
            [{"expected_route": "booking+info"}, {"expected_route": "booking+info"}],
        )
        results = eval_routing_accuracy(run, example)
        scores = {r["key"]: r["score"] for r in results if "score" in r}
        assert scores["route_accuracy"] == 0.5  # noqa: PLR2004
        confusions_entry = next(r for r in results if r["key"] == "route_confusions")
        assert "booking+info->info+booking" in confusions_entry["value"]
