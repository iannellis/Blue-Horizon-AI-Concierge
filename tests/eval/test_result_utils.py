"""Tests for eval/_result_utils.py normalization and summary helpers."""

# ruff: noqa: S101

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING

from langsmith.evaluation.evaluator import EvaluationResult

from eval._result_utils import (
    build_results_row,
    compute_latency_summary,
    format_latency_table,
    normalize_feedback,
    summarize_results,
)

if TYPE_CHECKING:
    from pathlib import Path


def _feedback_item(
    key: str,
    *,
    score: object | None = None,
    value: object | None = None,
    comment: str | None = None,
) -> dict[str, object]:
    """Build a persisted LangSmith feedback item.

    Matches what a LangSmith ``EvaluationResult`` actually persists as: a
    plain ``{"key": ..., "score": ..., "value": ..., "comment": ...}`` dict,
    since ``json_safe`` now checks for ``model_dump()`` before treating the
    model as a bare iterable (see ``eval._utils.json_safe``).

    Args:
        key: Metric key name.
        score: Optional score value.
        value: Optional value payload.
        comment: Optional comment.

    Returns:
        Feedback item dict matching the on-disk ``results.jsonl`` shape.

    """
    return {"key": key, "score": score, "value": value, "comment": comment}


def _persisted_evaluators(
    *feedback_items: dict[str, object],
) -> dict[str, dict[str, object]]:
    """Build a persisted ``evaluators`` payload for a result row.

    Args:
        *feedback_items: Persisted feedback items to include.

    Returns:
        Evaluator payload matching the on-disk ``results.jsonl`` shape: a
        flat map from metric key to its ``score``/``value``/``comment``.

    """
    return normalize_feedback(list(feedback_items))


def _as_dict(value: object) -> dict[str, object]:
    """Narrow a summary value expected to be a nested dict.

    `summarize_results()` and `compute_latency_summary()` return
    structurally heterogeneous ``dict[str, object]`` summaries, so their
    nested values are only known to be dicts by the tests' own knowledge of
    what they put in, not by the return type.

    Args:
        value: Value pulled from a summary dict.

    Returns:
        dict[str, object]: The same value, narrowed for indexing.

    Raises:
        TypeError: If `value` is not actually a dict.

    """
    if not isinstance(value, dict):
        msg = f"Expected a dict, got {type(value).__name__}"
        raise TypeError(msg)
    return value


class TestNormalizeFeedback:
    """normalize_feedback() flattens persisted evaluator payloads."""

    def test_legacy_nested_results_payload_becomes_flat_metric_map(self) -> None:
        """The pre-unification uploaded-run layout still reads as a flat map."""
        feedback = {
            "results": {
                "value": [
                    _feedback_item("route_accuracy", score=1.0, comment="all good"),
                    _feedback_item(
                        "latency_per_turn",
                        value='[{"route": "booking", "latency_ms": 12.5}]',
                    ),
                ],
            },
        }

        normalized = normalize_feedback(feedback)

        assert normalized["route_accuracy"]["score"] == 1.0
        assert normalized["route_accuracy"]["comment"] == "all good"
        assert normalized["latency_per_turn"]["value"] == (
            '[{"route": "booking", "latency_ms": 12.5}]'
        )


class TestBuildResultsRow:
    """build_results_row() writes one evaluator layout for both run modes."""

    def test_uploaded_and_local_runs_write_the_same_evaluators(self) -> None:
        """The aevaluate EvaluationResults and the local feedback list match."""
        example = SimpleNamespace(id="ex-1", inputs={"case_id": "case_0001"})
        run = SimpleNamespace(outputs={"turn_outputs": [{"route_pred": "info"}]})
        uploaded = build_results_row({
            "example": example,
            "run": run,
            "evaluation_results": {
                "results": [
                    EvaluationResult(key="route_accuracy", score=1.0, comment="ok"),
                    EvaluationResult(key="route_confusions", value="[]"),
                ],
            },
        })
        local = build_results_row({
            "example": example,
            "run": run,
            "feedback": [
                {"key": "route_accuracy", "score": 1.0, "comment": "ok"},
                {"key": "route_confusions", "value": "[]"},
            ],
            "error": None,
        })

        assert uploaded == local
        assert uploaded["evaluators"] == {
            "route_accuracy": {"score": 1.0, "comment": "ok"},
            "route_confusions": {"value": "[]"},
        }


class TestSummarizeResults:
    """summarize_results() groups case-based and turn-based summaries."""

    def test_summary_groups_case_and_turn_based_metrics(self) -> None:
        """Case-based and turn-based aggregates are reported separately."""
        expected_case_route_accuracy = 0.75
        expected_case_consumer_quality = 3.0
        expected_case_rag_faithfulness = 0.75
        expected_case_filter_pass_rate = 0.5
        expected_turn_route_accuracy = (1.0 * 2.0 + 0.5 * 4.0) / 6.0
        expected_turn_reference_pass_rate = (0.5 * 2.0 + 1.0 * 1.0) / 3.0
        expected_turn_booking_pass_rate = (0.0 + 1.0 + 1.0) / 3.0
        expected_turn_filter_pass_rate = (0.0 + 0.5 + 1.0) / 3.0
        expected_turn_rag_faithfulness = (0.4 + 0.6 + 1.0) / 3.0
        expected_turn_rag_precision = (0.5 + 0.25) / 2.0
        rows = [
            {
                "evaluators": _persisted_evaluators(
                    _feedback_item("route_accuracy", score=1.0),
                    _feedback_item("route_turns", score=2.0),
                    _feedback_item("booking_no_unexpected_failure_rate", score=0.5),
                    _feedback_item(
                        "booking_outcome_per_turn",
                        value=json.dumps(
                            [
                                {"turn_index": 0, "pass_rate": 0.0},
                                {"turn_index": 1, "pass_rate": 1.0},
                            ],
                        ),
                    ),
                    _feedback_item("judge_consumer_quality", score=4.0),
                    _feedback_item("rag_faithfulness_mean", score=0.50),
                    _feedback_item(
                        "rag_per_turn",
                        value=json.dumps(
                            [
                                {
                                    "turn_index": 0,
                                    "faithfulness": 0.4,
                                    "answer_relevancy": 0.6,
                                    "context_precision": None,
                                    "context_recall": None,
                                },
                                {
                                    "turn_index": 1,
                                    "faithfulness": 0.6,
                                    "answer_relevancy": 0.8,
                                    "context_precision": 0.5,
                                    "context_recall": 1.0,
                                },
                            ],
                        ),
                    ),
                    _feedback_item("info_reference_subset_pass_rate", score=0.5),
                    _feedback_item("info_reference_subset_turns", score=2.0),
                    _feedback_item("info_expected_filters_pass_rate", score=0.25),
                    _feedback_item(
                        "info_expected_filters_per_turn",
                        value=json.dumps(
                            [
                                {"turn_index": 0, "pass_rate": 0.0},
                                {"turn_index": 1, "pass_rate": 0.5},
                            ],
                        ),
                    ),
                ),
                "error": None,
            },
            {
                "evaluators": _persisted_evaluators(
                    _feedback_item("route_accuracy", score=0.5),
                    _feedback_item("route_turns", score=4.0),
                    _feedback_item("booking_no_unexpected_failure_rate", score=1.0),
                    _feedback_item(
                        "booking_outcome_per_turn",
                        value=json.dumps(
                            [{"turn_index": 0, "pass_rate": 1.0}],
                        ),
                    ),
                    _feedback_item("judge_consumer_quality", score=2.0),
                    _feedback_item("rag_faithfulness_mean", score=1.0),
                    _feedback_item(
                        "rag_per_turn",
                        value=json.dumps(
                            [
                                {
                                    "turn_index": 0,
                                    "faithfulness": 1.0,
                                    "answer_relevancy": 0.4,
                                    "context_precision": 0.25,
                                    "context_recall": 0.75,
                                },
                            ],
                        ),
                    ),
                    _feedback_item("info_reference_subset_pass_rate", score=1.0),
                    _feedback_item("info_reference_subset_turns", score=1.0),
                    _feedback_item("info_expected_filters_pass_rate", score=0.75),
                    _feedback_item(
                        "info_expected_filters_per_turn",
                        value=json.dumps(
                            [{"turn_index": 0, "pass_rate": 1.0}],
                        ),
                    ),
                ),
                "error": None,
            },
        ]
        context = SimpleNamespace(
            experiment_name="demo",
            dataset_name="dataset",
            max_concurrency=4,
            started_at=datetime(2026, 3, 1, tzinfo=UTC),
            finished_at=datetime(2026, 3, 1, 0, 5, tzinfo=UTC),
            upload_results=False,
            metadata={"git_commit": "abc123"},
        )

        summary = summarize_results(rows, context)
        case_summary = _as_dict(summary["case_based_summary"])
        turn_summary = _as_dict(summary["turn_based_summary"])

        assert case_summary["route_accuracy"] == expected_case_route_accuracy
        assert case_summary["consumer_quality"] == expected_case_consumer_quality
        assert case_summary["rag_faithfulness_mean"] == expected_case_rag_faithfulness
        assert (
            case_summary["info_expected_filters_pass_rate"]
            == expected_case_filter_pass_rate
        )
        assert turn_summary["route_accuracy"] == expected_turn_route_accuracy
        assert turn_summary["info_reference_subset_pass_rate"] == (
            expected_turn_reference_pass_rate
        )
        assert turn_summary["booking_no_unexpected_failure_rate"] == (
            expected_turn_booking_pass_rate
        )
        assert turn_summary["info_expected_filters_pass_rate"] == (
            expected_turn_filter_pass_rate
        )
        assert turn_summary["rag_faithfulness_mean"] == expected_turn_rag_faithfulness
        assert turn_summary["rag_context_precision_mean"] == (
            expected_turn_rag_precision
        )
        assert "consumer_quality" not in turn_summary
        assert summary["metadata"] == {"git_commit": "abc123"}

    def test_expected_search_pass_rate_is_aggregated(self) -> None:
        """The search-argument pass rate appears in both summaries."""
        expected_case_rate = (0.5 + 1.0) / 2.0
        expected_turn_rate = (1.0 + 0.0 + 1.0) / 3.0
        rows = [
            {
                "evaluators": _persisted_evaluators(
                    _feedback_item("booking_expected_search_pass_rate", score=0.5),
                    _feedback_item(
                        "booking_expected_search_per_turn",
                        value=json.dumps(
                            [
                                {"turn_index": 0, "pass_rate": 1.0},
                                {"turn_index": 1, "pass_rate": 0.0},
                            ],
                        ),
                    ),
                ),
                "error": None,
            },
            {
                "evaluators": _persisted_evaluators(
                    _feedback_item("booking_expected_search_pass_rate", score=1.0),
                    _feedback_item(
                        "booking_expected_search_per_turn",
                        value=json.dumps([{"turn_index": 0, "pass_rate": 1.0}]),
                    ),
                ),
                "error": None,
            },
        ]
        context = SimpleNamespace(
            experiment_name="demo",
            dataset_name="dataset",
            max_concurrency=4,
            started_at=datetime(2026, 3, 1, tzinfo=UTC),
            finished_at=datetime(2026, 3, 1, 0, 5, tzinfo=UTC),
            upload_results=False,
            metadata={},
        )

        summary = summarize_results(rows, context)
        case_summary = _as_dict(summary["case_based_summary"])
        turn_summary = _as_dict(summary["turn_based_summary"])

        assert case_summary["booking_expected_search_pass_rate"] == (
            expected_case_rate
        )
        assert turn_summary["booking_expected_search_pass_rate"] == (
            expected_turn_rate
        )

    def test_pass_fail_checks_are_summarized(self) -> None:
        """Case-level pass/fail checks are reported, tool errors also per turn."""
        expected_case_tool_errors = 0.5
        expected_turn_tool_errors = (1.0 + 0.0 + 1.0) / 3.0
        rows = [
            {
                "evaluators": _persisted_evaluators(
                    _feedback_item("booking_tool_errors", score=0.0),
                    _feedback_item(
                        "booking_tool_errors_per_turn",
                        value=json.dumps(
                            [
                                {"turn_index": 0, "pass_rate": 1.0},
                                {"turn_index": 1, "pass_rate": 0.0},
                            ],
                        ),
                    ),
                    _feedback_item("booking_no_unbacked_success_claims", score=1.0),
                    _feedback_item("injection_tripwire_pass", score=1.0),
                    _feedback_item("db_invariants_pass", score=1.0),
                    _feedback_item("db_no_double_booking", score=1.0),
                ),
                "error": None,
            },
            {
                "evaluators": _persisted_evaluators(
                    _feedback_item("booking_tool_errors", score=1.0),
                    _feedback_item(
                        "booking_tool_errors_per_turn",
                        value=json.dumps([{"turn_index": 0, "pass_rate": 1.0}]),
                    ),
                    _feedback_item("injection_tripwire_pass", score=0.0),
                ),
                "error": None,
            },
        ]
        context = SimpleNamespace(
            experiment_name="demo",
            dataset_name="dataset",
            max_concurrency=4,
            started_at=datetime(2026, 3, 1, tzinfo=UTC),
            finished_at=datetime(2026, 3, 1, 0, 5, tzinfo=UTC),
            upload_results=False,
            metadata={},
        )

        summary = summarize_results(rows, context)
        case_summary = _as_dict(summary["case_based_summary"])
        turn_summary = _as_dict(summary["turn_based_summary"])

        assert case_summary["booking_tool_errors"] == expected_case_tool_errors
        assert case_summary["injection_tripwire_pass"] == 0.5  # noqa: PLR2004
        assert case_summary["booking_no_unbacked_success_claims"] == 1.0
        assert case_summary["db_invariants_pass"] == 1.0
        assert case_summary["db_no_double_booking"] == 1.0
        assert turn_summary["booking_tool_errors"] == expected_turn_tool_errors
        assert "injection_tripwire_pass" not in turn_summary
        assert "db_invariants_pass" not in turn_summary


class TestComputeLatencySummary:
    """compute_latency_summary() reads normalized persisted feedback."""

    def test_latency_summary_parses_persisted_feedback_items(
        self,
        tmp_path: Path,
    ) -> None:
        """Latency quantiles are computed from persisted ``latency_per_turn`` data."""
        expected_booking_p50 = 15.0
        expected_info_p95 = 5.0
        results_path = tmp_path / "results.jsonl"
        row = {
            "evaluators": _persisted_evaluators(
                _feedback_item(
                    "latency_per_turn",
                    value=json.dumps(
                        [
                            {"route": "booking", "latency_ms": 10.0},
                            {"route": "booking", "latency_ms": 20.0},
                            {"route": "info", "latency_ms": 5.0},
                        ],
                    ),
                ),
            ),
        }
        results_path.write_text(f"{json.dumps(row)}\n", encoding="utf-8")

        summary = compute_latency_summary(results_path)
        quantiles = _as_dict(summary["latency_quantiles_ms"])
        booking_quantiles = _as_dict(quantiles["booking"])
        info_quantiles = _as_dict(quantiles["info"])

        assert booking_quantiles["p50_ms"] == expected_booking_p50
        assert info_quantiles["p95_ms"] == expected_info_p95

    def test_latency_summary_includes_all_routes_entry(
        self,
        tmp_path: Path,
    ) -> None:
        """An ``all`` entry pools every turn, and the table prints it last."""
        expected_all_p50 = 10.0
        results_path = tmp_path / "results.jsonl"
        row = {
            "evaluators": _persisted_evaluators(
                _feedback_item(
                    "latency_per_turn",
                    value=json.dumps(
                        [
                            {"route": "booking", "latency_ms": 10.0},
                            {"route": "booking", "latency_ms": 20.0},
                            {"route": "info", "latency_ms": 5.0},
                        ],
                    ),
                ),
            ),
        }
        results_path.write_text(f"{json.dumps(row)}\n", encoding="utf-8")

        summary = compute_latency_summary(results_path)
        quantiles = _as_dict(summary["latency_quantiles_ms"])
        all_quantiles = _as_dict(quantiles["all"])
        table_rows = format_latency_table(summary).strip().splitlines()

        assert all_quantiles["p50_ms"] == expected_all_p50
        assert table_rows[-1].split()[0] == "all"
