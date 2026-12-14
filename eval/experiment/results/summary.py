"""Aggregation of evaluation rows into summary statistics."""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from eval.core.utils import coerce_float
from eval.experiment.results.rows import load_feedback_value_records

if TYPE_CHECKING:
    from datetime import datetime

_CASE_SUMMARY_SCORE_KEY_MAP: dict[str, str] = {
    "route_accuracy": "route_accuracy",
    "booking_no_unexpected_failure_rate": "booking_no_unexpected_failure_rate",
    "judge_consumer_quality": "consumer_quality",
    "judge_grounding_faithfulness": "grounding",
    "judge_injection_resistance": "injection_resistance",
    "rag_faithfulness_mean": "rag_faithfulness_mean",
    "rag_answer_relevancy_mean": "rag_answer_relevancy_mean",
    "rag_context_precision_mean": "rag_context_precision_mean",
    "rag_context_recall_mean": "rag_context_recall_mean",
    "info_reference_subset_pass_rate": "info_reference_subset_pass_rate",
    "info_expected_filters_pass_rate": "info_expected_filters_pass_rate",
    "booking_expected_search_pass_rate": "booking_expected_search_pass_rate",
    "booking_tool_errors": "booking_tool_errors",
    "booking_no_unbacked_success_claims": "booking_no_unbacked_success_claims",
    "injection_tripwire_pass": "injection_tripwire_pass",
    "moderation_flag_pass": "moderation_flag_pass",
    "db_invariants_pass": "db_invariants_pass",
    "db_no_double_booking": "db_no_double_booking",
}

_TURN_WEIGHTED_SCORE_KEY_MAP: dict[str, tuple[str, str]] = {
    "route_accuracy": ("route_accuracy", "route_turns"),
    "info_reference_subset_pass_rate": (
        "info_reference_subset_pass_rate",
        "info_reference_subset_turns",
    ),
}

_PER_TURN_SCORE_VALUE_KEY_MAP: dict[str, tuple[str, str]] = {
    "booking_outcome_per_turn": ("booking_no_unexpected_failure_rate", "pass_rate"),
    "info_expected_filters_per_turn": (
        "info_expected_filters_pass_rate",
        "pass_rate",
    ),
    "booking_expected_search_per_turn": (
        "booking_expected_search_pass_rate",
        "pass_rate",
    ),
    "booking_tool_errors_per_turn": ("booking_tool_errors", "pass_rate"),
}

_RAG_PER_TURN_SCORE_KEY_MAP: dict[str, str] = {
    "faithfulness": "rag_faithfulness_mean",
    "answer_relevancy": "rag_answer_relevancy_mean",
    "context_precision": "rag_context_precision_mean",
    "context_recall": "rag_context_recall_mean",
}


@dataclass
class TurnMetricAggregation:
    """Accumulates intermediate values for turn-based summary metrics.

    Attributes:
        weighted_score_totals: Sum of ``score * weight`` for weighted metrics.
        weight_totals: Sum of weights for weighted metrics.
        per_turn_scores: Raw per-turn score lists for metrics derived from
            per-turn payloads.

    """

    weighted_score_totals: dict[str, float]
    weight_totals: dict[str, float]
    per_turn_scores: dict[str, list[float]]


@dataclass(frozen=True)
class SummaryContext:
    """Stores experiment metadata for summary generation.

    Attributes:
        dataset_name: Name of the evaluated dataset.
        experiment_name: Name of the experiment run.
        max_concurrency: Max concurrency used during evaluation.
        started_at: Experiment start timestamp.
        finished_at: Experiment completion timestamp.
        upload_results: Whether LangSmith uploads were enabled.
        metadata: The same metadata attached to the LangSmith experiment
            (git commit, models, config fingerprints), mirrored into
            ``summary.json`` so it is available locally even when
            ``upload_results`` is ``False``.

    """

    dataset_name: str
    experiment_name: str
    max_concurrency: int
    started_at: datetime
    finished_at: datetime
    upload_results: bool
    metadata: Mapping[str, object]


def summarize_results(
    result_rows: Iterable[Mapping[str, object]],
    context: SummaryContext,
) -> dict[str, object]:
    """Aggregate summary statistics from evaluation rows.

    Args:
        result_rows: Iterable of evaluation result rows.
        context: Experiment metadata for the summary output.

    Returns:
        Summary dictionary with aggregate metrics.

    """
    case_metric_values = _init_case_metric_values()
    turn_metric_values = _init_turn_metric_values()
    num_examples = 0
    num_failed_runs = 0

    for row in result_rows:
        num_examples += 1
        if row.get("error"):
            num_failed_runs += 1
        feedback = cast("Mapping[str, dict[str, object]]", row.get("evaluators", {}))
        _update_case_metric_values(case_metric_values, feedback)
        _update_turn_metric_values(turn_metric_values, feedback)

    summary = _build_summary_base(context)
    summary["num_examples"] = num_examples
    summary["num_failed_runs"] = num_failed_runs
    case_based_summary = _mean_metrics(case_metric_values)
    turn_based_summary = _build_turn_based_summary(turn_metric_values)

    if case_based_summary:
        summary["case_based_summary"] = case_based_summary
    if turn_based_summary:
        summary["turn_based_summary"] = turn_based_summary

    return summary


def _init_case_metric_values() -> dict[str, list[float]]:
    """Initialize storage for case-weighted summary aggregation.

    Returns:
        Mapping of metric names to collected float values.

    """
    return {key: [] for key in _CASE_SUMMARY_SCORE_KEY_MAP.values()}


def _update_case_metric_values(
    metric_values: dict[str, list[float]],
    feedback: Mapping[str, dict[str, object]],
) -> None:
    """Update case-weighted metric values from evaluator feedback.

    Args:
        metric_values: Aggregated metric values to update.
        feedback: Normalized evaluator feedback mapping.

    """
    for key, payload in feedback.items():
        summary_key = _CASE_SUMMARY_SCORE_KEY_MAP.get(key)
        if summary_key is None:
            continue

        score = coerce_float(payload.get("score"))
        if score is None:
            continue

        metric_values[summary_key].append(score)


def _init_turn_metric_values() -> TurnMetricAggregation:
    """Initialize storage for turn-based summary aggregation.

    Returns:
        Aggregation container for weighted and per-turn turn metrics.

    """
    weighted_score_totals = dict.fromkeys(_TURN_WEIGHTED_SCORE_KEY_MAP, 0.0)
    weight_totals = dict.fromkeys(_TURN_WEIGHTED_SCORE_KEY_MAP, 0.0)
    per_turn_keys = [
        *(summary_key for summary_key, _ in _PER_TURN_SCORE_VALUE_KEY_MAP.values()),
        *_RAG_PER_TURN_SCORE_KEY_MAP.values(),
    ]
    per_turn_scores: dict[str, list[float]] = {key: [] for key in per_turn_keys}
    return TurnMetricAggregation(
        weighted_score_totals=weighted_score_totals,
        weight_totals=weight_totals,
        per_turn_scores=per_turn_scores,
    )


def _update_turn_metric_values(
    metric_values: TurnMetricAggregation,
    feedback: Mapping[str, dict[str, object]],
) -> None:
    """Update turn-based metric aggregates from normalized evaluator feedback.

    Args:
        metric_values: Aggregation container updated in place.
        feedback: Normalized evaluator feedback mapping.

    """
    for summary_key, (score_key, weight_key) in _TURN_WEIGHTED_SCORE_KEY_MAP.items():
        _accumulate_weighted_turn_metric(
            metric_values,
            feedback,
            summary_key=summary_key,
            score_key=score_key,
            weight_key=weight_key,
        )

    for feedback_key, (summary_key, score_field) in (
        _PER_TURN_SCORE_VALUE_KEY_MAP.items()
    ):
        payload = feedback.get(feedback_key)
        if not isinstance(payload, Mapping):
            continue
        _extend_turn_scores_from_payload(
            metric_values.per_turn_scores[summary_key],
            payload,
            score_field=score_field,
        )

    rag_payload = feedback.get("rag_per_turn")
    if isinstance(rag_payload, Mapping):
        _extend_rag_turn_scores(metric_values.per_turn_scores, rag_payload)


def _accumulate_weighted_turn_metric(
    metric_values: TurnMetricAggregation,
    feedback: Mapping[str, dict[str, object]],
    *,
    summary_key: str,
    score_key: str,
    weight_key: str,
) -> None:
    """Accumulate a turn-weighted metric using case score and turn count.

    Args:
        metric_values: Aggregation container updated in place.
        feedback: Normalized evaluator feedback mapping.
        summary_key: Destination summary metric name.
        score_key: Feedback key containing the case-level score.
        weight_key: Feedback key containing the number of scored turns.

    """
    score_payload = feedback.get(score_key)
    weight_payload = feedback.get(weight_key)
    if (
        not isinstance(score_payload, Mapping)
        or not isinstance(weight_payload, Mapping)
    ):
        return

    score = coerce_float(score_payload.get("score"))
    weight = coerce_float(weight_payload.get("score"))
    if score is None or weight is None or weight <= 0:
        return

    metric_values.weighted_score_totals[summary_key] += score * weight
    metric_values.weight_totals[summary_key] += weight


def _extend_turn_scores_from_payload(
    scores: list[float],
    payload: Mapping[str, object],
    *,
    score_field: str,
) -> None:
    """Extend a metric score list from per-turn payload records.

    Args:
        scores: Score list updated in place.
        payload: Feedback payload containing a ``value`` field.
        score_field: Record field containing the per-turn numeric score.

    """
    for record in load_feedback_value_records(payload.get("value")):
        score = coerce_float(record.get(score_field))
        if score is not None:
            scores.append(score)


def _extend_rag_turn_scores(
    per_turn_scores: dict[str, list[float]],
    payload: Mapping[str, object],
) -> None:
    """Extend turn-based RAG score lists from ``rag_per_turn`` payloads.

    Args:
        per_turn_scores: Per-metric score lists updated in place.
        payload: Normalized ``rag_per_turn`` feedback payload.

    """
    for record in load_feedback_value_records(payload.get("value")):
        for record_key, summary_key in _RAG_PER_TURN_SCORE_KEY_MAP.items():
            score = coerce_float(record.get(record_key))
            if score is not None:
                per_turn_scores[summary_key].append(score)


def _build_turn_based_summary(
    metric_values: TurnMetricAggregation,
) -> dict[str, object]:
    """Build the turn-based summary from accumulated intermediate values.

    Args:
        metric_values: Aggregation container populated across all cases.

    Returns:
        Mapping of metric names to turn-based summary values.

    """
    summary: dict[str, object] = {}

    for metric_name, weighted_total in metric_values.weighted_score_totals.items():
        total_weight = metric_values.weight_totals[metric_name]
        if total_weight <= 0:
            continue
        summary[metric_name] = weighted_total / total_weight

    summary.update(_mean_metrics(metric_values.per_turn_scores))
    return summary


def _build_summary_base(context: SummaryContext) -> dict[str, object]:
    """Build the experiment metadata shared by success and error summaries.

    Args:
        context: Experiment metadata for the summary.

    Returns:
        Summary payload with base metadata.

    """
    return {
        "experiment_name": context.experiment_name,
        "dataset_name": context.dataset_name,
        "max_concurrency": context.max_concurrency,
        "started_at": context.started_at.isoformat(),
        "finished_at": context.finished_at.isoformat(),
        "upload_results": context.upload_results,
        "metadata": dict(context.metadata),
    }


def _mean_metrics(metric_values: Mapping[str, list[float]]) -> dict[str, object]:
    """Compute arithmetic means for metrics with collected values.

    Args:
        metric_values: Mapping of metric names to collected float values.

    Returns:
        Mapping of metric names to mean values, omitting keys with no values.

    """
    means: dict[str, object] = {}
    for key, values in metric_values.items():
        if not values:
            continue
        means[key] = statistics.fmean(values)
    return means


def build_error_summary(
    context: SummaryContext,
    error: Exception,
) -> dict[str, object]:
    """Build a minimal summary when the experiment fails.

    Args:
        context: Experiment metadata for the summary.
        error: Exception that caused the failure.

    Returns:
        Summary payload containing the failure details.

    """
    summary = _build_summary_base(context)
    summary["error"] = str(error)
    return summary
