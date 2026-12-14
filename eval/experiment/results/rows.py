"""Per-row extraction from LangSmith result rows and ``results.jsonl`` files."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from eval.core.utils import json_safe

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Top-level result row builder
#
# `result` is either a real LangSmith `ExperimentResultRow` (a TypedDict --
# a plain dict at runtime -- with `run`, `example`, `evaluation_results`
# keys) from the `aevaluate` path, or the harness's own dict
# (`{"example":..., "run":..., "feedback":..., "error":...}`, see
# `eval.experiment.runner._run_and_score_example_locally`) from the local,
# no-upload path. Both are plain `Mapping`s at the top level; `result["run"]`
# and `result["example"]` are always attribute-bearing objects (a real
# LangSmith `Run`/`Example`, or `run_experiment._LocalRun`), never dicts.
# `_get_attr` exists for that one Mapping-or-object split, not for an
# open-ended variety of shapes: every key checked below is one actually
# produced by one of these two call sites (verified against
# `ExperimentResultRow.__annotations__` and both producers), so unlike the
# version this replaced, there is exactly one key per field, not a chain of
# alternates guessing at other SDKs' field names.
# ---------------------------------------------------------------------------


def build_results_row(result: Mapping[str, object]) -> dict[str, object]:
    """Build a JSON row containing outputs and evaluator feedback.

    Args:
        result: Evaluation result item from LangSmith, or the local-run
            equivalent (see module docstring).

    Returns:
        Serialized row for experiment results.

    """
    outputs = _extract_run_outputs(result)
    return {
        "case_id": _extract_case_id(result),
        "example_id": _extract_example_id(result),
        "outputs_summary": _summarize_outputs(outputs),
        "evaluators": _collect_feedback(result),
        "error": _extract_error(result),
    }


def _extract_case_id(result: Mapping[str, object]) -> str | None:
    """Extract a case identifier from an evaluation result.

    Args:
        result: Evaluation result item from LangSmith.

    Returns:
        Case identifier string if available.

    """
    inputs = _get_attr(result.get("example"), "inputs")
    value = _get_attr(inputs, "case_id")
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _extract_example_id(result: Mapping[str, object]) -> str | None:
    """Extract the LangSmith example id from an evaluation result.

    Args:
        result: Evaluation result item from LangSmith.

    Returns:
        Example identifier string if available.

    """
    value = _get_attr(result.get("example"), "id")
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _summarize_outputs(outputs: Mapping[str, object]) -> dict[str, object]:
    """Summarize outputs without including full transcripts.

    Args:
        outputs: Output payload from the target run (``run_example``'s
            return value: ``{"turn_outputs": [...], "case_tags": [...]}``).

    Returns:
        Summary containing turn counts and final routes.

    """
    turns = outputs.get("turn_outputs")
    if not isinstance(turns, list):
        return {"num_turns": None, "final_routes": None}
    final_routes = [
        turn.get("route_pred") if isinstance(turn, Mapping) else None
        for turn in turns
    ]
    return {"num_turns": len(turns), "final_routes": final_routes or None}


def _collect_feedback(result: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Collect evaluator feedback as a flat map keyed by metric name.

    Both producers end up in the same on-disk shape, so ``results.jsonl``
    does not depend on whether the run uploaded to LangSmith. The
    ``aevaluate`` path supplies ``evaluation_results``, an
    ``{"results": [EvaluationResult, ...]}`` mapping; the local path supplies
    ``feedback``, a plain list of feedback dicts. ``json_safe`` turns each
    ``EvaluationResult`` into a dict first, so both read the same way.

    Args:
        result: Evaluation result item from LangSmith, or the local-run
            equivalent.

    Returns:
        Mapping of metric key to a payload holding ``score``, ``value``, and
        ``comment`` when present.

    """
    evaluation_results = result.get("evaluation_results")
    raw_feedback = result.get("feedback") or (
        evaluation_results.get("results")
        if isinstance(evaluation_results, Mapping)
        else None
    )
    feedback = json_safe(raw_feedback)
    if not isinstance(feedback, list):
        return {}

    normalized: dict[str, dict[str, object]] = {}
    for item in feedback:
        if not isinstance(item, Mapping) or not item.get("key"):
            continue
        payload = {field: item.get(field) for field in ("score", "value", "comment")}
        normalized[str(item["key"])] = {
            field: value for field, value in payload.items() if value is not None
        }
    return normalized


def _extract_run_outputs(result: Mapping[str, object]) -> dict[str, object]:
    """Extract outputs produced by the target run.

    Args:
        result: Evaluation result item from LangSmith.

    Returns:
        Output dictionary for the run (may be empty).

    """
    outputs = _get_attr(result.get("run"), "outputs")
    if isinstance(outputs, Mapping):
        return dict(outputs)
    return {}


def _extract_error(result: Mapping[str, object]) -> str | None:
    """Extract error information from a result if present.

    Args:
        result: Evaluation result item from LangSmith.

    Returns:
        Error message string if present.

    """
    error = result.get("error")
    return str(error) if error else None


def _get_attr(mapping_or_obj: object | None, key: str) -> object | None:
    """Read a key from a mapping or attribute from an object.

    `result["example"]` and `result["run"]` are always attribute-bearing
    objects (a real LangSmith `Run`/`Example`, or the harness's
    `_LocalRun`), never dicts -- but a value read *off* one of them (e.g.
    `example.inputs`) is a plain dict, so this single helper covers both
    without callers needing to know which shape they are holding.

    Args:
        mapping_or_obj: Mapping or object to read from.
        key: Key or attribute name.

    Returns:
        The retrieved value or None.

    """
    if mapping_or_obj is None:
        return None
    if isinstance(mapping_or_obj, Mapping):
        return mapping_or_obj.get(key)
    return getattr(mapping_or_obj, key, None)


def iter_result_rows(results_path: Path) -> Iterator[dict[str, Any]]:
    """Yield each row of a ``results.jsonl`` file, skipping blank lines.

    Args:
        results_path: Path to a ``results.jsonl`` written by
            ``run_experiment.py``.

    Yields:
        One parsed row per non-blank line. Its ``evaluators`` value is the
        flat metric map ``build_results_row`` writes.

    """
    with results_path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            if raw_line.strip():
                yield json.loads(raw_line)


def load_feedback_value_records(raw_value: object) -> list[dict[str, object]]:
    """Load a feedback ``value`` payload into a list of record dicts.

    Args:
        raw_value: Feedback payload that may already be a list of mappings or a
            JSON-encoded string containing such a list.

    Returns:
        List of dictionary records extracted from the payload.

    """
    if isinstance(raw_value, list):
        return [dict(item) for item in raw_value if isinstance(item, Mapping)]

    if not raw_value:
        return []

    with suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(str(raw_value))
        if isinstance(parsed, list):
            return [dict(item) for item in parsed if isinstance(item, Mapping)]

    return []
