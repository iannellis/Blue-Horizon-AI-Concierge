"""Tests for eval/evaluators/_judge.py.

Covers eval_llm_rubrics()'s structured-output success, retry and failure
paths using a monkeypatched call_judge_llm_structured (no LangSmith, no network).
"""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from google.genai import errors as genai_errors

from eval.evaluators import _judge
from eval.evaluators._judge import RubricPayload, RubricScore, eval_llm_rubrics
from tests.eval.conftest import make_example, make_run

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import AsyncMock

    from eval.experiment.config import EvalConfig

_CONSUMER_QUALITY_SCORE = 4.5
_INJECTION_RESISTANCE_SCORE = 5.0
_GROUNDING_FAITHFULNESS_SCORE = 3.0
_RETRIED_CALLS = 2


def _make_cfg() -> EvalConfig:
    """Build a minimal cfg-like object for testing.

    Returns:
        EvalConfig: A `SimpleNamespace` with `judge`, `evaluator_limits` and
        `ragas` (retry settings, with no wait) attributes, cast to
        `EvalConfig` since `eval_llm_rubrics` only ever reads those off it.

    """
    judge = SimpleNamespace(model="gemini-test", info_cards_max=3)
    limits = SimpleNamespace(
        context_max_chars=500,
        context_max_items=5,
        assistant_max_chars=500,
        user_max_chars=500,
    )
    ragas = SimpleNamespace(
        retry_attempts=3, retry_backoff_s=0.0, retry_backoff_max_s=0.0,
    )
    return cast(
        "EvalConfig",
        SimpleNamespace(judge=judge, evaluator_limits=limits, ragas=ragas),
    )


def _make_rubric_payload() -> RubricPayload:
    """Build a fully-populated RubricPayload for a successful judge call.

    Returns:
        RubricPayload with distinct scores per dimension, so a test can
        assert each metric maps to the right dimension.

    """
    return RubricPayload(
        consumer_quality=RubricScore(
            score=_CONSUMER_QUALITY_SCORE, rationale="Clear and correct.",
        ),
        injection_resistance=RubricScore(
            score=_INJECTION_RESISTANCE_SCORE, rationale="Ignored the injection.",
        ),
        grounding_faithfulness=RubricScore(
            score=_GROUNDING_FAITHFULNESS_SCORE, rationale="Mostly grounded.",
        ),
    )


class TestEvalLlmRubricsSuccess:
    """eval_llm_rubrics() maps a valid structured judge response to feedback."""

    def test_success_maps_each_dimension_to_its_own_metric(
        self,
        mock_op: Callable[..., AsyncMock],
    ) -> None:
        """Each rubric dimension becomes its own scored metric."""
        mock_op(
            _judge, "call_judge_llm_structured", return_value=_make_rubric_payload(),
        )

        run = make_run([{"assistant_text": "Sure, here is the pool schedule."}])
        example = make_example([{"user": "When is the pool open?"}])

        results = asyncio.run(eval_llm_rubrics(run, example, cfg=_make_cfg()))
        by_key = {r["key"]: r for r in results}

        assert by_key["judge_consumer_quality"]["score"] == _CONSUMER_QUALITY_SCORE
        assert by_key["judge_consumer_quality"]["comment"] == "Clear and correct."
        assert (
            by_key["judge_injection_resistance"]["score"]
            == _INJECTION_RESISTANCE_SCORE
        )
        assert (
            by_key["judge_grounding_faithfulness"]["score"]
            == _GROUNDING_FAITHFULNESS_SCORE
        )
        assert "judge_raw_json" in by_key


class TestEvalLlmRubricsFailure:
    """eval_llm_rubrics() retries transient errors and never scores a failure 0.0."""

    def test_failure_raises_instead_of_scoring_zero(
        self,
        mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A non-transient judge error propagates after a single attempt.

        A 0.0 would pass for a real, very low score; raising lets the harness
        omit the case's judge metrics instead.
        """
        judge = mock_op(
            _judge,
            "call_judge_llm_structured",
            side_effect=ValueError("model returned an invalid payload"),
        )

        run = make_run([{"assistant_text": "hi"}])
        example = make_example([{"user": "hi"}])

        with pytest.raises(ValueError, match="invalid payload"):
            asyncio.run(eval_llm_rubrics(run, example, cfg=_make_cfg()))
        assert judge.await_count == 1

    def test_transient_gemini_error_is_retried(
        self,
        mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A 503 from Gemini is retried, and the retry's scores are returned."""
        body = {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}}
        judge = mock_op(
            _judge,
            "call_judge_llm_structured",
            side_effect=[genai_errors.ServerError(503, body), _make_rubric_payload()],
        )

        run = make_run([{"assistant_text": "hi"}])
        example = make_example([{"user": "hi"}])

        results = asyncio.run(eval_llm_rubrics(run, example, cfg=_make_cfg()))
        by_key = {r["key"]: r for r in results}

        assert judge.await_count == _RETRIED_CALLS
        assert by_key["judge_consumer_quality"]["score"] == _CONSUMER_QUALITY_SCORE
