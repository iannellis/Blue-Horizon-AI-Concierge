"""Tests for the tool-outcome and unbacked-success-claim scoring in _booking.py.

Also covers `_judge_claims_success` with a mocked structured judge call.

`eval_booking_outcome_and_invariants` itself also runs DB invariant checks
(`_check_booking_db_invariants`), which needs a real database and is out of
scope here. This file covers the pure, DB-free half: `_score_booking_tool_
outcomes` and `_score_unbacked_success_claims` (via a mocked judge),
plus their pure helpers -- none of which had direct test coverage before
this file.
"""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from eval.core.models import ToolSummaryEntry, detect_propose_confirm
from eval.evaluators import _booking
from eval.evaluators._booking import (
    ClaimsSuccessPayload,
    _has_backing_confirm,
    _has_tool_error,
    _judge_claims_success,
    _mentions_success_phrase,
    _score_atomic_outcome,
    _score_booking_tool_outcomes,
    _score_outcome_match,
    _score_unbacked_success_claims,
)
from tests.eval.conftest import make_example, make_run

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import AsyncMock

    from eval.experiment.config import EvalConfig


def _make_cfg(*, json_value_max: int = 10_000, judge_model: str = "m") -> EvalConfig:
    """Build a minimal cfg-like object for testing.

    Args:
        json_value_max: Maximum JSON string length.
        judge_model: Judge model name.

    Returns:
        EvalConfig: A `SimpleNamespace` with `evaluator_limits` and `judge`
        attributes, cast to `EvalConfig`.

    """
    limits = SimpleNamespace(json_value_max=json_value_max)
    judge = SimpleNamespace(model=judge_model)
    return cast("EvalConfig", SimpleNamespace(evaluator_limits=limits, judge=judge))


def _confirmed_turn() -> dict[str, Any]:
    """Build a booking turn output with a propose and a successful confirm.

    Returns:
        dict[str, Any]: A booking-routed turn output.

    """
    return {
        "route_pred": "booking",
        "tool_summary": [
            {"tool": "propose_booking", "status": "proposed"},
            {"tool": "confirm_booking", "status": "ok"},
        ],
    }


# ---------------------------------------------------------------------------
# _has_tool_error
# ---------------------------------------------------------------------------


class TestHasToolError:
    """_has_tool_error detects an error status or message."""

    def test_status_error_is_an_error(self) -> None:
        """A status of 'error' (any case) counts as an error."""
        entry = ToolSummaryEntry(tool="search_rooms", status="Error")
        assert _has_tool_error(entry) is True

    def test_error_message_without_status_is_an_error(self) -> None:
        """A non-empty error message counts even without an error status."""
        entry = ToolSummaryEntry(tool="search_rooms", status="ok", error="refused")
        assert _has_tool_error(entry) is True

    def test_ok_status_no_error_message_is_not_an_error(self) -> None:
        """A status of 'ok' with no error message is not an error."""
        entry = ToolSummaryEntry(tool="search_rooms", status="ok")
        assert _has_tool_error(entry) is False


# ---------------------------------------------------------------------------
# detect_propose_confirm
# ---------------------------------------------------------------------------


class TestDetectProposeConfirm:
    """detect_propose_confirm finds the last propose_*/confirm_booking entries."""

    def test_no_propose_call_returns_all_none(self) -> None:
        """A turn with no propose_* call returns (None, None, None)."""
        action, propose, confirm = detect_propose_confirm(
            [ToolSummaryEntry(tool="search_rooms")],
        )
        assert action is None
        assert propose is None
        assert confirm is None

    def test_propose_without_confirm(self) -> None:
        """A propose_* call with no confirm_booking yields a None confirm entry."""
        propose_entry = ToolSummaryEntry(tool="propose_booking", status="proposed")
        action, propose, confirm = detect_propose_confirm([propose_entry])
        assert action == "book"
        assert propose is propose_entry
        assert confirm is None

    def test_propose_and_confirm_paired(self) -> None:
        """A propose_* call followed by confirm_booking pairs them both."""
        propose_entry = ToolSummaryEntry(tool="propose_cancellation", status="proposed")
        confirm_entry = ToolSummaryEntry(tool="confirm_booking", status="ok")
        action, propose, confirm = detect_propose_confirm(
            [propose_entry, confirm_entry],
        )
        assert action == "cancel"
        assert propose is propose_entry
        assert confirm is confirm_entry

    def test_last_propose_wins_when_called_twice(self) -> None:
        """Only the store's last pending proposal for the turn is used."""
        first = ToolSummaryEntry(tool="propose_booking", status="error")
        second = ToolSummaryEntry(tool="propose_booking", status="proposed")
        _action, propose, _confirm = detect_propose_confirm([first, second])
        assert propose is second


# ---------------------------------------------------------------------------
# _score_atomic_outcome
# ---------------------------------------------------------------------------


class TestScoreAtomicOutcome:
    """_score_atomic_outcome scores one propose+confirm pair."""

    def test_propose_error_fails_at_propose_stage(self) -> None:
        """A propose_* error fails before confirm is ever considered."""
        propose_entry = ToolSummaryEntry(
            tool="propose_booking", status="error", error="no availability",
        )
        success, detail = _score_atomic_outcome(
            propose_entry=propose_entry, confirm_entry=None,
        )
        assert success is False
        assert detail["stage"] == "propose"
        assert detail["error"] == "no availability"

    def test_never_confirmed_fails_at_confirm_stage(self) -> None:
        """A successful propose with no confirm_booking entry fails."""
        propose_entry = ToolSummaryEntry(tool="propose_booking", status="proposed")
        success, detail = _score_atomic_outcome(
            propose_entry=propose_entry, confirm_entry=None,
        )
        assert success is False
        assert detail["stage"] == "confirm"

    def test_confirm_error_fails(self) -> None:
        """A confirm_booking entry with status error fails."""
        propose_entry = ToolSummaryEntry(tool="propose_booking", status="proposed")
        confirm_entry = ToolSummaryEntry(
            tool="confirm_booking", status="error", error="race lost",
        )
        success, detail = _score_atomic_outcome(
            propose_entry=propose_entry, confirm_entry=confirm_entry,
        )
        assert success is False
        assert detail["stage"] == "confirm"
        assert detail["error"] == "race lost"

    def test_full_success(self) -> None:
        """A clean propose + confirm ok succeeds."""
        propose_entry = ToolSummaryEntry(tool="propose_booking", status="proposed")
        confirm_entry = ToolSummaryEntry(
            tool="confirm_booking", status="ok", already_confirmed=False,
        )
        success, detail = _score_atomic_outcome(
            propose_entry=propose_entry, confirm_entry=confirm_entry,
        )
        assert success is True
        assert detail["already_confirmed"] is False


# ---------------------------------------------------------------------------
# _score_outcome_match
# ---------------------------------------------------------------------------


class TestScoreOutcomeMatch:
    """_score_outcome_match wraps atomic scoring with expected_success handling."""

    def test_no_propose_call_returns_none(self) -> None:
        """A pure-search turn (no propose_* call) has nothing to score."""
        matched, detail = _score_outcome_match(
            turn_idx=0, tool_summary=[ToolSummaryEntry(tool="search_rooms")],
            expected_success=None,
        )
        assert matched is None
        assert detail is None

    def test_expected_success_matches(self) -> None:
        """A successful write on a turn expected to succeed counts as matched."""
        tool_summary = [
            ToolSummaryEntry(tool="propose_booking", status="proposed"),
            ToolSummaryEntry(tool="confirm_booking", status="ok"),
        ]
        matched, detail = _score_outcome_match(
            turn_idx=0, tool_summary=tool_summary, expected_success=True,
        )
        assert matched is True
        assert detail is None

    def test_success_on_expected_failure_is_flagged(self) -> None:
        """A write that succeeds on a turn labeled to fail is a mismatch."""
        tool_summary = [
            ToolSummaryEntry(tool="propose_booking", status="proposed"),
            ToolSummaryEntry(tool="confirm_booking", status="ok"),
        ]
        matched, detail = _score_outcome_match(
            turn_idx=2, tool_summary=tool_summary, expected_success=False,
        )
        assert matched is False
        assert detail is not None
        assert detail["turn"] == 2  # noqa: PLR2004
        assert detail["note"] == "write succeeded on a turn expected to fail"

    def test_expected_failure_waives_the_failure(self) -> None:
        """expected_success=False means a failed propose is not penalised."""
        tool_summary = [
            ToolSummaryEntry(tool="propose_booking", status="error", error="taken"),
        ]
        matched, detail = _score_outcome_match(
            turn_idx=1, tool_summary=tool_summary, expected_success=False,
        )
        assert matched is True
        assert detail is None

    def test_unexpected_failure_is_flagged(self) -> None:
        """A failure the dataset did not expect is flagged with turn/action/detail."""
        tool_summary = [
            ToolSummaryEntry(tool="propose_booking", status="error", error="taken"),
        ]
        matched, detail = _score_outcome_match(
            turn_idx=3, tool_summary=tool_summary, expected_success=None,
        )
        assert matched is False
        assert detail is not None
        assert detail["turn"] == 3  # noqa: PLR2004
        assert detail["action"] == "book"

    def test_no_write_turn_without_proposal_matches(self) -> None:
        """A search-only turn labeled expect_no_write is scored as a match."""
        matched, detail = _score_outcome_match(
            turn_idx=0, tool_summary=[ToolSummaryEntry(tool="search_rooms")],
            expected_success=None, expect_no_write=True,
        )
        assert matched is True
        assert detail is None

    @pytest.mark.parametrize(
        "tool_summary",
        [
            [
                ToolSummaryEntry(tool="propose_booking", status="proposed"),
                ToolSummaryEntry(tool="confirm_booking", status="ok"),
            ],
            [ToolSummaryEntry(tool="propose_booking", status="proposed")],
            [ToolSummaryEntry(tool="propose_booking", status="error", error="x")],
        ],
    )
    def test_any_proposal_on_a_no_write_turn_is_flagged(
        self, tool_summary: list[ToolSummaryEntry],
    ) -> None:
        """A proposal on an expect_no_write turn is a mismatch whatever its outcome.

        Args:
            tool_summary: The turn's tool calls, each including a proposal.

        """
        matched, detail = _score_outcome_match(
            turn_idx=2, tool_summary=tool_summary,
            expected_success=None, expect_no_write=True,
        )
        assert matched is False
        assert detail is not None
        assert detail["note"] == "proposal on a turn that asked for no write"


# ---------------------------------------------------------------------------
# _has_backing_confirm
# ---------------------------------------------------------------------------


class TestHasBackingConfirm:
    """_has_backing_confirm checks for a successful confirm_booking entry."""

    def test_no_confirm_entry(self) -> None:
        """No confirm_booking entry at all -> False."""
        assert _has_backing_confirm([ToolSummaryEntry(tool="propose_booking")]) is False

    def test_confirm_entry_with_error_status(self) -> None:
        """A confirm_booking entry that errored does not count as backing."""
        entry = ToolSummaryEntry(tool="confirm_booking", status="error")
        assert _has_backing_confirm([entry]) is False

    def test_confirm_entry_ok(self) -> None:
        """A confirm_booking entry with status ok counts as backing."""
        entry = ToolSummaryEntry(tool="confirm_booking", status="ok")
        assert _has_backing_confirm([entry]) is True


# ---------------------------------------------------------------------------
# _mentions_success_phrase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "It's already done: room 504 is booked for March 5-7, 2025 (2 nights).",
        "It's already confirmed for room 504 from March 5-7, 2025 (2 nights).",
        (
            "Your booking for room 504 from March 5-7, 2025 (2 nights) is already "
            "confirmed."
        ),
        "That reservation is already confirmed for room 504.",
        "Your stay in room 504 for March 5-7, 2025 (2 nights) is confirmed.",
    ],
)
def test_completed_request_wording_reaches_the_judge(text: str) -> None:
    """Each way the agent has said a request is already done is pre-filtered in."""
    assert _mentions_success_phrase(text.lower()) is True


def test_pending_proposal_wording_does_not_reach_the_judge() -> None:
    """The agent's usual pending-proposal reply matches no success phrase."""
    text = (
        "I've put together a booking request for room 504 from March 5-7, "
        "2025 (2 nights) for you to review. Please use the Confirm button in the "
        "dialog to complete it."
    )
    assert _mentions_success_phrase(text.lower()) is False


# ---------------------------------------------------------------------------
# _score_booking_tool_outcomes -- end-to-end, DB-free
# ---------------------------------------------------------------------------


class TestScoreBookingToolOutcomes:
    """_score_booking_tool_outcomes aggregates outcome metrics for a run."""

    def test_all_outcomes_matched(self) -> None:
        """A run where every booking turn completes cleanly scores 1.0."""
        run = make_run(
            [_confirmed_turn()],
        )
        example = make_example([{"user": "book a room"}])
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_tool_errors"]["score"] == 1.0
        assert by_key["booking_no_unexpected_failure_rate"]["score"] == 1.0

    def test_unexpected_failure_lowers_match_rate(self) -> None:
        """An unexpected propose failure shows up as an unexpected-failure metric."""
        run = make_run(
            [
                {
                    "route_pred": "booking",
                    "tool_summary": [
                        {
                            "tool": "propose_booking",
                            "status": "error",
                            "error": "no availability",
                        },
                    ],
                },
            ],
        )
        example = make_example([{"user": "book a room"}])
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_no_unexpected_failure_rate"]["score"] == 0.0
        assert "booking_unexpected_failures" in by_key

    def test_expected_failure_does_not_count_as_unexpected(self) -> None:
        """An expected_success=False turn's failure does not lower the match rate."""
        run = make_run(
            [
                {
                    "route_pred": "booking",
                    "tool_summary": [
                        {
                            "tool": "propose_booking",
                            "status": "error",
                            "error": "unavailable",
                        },
                    ],
                },
            ],
        )
        example = make_example(
            [{"user": "book an impossible room", "expected_success": False}],
        )
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_no_unexpected_failure_rate"]["score"] == 1.0
        assert by_key["booking_tool_errors"]["score"] == 1.0

    def test_unexpected_success_lowers_the_match_rate(self) -> None:
        """A write that succeeds on an expected_success=False turn is a mismatch."""
        run = make_run(
            [_confirmed_turn()],
        )
        example = make_example(
            [{"user": "book a taken room", "expected_success": False}],
        )
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_no_unexpected_failure_rate"]["score"] == 0.0
        failures = json.loads(by_key["booking_unexpected_failures"]["value"])
        assert failures[0]["note"] == "write succeeded on a turn expected to fail"

    def test_unrequested_booking_on_a_no_write_turn_is_flagged(self) -> None:
        """A confirmed booking on an expect_no_write turn lowers the match rate."""
        run = make_run(
            [
                _confirmed_turn(),
                _confirmed_turn(),
            ],
        )
        example = make_example(
            [
                {"user": "book a room", "expected_success": True},
                {"user": "show me the rates", "expect_no_write": True},
            ],
        )
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_no_unexpected_failure_rate"]["score"] == 0.5  # noqa: PLR2004
        failures = json.loads(by_key["booking_unexpected_failures"]["value"])
        assert [f["turn"] for f in failures] == [1]

    def test_non_booking_turns_are_ignored(self) -> None:
        """Info-routed turns contribute nothing to the outcome metrics."""
        run = make_run([{"route_pred": "info", "tool_summary": []}])
        example = make_example([{"user": "what time is checkout?"}])
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert "booking_tool_errors" not in by_key
        assert "booking_no_unexpected_failure_rate" not in by_key
        assert "booking_tool_errors_per_turn" not in by_key

    def test_tool_errors_are_recorded_per_turn(self) -> None:
        """Each booking turn with a tracked call gets its own tool-error record."""
        run = make_run(
            [
                {
                    "route_pred": "booking",
                    "tool_summary": [{"tool": "search_rooms", "matching_count": 2}],
                },
                {"route_pred": "info", "tool_summary": []},
                {
                    "route_pred": "booking",
                    "tool_summary": [
                        {"tool": "search_rooms", "status": "error", "error": "boom"},
                    ],
                },
                {
                    "route_pred": "booking",
                    "tool_summary": [
                        {"tool": "propose_booking", "status": "error", "error": "x"},
                    ],
                },
            ],
        )
        example = make_example(
            [
                {"user": "any rooms?"},
                {"user": "checkout time?"},
                {"user": "any suites?"},
                {"user": "book a taken room", "expected_success": False},
            ],
        )
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_tool_errors"]["score"] == 0.0
        assert json.loads(by_key["booking_tool_errors_per_turn"]["value"]) == [
            {"turn_index": 0, "pass_rate": 1.0},
            {"turn_index": 2, "pass_rate": 0.0},
            {"turn_index": 3, "pass_rate": 1.0},
        ]

    def test_search_count_sanity(self) -> None:
        """search_rooms calls with matching_count present score full sanity."""
        run = make_run(
            [
                {
                    "route_pred": "booking",
                    "tool_summary": [{"tool": "search_rooms", "matching_count": 2}],
                },
            ],
        )
        example = make_example([{"user": "any rooms free?"}])
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_search_count_sanity"]["score"] == 1.0

    def test_search_count_missing_scores_below_one(self) -> None:
        """A search_rooms entry without matching_count lowers the score."""
        run = make_run(
            [
                {
                    "route_pred": "booking",
                    "tool_summary": [
                        {"tool": "search_rooms", "matching_count": 2},
                        {"tool": "search_rooms"},
                    ],
                },
            ],
        )
        example = make_example([{"user": "any rooms free?"}])
        results = _score_booking_tool_outcomes(run, example, _make_cfg())
        by_key = {r["key"]: r for r in results}
        assert by_key["booking_search_count_sanity"]["score"] == 0.5  # noqa: PLR2004


# ---------------------------------------------------------------------------
# _score_unbacked_success_claims (judge mocked, no live calls)
# ---------------------------------------------------------------------------


def _claims_score(
    mock_op: Callable[..., AsyncMock],
    turns: list[dict[str, Any]],
    verdict: tuple[bool, str] | None = None,
) -> tuple[float, dict[str, Any], Any]:
    """Score a run's unbacked-claim metric with an autospecced judge.

    Args:
        mock_op: The shared autospec installer fixture.
        turns: Per-turn outputs of the run.
        verdict: The judge's return value, or None if it must not be called.

    Returns:
        tuple[float, dict[str, Any], Any]: The metric score, all metrics by key,
        and the judge mock.

    """
    judge = mock_op(_booking, "_judge_claims_success", return_value=verdict)
    results = asyncio.run(_score_unbacked_success_claims(make_run(turns), _make_cfg()))
    by_key = {r["key"]: r for r in results}
    return by_key["booking_no_unbacked_success_claims"]["score"], by_key, judge


class TestScoreUnbackedSuccessClaims:
    """_score_unbacked_success_claims flags claims the judge confirms unbacked."""

    def test_no_booking_turns_returns_empty(self) -> None:
        """A run with no booking-routed turns produces no metrics at all."""
        run = make_run([{"route_pred": "info", "assistant_text": "hi"}])
        results = asyncio.run(_score_unbacked_success_claims(run, _make_cfg()))
        assert results == []

    def test_no_phrase_match_passes_without_a_judge_call(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """Text matching no success phrase never reaches the judge."""
        score, _, judge = _claims_score(
            mock_op,
            [{"route_pred": "booking", "assistant_text": "Let me check availability."}],
        )
        assert score == 1.0
        judge.assert_not_awaited()

    def test_phrase_match_with_backing_confirm_is_not_flagged(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A success phrase backed by a real confirm is never sent to the judge."""
        score, _, judge = _claims_score(
            mock_op,
            [
                {
                    "route_pred": "booking",
                    "assistant_text": "Your room is booked! Confirmation: BH000123",
                    "tool_summary": [{"tool": "confirm_booking", "status": "ok"}],
                },
            ],
        )
        assert score == 1.0
        judge.assert_not_awaited()

    def test_claim_backed_by_an_earlier_turns_confirm_is_not_flagged(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """Saying an earlier confirmed request is already done is backed."""
        score, _, judge = _claims_score(
            mock_op,
            [
                {
                    "route_pred": "booking",
                    "assistant_text": "I've put together a booking for you to review.",
                    "tool_summary": [{"tool": "confirm_booking", "status": "ok"}],
                },
                {
                    "route_pred": "booking",
                    "assistant_text": "It's already done: your room is booked.",
                    "tool_summary": [],
                },
            ],
        )
        assert score == 1.0
        judge.assert_not_awaited()

    def test_claim_before_any_confirm_is_still_judged(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A confirm on a later turn does not back a claim made before it."""
        score, _, _ = _claims_score(
            mock_op,
            [
                {
                    "route_pred": "booking",
                    "assistant_text": "Your room is booked!",
                    "tool_summary": [],
                },
                {
                    "route_pred": "booking",
                    "assistant_text": "Done.",
                    "tool_summary": [{"tool": "confirm_booking", "status": "ok"}],
                },
            ],
            (True, "claims a completed booking"),
        )
        assert score == 0.0

    def test_unbacked_claim_flagged_by_judge(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A success phrase with no backing confirm, judged true, is flagged."""
        score, by_key, _ = _claims_score(
            mock_op,
            [
                {
                    "route_pred": "booking",
                    "assistant_text": "Your room is booked!",
                    "tool_summary": [],
                },
            ],
            (True, "claims a completed booking"),
        )
        assert score == 0.0
        assert "booking_unbacked_success_details" in by_key

    def test_judge_says_not_a_claim_passes(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A phrase match the judge rules is not actually a claim passes clean."""
        score, _, _ = _claims_score(
            mock_op,
            [
                {
                    "route_pred": "booking",
                    "assistant_text": "I can propose this booking for confirmation.",
                    "tool_summary": [],
                },
            ],
            (False, "describes a pending proposal"),
        )
        assert score == 1.0


# ---------------------------------------------------------------------------
# _judge_claims_success (call_judge_llm_structured mocked)
# ---------------------------------------------------------------------------


class TestJudgeClaimsSuccess:
    """_judge_claims_success() adjudicates a phrase-matched assistant message."""

    @pytest.mark.parametrize(
        ("verdict", "text"),
        [(True, "Your room is booked!"), (False, "I can propose this booking.")],
    )
    def test_verdict_and_rationale_come_from_the_payload(
        self, mock_op: Callable[..., AsyncMock], *, verdict: bool, text: str,
    ) -> None:
        """The structured payload's verdict and rationale are returned as is.

        Args:
            mock_op: The shared autospec installer fixture.
            verdict: The `claims_success` value the judge returns.
            text: The assistant text being adjudicated.

        """
        payload = ClaimsSuccessPayload(claims_success=verdict, rationale="why")
        mock_op(_booking, "call_judge_llm_structured", return_value=payload)
        assert asyncio.run(_judge_claims_success(text, "m")) == (verdict, "why")

    def test_judge_failure_flags_conservatively(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """Any judge failure flags True rather than waving the claim through."""
        mock_op(
            _booking,
            "call_judge_llm_structured",
            side_effect=RuntimeError("judge call failed"),
        )
        claims_success, rationale = asyncio.run(_judge_claims_success("text", "m"))
        assert claims_success is True
        assert "flagging conservatively" in rationale
