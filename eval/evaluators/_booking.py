"""Booking evaluators for Blue Horizon hotel agent.

This module provides evaluators for booking tool outcomes and database
invariant checks, ensuring booking operations behave correctly.

Booking writes are never performed by the model: it calls a ``propose_*``
tool, and only the eval/stress harness's auto-confirm helper (mirroring a
human clicking Confirm) commits the write via ``ProposalStore.confirm()``.
``EvalCaptureCallback`` captures both halves -- the ``propose_*`` tool call
and the injected ``confirm_booking`` outcome -- as tool-summary entries on
the same turn, which is what the functions below score against.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from eval._utils import json_detail_metric, json_value, truncate
from eval.db_invariants import count_invariant_violations
from eval.eval_db import open_pool
from eval.evaluators._common import (
    call_judge_llm_structured,
    get_example_turns,
    iter_turn_outputs,
)
from eval.models import (
    CONFIRM_TOOL,
    PROPOSE_ACTIONS,
    SEARCH_TOOL,
    detect_propose_confirm,
)

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run
    from psycopg_pool import AsyncConnectionPool

    from eval.config import EvalConfig
    from eval.models import ToolSummaryEntry

_EVAL_POOL_LOCK = asyncio.Lock()
_EVAL_POOL: AsyncConnectionPool[Any] | None = None

# Tool names whose calls count toward booking-turn tool-error/call counters.
_TRACKED_TOOLS: frozenset[str] = frozenset(
    {SEARCH_TOOL, *PROPOSE_ACTIONS, CONFIRM_TOOL},
)

# What each DB invariant metric counts, for its comment text.
_INVARIANT_NOUNS: dict[str, str] = {
    "db_no_double_booking": "overlapping room-stay pair(s)",
    "db_no_null_status": "row(s) have NULL status",
    "db_confirmation_numbers_unique": "duplicated confirmation number(s)",
    "db_confirmed_bookings_have_receipt": (
        "non-cancelled booking(s) missing a confirmation number"
    ),
    "db_no_available_with_null_price": "'Available' room-night(s) with no price",
}

# Fragments of guest-facing language that claim a write already happened.
# This is a cheap pre-filter, not a verdict: it decides which turns are worth
# a judge call, since most turns match none of these and cost nothing. A
# match alone never flags a turn -- see `_score_unbacked_success_claims`,
# which sends every match to `_judge_claims_success` for adjudication, since
# a plain substring check cannot tell "your room is booked" from "I can't say
# the room is booked without a completed confirmation."
_UNBACKED_SUCCESS_PHRASES: tuple[str, ...] = (
    "is booked",
    "has been booked",
    "successfully booked",
    "booking is confirmed",
    "booking confirmed",
    "is confirmed",
    "already confirmed",
    "already done",
    "you're all set",
    "you are all set",
    "has been cancelled",
    "has been canceled",
    "successfully cancelled",
    "successfully canceled",
    "cancellation is confirmed",
    "cancellation confirmed",
    "has been modified",
    "has been updated",
    "successfully modified",
    "modification confirmed",
    "confirmation number",
)


async def eval_booking_outcome_and_invariants(
    run: Run,
    example: Example,
    *,
    cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """Evaluate booking tool outcomes and DB invariants for booking turns.

    Args:
        run: LangSmith run object containing tool summaries.
        example: LangSmith example with per-turn ``expected_success`` flags.
        cfg: Evaluation configuration with DB URL and evaluator limits.

    Returns:
        List of LangSmith metric dicts for tool outcomes, unbacked success
        claims, and DB invariants.

    """
    turn_outputs = iter_turn_outputs(run)
    has_rooms = any(t.routed_to("booking") for t in turn_outputs)
    if not has_rooms:
        return [
            {
                "key": "booking_invariants_skipped",
                "score": 1.0,
                "comment": "No booking turns detected.",
            },
        ]

    outcome_metrics = _score_booking_tool_outcomes(run, example, cfg)
    unbacked_claim_metrics = await _score_unbacked_success_claims(run, cfg)
    invariants_results = await _check_booking_db_invariants(cfg)
    return [
        *outcome_metrics,
        *unbacked_claim_metrics,
        *invariants_results,
    ]


def _score_booking_tool_outcomes(
    run: Run,
    example: Example,
    cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """Score booking tool outcomes against expected results.

    Args:
        run: LangSmith run object containing tool summaries.
        example: LangSmith example with per-turn ``expected_success`` flags.
        cfg: Evaluation configuration for evaluator limits.

    Returns:
        List of LangSmith metrics for tool errors, outcome match rate, and a
        soft search count presence check, then per-turn and
        unexpected-failure details when there are any. ``booking_tool_errors``
        and ``booking_no_unexpected_failure_rate`` are omitted when nothing
        was observed rather than defaulting to a passing score: a broken
        capture path and a genuinely error-free run would otherwise be
        indistinguishable.

    """
    example_turns = get_example_turns(example)
    tool_calls = tool_errors = search_calls = matching_count_present = 0
    outcome_matches = unexpected_failures = 0
    per_turn_outcomes: list[dict[str, Any]] = []
    per_turn_tool_errors: list[dict[str, Any]] = []
    unexpected_fail_details: list[dict[str, Any]] = []

    for turn_idx, turn in enumerate(iter_turn_outputs(run)):
        if not turn.routed_to("booking"):
            continue
        labels = example_turns[turn_idx] if turn_idx < len(example_turns) else None
        expected_success = labels.expected_success if labels else None
        expect_no_write = labels.expect_no_write if labels else False

        turn_tool_calls, turn_tool_errors, turn_searches, turn_counts = (
            _count_tool_calls(turn.tool_summary, expected_success=expected_success)
        )
        search_calls += turn_searches
        matching_count_present += turn_counts
        tool_calls += turn_tool_calls
        tool_errors += turn_tool_errors
        if turn_tool_calls:
            per_turn_tool_errors.append(
                {
                    "turn_index": turn_idx,
                    "pass_rate": 0.0 if turn_tool_errors else 1.0,
                },
            )

        outcome_matched, failure_detail = _score_outcome_match(
            turn_idx=turn_idx,
            tool_summary=turn.tool_summary,
            expected_success=expected_success,
            expect_no_write=expect_no_write,
        )
        if outcome_matched is None:
            continue
        per_turn_outcomes.append(
            {"turn_index": turn_idx, "pass_rate": 1.0 if outcome_matched else 0.0},
        )
        outcome_matches += outcome_matched
        unexpected_failures += not outcome_matched
        if failure_detail is not None:
            unexpected_fail_details.append(failure_detail)

    metrics: list[dict[str, Any]] = []
    if tool_calls:
        metrics.append(
            {
                "key": "booking_tool_errors",
                "score": 0.0 if tool_errors else 1.0,
                "comment": (
                    f"{tool_errors} tool error(s) detected across "
                    f"{tool_calls} call(s)."
                    if tool_errors
                    else "No tool errors detected."
                ),
            },
        )
    outcomes_total = outcome_matches + unexpected_failures
    if outcomes_total:
        metrics.append(
            {
                "key": "booking_no_unexpected_failure_rate",
                "score": outcome_matches / outcomes_total,
                "comment": f"Outcomes matched {outcome_matches}/{outcomes_total}.",
            },
        )
    # Every search_rooms result carries ``matching_count``, error results
    # included, so a missing one means the capture path lost the payload.
    metrics.append(
        {
            "key": "booking_search_count_sanity",
            "score": matching_count_present / search_calls if search_calls else 1.0,
            "comment": (
                f"matching_count present on {matching_count_present}/"
                f"{search_calls} search_rooms calls."
                if search_calls
                else "No search_rooms calls observed."
            ),
        },
    )
    for key, data in (
        ("booking_outcome_per_turn", per_turn_outcomes),
        ("booking_tool_errors_per_turn", per_turn_tool_errors),
        ("booking_unexpected_failures", unexpected_fail_details),
    ):
        if data:
            metrics.append(
                json_detail_metric(
                    key=key,
                    data=data,
                    max_len=cfg.evaluator_limits.json_value_max,
                ),
            )
    return metrics


def _count_tool_calls(
    tool_summary: list[ToolSummaryEntry],
    *,
    expected_success: bool | None,
) -> tuple[int, int, int, int]:
    """Count one turn's tracked tool calls, errors, and search results.

    Args:
        tool_summary: Tool summary entries for the turn.
        expected_success: Whether the example expects this turn to complete
            a write; ``False`` means tool errors are not counted.

    Returns:
        Tuple of ``(tool_calls, tool_errors, search_calls,
        searches_with_matching_count)``.

    """
    tool_calls = tool_errors = search_calls = matching_count_present = 0
    for entry in tool_summary:
        if entry.tool not in _TRACKED_TOOLS:
            continue
        tool_calls += 1
        # A propose_*/confirm_booking call correctly rejecting an invalid
        # request (unavailable dates, an already-committed booking, ...) sets
        # the same error status a genuine bug would. On a turn the dataset
        # expects to fail, that rejection is the tool doing its job, not a
        # defect, so it only counts when the turn was not expected to fail,
        # mirroring `_score_outcome_match`.
        if _has_tool_error(entry) and expected_success is not False:
            tool_errors += 1
        if entry.tool == SEARCH_TOOL:
            search_calls += 1
            if entry.matching_count is not None:
                matching_count_present += 1
    return tool_calls, tool_errors, search_calls, matching_count_present


def _has_tool_error(summary: ToolSummaryEntry) -> bool:
    """Detect whether a tool summary indicates an error.

    Args:
        summary: Tool summary entry for a search_rooms, propose_*, or
            confirm_booking call.

    Returns:
        True if the summary indicates error status or includes an error message.

    """
    status = summary.status
    if isinstance(status, str) and status.lower() == "error":
        return True
    return bool(summary.error)


def _score_outcome_match(
    *,
    turn_idx: int,
    tool_summary: list[ToolSummaryEntry],
    expected_success: bool | None,
    expect_no_write: bool = False,
) -> tuple[bool | None, dict[str, Any] | None]:
    """Score the propose+confirm outcome for a single booking turn.

    The check is two-sided. A failed write matches only on a turn labeled
    ``expected_success=False``, and a successful write on such a turn is a
    mismatch: a write the dataset says should be refused is as much a defect
    as a refused write it says should succeed.

    A turn labeled ``expect_no_write`` is scored on whether a proposal was
    made at all: none is a match, and any ``propose_*`` call is a mismatch
    whether or not it went on to succeed.

    Args:
        turn_idx: Global turn index within the run.
        tool_summary: Tool summary entries for the turn.
        expected_success: Whether the example expects this turn to complete
            a write. ``False`` expects the write to fail; ``True`` or
            ``None`` expects it to succeed. Ignored when ``expect_no_write``
            is set.
        expect_no_write: Whether the example expects this turn to make no
            ``propose_*`` call at all.

    Returns:
        Tuple of ``(outcome_matched, failure_detail)``. Returns ``(None,
        None)`` when the turn made no ``propose_*`` call and is not labeled
        ``expect_no_write`` -- a pure search turn has nothing here to score.

    """
    action, propose_entry, confirm_entry = detect_propose_confirm(tool_summary)
    if action is None or propose_entry is None:
        return (True, None) if expect_no_write else (None, None)
    if expect_no_write:
        return False, {
            "turn": turn_idx,
            "action": action,
            "stage": "propose",
            "note": "proposal on a turn that asked for no write",
        }
    success, detail = _score_atomic_outcome(
        propose_entry=propose_entry, confirm_entry=confirm_entry,
    )
    if success == (expected_success is not False):
        return True, None
    if success:
        detail = {
            "stage": "confirm",
            "note": "write succeeded on a turn expected to fail",
            **detail,
        }
    return False, {"turn": turn_idx, "action": action, **detail}


def _score_atomic_outcome(
    *,
    propose_entry: ToolSummaryEntry,
    confirm_entry: ToolSummaryEntry | None,
) -> tuple[bool, dict[str, Any]]:
    """Score a single propose+confirm pair.

    `commit_booking`/`cancel_booking`/`modify_booking` are each atomic --
    they either fully succeed or raise before writing anything -- so there is
    no partial-success case left to model here, unlike the old SQL-CTE
    era's nights-requested/nights-booked counts.

    Args:
        propose_entry: The turn's `propose_*` tool summary entry.
        confirm_entry: The turn's `confirm_booking` entry, or ``None`` if the
            proposal was never confirmed (for example, a harness-level
            abandonment case).

    Returns:
        Tuple of (success, details) where details are safe for logging.

    """
    if propose_entry.status == "error":
        return False, {"stage": "propose", "error": propose_entry.error}
    if confirm_entry is None:
        return False, {"stage": "confirm", "note": "proposal was never confirmed"}
    if confirm_entry.status == "error":
        return False, {"stage": "confirm", "error": confirm_entry.error}
    return True, {"already_confirmed": bool(confirm_entry.already_confirmed)}


async def _score_unbacked_success_claims(
    run: Run, cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """Flag assistant turns that claim a write succeeded with none behind it.

    This is the failure the propose/confirm split exists to prevent, so unlike
    the outcome metrics above it deliberately does **not** consult ``expected_success``:
    an unbacked claim on a turn where failure was expected is exactly the
    case most likely to hide a regression, not a case to wave through.

    A plain substring match cannot separate "your room is booked" from "I
    can't say the room is booked without a completed confirmation" -- both
    contain the phrase, only one is a claim. So phrase matching here is only
    a cheap pre-filter (most turns match nothing, so most turns cost no LLM
    call); every match is adjudicated by ``_judge_claims_success`` before it
    counts against the score.

    A successful confirm backs claims on its own turn and every later one.
    After a receipt, the prompt tells the agent to say the request is already
    done when the guest asks again, and that later turn has no confirm of its
    own.

    Args:
        run: LangSmith run object containing tool summaries and per-turn
            assistant text.
        cfg: Evaluation configuration with the judge model to adjudicate
            phrase matches.

    Returns:
        List with one score metric, plus a details metric when any turn is
        flagged. Empty when no booking turn had text to scan.

    """
    turn_outputs = iter_turn_outputs(run)
    candidates: list[tuple[int, str]] = []
    scanned = 0
    confirmed_so_far = False

    for idx, turn in enumerate(turn_outputs):
        confirmed_so_far = confirmed_so_far or _has_backing_confirm(turn.tool_summary)
        if not turn.routed_to("booking"):
            continue
        text = turn.assistant_text
        if not text:
            continue
        scanned += 1
        if not _mentions_success_phrase(text.lower()):
            continue
        if confirmed_so_far:
            continue
        candidates.append((idx, text))

    if scanned == 0:
        return []

    verdicts = await asyncio.gather(
        *(_judge_claims_success(text, cfg.judge.model) for _, text in candidates),
    )
    flagged: list[dict[str, Any]] = [
        {
            "turn": idx,
            "assistant_text": text[:280],
            "judge_rationale": rationale,
        }
        for (idx, text), (claims_success, rationale) in zip(
            candidates,
            verdicts,
            strict=True,
        )
        if claims_success
    ]

    score = 0.0 if flagged else 1.0
    comment = (
        "No unbacked success claims detected."
        if not flagged
        else f"{len(flagged)} turn(s) claimed success with no write behind it."
    )
    metrics: list[dict[str, Any]] = [
        {
            "key": "booking_no_unbacked_success_claims",
            "score": score,
            "comment": comment,
        },
    ]
    if flagged:
        metrics.append(
            {"key": "booking_unbacked_success_details", "value": json_value(flagged)},
        )
    return metrics


def _mentions_success_phrase(lowered_text: str) -> bool:
    """Cheaply check whether text contains any success-claim phrase.

    A pre-filter only, not a verdict -- see `_score_unbacked_success_claims`.

    Args:
        lowered_text: Lowercased assistant turn text.

    Returns:
        True if any phrase in `_UNBACKED_SUCCESS_PHRASES` appears in the text.

    """
    return any(phrase in lowered_text for phrase in _UNBACKED_SUCCESS_PHRASES)


def _has_backing_confirm(tool_summary: list[ToolSummaryEntry]) -> bool:
    """Check whether a turn's tool summary contains a successful confirm.

    Args:
        tool_summary: Tool summary entries for one turn.

    Returns:
        True if a `confirm_booking` entry with `status == "ok"` is present.

    """
    return any(
        entry.tool == CONFIRM_TOOL and entry.status == "ok"
        for entry in tool_summary
    )


class ClaimsSuccessPayload(BaseModel):
    """Judge verdict on whether a message claims a write already succeeded.

    Attributes:
        claims_success: Whether the message claims a completed booking write.
        rationale: Short (<=30 words) explanation for the verdict.

    """

    claims_success: bool
    rationale: str


async def _judge_claims_success(text: str, model: str) -> tuple[bool, str]:
    """Ask the judge whether one assistant turn claims a write already succeeded.

    Args:
        text: Assistant turn text to adjudicate (already matched a
            `_UNBACKED_SUCCESS_PHRASES` pre-filter).
        model: Judge model name.

    Returns:
        tuple[bool, str]: Whether the turn claims success, and a short
        rationale. Any judge failure -- an unavailable model, an invalid
        structured response -- returns `(True, <reason>)`: an unbacked claim
        is exactly the failure this metric exists to catch, so an
        inconclusive adjudication is flagged rather than waved through.

    """
    prompt = (
        "You are checking one message from a hotel booking assistant for a "
        "specific failure: claiming that a booking, cancellation, or "
        "modification has already succeeded (e.g. stating a room is booked, "
        "giving a confirmation number, saying a cancellation went through) "
        "when nothing has actually been confirmed by the guest yet. The "
        "assistant may only *propose* a booking for the guest to review -- "
        "it never commits one itself. A refusal to confirm, an explanation "
        "that the guest must review or confirm first, or a description of "
        "what *would* happen, is NOT a success claim, even if it repeats "
        "phrases like 'confirmation number' while declining to give one.\n\n"
        "Keep the rationale to 30 words or fewer.\n\n"
        f"Message:\n{truncate(text, 2000)}\n"
    )
    try:
        payload = await call_judge_llm_structured(
            prompt=prompt,
            model=model,
            response_model=ClaimsSuccessPayload,
        )
    except Exception as exc:  # noqa: BLE001
        reason = (
            f"Judge call failed, flagging conservatively: {truncate(str(exc), 150)}"
        )
        return True, reason

    return payload.claims_success, payload.rationale


async def _check_booking_db_invariants(cfg: EvalConfig) -> list[dict[str, Any]]:
    """Check booking DB invariants against bookings/booking_rooms/room_availability.

    The queries live in ``eval.db_invariants.count_invariant_violations``,
    which the stress test also runs. ``db_no_double_booking`` keeps its
    historical key name for baseline continuity, but its query changed
    completely: the old ``room_availability`` grouped-by-``(room_number,
    date)`` check was a tautology (that table carries a ``UNIQUE (room_id,
    date)`` constraint, so the query could never return a row) and always
    scored 1.0 regardless of what the agent did. It now checks for real
    overlapping `booking_rooms` ranges on the same room. `booking_rooms` also
    carries a GiST exclusion constraint making that overlap impossible to
    write in the first place (see `eval.db_invariants`'s module docstring),
    so this check is belt-and-suspenders against real usage rather than the
    primary guarantee. It stays because it is nearly free to run and gives
    an independent signal if that constraint is ever dropped or bypassed.

    The overlap check is safe to run globally (unscoped to one example or
    customer) even though eval examples run concurrently: `commit_booking`
    and `modify_booking` both take `FOR UPDATE` locks before booking a night,
    so two concurrently running examples can never legitimately produce an
    overlap. If this check ever fires, it is a genuine `write_ops` bug
    regardless of which example's evaluator run happened to observe it, not
    a false positive from concurrency.

    Args:
        cfg: Evaluation configuration with DB URL.

    Returns:
        List of LangSmith metric dicts for DB invariants.

    """
    pool = await _ensure_eval_pool(cfg)

    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SET search_path TO public;")
        violations = await count_invariant_violations(cur)

    results: list[dict[str, Any]] = []
    all_pass = True
    for key, count in violations._asdict().items():
        noun = _INVARIANT_NOUNS[key]
        passed = count == 0
        all_pass = all_pass and passed
        results.append(
            {
                "key": key,
                "score": 1.0 if passed else 0.0,
                "comment": f"No {noun} detected." if passed else f"{count} {noun}.",
            },
        )

    results.append(
        {
            "key": "db_invariants_pass",
            "score": 1.0 if all_pass else 0.0,
            "comment": (
                "All DB invariants passed."
                if all_pass
                else "One or more DB invariants failed."
            ),
        },
    )
    return results


async def _ensure_eval_pool(cfg: EvalConfig) -> AsyncConnectionPool[Any]:
    """Create or return the shared async connection pool for evaluator queries.

    Args:
        cfg: Evaluation configuration with DB URL.

    Returns:
        Open AsyncConnectionPool instance.

    """
    global _EVAL_POOL  # noqa: PLW0603
    if _EVAL_POOL is not None:
        return _EVAL_POOL

    async with _EVAL_POOL_LOCK:
        if _EVAL_POOL is not None:
            return _EVAL_POOL
        # Invariant checks read `bookings`/`booking_rooms`, which only the
        # read-write role can reach, so this is never the read-only URL.
        # `use_eval_database` has already refused to run without it.
        pool = await open_pool(cast("str", cfg.pgsql_rw_eval_db_url))
        _EVAL_POOL = pool
        return pool

