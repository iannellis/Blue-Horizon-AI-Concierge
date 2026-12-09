"""Tests for the stress harness's pure PASS/FAIL bookkeeping.

Covers the per-user state machine in `eval/stress/workload.py`
(`_build_operation_request`, `_update_booking_state`) and the op-log walk in
`eval/stress/reconciliation.py` (`_build_thread_final_states`,
`_find_suspicious_conflicts`) over hand-built operation sequences. Nothing
here touches a database or a model.
"""

# ruff: noqa: S101

import asyncio
from datetime import date, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

from eval.stress import reconciliation
from eval.stress.models import UserState
from eval.stress.reconciliation import (
    _build_thread_final_states,
    _find_suspicious_conflicts,
    reconcile_with_db,
)
from eval.stress.workload import (
    _build_op_entry,
    _build_operation_request,
    _update_booking_state,
)

if TYPE_CHECKING:
    import pytest

_THREAD_ID = "thread-1"
_TARGET_A: dict[str, object] = {
    "room_number": 101,
    "check_in": "2027-03-01",
    "check_out": "2027-03-03",
}
_TARGET_B: dict[str, object] = {
    "room_number": 202,
    "check_in": "2027-04-10",
    "check_out": "2027-04-12",
}


def _run_op(
    state: UserState,
    requested_op: str,
    outcome: str,
    targets: list[dict[str, object]],
) -> dict[str, object]:
    """Build one operation, apply its outcome to state, and return its log entry.

    Mirrors the per-op sequence in `run_workload` minus the agent call.

    Args:
        state: Per-user state, mutated in place.
        requested_op: The sampled op type before promotion/normalisation.
        outcome: The classified outcome to apply.
        targets: Target pool; no hot targets, so selection is deterministic
            up to shuffling.

    Returns:
        The op log entry, as `run_workload` would record it.

    """
    build = _build_operation_request(
        requested_op,
        state,
        targets=targets,
        hot_targets=[],
        hot_target_probability=0.0,
    )
    _update_booking_state(state, build, outcome=outcome)
    return _build_op_entry(
        op_type=build.op_type,
        user_idx=0,
        op_idx=0,
        thread_id=_THREAD_ID,
        prompt=build.prompt,
        latency_ms=1.0,
        outcome=outcome,
        assistant_text="",
        err_text=None,
        target_used=build.target_used,
        old_room=build.old_room,
        old_check_in=build.old_check_in,
        old_check_out=build.old_check_out,
        search_calls=[],
    )


def _nights(target: dict[str, object]) -> set[tuple[int, date]]:
    """Return the booked `(room_number, night)` pairs a target occupies.

    Args:
        target: Target dict with `room_number`, `check_in`, `check_out`.

    Returns:
        One pair per night in `[check_in, check_out)`.

    """
    start = date.fromisoformat(str(target["check_in"]))
    end = date.fromisoformat(str(target["check_out"]))
    room = int(str(target["room_number"]))
    return {(room, start + timedelta(days=i)) for i in range((end - start).days)}


def _booking(target: dict[str, object]) -> dict[str, object]:
    """Return the expected final-state booking dict for a target.

    Args:
        target: Target dict with `room_number`, `check_in`, `check_out`.

    Returns:
        The dict shape `_build_thread_final_states` produces.

    """
    return {
        "room_number": target["room_number"],
        "check_in": target["check_in"],
        "check_out": target["check_out"],
    }


def test_book_modify_cancel_happy_path() -> None:
    """Successful BOOK, MODIFY, CANCEL leaves no expected booking."""
    state = UserState()
    book = _run_op(state, "BOOK", "success", [_TARGET_A])
    assert book["op_type"] == "BOOK"
    assert state.has_booking
    assert state.last_room_number == _TARGET_A["room_number"]

    modify = _run_op(state, "MODIFY", "success", [_TARGET_A, _TARGET_B])
    assert modify["op_type"] == "MODIFY"
    assert modify["old_room_number"] == _TARGET_A["room_number"]
    assert modify["room_number"] == _TARGET_B["room_number"]
    assert state.last_room_number == _TARGET_B["room_number"]
    assert _build_thread_final_states([book, modify]) == {
        _THREAD_ID: _booking(_TARGET_B),
    }

    cancel = _run_op(state, "CANCEL", "success", [_TARGET_A])
    assert cancel["op_type"] == "CANCEL"
    assert cancel["room_number"] == _TARGET_B["room_number"]
    assert not state.has_booking
    assert state.last_check_in is None
    assert _build_thread_final_states([book, modify, cancel]) == {_THREAD_ID: None}


def test_modify_conflict_reverts_user_state() -> None:
    """A MODIFY conflict reverts state and keeps the original booking expected."""
    state = UserState()
    book = _run_op(state, "BOOK", "success", [_TARGET_A])
    modify = _run_op(state, "MODIFY", "conflict", [_TARGET_A, _TARGET_B])

    assert modify["op_type"] == "MODIFY"
    assert state.has_booking
    assert state.last_room_number == _TARGET_A["room_number"]
    assert state.last_check_in == _TARGET_A["check_in"]
    assert state.last_check_out == _TARGET_A["check_out"]
    assert _build_thread_final_states([book, modify]) == {
        _THREAD_ID: _booking(_TARGET_A),
    }

    # Nobody holds the MODIFY's target, so the conflict is suspicious ...
    booked_a = frozenset(_nights(_TARGET_A))
    suspicious = _find_suspicious_conflicts([book, modify], booked_a)
    assert [s["room_number"] for s in suspicious] == [_TARGET_B["room_number"]]
    assert suspicious[0]["op_type"] == "MODIFY"

    # ... but not once another guest holds one of its nights.
    booked_both = frozenset(_nights(_TARGET_A) | _nights(_TARGET_B))
    assert _find_suspicious_conflicts([book, modify], booked_both) == []


def test_failed_book_leaves_no_booking() -> None:
    """A BOOK conflict reverts to no booking and expects nothing in the DB."""
    state = UserState()
    book = _run_op(state, "BOOK", "conflict", [_TARGET_A])

    assert not state.has_booking
    assert state.last_room_number is None
    assert _build_thread_final_states([book]) == {}


def test_op_type_promotion_and_normalisation() -> None:
    """BOOK with a booking becomes MODIFY; CANCEL without one becomes BOOK."""
    state = UserState()
    first = _run_op(state, "CANCEL", "success", [_TARGET_A])
    assert first["op_type"] == "BOOK"

    second = _run_op(state, "BOOK", "success", [_TARGET_A, _TARGET_B])
    assert second["op_type"] == "MODIFY"


def test_failed_cancel_keeps_booking() -> None:
    """A CANCEL error leaves both user state and the expected booking intact."""
    state = UserState()
    book = _run_op(state, "BOOK", "success", [_TARGET_A])
    cancel = _run_op(state, "CANCEL", "error", [_TARGET_A])

    assert state.has_booking
    assert _build_thread_final_states([book, cancel]) == {
        _THREAD_ID: _booking(_TARGET_A),
    }


def test_final_booking_without_dates_is_reported_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A final booking lacking dates counts as expected and is reported missing."""
    async def _no_booked_dates(*_args: object) -> frozenset[tuple[int, date]]:
        return frozenset()

    monkeypatch.setattr(reconciliation, "fetch_booked_dates", _no_booked_dates)
    op: dict[str, object] = {
        "thread_id": _THREAD_ID,
        "op_type": "BOOK",
        "outcome": "success",
    }
    result = asyncio.run(
        reconcile_with_db(
            None,  # type: ignore[arg-type]
            [op],
            SimpleNamespace(db=SimpleNamespace(reconcile_max_detail=5)),  # type: ignore[arg-type]
        ),
    )
    assert result["expected_bookings"] == 1
    assert result["missing_from_db"] == 1
    assert result["passed"] is False
