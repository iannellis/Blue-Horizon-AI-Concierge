"""Tests for `write_ops.resolve_trim` and `write_ops.drop_echoed_edges`.

`resolve_trim` is pure date arithmetic shared by `_apply_cancel_instruction`
(which locks and writes) and `write_ops.preview_refund` (which only reads,
for the confirmation dialog), so it needs no database and runs in the
default (non-`db_integration`) suite. The trim/cancel behaviour this exists
to serve is also covered end-to-end through `cancel_booking` in
`tests/booking/test_write_ops.py`, but that coverage is `db_integration`-only
and does not run by default -- these tests close that gap.
"""
# ruff: noqa: S101

from __future__ import annotations

import datetime as dt

import pytest

from blue_horizon.agents.booking.write_ops import (
    BookingWriteError,
    CancelRoomInstruction,
    TrimRanges,
    drop_echoed_edges,
    resolve_trim,
)

_CHECK_IN = dt.date(2026, 9, 1)
_CHECK_OUT = dt.date(2026, 9, 10)


class TestResolveTrim:
    """resolve_trim() turns a trim/cancel instruction into release ranges."""

    def test_no_edges_set_cancels_whole_stay(self) -> None:
        """Neither edge set means the whole stay is released."""
        instruction = CancelRoomInstruction(booking_room_id=1)
        assert (
            resolve_trim(instruction, check_in=_CHECK_IN, check_out=_CHECK_OUT)
            is None
        )

    @pytest.mark.parametrize(
        ("edge", "new_date", "expected"),
        [
            ("new_check_in", dt.date(2026, 9, 4), (_CHECK_IN, dt.date(2026, 9, 4))),
            ("new_check_out", dt.date(2026, 9, 7), (dt.date(2026, 9, 7), _CHECK_OUT)),
        ],
    )
    def test_trim(
        self, edge: str, new_date: dt.date, expected: tuple[dt.date, dt.date],
    ) -> None:
        """A later check-in releases the front; an earlier check-out the back."""
        instruction = CancelRoomInstruction(booking_room_id=1, **{edge: new_date})
        released = resolve_trim(instruction, check_in=_CHECK_IN, check_out=_CHECK_OUT)
        kept = (
            (new_date, _CHECK_OUT) if edge == "new_check_in" else (_CHECK_IN, new_date)
        )
        assert released == TrimRanges(*expected, *kept)

    def test_both_edges_changed_is_rejected(self) -> None:
        """Changing both edges at once would leave a mid-stay hole."""
        instruction = CancelRoomInstruction(
            booking_room_id=1,
            new_check_in=dt.date(2026, 9, 4),
            new_check_out=dt.date(2026, 9, 7),
        )
        with pytest.raises(BookingWriteError, match="both ends"):
            resolve_trim(instruction, check_in=_CHECK_IN, check_out=_CHECK_OUT)

    def test_front_edge_outside_stay_is_rejected(self) -> None:
        """A new check-in on or before the current one is not a trim."""
        instruction = CancelRoomInstruction(
            booking_room_id=1, new_check_in=dt.date(2026, 8, 25),
        )
        with pytest.raises(BookingWriteError, match="Trim start"):
            resolve_trim(instruction, check_in=_CHECK_IN, check_out=_CHECK_OUT)

    def test_back_edge_outside_stay_is_rejected(self) -> None:
        """A new check-out on or after the current one is not a trim."""
        instruction = CancelRoomInstruction(
            booking_room_id=1, new_check_out=dt.date(2026, 9, 15),
        )
        with pytest.raises(BookingWriteError, match="Trim end"):
            resolve_trim(instruction, check_in=_CHECK_IN, check_out=_CHECK_OUT)

    def test_trim_already_applied_is_rejected_not_a_full_cancel(self) -> None:
        """A retried trim that already landed is refused, not widened.

        After the first attempt, the stay's check-out equals the trim's new
        check-out. Treating that as an echo would cancel the rest of the stay.
        """
        trimmed_out = dt.date(2026, 9, 7)
        instruction = CancelRoomInstruction(
            booking_room_id=1, new_check_out=trimmed_out,
        )
        with pytest.raises(BookingWriteError, match="already been made"):
            resolve_trim(instruction, check_in=_CHECK_IN, check_out=trimmed_out)


class TestDropEchoedEdges:
    """drop_echoed_edges() unsets edges the model restated unchanged."""

    def test_check_in_echo_is_dropped(self) -> None:
        """A restated check-in is unset; the new check-out stays."""
        new_check_out = dt.date(2026, 9, 7)
        instruction = drop_echoed_edges(
            CancelRoomInstruction(
                booking_room_id=1, new_check_in=_CHECK_IN, new_check_out=new_check_out,
            ),
            check_in=_CHECK_IN,
            check_out=_CHECK_OUT,
        )
        assert instruction.new_check_in is None
        assert instruction.new_check_out == new_check_out

    def test_check_out_echo_is_dropped(self) -> None:
        """A restated check-out is unset; the new check-in stays."""
        new_check_in = dt.date(2026, 9, 4)
        instruction = drop_echoed_edges(
            CancelRoomInstruction(
                booking_room_id=1, new_check_in=new_check_in, new_check_out=_CHECK_OUT,
            ),
            check_in=_CHECK_IN,
            check_out=_CHECK_OUT,
        )
        assert instruction.new_check_in == new_check_in
        assert instruction.new_check_out is None

    def test_both_edges_echoed_drops_both(self) -> None:
        """Both edges restated unchanged leaves neither set."""
        instruction = drop_echoed_edges(
            CancelRoomInstruction(
                booking_room_id=1, new_check_in=_CHECK_IN, new_check_out=_CHECK_OUT,
            ),
            check_in=_CHECK_IN,
            check_out=_CHECK_OUT,
        )
        assert instruction.new_check_in is None
        assert instruction.new_check_out is None
