"""Tests for `proposal_pricing`, the propose-time dialog pricing."""
# ruff: noqa: S101

from __future__ import annotations

import asyncio
import datetime as dt
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

import pytest

from blue_horizon.agents.booking import proposal_pricing, queries, write_ops

if TYPE_CHECKING:
    from psycopg_pool import AsyncConnectionPool

_STAY = write_ops.PricedRoomStay(
    booking_room_id=5,
    room_id=1,
    room_number=101,
    check_in=dt.date(2026, 3, 1),
    check_out=dt.date(2026, 3, 4),
    total_amount=Decimal("300.00"),
)
_BOOKING = queries.BookingSummary(
    booking_id=1,
    status="confirmed",
    confirmation_number="BH000001",
    booked_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    cancelled_at=None,
    rooms=(_STAY,),
    total_amount=_STAY.total_amount,
)
# The pool is never touched by these tests, so `None` stands in for it.
_NO_POOL = cast("AsyncConnectionPool[Any]", None)


def test_price_cancellation_refuses_a_repeated_room_stay() -> None:
    """A room-stay listed twice is refused before any dialog is priced."""
    trim: proposal_pricing.CancelRoomRequest = {
        "booking_room_id": 5, "new_check_out": dt.date(2026, 3, 2),
    }
    with pytest.raises(write_ops.BookingWriteError, match="only once"):
        asyncio.run(
            proposal_pricing.price_cancellation(
                _NO_POOL, booking=_BOOKING, rooms=[trim, trim],
            ),
        )


def test_price_cancellation_stores_trim_without_echoed_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restated check-in is dropped before the instruction is stored.

    The commit no longer drops echoes, so the stored instruction must
    already be a plain one-edge trim.

    Args:
        monkeypatch: Replaces the database-backed refund preview.

    """

    async def _fake_refund(*_args: object) -> Decimal:
        """Stand in for the refund preview without a database.

        Args:
            *_args: Ignored preview arguments.

        Returns:
            Decimal: A fixed refund.

        """
        return Decimal("100.00")

    monkeypatch.setattr(write_ops, "preview_refund", _fake_refund)
    trim: proposal_pricing.CancelRoomRequest = {
        "booking_room_id": 5,
        "new_check_in": _STAY.check_in,
        "new_check_out": dt.date(2026, 3, 3),
    }
    instructions, _, _ = asyncio.run(
        proposal_pricing.price_cancellation(
            _NO_POOL, booking=_BOOKING, rooms=[trim],
        ),
    )
    assert instructions == [
        write_ops.CancelRoomInstruction(
            booking_room_id=5, new_check_out=dt.date(2026, 3, 3),
        ),
    ]


@pytest.mark.parametrize(
    ("stays", "refused"),
    [
        # Same room, overlapping nights: refused even when listed out of order.
        ([(101, 5, 8), (102, 1, 9), (101, 1, 6)], True),
        # Same room, back to back: checkout day is the next check-in, allowed.
        ([(101, 1, 4), (101, 4, 6)], False),
        # Different rooms on the same nights: allowed.
        ([(101, 1, 4), (102, 1, 4)], False),
    ],
)
def test_require_no_same_room_overlap(
    stays: list[tuple[int, int, int]], *, refused: bool,
) -> None:
    """Only overlapping stays of one room are refused."""
    dated = [
        (room, dt.date(2026, 3, d_in), dt.date(2026, 3, d_out))
        for room, d_in, d_out in stays
    ]
    if refused:
        with pytest.raises(write_ops.BookingWriteError, match="Room 101"):
            proposal_pricing.require_no_same_room_overlap(dated)
    else:
        proposal_pricing.require_no_same_room_overlap(dated)
