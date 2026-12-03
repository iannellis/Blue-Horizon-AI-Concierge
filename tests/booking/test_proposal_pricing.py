"""Tests for `proposal_pricing`, the propose-time dialog pricing."""

from __future__ import annotations

import asyncio
import datetime as dt
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

import pytest

from blue_horizon.agents.booking import proposal_pricing, queries, write_ops

if TYPE_CHECKING:
    from psycopg_pool import AsyncConnectionPool


def test_price_cancellation_refuses_a_repeated_room_stay() -> None:
    """A room-stay listed twice is refused before any dialog is priced.

    The pool is never touched, so `None` stands in for it.
    """
    stay = write_ops.PricedRoomStay(
        booking_room_id=5,
        room_id=1,
        room_number=101,
        check_in=dt.date(2026, 3, 1),
        check_out=dt.date(2026, 3, 4),
        total_amount=Decimal("300.00"),
    )
    booking = queries.BookingSummary(
        booking_id=1,
        status="confirmed",
        confirmation_number="BH000001",
        booked_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        cancelled_at=None,
        rooms=(stay,),
        total_amount=stay.total_amount,
    )
    trim: proposal_pricing.CancelRoomRequest = {
        "booking_room_id": 5, "new_check_out": dt.date(2026, 3, 2),
    }
    with pytest.raises(write_ops.BookingWriteError, match="only once"):
        asyncio.run(
            proposal_pricing.price_cancellation(
                cast("AsyncConnectionPool[Any]", None),
                booking=booking,
                rooms=[trim, trim],
            ),
        )
