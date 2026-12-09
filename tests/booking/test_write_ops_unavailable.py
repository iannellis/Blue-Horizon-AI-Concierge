"""Tests that write_ops, queries and pricing previews report a dead pool as unavailable.

No database is needed: `pool.connection()` is a fake that raises on entry.
"""

# ruff: noqa: S101

import asyncio
import datetime as dt
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from blue_horizon.agents.booking import queries, write_ops
from blue_horizon.agents.booking.proposal_pricing import room_id_for_number
from tests.booking._fake_pools import (
    empty_result_connection_cm,
    failing_connection_cm,
    pool_returning,
)

if TYPE_CHECKING:
    from unittest.mock import MagicMock


def _failing_pool(
    exc: BaseException = PoolTimeout("no connection"),  # noqa: B008
) -> MagicMock:
    """Build a fake pool whose checkout raises `exc` on entry.

    Args:
        exc: The exception to raise; a checkout timeout by default.

    Returns:
        A mock pool.

    """
    return pool_returning(failing_connection_cm(exc))


_ROOM_REQUEST = write_ops.RoomRequest(
    room_id=1,
    room_number=101,
    check_in=dt.date(2024, 1, 1),
    check_out=dt.date(2024, 1, 3),
)

# Unreached by every test here: each refuses or fails before the total check.
_TOTAL = Decimal("0.00")

# One case per write_ops write function, each hitting the pool-acquisition
# boundary before doing anything function-specific.
_WRITE_CALLS: dict[str, tuple[Any, dict[str, Any]]] = {
    "commit_booking": (
        write_ops.commit_booking,
        {"customer_id": 1, "rooms": [_ROOM_REQUEST], "expected_total": _TOTAL},
    ),
    "cancel_booking": (
        write_ops.cancel_booking,
        {"customer_id": 1, "booking_id": 1, "expected_total": _TOTAL},
    ),
    "modify_booking": (
        write_ops.modify_booking,
        {
            "customer_id": 1,
            "booking_id": 1,
            "changes": [],
            "expected_total": _TOTAL,
        },
    ),
}


# ---------------------------------------------------------------------------
# Operational failures become BookingUnavailableError
# ---------------------------------------------------------------------------


class TestPoolAcquisitionFailureIsUnavailable:
    """Every write function reports a dead pool as `BookingUnavailableError`."""

    @pytest.mark.parametrize("write_name", list(_WRITE_CALLS))
    @pytest.mark.parametrize(
        "exc",
        [
            psycopg.OperationalError("connection timeout expired"),
            psycopg.InterfaceError("connection already closed"),
            PoolTimeout("couldn't get a connection in time"),
            TimeoutError("timed out"),
        ],
    )
    def test_operational_failure_raises_unavailable(
        self, write_name: str, exc: BaseException,
    ) -> None:
        """A connect-time failure of any recognised kind is reported uniformly."""
        write_fn, kwargs = _WRITE_CALLS[write_name]
        pool = _failing_pool(exc)
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(write_fn(pool, **kwargs))

    def test_unavailable_error_chains_the_original_exception(self) -> None:
        """The original driver exception is preserved as the cause, for logs."""
        original = psycopg.OperationalError("connection timeout expired")
        pool = _failing_pool(original)
        with pytest.raises(write_ops.BookingUnavailableError) as exc_info:
            asyncio.run(
                write_ops.commit_booking(
                    pool, customer_id=1, rooms=[_ROOM_REQUEST], expected_total=_TOTAL,
                ),
            )
        assert exc_info.value.__cause__ is original


# ---------------------------------------------------------------------------
# BookingWriteError is never converted
# ---------------------------------------------------------------------------


class TestBookingWriteErrorNotSwallowed:
    """`reraise_operational_as_unavailable` leaves a real refusal alone."""

    def test_commit_booking_write_error_propagates_unchanged(self) -> None:
        """An ordinary refusal (no nights available) is not reported as unavailable."""
        pool = pool_returning(empty_result_connection_cm())
        with pytest.raises(write_ops.BookingWriteError) as exc_info:
            asyncio.run(
                write_ops.commit_booking(
                    pool, customer_id=1, rooms=[_ROOM_REQUEST], expected_total=_TOTAL,
                ),
            )
        assert "not available" in str(exc_info.value)

    def test_cancel_booking_write_error_propagates_unchanged(self) -> None:
        """A booking that does not exist raises `BookingWriteError`, not unavailable."""
        pool = pool_returning(empty_result_connection_cm())
        with pytest.raises(write_ops.BookingWriteError) as exc_info:
            asyncio.run(
                write_ops.cancel_booking(
                    pool, customer_id=1, booking_id=1, expected_total=_TOTAL,
                ),
            )
        assert "does not exist" in str(exc_info.value)


# ---------------------------------------------------------------------------
# The reservations-panel reads share the same handling
# ---------------------------------------------------------------------------


class TestListReadsPoolAcquisitionFailure:
    """`list_bookings` and `list_customers` report a dead pool as unavailable.

    Without this, a network outage reached `/v1/bookings` and
    `/v1/customers` as an uncaught `PoolTimeout` and a 500.
    """

    def test_list_bookings_raises_unavailable(self) -> None:
        """A checkout timeout in `list_bookings` becomes `BookingUnavailableError`."""
        pool = _failing_pool()
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(queries.list_bookings(pool, customer_id=1))

    def test_list_customers_raises_unavailable(self) -> None:
        """A checkout timeout in `list_customers` becomes `BookingUnavailableError`."""
        pool = _failing_pool()
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(queries.list_customers(pool, seeded_customer_count=15))


# ---------------------------------------------------------------------------
# find_booking_for_rooms shares the same pool-acquisition failure handling
# ---------------------------------------------------------------------------


class TestFindBookingForRoomsPoolAcquisitionFailure:
    """The reconciliation read reports a dead pool the same way the writes do.

    So the confirm-path caller (`ProposalStore.confirm`) can tell "checked
    and found nothing" (a clean `None`) apart from "could not check" (this
    exception) -- collapsing the two would let a failed reconciliation read
    report a room as lost when nothing was actually established.
    """

    @pytest.mark.parametrize(
        "exc",
        [
            psycopg.OperationalError("connection timeout expired"),
            psycopg.InterfaceError("connection already closed"),
            PoolTimeout("couldn't get a connection in time"),
            TimeoutError("timed out"),
        ],
    )
    def test_operational_failure_raises_unavailable(self, exc: BaseException) -> None:
        """A connect-time failure of any recognised kind is reported uniformly."""
        pool = _failing_pool(exc)
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(
                queries.find_booking_for_rooms(
                    pool, customer_id=1, rooms=[_ROOM_REQUEST],
                ),
            )

    def test_empty_rooms_returns_none_without_touching_the_pool(self) -> None:
        """No rooms to reconcile is a trivial `None`, never a database round trip."""
        pool = _failing_pool(
            psycopg.OperationalError("connection timeout expired"),
        )
        result = asyncio.run(
            queries.find_booking_for_rooms(pool, customer_id=1, rooms=[]),
        )
        assert result is None


# ---------------------------------------------------------------------------
# Pricing previews and factory queries
# ---------------------------------------------------------------------------


class TestPricingPreviewsRaiseUnavailable:
    """The `write_ops` pricing previews report a dead pool as unavailable."""

    def test_price_rooms(self) -> None:
        """`propose_booking`'s pricing read raises `BookingUnavailableError`."""
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(
                write_ops.price_rooms(_failing_pool(), [_ROOM_REQUEST]),
            )

    def test_price_modification_room(self) -> None:
        """`propose_modification`'s pricing read raises `BookingUnavailableError`."""
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(
                write_ops.price_modification_room(
                    _failing_pool(),
                    existing_room_id=1,
                    existing_check_in=dt.date(2024, 1, 1),
                    existing_check_out=dt.date(2024, 1, 3),
                    request=_ROOM_REQUEST,
                ),
            )


class TestFactoryQueriesRaiseUnavailable:
    """The booking factory's own queries report a dead pool as unavailable."""

    def test_room_id_for_number(self) -> None:
        """Resolving a room number raises `BookingUnavailableError`."""
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(room_id_for_number(_failing_pool(), 101))

    def test_refund_preview(self) -> None:
        """A partial cancellation's refund preview raises `BookingUnavailableError`."""
        row = write_ops.PricedRoomStay(
            booking_room_id=1,
            room_id=1,
            room_number=101,
            check_in=dt.date(2024, 1, 1),
            check_out=dt.date(2024, 1, 4),
            total_amount=Decimal("300.00"),
        )
        # A trim, not a full cancellation, so the preview queries the database.
        instruction = write_ops.CancelRoomInstruction(
            booking_room_id=1, new_check_out=dt.date(2024, 1, 2),
        )
        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(
                write_ops.preview_refund(
                    _failing_pool(), row, instruction,
                ),
            )


# ---------------------------------------------------------------------------
# A room-stay named twice is refused before the database is reached
# ---------------------------------------------------------------------------


class TestRepeatedRoomStayRefused:
    """`cancel_booking` and `modify_booking` refuse a repeated `booking_room_id`.

    A trim listed twice would subtract its refund from `total_amount` twice.
    The pool here fails to connect, so a `BookingWriteError` rather than a
    `BookingUnavailableError` proves the refusal happens first.
    """

    def test_cancel_booking_refuses_repeated_room_stay(self) -> None:
        """Two instructions for one room-stay are refused."""
        pool = _failing_pool()
        trim = write_ops.CancelRoomInstruction(
            booking_room_id=5, new_check_out=dt.date(2024, 1, 2),
        )
        with pytest.raises(write_ops.BookingWriteError, match="only once"):
            asyncio.run(
                write_ops.cancel_booking(
                    pool,
                    customer_id=1,
                    booking_id=1,
                    rooms=[trim, trim],
                    expected_total=_TOTAL,
                ),
            )

    def test_modify_booking_refuses_repeated_room_stay(self) -> None:
        """Two replacements for one room-stay are refused."""
        pool = _failing_pool()
        change = write_ops.ModifyRoomInstruction(
            booking_room_id=5,
            new_room_id=1,
            new_room_number=101,
            new_check_in=dt.date(2024, 1, 1),
            new_check_out=dt.date(2024, 1, 3),
        )
        with pytest.raises(write_ops.BookingWriteError, match="only once"):
            asyncio.run(
                write_ops.modify_booking(
                    pool,
                    customer_id=1,
                    booking_id=1,
                    changes=[change, change],
                    expected_total=_TOTAL,
                ),
            )
