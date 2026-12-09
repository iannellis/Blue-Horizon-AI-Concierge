"""Tests for `blue_horizon.agents.booking.write_ops` against a real database.

These exercise the only code paths permitted to mutate `bookings`,
`booking_rooms`, or `room_availability.status`, connected as `bh_agent_rw`
(`PGSQL_RW_DB_URL`). Every test that leaves a booking behind cancels it on
exit, so a run does not permanently consume inventory.
"""
# ruff: noqa: S101

from __future__ import annotations

import asyncio
import datetime as dt
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest
from psycopg.rows import dict_row

from blue_horizon.agents.booking import queries, write_ops
from tests.booking.conftest import (
    cancel_hand_inserted_booking,
    first_customer_ids,
    insert_booking_room,
    small_pool,
)
from tests.selector_loop import run_on_selector_loop

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from psycopg_pool import AsyncConnectionPool

pytestmark = pytest.mark.db_integration


_SEARCH_CANDIDATE_ROOMS = 60
# The seeded `room_availability` dataset spans a fixed, roughly year-long
# window that is not anchored to the real-world current date, so searches
# scan the whole span rather than starting from `dt.date.today()`.
_SEARCH_WINDOW_DAYS = 366


async def _find_available_block(
    pool: AsyncConnectionPool[Any],
    *,
    nights: int,
    not_before: dt.date | None = None,
) -> tuple[write_ops.RoomRequest, Decimal]:
    """Find a room and a contiguous block of currently-bookable nights.

    Args:
        pool: Read-write booking database pool.
        nights: Number of consecutive nights required.
        not_before: Earliest acceptable check-in date. Defaults to the
            earliest date in `room_availability`.

    Returns:
        tuple: A `RoomRequest` for the found block, and the total price of
        those nights at the time of the search.

    Raises:
        RuntimeError: If no qualifying block is found among the candidates
        searched, meaning the shared branch is unusually fully booked.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        if not_before is None:
            await cur.execute("SELECT MIN(date) AS earliest FROM room_availability")
            not_before = (await cur.fetchone())["earliest"]

        await cur.execute(
            "SELECT room_id, room_number FROM rooms ORDER BY room_number LIMIT %s",
            (_SEARCH_CANDIDATE_ROOMS,),
        )
        candidates = await cur.fetchall()

        for candidate in candidates:
            await cur.execute(
                """
                SELECT date, status, price FROM room_availability
                WHERE room_id = %s AND date >= %s
                ORDER BY date LIMIT %s
                """,
                (candidate["room_id"], not_before, _SEARCH_WINDOW_DAYS),
            )
            rows = await cur.fetchall()
            block = _first_contiguous_free_block(rows, nights=nights)
            if block is not None:
                check_in, check_out, total = block
                return (
                    write_ops.RoomRequest(
                        room_id=candidate["room_id"],
                        room_number=candidate["room_number"],
                        check_in=check_in,
                        check_out=check_out,
                    ),
                    total,
                )

    msg = (
        f"No {nights}-night available block found among the first "
        f"{_SEARCH_CANDIDATE_ROOMS} rooms; the shared branch may need a reset."
    )
    raise RuntimeError(msg)


def _first_contiguous_free_block(
    rows: list[dict[str, Any]], *, nights: int,
) -> tuple[dt.date, dt.date, Decimal] | None:
    """Find the first run of `nights` consecutive, bookable rows.

    Args:
        rows: Availability rows for one room, ordered by date.
        nights: Run length required.

    Returns:
        `(check_in, check_out, total_price)` for the first qualifying run,
        or `None` if no run of that length is bookable.

    """
    run: list[dict[str, Any]] = []
    for row in rows:
        is_bookable = row["status"] == "Available" and row["price"] is not None
        continues_run = run and row["date"] == run[-1]["date"] + dt.timedelta(days=1)
        if is_bookable and (not run or continues_run):
            run.append(row)
        elif is_bookable:
            run = [row]
        else:
            run = []
        if len(run) == nights:
            total = sum((r["price"] for r in run), Decimal("0.00"))
            return run[0]["date"], run[-1]["date"] + dt.timedelta(days=1), total
    return None


async def _total_for(
    pool: AsyncConnectionPool[Any], rooms: list[write_ops.RoomRequest],
) -> Decimal:
    """Price room requests read-only and sum them, as a dialog total would be.

    Args:
        pool: Read-write booking database pool.
        rooms: Room, date-range requests to price.

    Returns:
        Decimal: The sum of the priced stays' totals.

    """
    priced = await write_ops.price_rooms(pool, rooms)
    return sum((stay.total_amount for stay in priced), Decimal("0.00"))


@asynccontextmanager
async def _committed(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    rooms: list[write_ops.RoomRequest],
    expected_total: Decimal,
    room_night_limit: write_ops.RoomNightLimit | None = None,
) -> AsyncIterator[write_ops.CommitResult]:
    """Commit a booking, yield its receipt, and cancel it on exit even on error.

    Args:
        pool: Read-write booking database pool.
        customer_id: Guest booking the rooms.
        rooms: Room, date-range requests to book.
        expected_total: Total the commit must match.
        room_night_limit: Optional per-guest limit the commit enforces.

    Yields:
        write_ops.CommitResult: The commit's receipt.

    """
    result = await write_ops.commit_booking(
        pool,
        customer_id=customer_id,
        rooms=rooms,
        expected_total=expected_total,
        room_night_limit=room_night_limit,
    )
    try:
        yield result
    finally:
        await _cancel_whole_booking(
            pool, customer_id=customer_id, booking_id=result.booking_id,
        )


async def _cancel_whole_booking(
    pool: AsyncConnectionPool[Any], *, customer_id: int, booking_id: int,
) -> write_ops.CancelResult:
    """Cancel every remaining room-stay, expecting the booking's current total.

    Args:
        pool: Read-write booking database pool.
        customer_id: Owner of the booking.
        booking_id: Booking to cancel.

    Returns:
        write_ops.CancelResult: The cancellation's result.

    """
    bookings = await queries.list_bookings(pool, customer_id=customer_id)
    held = next(b for b in bookings if b.booking_id == booking_id)
    return await write_ops.cancel_booking(
        pool,
        customer_id=customer_id,
        booking_id=booking_id,
        expected_total=held.total_amount,
    )


async def _first_booking_room_id(
    pool: AsyncConnectionPool[Any], *, customer_id: int, booking_id: int,
) -> int:
    """Look up the `booking_room_id` of a booking's first room-stay.

    `CommitResult` does not carry it, so it is read back via `list_bookings`.

    Args:
        pool: Read-write booking database pool.
        customer_id: Owner of the booking.
        booking_id: Booking to look up.

    Returns:
        int: `booking_room_id` of the booking's first room-stay.

    """
    bookings = await queries.list_bookings(pool, customer_id=customer_id)
    matching = next(b for b in bookings if b.booking_id == booking_id)
    booking_room_id = matching.rooms[0].booking_room_id
    assert booking_room_id is not None
    return booking_room_id


async def _availability_status(
    pool: AsyncConnectionPool[Any], *, room_id: int, on_date: dt.date,
) -> tuple[str, Decimal | None]:
    """Read one night's `status`/`price` directly.

    Args:
        pool: Read-write booking database pool.
        room_id: Room to check.
        on_date: Date to check.

    Returns:
        tuple[str, Decimal | None]: `(status, price)`.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT status, price FROM room_availability "
            "WHERE room_id = %s AND date = %s",
            (room_id, on_date),
        )
        row = await cur.fetchone()
    return row["status"], row["price"]


async def _window_room_nights(
    pool: AsyncConnectionPool[Any], *, customer_id: int, window_hours: int,
) -> int:
    """Count a guest's room-nights on bookings made in the window.

    Args:
        pool: Read-write booking database pool.
        customer_id: Guest whose room-nights to count.
        window_hours: Length of the rolling window, ending now.

    Returns:
        int: Room-nights on the guest's non-cancelled bookings in the window.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            """
            SELECT COALESCE(SUM(br.check_out - br.check_in), 0) AS nights
            FROM booking_rooms br
            JOIN bookings b ON b.booking_id = br.booking_id
            WHERE b.customer_id = %s AND b.status <> 'cancelled'
              AND b.booked_at > now() - %s * interval '1 hour'
            """,
            (customer_id, window_hours),
        )
        row = await cur.fetchone()
    return row["nights"]


def _move_instruction(
    booking_room_id: int, request: write_ops.RoomRequest,
) -> write_ops.ModifyRoomInstruction:
    """Build an instruction moving a room-stay to a requested room and range.

    Args:
        booking_room_id: Room-stay to move.
        request: Room and date range to move it to.

    Returns:
        write_ops.ModifyRoomInstruction: The move.

    """
    return write_ops.ModifyRoomInstruction(
        booking_room_id=booking_room_id,
        new_room_id=request.room_id,
        new_room_number=request.room_number,
        new_check_in=request.check_in,
        new_check_out=request.check_out,
    )


class TestCommitBooking:
    """`commit_booking` -- the only path that ever books a night."""

    def test_happy_path_prices_persists_and_marks_nights_booked(
        self, rw_db_url: str,
    ) -> None:
        """A commit returns a receipt and the DB agrees with it."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=2)

                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                ) as result:
                    assert result.total_amount == expected_total
                    assert result.confirmation_number == f"BH{result.booking_id:06d}"
                    status, price = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert status == "Booked"
                    assert price is not None

        run_on_selector_loop(_run())

    def test_unavailable_night_raises_and_leaves_no_partial_writes(
        self, rw_db_url: str,
    ) -> None:
        """A second guest booking already-booked nights fails and adds no booking."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_customer, second_customer = await first_customer_ids(pool, 2)
                request, total = await _find_available_block(pool, nights=1)

                async def _active_count(customer_id: int) -> int:
                    bookings = await queries.list_bookings(
                        pool, customer_id=customer_id,
                    )
                    return len([b for b in bookings if b.status != "cancelled"])

                first_before = await _active_count(first_customer)
                second_before = await _active_count(second_customer)

                async with _committed(
                    pool,
                    customer_id=first_customer,
                    rooms=[request],
                    expected_total=total,
                ):
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=second_customer,
                            rooms=[request],
                            expected_total=total,
                        )
                    assert await _active_count(first_customer) == first_before + 1
                    assert await _active_count(second_customer) == second_before

        run_on_selector_loop(_run())

    def test_all_or_nothing_across_multiple_rooms(self, rw_db_url: str) -> None:
        """One unavailable room in a multi-room request rolls back every room."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                good_request, good_total = await _find_available_block(
                    pool, nights=1,
                )
                bad_request, bad_total = await _find_available_block(
                    pool,
                    nights=1,
                    not_before=good_request.check_in + dt.timedelta(days=1),
                )
                # Book the bad night first so the multi-room commit sees it taken.
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[bad_request],
                    expected_total=bad_total,
                ):
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=customer_id,
                            rooms=[good_request, bad_request],
                            expected_total=good_total + bad_total,
                        )
                    status, _ = await _availability_status(
                        pool,
                        room_id=good_request.room_id,
                        on_date=good_request.check_in,
                    )
                    assert status == "Available"

        run_on_selector_loop(_run())

    def test_total_mismatch_books_nothing(self, rw_db_url: str) -> None:
        """A total that differs from the expected one creates no booking.

        The check runs inside the transaction, before any night is booked.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)
                before = await queries.list_bookings(pool, customer_id=customer_id)

                with pytest.raises(write_ops.PricingMismatchError) as caught:
                    await write_ops.commit_booking(
                        pool,
                        customer_id=customer_id,
                        rooms=[request],
                        expected_total=total + Decimal("1.00"),
                    )

                assert caught.value.computed_total == total
                status, _ = await _availability_status(
                    pool, room_id=request.room_id, on_date=request.check_in,
                )
                assert status == "Available"
                after = await queries.list_bookings(pool, customer_id=customer_id)
                assert len(after) == len(before)

        run_on_selector_loop(_run())


class TestCancelBooking:
    """`cancel_booking` -- whole-stay cancel and end-trim."""

    def test_refund_mismatch_rolls_back_the_release(self, rw_db_url: str) -> None:
        """A refund that differs from the expected one leaves the booking intact.

        The check runs after the nights are released but before commit, so the
        mismatch must roll that release back.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                ) as committed:
                    with pytest.raises(write_ops.PricingMismatchError):
                        await write_ops.cancel_booking(
                            pool,
                            customer_id=customer_id,
                            booking_id=committed.booking_id,
                            expected_total=total + Decimal("1.00"),
                        )
                    status, _ = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert status == "Booked"

        run_on_selector_loop(_run())

    def test_full_cancel_round_trip_preserves_price_and_reopens_night(
        self, rw_db_url: str,
    ) -> None:
        """Book then fully cancel: the night returns Available at the same price."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=2)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                )

                result = await _cancel_whole_booking(
                    pool, customer_id=customer_id, booking_id=committed.booking_id,
                )

                assert result.fully_cancelled is True
                assert result.refunded_amount == expected_total
                status, price = await _availability_status(
                    pool, room_id=request.room_id, on_date=request.check_in,
                )
                assert status == "Available"
                assert price is not None  # price is never cleared by a cancel

        run_on_selector_loop(_run())

    def test_mid_stay_hole_is_refused(self, rw_db_url: str) -> None:
        """Trimming both ends of a stay at once -- a mid-stay hole -- is refused."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=4)
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                ) as committed:
                    booking_room_id = await _first_booking_room_id(
                        pool, customer_id=customer_id, booking_id=committed.booking_id,
                    )
                    instruction = write_ops.CancelRoomInstruction(
                        booking_room_id=booking_room_id,
                        new_check_in=request.check_in + dt.timedelta(days=1),
                        new_check_out=request.check_out - dt.timedelta(days=1),
                    )
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.cancel_booking(
                            pool,
                            customer_id=customer_id,
                            booking_id=committed.booking_id,
                            rooms=[instruction],
                            expected_total=Decimal("0.00"),  # refused first
                        )

        run_on_selector_loop(_run())

    def test_trim_from_front_refunds_only_trimmed_nights(self, rw_db_url: str) -> None:
        """Trimming the front of a stay refunds and reopens only that night."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=3)
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                ) as committed:
                    booking_room_id = await _first_booking_room_id(
                        pool, customer_id=customer_id, booking_id=committed.booking_id,
                    )
                    # Price is never cleared by booking, so this is what a full
                    # cancel would refund for this one night.
                    _, first_night_price = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert first_night_price is not None
                    new_check_in = request.check_in + dt.timedelta(days=1)
                    instruction = write_ops.CancelRoomInstruction(
                        booking_room_id=booking_room_id, new_check_in=new_check_in,
                    )
                    result = await write_ops.cancel_booking(
                        pool,
                        customer_id=customer_id,
                        booking_id=committed.booking_id,
                        rooms=[instruction],
                        expected_total=first_night_price,
                    )
                    assert result.fully_cancelled is False
                    assert result.refunded_amount == first_night_price
                    trimmed_status, trimmed_price = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert trimmed_status == "Available"
                    assert trimmed_price is not None
                    kept_status, _ = await _availability_status(
                        pool, room_id=request.room_id, on_date=new_check_in,
                    )
                    assert kept_status == "Booked"

        run_on_selector_loop(_run())

    def test_retried_trim_is_refused_and_keeps_remaining_nights(
        self, rw_db_url: str,
    ) -> None:
        """Running a trim a second time refuses, rather than cancelling the rest."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=3)
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                ) as committed:
                    booking_room_id = await _first_booking_room_id(
                        pool, customer_id=customer_id, booking_id=committed.booking_id,
                    )
                    new_check_out = request.check_out - dt.timedelta(days=1)
                    instruction = write_ops.CancelRoomInstruction(
                        booking_room_id=booking_room_id, new_check_out=new_check_out,
                    )
                    _, last_night_price = await _availability_status(
                        pool, room_id=request.room_id, on_date=new_check_out,
                    )
                    assert last_night_price is not None
                    await write_ops.cancel_booking(
                        pool,
                        customer_id=customer_id,
                        booking_id=committed.booking_id,
                        rooms=[instruction],
                        expected_total=last_night_price,
                    )
                    with pytest.raises(
                        write_ops.BookingWriteError, match="already been made",
                    ):
                        await write_ops.cancel_booking(
                            pool,
                            customer_id=customer_id,
                            booking_id=committed.booking_id,
                            rooms=[instruction],
                            expected_total=last_night_price,
                        )
                    kept_status, _ = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert kept_status == "Booked"

        run_on_selector_loop(_run())

    def test_wrong_customer_is_refused(self, rw_db_url: str) -> None:
        """Cancelling another guest's booking is refused."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                owner_id, other_id = await first_customer_ids(pool, 2)
                request, total = await _find_available_block(pool, nights=1)
                async with _committed(
                    pool,
                    customer_id=owner_id,
                    rooms=[request],
                    expected_total=total,
                ) as committed:
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.cancel_booking(
                            pool,
                            customer_id=other_id,
                            booking_id=committed.booking_id,
                            expected_total=Decimal("0.00"),  # refused first
                        )

        run_on_selector_loop(_run())

    def test_unknown_booking_raises(self, rw_db_url: str) -> None:
        """Cancelling a nonexistent booking id raises `BookingWriteError`."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                with pytest.raises(write_ops.BookingWriteError):
                    await write_ops.cancel_booking(
                        pool,
                        customer_id=customer_id,
                        booking_id=-1,
                        expected_total=Decimal("0.00"),  # refused first
                    )

        run_on_selector_loop(_run())


class TestModifyBooking:
    """`modify_booking` -- atomic release-and-reacquire."""

    def test_modify_releases_old_nights_and_books_new_ones(
        self, rw_db_url: str,
    ) -> None:
        """A modification frees the old room-stay and books the replacement."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                old_request, old_total = await _find_available_block(pool, nights=2)
                new_request, new_total = await _find_available_block(
                    pool,
                    nights=2,
                    not_before=old_request.check_out + dt.timedelta(days=30),
                )
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[old_request],
                    expected_total=old_total,
                ) as committed:
                    booking_room_id = await _first_booking_room_id(
                        pool, customer_id=customer_id, booking_id=committed.booking_id,
                    )
                    result = await write_ops.modify_booking(
                        pool,
                        customer_id=customer_id,
                        booking_id=committed.booking_id,
                        changes=[_move_instruction(booking_room_id, new_request)],
                        expected_total=new_total,
                    )
                    assert len(result.rooms) == 1
                    assert result.rooms[0].room_id == new_request.room_id
                    assert result.rooms[0].check_in == new_request.check_in

                    old_status, _ = await _availability_status(
                        pool, room_id=old_request.room_id, on_date=old_request.check_in,
                    )
                    assert old_status == "Available"
                    new_status, _ = await _availability_status(
                        pool, room_id=new_request.room_id, on_date=new_request.check_in,
                    )
                    assert new_status == "Booked"

        run_on_selector_loop(_run())


class TestPriceModificationRoom:
    """`price_modification_room` -- the propose-time preview, which never writes.

    It must treat nights the guest already holds under the room-stay as
    available, but still refuse nights someone else holds.
    """

    def test_extending_a_stay_in_place_prices_without_raising(
        self, rw_db_url: str,
    ) -> None:
        """Extending a booked stay's checkout in the same room does not raise."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                original, _ = await _find_available_block(pool, nights=4)
                # Book only the first half so the extension has free nights.
                held = write_ops.RoomRequest(
                    room_id=original.room_id,
                    room_number=original.room_number,
                    check_in=original.check_in,
                    check_out=original.check_in + dt.timedelta(days=2),
                )
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[held],
                    expected_total=await _total_for(pool, [held]),
                ):
                    priced = await write_ops.price_modification_room(
                        pool,
                        existing_room_id=held.room_id,
                        existing_check_in=held.check_in,
                        existing_check_out=held.check_out,
                        request=original,
                    )
                    assert priced.check_out == original.check_out
                    assert priced.total_amount > Decimal("0.00")

        run_on_selector_loop(_run())

    def test_nights_outside_owned_range_still_require_available(
        self, rw_db_url: str,
    ) -> None:
        """A replacement range is still refused if its new nights are taken."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_customer, second_customer = await first_customer_ids(pool, 2)
                original, _ = await _find_available_block(pool, nights=4)
                held = write_ops.RoomRequest(
                    room_id=original.room_id,
                    room_number=original.room_number,
                    check_in=original.check_in,
                    check_out=original.check_in + dt.timedelta(days=2),
                )
                # Someone else takes the second half of the same block.
                blocker = write_ops.RoomRequest(
                    room_id=original.room_id,
                    room_number=original.room_number,
                    check_in=held.check_out,
                    check_out=original.check_out,
                )
                async with (
                    _committed(
                        pool,
                        customer_id=first_customer,
                        rooms=[held],
                        expected_total=await _total_for(pool, [held]),
                    ),
                    _committed(
                        pool,
                        customer_id=second_customer,
                        rooms=[blocker],
                        expected_total=await _total_for(pool, [blocker]),
                    ),
                ):
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.price_modification_room(
                            pool,
                            existing_room_id=held.room_id,
                            existing_check_in=held.check_in,
                            existing_check_out=held.check_out,
                            request=original,
                        )

        run_on_selector_loop(_run())


class TestCommitBookingConstraintTranslation:
    """`commit_booking` translates a `booking_rooms` constraint hit cleanly."""

    def test_data_drift_overlap_is_refused_not_leaked(self, rw_db_url: str) -> None:
        """A `booking_rooms`/`room_availability` drift is refused, not leaked raw.

        The overlap constraint is the second line of defense; it must surface
        as `BookingWriteError`, not a raw `ExclusionViolation`, and leave no
        partial write.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_customer, second_customer = await first_customer_ids(pool, 2)
                request, total = await _find_available_block(pool, nights=1)

                # Record the night in `booking_rooms` only, leaving
                # `room_availability` saying it is free.
                drift_booking_id, _ = await insert_booking_room(
                    pool,
                    customer_id=first_customer,
                    room_id=request.room_id,
                    check_in=request.check_in,
                    check_out=request.check_out,
                )
                try:
                    before = await queries.list_bookings(
                        pool, customer_id=second_customer,
                    )
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=second_customer,
                            rooms=[request],
                            expected_total=total,
                        )
                    after = await queries.list_bookings(
                        pool, customer_id=second_customer,
                    )
                    assert len(after) == len(before)
                    status, _ = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert status == "Available"
                finally:
                    await cancel_hand_inserted_booking(
                        pool, booking_id=drift_booking_id,
                    )

        run_on_selector_loop(_run())


class TestRoomNightLimit:
    """The per-guest room-night limit, checked inside each booking write."""

    _WINDOW_HOURS = 24

    async def _limit_with_headroom(
        self, pool: AsyncConnectionPool[Any], customer_id: int, headroom: int,
    ) -> write_ops.RoomNightLimit:
        """Build a limit `headroom` room-nights above the guest's current total.

        Args:
            pool: Read-write booking database pool.
            customer_id: Guest the limit is for.
            headroom: Room-nights the guest may still book under the limit.

        Returns:
            write_ops.RoomNightLimit: The limit.

        """
        held = await _window_room_nights(
            pool, customer_id=customer_id, window_hours=self._WINDOW_HOURS,
        )
        return write_ops.RoomNightLimit(
            max_room_nights=held + headroom, window_hours=self._WINDOW_HOURS,
        )

    def test_booking_past_the_limit_books_nothing(self, rw_db_url: str) -> None:
        """The preview and the write both refuse, and no night is booked."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=2)
                limit = await self._limit_with_headroom(pool, customer_id, 1)

                with pytest.raises(write_ops.BookingLimitError):
                    await write_ops.check_room_night_limit(
                        pool,
                        customer_id=customer_id,
                        limit=limit,
                        booking_id=None,
                        nights_before=0,
                        nights_after=2,
                    )
                with pytest.raises(write_ops.BookingLimitError) as caught:
                    await write_ops.commit_booking(
                        pool,
                        customer_id=customer_id,
                        rooms=[request],
                        expected_total=total,
                        room_night_limit=limit,
                    )

                assert caught.value.total_room_nights == limit.max_room_nights + 1
                status, _ = await _availability_status(
                    pool, room_id=request.room_id, on_date=request.check_in,
                )
                assert status == "Available"

        run_on_selector_loop(_run())

    def test_a_second_booking_counts_the_first(self, rw_db_url: str) -> None:
        """Room-nights accumulate across bookings made in the window."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                first_request, first_total = await _find_available_block(
                    pool, nights=2,
                )
                second_request, second_total = await _find_available_block(
                    pool,
                    nights=2,
                    not_before=first_request.check_out + dt.timedelta(days=30),
                )
                limit = await self._limit_with_headroom(pool, customer_id, 3)

                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[first_request],
                    expected_total=first_total,
                    room_night_limit=limit,
                ):
                    with pytest.raises(write_ops.BookingLimitError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=customer_id,
                            rooms=[second_request],
                            expected_total=second_total,
                            room_night_limit=limit,
                        )

        run_on_selector_loop(_run())

    def test_concurrent_bookings_cannot_both_pass(self, rw_db_url: str) -> None:
        """The guest's advisory lock makes the second write count the first."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                first_request, first_total = await _find_available_block(
                    pool, nights=2,
                )
                second_request, second_total = await _find_available_block(
                    pool,
                    nights=2,
                    not_before=first_request.check_out + dt.timedelta(days=30),
                )
                limit = await self._limit_with_headroom(pool, customer_id, 2)

                outcomes = await asyncio.gather(
                    *(
                        write_ops.commit_booking(
                            pool,
                            customer_id=customer_id,
                            rooms=[request],
                            expected_total=total,
                            room_night_limit=limit,
                        )
                        for request, total in (
                            (first_request, first_total),
                            (second_request, second_total),
                        )
                    ),
                    return_exceptions=True,
                )
                committed = [
                    o for o in outcomes if isinstance(o, write_ops.CommitResult)
                ]
                try:
                    refused = [
                        o for o in outcomes
                        if isinstance(o, write_ops.BookingLimitError)
                    ]
                    assert len(committed) == 1
                    assert len(refused) == 1
                finally:
                    for result in committed:
                        await _cancel_whole_booking(
                            pool, customer_id=customer_id, booking_id=result.booking_id,
                        )

        run_on_selector_loop(_run())

    def test_modification_is_checked_only_when_it_adds_nights(
        self, rw_db_url: str,
    ) -> None:
        """A same-length move passes at the limit; a longer one is refused."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                old_request, old_total = await _find_available_block(pool, nights=2)
                same_length, same_total = await _find_available_block(
                    pool,
                    nights=2,
                    not_before=old_request.check_out + dt.timedelta(days=30),
                )
                longer, longer_total = await _find_available_block(
                    pool,
                    nights=3,
                    not_before=same_length.check_out + dt.timedelta(days=30),
                )
                limit = await self._limit_with_headroom(pool, customer_id, 2)

                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[old_request],
                    expected_total=old_total,
                    room_night_limit=limit,
                ) as committed:
                    booking_room_id = await _first_booking_room_id(
                        pool,
                        customer_id=customer_id,
                        booking_id=committed.booking_id,
                    )
                    await write_ops.modify_booking(
                        pool,
                        customer_id=customer_id,
                        booking_id=committed.booking_id,
                        changes=[_move_instruction(booking_room_id, same_length)],
                        expected_total=same_total,
                        room_night_limit=limit,
                    )
                    with pytest.raises(write_ops.BookingLimitError):
                        await write_ops.modify_booking(
                            pool,
                            customer_id=customer_id,
                            booking_id=committed.booking_id,
                            changes=[_move_instruction(booking_room_id, longer)],
                            expected_total=longer_total,
                            room_night_limit=limit,
                        )
                    status, _ = await _availability_status(
                        pool, room_id=longer.room_id, on_date=longer.check_in,
                    )
                    assert status == "Available"

        run_on_selector_loop(_run())


class TestLockOrder:
    """Writers naming the same nights in opposite orders queue, not deadlock.

    A Postgres deadlock reaches the guest as an outage
    (`BookingUnavailableError`) rather than a clean refusal.
    """

    _ROUNDS = 5

    def test_opposite_order_commits_refuse_cleanly(self, rw_db_url: str) -> None:
        """Two guests booking the same two rooms, listed in opposite orders."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_guest, second_guest = await first_customer_ids(pool, 2)
                for _ in range(self._ROUNDS):
                    room_a, total_a = await _find_available_block(pool, nights=1)
                    room_b, total_b = await _find_available_block(
                        pool,
                        nights=1,
                        not_before=room_a.check_out + dt.timedelta(days=1),
                    )
                    outcomes = await asyncio.gather(
                        write_ops.commit_booking(
                            pool,
                            customer_id=first_guest,
                            rooms=[room_a, room_b],
                            expected_total=total_a + total_b,
                        ),
                        write_ops.commit_booking(
                            pool,
                            customer_id=second_guest,
                            rooms=[room_b, room_a],
                            expected_total=total_a + total_b,
                        ),
                        return_exceptions=True,
                    )
                    try:
                        assert not any(
                            isinstance(o, write_ops.BookingUnavailableError)
                            for o in outcomes
                        ), outcomes
                    finally:
                        for guest, outcome in zip(
                            (first_guest, second_guest), outcomes, strict=True,
                        ):
                            if isinstance(outcome, write_ops.CommitResult):
                                await _cancel_whole_booking(
                                    pool,
                                    customer_id=guest,
                                    booking_id=outcome.booking_id,
                                )

        run_on_selector_loop(_run())

    def test_swapping_modifies_refuse_cleanly(self, rw_db_url: str) -> None:
        """Guest one moves from room A to B while guest two moves from B to A.

        Each releases its own room and then wants the other's, which the
        other still holds, so both are refused rather than deadlocking.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_guest, second_guest = await first_customer_ids(pool, 2)
                room_a, total_a = await _find_available_block(pool, nights=1)
                room_b, total_b = await _find_available_block(
                    pool,
                    nights=1,
                    not_before=room_a.check_out + dt.timedelta(days=1),
                )
                async with (
                    _committed(
                        pool,
                        customer_id=first_guest,
                        rooms=[room_a],
                        expected_total=total_a,
                    ) as first,
                    _committed(
                        pool,
                        customer_id=second_guest,
                        rooms=[room_b],
                        expected_total=total_b,
                    ) as second,
                ):
                    moves = [
                        (
                            guest,
                            booking.booking_id,
                            _move_instruction(
                                await _first_booking_room_id(
                                    pool,
                                    customer_id=guest,
                                    booking_id=booking.booking_id,
                                ),
                                target,
                            ),
                            target_total,
                        )
                        for guest, booking, target, target_total in (
                            (first_guest, first, room_b, total_b),
                            (second_guest, second, room_a, total_a),
                        )
                    ]
                    for _ in range(self._ROUNDS):
                        outcomes = await asyncio.gather(
                            *(
                                write_ops.modify_booking(
                                    pool,
                                    customer_id=guest,
                                    booking_id=booking_id,
                                    changes=[move],
                                    expected_total=move_total,
                                )
                                for guest, booking_id, move, move_total in moves
                            ),
                            return_exceptions=True,
                        )
                        assert all(
                            isinstance(o, write_ops.BookingWriteError)
                            for o in outcomes
                        ), outcomes

        run_on_selector_loop(_run())
