"""Tests for `blue_horizon.agents.booking.write_ops` against a real database.

These exercise the only code paths permitted to mutate `bookings`,
`booking_rooms`, or `room_availability.status`, against a real Postgres
connected as `bh_agent_rw` (`PGSQL_RW_DB_URL`). Every test that leaves a
booking behind cleans it up in a `finally` block, so a single run does not
permanently consume inventory even though the shared CI branch is reset
before the whole session anyway.

Marked `db_integration` and excluded from the default `pytest` run -- see
`.github/workflows/ci.yml`'s `db-integration-tests` job, which resets the
Development branch before running these.
"""
# ruff: noqa: S101

from __future__ import annotations

import asyncio
import datetime as dt
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest
from psycopg.rows import dict_row

from blue_horizon.agents.booking import queries, write_ops
from tests.booking.conftest import (
    cancel_hand_inserted_booking,
    insert_booking_room,
    small_pool,
)
from tests.selector_loop import run_on_selector_loop

if TYPE_CHECKING:
    from psycopg_pool import AsyncConnectionPool

pytestmark = pytest.mark.db_integration


_SEARCH_CANDIDATE_ROOMS = 60
# The seeded `room_availability` dataset spans a fixed, roughly year-long
# window that is not anchored to the real-world current date (it was seeded
# once, at rest, rather than regenerated relative to "today"), so searches
# scan the whole span rather than starting from `dt.date.today()`.
_SEARCH_WINDOW_DAYS = 366


async def _find_available_block(
    pool: AsyncConnectionPool[Any],
    *,
    nights: int,
    not_before: dt.date | None = None,
) -> tuple[write_ops.RoomRequest, Decimal]:
    """Find a room and a contiguous block of currently-bookable nights.

    Scans a bounded number of rooms, most likely to succeed rather than
    depend on hardcoded dates that may already be consumed by other work on
    a shared branch.

    Args:
        pool: Read-write booking database pool.
        nights: Number of consecutive nights required.
        not_before: Earliest acceptable check-in date. Defaults to the
            earliest date in `room_availability` -- the seeded dataset spans
            a fixed window that is not anchored to the real-world current
            date, so `dt.date.today()` is not a usable lower bound here.

    Returns:
        tuple: A `RoomRequest` for the found block, and the total price of
        those nights at the time of the search (informational; re-priced
        under lock by every write_ops function that uses it).

    Raises:
        RuntimeError: If no qualifying block is found among the candidates
        searched -- indicates the shared branch is in an unusually
        fully-booked state.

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
        rows: Availability rows for one room, ordered by date, with no gaps
            assumed between consecutive dates in the underlying data.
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


async def _first_two_customer_ids(pool: AsyncConnectionPool[Any]) -> tuple[int, int]:
    """Fetch two distinct seeded customer ids.

    Args:
        pool: Read-write booking database pool.

    Returns:
        tuple[int, int]: Two distinct `customer_id` values.

    Raises:
        RuntimeError: If fewer than two customers are seeded.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT customer_id FROM customers ORDER BY customer_id LIMIT 2",
        )
        rows = await cur.fetchall()
    if len(rows) < 2:  # noqa: PLR2004
        msg = "Fewer than two seeded customers; cannot test cross-customer refusal."
        raise RuntimeError(msg)
    return rows[0]["customer_id"], rows[1]["customer_id"]


async def _first_booking_room_id(
    pool: AsyncConnectionPool[Any], *, customer_id: int, booking_id: int,
) -> int:
    """Look up the real `booking_room_id` for a just-committed booking's first room.

    `CommitResult.rooms[i].booking_room_id` is never populated by
    `commit_booking` -- it inserts each `booking_rooms` row without reading
    the generated id back into the `PricedRoomStay` it returns -- so, exactly
    like the real `propose_cancellation`/`propose_modification` tools in
    `blue_horizon.agents.booking.factory`, this resolves it via
    `list_bookings` instead.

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

    The shared branch may already hold bookings for the guest from other
    work, so the limit tests set their limit relative to this count rather
    than assuming it starts at zero.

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


class TestCommitBooking:
    """`commit_booking` -- the only path that ever books a night."""

    def test_happy_path_prices_persists_and_marks_nights_booked(
        self, rw_db_url: str,
    ) -> None:
        """A commit returns a receipt and the DB agrees with it."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=2)

                result = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                )
                try:
                    assert result.total_amount == expected_total
                    assert result.confirmation_number == f"BH{result.booking_id:06d}"
                    status, price = await _availability_status(
                        pool, room_id=request.room_id, on_date=request.check_in,
                    )
                    assert status == "Booked"
                    assert price is not None
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=result.booking_id,
)

        run_on_selector_loop(_run())

    def test_unavailable_night_raises_and_leaves_no_partial_writes(
        self, rw_db_url: str,
    ) -> None:
        """Booking an already-booked night fails, leaving no dangling booking."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)

                before = await queries.list_bookings(
                    pool, customer_id=customer_id,
                )
                active_before = len(
                    [b for b in before if b.status != "cancelled"],
                )

                first = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                )
                try:
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=customer_id,
                            rooms=[request],
                            expected_total=total,
                        )
                    bookings = await queries.list_bookings(
                        pool, customer_id=customer_id,
                    )
                    active = [b for b in bookings if b.status != "cancelled"]
                    assert len(active) == active_before + 1
                    assert any(b.booking_id == first.booking_id for b in active)
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=first.booking_id,
)

        run_on_selector_loop(_run())

    def test_all_or_nothing_across_multiple_rooms(self, rw_db_url: str) -> None:
        """One unavailable room in a multi-room request rolls back every room."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                good_request, good_total = await _find_available_block(
                    pool, nights=1,
                )
                # An already-booked night: book it first so the second
                # `commit_booking` call below sees it as unavailable.
                bad_request, bad_total = await _find_available_block(
                    pool,
                    nights=1,
                    not_before=good_request.check_in + dt.timedelta(days=1),
                )
                blocker = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[bad_request],
                    expected_total=bad_total,
                )
                try:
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=blocker.booking_id,
)

        run_on_selector_loop(_run())

    def test_total_mismatch_books_nothing(self, rw_db_url: str) -> None:
        """A total that differs from the expected one creates no booking.

        `expected_total` is the total the guest's confirmation dialog showed.
        The check runs inside the transaction, before any night is booked.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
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

        The check runs after the nights are released but before the
        transaction commits, so the mismatch must roll that release back.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                )
                try:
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_full_cancel_round_trip_preserves_price_and_reopens_night(
        self, rw_db_url: str,
    ) -> None:
        """Book then fully cancel: the night returns Available at the same price.

        Regression test for a real bug found during manual verification:
        `cancel_booking`'s default-instructions comprehension iterated the
        `_lock_booking_rooms` dict's keys (`int`s) instead of its values,
        raising `TypeError: 'int' object is not subscriptable` on every
        full-booking cancellation.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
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
                customer_id, _ = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=4)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                )
                booking_room_id = await _first_booking_room_id(
                    pool, customer_id=customer_id, booking_id=committed.booking_id,
                )
                try:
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_trim_from_front_refunds_only_trimmed_nights(self, rw_db_url: str) -> None:
        """Trimming the front of a stay refunds and reopens only that night."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=3)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                )
                booking_room_id = await _first_booking_room_id(
                    pool, customer_id=customer_id, booking_id=committed.booking_id,
                )
                # Price is never cleared by booking, so this is the same
                # price a full cancel would refund for this one night.
                _, first_night_price = await _availability_status(
                    pool, room_id=request.room_id, on_date=request.check_in,
                )
                assert first_night_price is not None
                try:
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_retried_trim_is_refused_and_keeps_remaining_nights(
        self, rw_db_url: str,
    ) -> None:
        """Running a trim a second time refuses, rather than cancelling the rest.

        A confirm whose commit landed but whose ack was lost leaves the
        proposal pending, so the guest's second Confirm runs the same trim
        again. When the commit treated an edge equal to the stay's current
        one as an echo to drop, that second run became a full cancellation of
        the nights the guest kept.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=3)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=total,
                )
                booking_room_id = await _first_booking_room_id(
                    pool, customer_id=customer_id, booking_id=committed.booking_id,
                )
                try:
                    new_check_out = request.check_out - dt.timedelta(days=1)
                    instruction = write_ops.CancelRoomInstruction(
                        booking_room_id=booking_room_id, new_check_out=new_check_out,
                    )
                    _, last_night_price = await _availability_status(
                        pool,
                        room_id=request.room_id,
                        on_date=new_check_out,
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_wrong_customer_is_refused(self, rw_db_url: str) -> None:
        """Cancelling another guest's booking is refused."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                owner_id, other_id = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=owner_id,
                    rooms=[request],
                    expected_total=total,
                )
                try:
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.cancel_booking(
                            pool,
                            customer_id=other_id,
                            booking_id=committed.booking_id,
                            expected_total=Decimal("0.00"),  # refused first
                        )
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=owner_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_unknown_booking_raises(self, rw_db_url: str) -> None:
        """Cancelling a nonexistent booking id raises `BookingWriteError`."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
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
                customer_id, _ = await _first_two_customer_ids(pool)
                old_request, old_total = await _find_available_block(pool, nights=2)
                new_request, new_total = await _find_available_block(
                    pool,
                    nights=2,
                    not_before=old_request.check_out + dt.timedelta(days=30),
                )
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[old_request],
                    expected_total=old_total,
                )
                booking_room_id = await _first_booking_room_id(
                    pool, customer_id=customer_id, booking_id=committed.booking_id,
                )
                try:
                    change = write_ops.ModifyRoomInstruction(
                        booking_room_id=booking_room_id,
                        new_room_id=new_request.room_id,
                        new_room_number=new_request.room_number,
                        new_check_in=new_request.check_in,
                        new_check_out=new_request.check_out,
                    )
                    result = await write_ops.modify_booking(
                        pool,
                        customer_id=customer_id,
                        booking_id=committed.booking_id,
                        changes=[change],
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())


class TestPriceModificationRoom:
    """`price_modification_room` -- the propose-time preview for a modification.

    Unlike `modify_booking`, this must price the replacement range without
    writing, so it cannot release the existing room-stay first. It has to
    treat nights the guest already holds under that room-stay as available on
    its own -- these tests are the regression case for when it did not: an
    in-place extension raised `BookingWriteError` on nights the guest already
    owned, even though `modify_booking` would have released and rebooked them
    without issue.
    """

    def test_extending_a_stay_in_place_prices_without_raising(
        self, rw_db_url: str,
    ) -> None:
        """Extending a booked stay's checkout in the same room does not raise."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                original, _ = await _find_available_block(pool, nights=4)
                # Book only the first half; the second half stays `Available`
                # so the extension below has somewhere free to grow into.
                held_check_out = original.check_in + dt.timedelta(days=2)
                held = write_ops.RoomRequest(
                    room_id=original.room_id,
                    room_number=original.room_number,
                    check_in=original.check_in,
                    check_out=held_check_out,
                )
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[held],
                    expected_total=await _total_for(pool, [held]),
                )
                try:
                    extended = write_ops.RoomRequest(
                        room_id=original.room_id,
                        room_number=original.room_number,
                        check_in=original.check_in,
                        check_out=original.check_out,
                    )
                    priced = await write_ops.price_modification_room(
                        pool,
                        existing_room_id=held.room_id,
                        existing_check_in=held.check_in,
                        existing_check_out=held.check_out,
                        request=extended,
                    )
                    assert priced.check_out == original.check_out
                    assert priced.total_amount > Decimal("0.00")
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_nights_outside_owned_range_still_require_available(
        self, rw_db_url: str,
    ) -> None:
        """A replacement range is still refused if its new nights are taken."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_customer, second_customer = await _first_two_customer_ids(pool)
                original, _ = await _find_available_block(pool, nights=4)
                held = write_ops.RoomRequest(
                    room_id=original.room_id,
                    room_number=original.room_number,
                    check_in=original.check_in,
                    check_out=original.check_in + dt.timedelta(days=2),
                )
                # Someone else takes the second half of the same block, so
                # extending `held` into it must still be refused.
                blocker = write_ops.RoomRequest(
                    room_id=original.room_id,
                    room_number=original.room_number,
                    check_in=held.check_out,
                    check_out=original.check_out,
                )
                first_commit = await write_ops.commit_booking(
                    pool,
                    customer_id=first_customer,
                    rooms=[held],
                    expected_total=await _total_for(pool, [held]),
                )
                second_commit = await write_ops.commit_booking(
                    pool,
                    customer_id=second_customer,
                    rooms=[blocker],
                    expected_total=await _total_for(pool, [blocker]),
                )
                try:
                    extended = write_ops.RoomRequest(
                        room_id=held.room_id,
                        room_number=held.room_number,
                        check_in=held.check_in,
                        check_out=blocker.check_out,
                    )
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.price_modification_room(
                            pool,
                            existing_room_id=held.room_id,
                            existing_check_in=held.check_in,
                            existing_check_out=held.check_out,
                            request=extended,
                        )
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=first_customer, booking_id=first_commit.booking_id,
)
                    await _cancel_whole_booking(
 pool, customer_id=second_customer, booking_id=second_commit.booking_id,
)

        run_on_selector_loop(_run())


class TestStaleProposalCommit:
    """A commit whose priced nights were taken by someone else in the meantime."""

    def test_commit_after_nights_taken_elsewhere_fails_without_partial_writes(
        self, rw_db_url: str,
    ) -> None:
        """A second commit for the same nights fails cleanly once the first commits.

        This is the scenario a stale, unconfirmed proposal hits if the guest
        confirms it after someone else already took the nights: `write_ops`
        re-validates under lock at commit time regardless of what a
        proposal's dialog showed.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_customer, second_customer = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)

                first_commit = await write_ops.commit_booking(
                    pool,
                    customer_id=first_customer,
                    rooms=[request],
                    expected_total=total,
                )
                try:
                    with pytest.raises(write_ops.BookingWriteError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=second_customer,
                            rooms=[request],
                            expected_total=total,
                        )
                    second_bookings = await queries.list_bookings(
                        pool, customer_id=second_customer,
                    )
                    assert all(
                        b.booking_id != first_commit.booking_id
                        for b in second_bookings
                    )
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=first_customer, booking_id=first_commit.booking_id,
)

        run_on_selector_loop(_run())


class TestCommitBookingConstraintTranslation:
    """`commit_booking` translates a `booking_rooms` constraint hit cleanly."""

    def test_data_drift_overlap_is_refused_not_leaked(self, rw_db_url: str) -> None:
        """A `booking_rooms`/`room_availability` drift is refused, not leaked raw.

        `_price_one_room`'s lock only ever consults `room_availability`, so
        it cannot itself detect a night already held in `booking_rooms` but
        never marked `Booked` there -- exactly the drift
        `booking_rooms_no_overlap` (and `write_ops._refuse_on_overlap`)
        exist to catch as a second line of defense. This proves that catch
        surfaces as `write_ops.BookingWriteError`, not a raw
        `psycopg.errors.ExclusionViolation` escaping `commit_booking`, and
        that the attempted commit leaves no partial write behind.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_customer, second_customer = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)

                # Bypasses `write_ops` to record the night in `booking_rooms`
                # only, leaving `room_availability` saying it is free: the
                # drift `commit_booking` cannot see before it writes.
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
                customer_id, _ = await _first_two_customer_ids(pool)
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
                customer_id, _ = await _first_two_customer_ids(pool)
                first_request, first_total = await _find_available_block(
                    pool, nights=2,
                )
                second_request, second_total = await _find_available_block(
                    pool,
                    nights=2,
                    not_before=first_request.check_out + dt.timedelta(days=30),
                )
                limit = await self._limit_with_headroom(pool, customer_id, 3)

                first = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[first_request],
                    expected_total=first_total,
                    room_night_limit=limit,
                )
                try:
                    with pytest.raises(write_ops.BookingLimitError):
                        await write_ops.commit_booking(
                            pool,
                            customer_id=customer_id,
                            rooms=[second_request],
                            expected_total=second_total,
                            room_night_limit=limit,
                        )
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=first.booking_id,
)

        run_on_selector_loop(_run())

    def test_concurrent_bookings_cannot_both_pass(self, rw_db_url: str) -> None:
        """The guest's advisory lock makes the second write count the first.

        Without it, both transactions would read the total before either
        committed, and both would book.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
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
                customer_id, _ = await _first_two_customer_ids(pool)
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

                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[old_request],
                    expected_total=old_total,
                    room_night_limit=limit,
                )
                try:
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
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())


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


class TestLockOrder:
    """Writers naming the same nights in opposite orders queue, not deadlock.

    Postgres breaks a deadlock by failing one transaction with an error
    psycopg reports as `OperationalError`, which reaches the guest as an
    outage (`BookingUnavailableError`) rather than a clean refusal.
    """

    _ROUNDS = 5

    def test_opposite_order_commits_refuse_cleanly(self, rw_db_url: str) -> None:
        """Two guests booking the same two rooms, listed in opposite orders."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_guest, second_guest = await _first_two_customer_ids(pool)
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
 pool, customer_id=guest, booking_id=outcome.booking_id,
)

        run_on_selector_loop(_run())

    def test_swapping_modifies_refuse_cleanly(self, rw_db_url: str) -> None:
        """Guest one moves from room A to B while guest two moves from B to A.

        Each releases its own room and then wants the other's, which the
        other still holds, so both are refused. Before every night was
        locked up front, each held its own release while waiting on the
        other's.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                first_guest, second_guest = await _first_two_customer_ids(pool)
                room_a, total_a = await _find_available_block(pool, nights=1)
                room_b, total_b = await _find_available_block(
                    pool,
                    nights=1,
                    not_before=room_a.check_out + dt.timedelta(days=1),
                )
                first = await write_ops.commit_booking(
                    pool,
                    customer_id=first_guest,
                    rooms=[room_a],
                    expected_total=total_a,
                )
                second = await write_ops.commit_booking(
                    pool,
                    customer_id=second_guest,
                    rooms=[room_b],
                    expected_total=total_b,
                )
                moves = [
                    (
                        guest,
                        booking.booking_id,
                        _move_instruction(
                            await _first_booking_room_id(
                                pool, customer_id=guest, booking_id=booking.booking_id,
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
                try:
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
                finally:
                    for guest, booking in (
                        (first_guest, first), (second_guest, second),
                    ):
                        await _cancel_whole_booking(
 pool, customer_id=guest, booking_id=booking.booking_id,
)

        run_on_selector_loop(_run())


class TestListCustomers:
    """`list_customers` -- the read path the UI's guest assignment relies on."""

    def test_result_is_capped_at_seeded_customer_count(self, rw_db_url: str) -> None:
        """`customers` may hold far more rows than automated assignment should offer.

        `booking_pgsql.reload_sql_tables` loads every source customer, not
        just the assignable identities, so this asserts `list_customers` caps
        its result at the `seeded_customer_count` it is given, rather than
        trusting the table to already be small.
        """
        seeded_customer_count = 3

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                async with pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute("SELECT count(*) FROM customers;")
                    row = await cur.fetchone()
                total_customers = row[0] if row is not None else 0

                customers = await queries.list_customers(
                    pool, seeded_customer_count=seeded_customer_count,
                )

                expected_count = min(seeded_customer_count, total_customers)
                assert len(customers) == expected_count
                assert [c.customer_id for c in customers] == list(
                    range(1, expected_count + 1),
                )

        run_on_selector_loop(_run())


class TestListBookings:
    """`list_bookings` -- the read path the confirmation panel relies on."""

    def test_list_bookings_includes_a_freshly_committed_booking(
        self, rw_db_url: str,
    ) -> None:
        """A just-committed booking is immediately visible to `list_bookings`."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=1)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                )
                try:
                    bookings = await queries.list_bookings(
                        pool, customer_id=customer_id,
                    )
                    matching = [
                        b for b in bookings if b.booking_id == committed.booking_id
                    ]
                    assert len(matching) == 1
                    assert matching[0].total_amount == expected_total
                    assert matching[0].confirmation_number == (
                        committed.confirmation_number
                    )
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())


class TestFindBookingForRooms:
    """`find_booking_for_rooms` -- the confirm path's lost-ack reconciliation read."""

    def test_finds_a_freshly_committed_booking(self, rw_db_url: str) -> None:
        """A just-committed booking's exact room-stays are found and match."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=2)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                )
                try:
                    found = await queries.find_booking_for_rooms(
                        pool, customer_id=customer_id, rooms=[request],
                    )
                    assert found is not None
                    assert found.booking_id == committed.booking_id
                    assert found.confirmation_number == committed.confirmation_number
                    assert found.total_amount == expected_total
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=customer_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())

    def test_returns_none_when_no_matching_booking_exists(
        self, rw_db_url: str,
    ) -> None:
        """A room-stay nobody has ever booked reconciles to nothing, not a guess."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                customer_id, _ = await _first_two_customer_ids(pool)
                request, _ = await _find_available_block(pool, nights=1)

                found = await queries.find_booking_for_rooms(
                    pool, customer_id=customer_id, rooms=[request],
                )

                assert found is None

        run_on_selector_loop(_run())

    def test_returns_none_for_a_different_customers_booking(
        self, rw_db_url: str,
    ) -> None:
        """The reconciliation read enforces ownership too, not only a fresh commit."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                owner_id, other_id = await _first_two_customer_ids(pool)
                request, total = await _find_available_block(pool, nights=1)
                committed = await write_ops.commit_booking(
                    pool,
                    customer_id=owner_id,
                    rooms=[request],
                    expected_total=total,
                )
                try:
                    found = await queries.find_booking_for_rooms(
                        pool, customer_id=other_id, rooms=[request],
                    )
                    assert found is None
                finally:
                    await _cancel_whole_booking(
 pool, customer_id=owner_id, booking_id=committed.booking_id,
)

        run_on_selector_loop(_run())
