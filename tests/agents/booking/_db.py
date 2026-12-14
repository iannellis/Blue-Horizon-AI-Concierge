"""Plain helpers shared by the booking tests that need a real database.

`test_db_invariants.py`, `test_write_ops.py`, `test_queries.py` and
`tests/api/test_app.py` connect as `bh_agent_rw` and hand-insert or commit
bookings, so the pool, the insert and cleanup helpers, and the commit helpers
live here once. The `rw_db_url` fixture stays in `conftest.py`.
"""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from blue_horizon.agents.booking import queries, write_ops

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

# Placeholder price for hand-inserted rows. Nothing these tests check reads
# `total_amount`; it only satisfies the column's `NOT NULL` constraint.
DUMMY_TOTAL_AMOUNT = Decimal("100.00")


@asynccontextmanager
async def small_pool(db_url: str) -> AsyncIterator[AsyncConnectionPool[Any]]:
    """Open a small connection pool for the duration of one test.

    A fresh pool is opened and closed inside each test's own `asyncio.run`
    call rather than shared across tests, since `AsyncConnectionPool`'s
    internal asyncio primitives are bound to the event loop they were
    created in.

    Args:
        db_url: Database URL to connect with.

    Yields:
        An open `AsyncConnectionPool`.

    """
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=db_url, min_size=0, max_size=2, open=False,
    )
    await pool.open()
    try:
        yield pool
    finally:
        await pool.close()


async def first_customer_ids(
    pool: AsyncConnectionPool[Any], count: int = 1,
) -> list[int]:
    """Fetch the lowest `count` seeded customer ids.

    Args:
        pool: Booking database pool.
        count: Number of distinct ids needed.

    Returns:
        list[int]: `count` distinct `customer_id` values, ascending.

    Raises:
        RuntimeError: If fewer than `count` customers are seeded.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT customer_id FROM customers ORDER BY customer_id LIMIT %s",
            (count,),
        )
        rows = await cur.fetchall()
    if len(rows) < count:
        msg = f"Fewer than {count} seeded customers."
        raise RuntimeError(msg)
    return [row["customer_id"] for row in rows]


async def insert_booking_room(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    room_id: int,
    check_in: dt.date,
    check_out: dt.date,
) -> tuple[int, int]:
    """Insert one booking and its `booking_rooms` row directly, bypassing `write_ops`.

    `room_availability` is left untouched. Both rows are written in one
    transaction, so if the insert is refused neither survives and there is
    nothing to clean up.

    Args:
        pool: Read-write booking database pool.
        customer_id: Owner of the hand-inserted `bookings` row.
        room_id: Room booked.
        check_in: First night of the stay (inclusive).
        check_out: Departure date (exclusive).

    Returns:
        tuple[int, int]: The new `booking_id` and `booking_room_id`.

    Raises:
        psycopg.errors.ExclusionViolation: If the insert overlaps an
            existing `booking_rooms` row on the same room.
        psycopg.errors.CheckViolation: If the stay covers a night marked
            `Maintenance`.

    """
    async with (
        pool.connection() as conn,
        conn.transaction(),
        conn.cursor(row_factory=dict_row) as cur,
    ):
        await cur.execute(
            "INSERT INTO bookings (customer_id) VALUES (%s) RETURNING booking_id",
            (customer_id,),
        )
        booking_id = (await cur.fetchone())["booking_id"]
        await cur.execute(
            """
            INSERT INTO booking_rooms
                (booking_id, room_id, check_in, check_out, total_amount)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING booking_room_id
            """,
            (booking_id, room_id, check_in, check_out, DUMMY_TOTAL_AMOUNT),
        )
        booking_room_id = (await cur.fetchone())["booking_room_id"]
    return booking_id, booking_room_id


async def cancel_hand_inserted_booking(
    pool: AsyncConnectionPool[Any], *, booking_id: int,
) -> None:
    """Clean up a booking created by `insert_booking_room`.

    Mirrors `write_ops.cancel_booking`'s real full-cancel behavior:
    `bh_agent_rw` has no DELETE grant on `bookings` (see
    `regrant_booking_agent_role.sql`), so the row is marked cancelled rather
    than deleted, while its `booking_rooms` rows are deleted.

    Args:
        pool: Read-write booking database pool.
        booking_id: Booking to delete `booking_rooms` rows from and cancel.

    """
    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            "DELETE FROM booking_rooms WHERE booking_id = %s", (booking_id,),
        )
        await cur.execute(
            "UPDATE bookings SET status = 'cancelled', cancelled_at = now()"
            " WHERE booking_id = %s",
            (booking_id,),
        )


_SEARCH_CANDIDATE_ROOMS = 60
# The seeded `room_availability` dataset spans a fixed, roughly year-long
# window that is not anchored to the real-world current date, so searches
# scan the whole span rather than starting from `dt.date.today()`.
_SEARCH_WINDOW_DAYS = 366


async def find_available_block(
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


@asynccontextmanager
async def committed_booking(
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
        await cancel_whole_booking(
            pool, customer_id=customer_id, booking_id=result.booking_id,
        )


async def cancel_whole_booking(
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
