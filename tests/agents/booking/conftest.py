"""Fixtures and helpers shared by the booking tests that need a real database.

`test_db_invariants.py` and `test_write_ops.py` both connect as `bh_agent_rw`
and both hand-insert bookings that bypass `write_ops`, so the URL fixture, the
per-test pool, and the insert and cleanup helpers live here once.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import AsyncIterator

# Placeholder price for hand-inserted rows. Nothing these tests check reads
# `total_amount`; it only satisfies the column's `NOT NULL` constraint.
DUMMY_TOTAL_AMOUNT = Decimal("100.00")


@pytest.fixture
def rw_db_url() -> str:
    """Return `PGSQL_RW_DB_URL`; `tests/conftest.py` skips the test when unset.

    Returns:
        The read-write (`bh_agent_rw`) database URL.

    """
    return os.environ["PGSQL_RW_DB_URL"]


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
