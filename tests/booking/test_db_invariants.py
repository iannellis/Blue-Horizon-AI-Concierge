"""Tests for `booking_rooms`'s overlap constraint and maintenance trigger.

Rows are hand-inserted via raw SQL, bypassing `write_ops`, so the schema-level
backstops (`booking_rooms_no_overlap`, `prevent_maintenance_booking`) are
exercised directly.

Marked `db_integration`; see `.github/workflows/ci.yml`.
"""
# ruff: noqa: S101

from __future__ import annotations

import datetime as dt
import os
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from psycopg.rows import dict_row

from eval.db_invariants import find_overlapping_booking_rooms
from tests.booking.conftest import (
    DUMMY_TOTAL_AMOUNT,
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


@pytest.fixture
def root_db_url() -> str:
    """Return `PGSQL_ROOT_DB_URL`, needed for the DDL `bh_agent_rw` lacks.

    Returns:
        The schema-owning role's database URL.

    """
    return os.environ["PGSQL_ROOT_DB_URL"]


async def _first_room_id(pool: AsyncConnectionPool[Any]) -> int:
    """Fetch a seeded room id to hand-insert bookings against.

    Args:
        pool: Read-write booking database pool.

    Returns:
        A `room_id` value.

    Raises:
        RuntimeError: If no rooms are seeded.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute("SELECT room_id FROM rooms ORDER BY room_id LIMIT 1")
        row = await cur.fetchone()
    if row is None:
        msg = "No seeded rooms; cannot hand-insert a booking against one."
        raise RuntimeError(msg)
    return row["room_id"]


async def _first_room_night_with_status(
    pool: AsyncConnectionPool[Any], status: str,
) -> tuple[int, dt.date]:
    """Fetch a seeded `room_availability` row currently marked with the given status.

    Args:
        pool: Read-write booking database pool.
        status: `room_availability.status` value to match (e.g. `Maintenance`).

    Returns:
        The row's `room_id` and `date`.

    Raises:
        RuntimeError: If no row has that status.

    """
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT room_id, date FROM room_availability "
            "WHERE status = %s ORDER BY room_id, date LIMIT 1",
            (status,),
        )
        row = await cur.fetchone()
    if row is None:
        msg = f"No room_availability row is marked {status}."
        raise RuntimeError(msg)
    return row["room_id"], row["date"]


@asynccontextmanager
async def _hand_inserted_booking_room(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    room_id: int,
    check_in: dt.date,
    check_out: dt.date,
) -> AsyncIterator[int]:
    """Insert one `booking_rooms` row directly, bypassing `write_ops` entirely.

    If the insert violates `booking_rooms_no_overlap`, the exception
    propagates out of this context manager before it ever yields -- both the
    `bookings` row and the `booking_rooms` row this function attempted are
    rolled back together as one transaction, so callers do not need to (and
    should not) clean up after a caught violation.

    Args:
        pool: Read-write booking database pool.
        customer_id: Owner of the hand-inserted `bookings` row.
        room_id: Room booked.
        check_in: First night of the stay (inclusive).
        check_out: Departure date (exclusive).

    Yields:
        int: The inserted row's `booking_room_id`.

    Raises:
        psycopg.errors.ExclusionViolation: If the insert overlaps an
            existing `booking_rooms` row on the same room.

    """
    booking_id, booking_room_id = await insert_booking_room(
        pool,
        customer_id=customer_id,
        room_id=room_id,
        check_in=check_in,
        check_out=check_out,
    )
    try:
        yield booking_room_id
    finally:
        await cancel_hand_inserted_booking(pool, booking_id=booking_id)


class TestBookingRoomsNoOverlapConstraint:
    """Positive/negative controls for the `booking_rooms_no_overlap` constraint."""

    def test_second_overlapping_booking_is_rejected(self, rw_db_url: str) -> None:
        """Positive control: a second, overlapping booking on one room is refused.

        Regression test for the "confirmed to go red against a hand-inserted
        overlapping pair" verification the README describes -- previously
        only done once, ad hoc, before the query it originally exercised was
        trusted; now it exercises the schema-level constraint that replaced
        that query as the actual enforcement mechanism.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                room_id = await _first_room_id(pool)
                async with _hand_inserted_booking_room(
                    pool,
                    customer_id=customer_id,
                    room_id=room_id,
                    check_in=dt.date(2099, 1, 10),
                    check_out=dt.date(2099, 1, 15),
                ):
                    with pytest.raises(psycopg.errors.ExclusionViolation):
                        async with _hand_inserted_booking_room(
                            pool,
                            customer_id=customer_id,
                            room_id=room_id,
                            check_in=dt.date(2099, 1, 12),  # overlaps above
                            check_out=dt.date(2099, 1, 18),
                        ):
                            pass

        run_on_selector_loop(_run())

    def test_second_adjacent_booking_is_not_rejected(self, rw_db_url: str) -> None:
        """Negative control: back-to-back same-day-turnover bookings both succeed.

        Guards against a constraint that is too strict (rejecting legitimate
        turnover) as well as against a `find_overlapping_booking_rooms` false
        positive on the same data -- the same tautology-avoidance goal the
        historical `room_availability` version of this check existed for.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                room_id = await _first_room_id(pool)
                async with (
                    _hand_inserted_booking_room(
                        pool,
                        customer_id=customer_id,
                        room_id=room_id,
                        check_in=dt.date(2098, 1, 10),
                        check_out=dt.date(2098, 1, 15),
                    ) as first_id,
                    _hand_inserted_booking_room(
                        pool,
                        customer_id=customer_id,
                        room_id=room_id,
                        check_in=dt.date(2098, 1, 15),  # adjacent, no gap
                        check_out=dt.date(2098, 1, 20),
                    ) as second_id,
                ):
                    async with pool.connection() as conn, conn.cursor() as cur:
                        overlaps = await find_overlapping_booking_rooms(cur)
                    flagged_ids = {
                        oid
                        for o in overlaps
                        for oid in (o.a_booking_room_id, o.b_booking_room_id)
                    }
                    assert not ({first_id, second_id} & flagged_ids)

        run_on_selector_loop(_run())

    def test_dropped_constraint_overlap_is_still_detected(
        self, root_db_url: str,
    ) -> None:
        """True-positive control: with the constraint gone, detection still fires.

        `booking_rooms_no_overlap` makes an overlapping pair impossible to
        create via a normal insert, so `find_overlapping_booking_rooms`'s
        true-positive path can no longer be exercised through one (see the
        two tests above). This manufactures the state the schema now
        forbids by dropping the constraint inside a transaction that always
        rolls back -- Postgres DDL is transactional, so `DROP CONSTRAINT`
        undoes cleanly on rollback just like any other statement, and the
        overlapping rows never survive to be seen by another test. Requires
        `PGSQL_ROOT_DB_URL`: `bh_agent_rw` has no DDL privilege on
        `booking_rooms` (see `regrant_booking_agent_role.sql`), so the
        `rw_db_url`-authenticated connection the other tests here use cannot
        run the `ALTER TABLE` this needs.
        """

        async def _run() -> None:
            async with small_pool(root_db_url) as pool, pool.connection() as conn:
                (customer_id,) = await first_customer_ids(pool)
                room_id = await _first_room_id(pool)
                async with (
                    conn.transaction(force_rollback=True),
                    conn.cursor(row_factory=dict_row) as cur,
                ):
                    await cur.execute(
                        "ALTER TABLE booking_rooms "
                        "DROP CONSTRAINT booking_rooms_no_overlap",
                    )

                    await cur.execute(
                        "INSERT INTO bookings (customer_id) VALUES (%s) "
                        "RETURNING booking_id",
                        (customer_id,),
                    )
                    row = await cur.fetchone()
                    assert row is not None
                    booking_id = row["booking_id"]

                    await cur.execute(
                        """
                        INSERT INTO booking_rooms
                            (booking_id, room_id, check_in, check_out, total_amount)
                        VALUES
                            (%s, %s, %s, %s, %s),
                            (%s, %s, %s, %s, %s)
                        RETURNING booking_room_id
                        """,
                        (
                            booking_id, room_id,
                            dt.date(2097, 1, 10), dt.date(2097, 1, 15),
                            DUMMY_TOTAL_AMOUNT,
                            booking_id, room_id,
                            dt.date(2097, 1, 12), dt.date(2097, 1, 18),
                            DUMMY_TOTAL_AMOUNT,
                        ),
                    )
                    inserted_ids = {
                        row["booking_room_id"] for row in await cur.fetchall()
                    }

                    overlaps = await find_overlapping_booking_rooms(cur)
                    flagged_ids = {
                        oid
                        for o in overlaps
                        for oid in (o.a_booking_room_id, o.b_booking_room_id)
                    }
                    assert inserted_ids <= flagged_ids

        run_on_selector_loop(_run())


class TestMaintenanceBookingGuard:
    """Positive/negative controls for the `prevent_maintenance_booking` trigger."""

    def test_maintenance_night_is_rejected(self, rw_db_url: str) -> None:
        """Positive control: booking over a Maintenance night is refused.

        `write_ops._price_one_room` already refuses to price a night whose
        `room_availability.status` isn't `Available`, so a real
        `commit_booking` call never reaches this trigger; this test bypasses
        `write_ops` entirely (see the module docstring) to exercise the
        trigger itself.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                room_id, night = await _first_room_night_with_status(
                    pool, "Maintenance",
                )
                with pytest.raises(psycopg.errors.CheckViolation):
                    async with _hand_inserted_booking_room(
                        pool,
                        customer_id=customer_id,
                        room_id=room_id,
                        check_in=night,
                        check_out=night + dt.timedelta(days=1),
                    ):
                        pass

        run_on_selector_loop(_run())

    def test_available_night_is_not_rejected(self, rw_db_url: str) -> None:
        """Negative control: booking an Available night is not refused.

        `room_availability` rows marked `Available` have no matching
        `booking_rooms` reservation by construction (see
        `reconcile_room_availability_status`), so this also cannot collide
        with `booking_rooms_no_overlap`.
        """

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                room_id, night = await _first_room_night_with_status(
                    pool, "Available",
                )
                async with _hand_inserted_booking_room(
                    pool,
                    customer_id=customer_id,
                    room_id=room_id,
                    check_in=night,
                    check_out=night + dt.timedelta(days=1),
                ):
                    pass  # No exception means the trigger did not over-fire.

        run_on_selector_loop(_run())
