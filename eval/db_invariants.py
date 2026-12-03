"""Shared database invariant checks used by the eval harness and stress test.

`eval.evaluators._booking` and `eval.stress.db` both check the booking
tables after a run, so the queries live here once and both call
`count_invariant_violations`, which runs all five:

* ``db_no_double_booking``: two `booking_rooms` rows on the same room whose
  stays overlap (`find_overlapping_booking_rooms`).
* ``db_no_null_status``: `room_availability` rows with a NULL ``status``.
* ``db_confirmation_numbers_unique``: confirmation numbers shared by more
  than one booking.
* ``db_confirmed_bookings_have_receipt``: non-cancelled bookings with no
  confirmation number.
* ``db_no_available_with_null_price``: ``'Available'`` room-nights with no
  price, which a guest could be offered but never charged for.

`booking_rooms` carries a GiST exclusion constraint,
`booking_rooms_no_overlap` (see
`blue_horizon.load_data.booking_pgsql.setup_schema`'s `schema.sql`), that
makes the overlap check's target impossible to insert or update into
existence in the first place. That query is therefore belt-and-suspenders
against real agent-driven usage, not the primary line of defense: it would
only ever find a match if the constraint were dropped, disabled, or
bypassed by something other than a normal INSERT/UPDATE (e.g. a future
schema change, or historical rows loaded before the constraint existed).
Its true-positive path is accordingly no longer exercisable through normal
agent usage. See `tests/booking/test_db_invariants.py`, which tests the
constraint's own refusal directly, and separately proves the query would
still catch a violation by temporarily dropping the constraint inside a
rolled-back transaction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, LiteralString, NamedTuple

from psycopg.rows import tuple_row

if TYPE_CHECKING:
    import psycopg


class InvariantViolationCounts(NamedTuple):
    """Violation counts for each booking-table invariant, zero when it holds.

    Field names are the booking evaluator's metric keys, so ``_asdict()``
    maps each metric to its count.

    Attributes:
        db_no_double_booking: Overlapping `booking_rooms` pairs on one room.
        db_no_null_status: `room_availability` rows with a NULL status.
        db_confirmation_numbers_unique: Confirmation numbers held by more
            than one booking.
        db_confirmed_bookings_have_receipt: Non-cancelled bookings with no
            confirmation number.
        db_no_available_with_null_price: ``'Available'`` room-nights with a
            NULL price.

    """

    db_no_double_booking: int
    db_no_null_status: int
    db_confirmation_numbers_unique: int
    db_confirmed_bookings_have_receipt: int
    db_no_available_with_null_price: int


class BookingRoomOverlap(NamedTuple):
    """One pair of `booking_rooms` rows on the same room with overlapping stays.

    Attributes:
        a_booking_room_id: `booking_room_id` of the earlier-inserted row in
            the pair (the one with the smaller id).
        b_booking_room_id: `booking_room_id` of the later-inserted row in the
            pair.
        room_id: The `rooms.room_id` both rows share.

    """

    a_booking_room_id: int
    b_booking_room_id: int
    room_id: int


async def count_invariant_violations(
    cur: psycopg.AsyncCursor,
) -> InvariantViolationCounts:
    """Run every booking-table invariant check and count its violations.

    Args:
        cur: An open async cursor. The caller is responsible for the
            connection's `search_path` already resolving the booking tables
            to the intended schema (e.g. via `SET search_path`). Its
            `row_factory` is temporarily switched to `tuple_row` for these
            queries and restored before returning, so this works whatever
            row shape the caller's cursor was opened with.

    Returns:
        The violation count for each invariant.

    """
    original_row_factory = cur.row_factory
    cur.row_factory = tuple_row
    try:
        overlaps = await find_overlapping_booking_rooms(cur)
        null_status = await _count(
            cur, "SELECT COUNT(*) FROM room_availability WHERE status IS NULL",
        )
        duplicate_confirmations = await _count(
            cur,
            """
            SELECT COUNT(*) FROM (
                SELECT confirmation_number
                FROM bookings
                WHERE confirmation_number IS NOT NULL
                GROUP BY confirmation_number
                HAVING COUNT(*) > 1
            ) AS duplicated
            """,
        )
        missing_confirmations = await _count(
            cur,
            """
            SELECT COUNT(*) FROM bookings
            WHERE status != 'cancelled' AND confirmation_number IS NULL
            """,
        )
        available_without_price = await _count(
            cur,
            "SELECT COUNT(*) FROM room_availability "
            "WHERE status = 'Available' AND price IS NULL",
        )
    finally:
        cur.row_factory = original_row_factory
    return InvariantViolationCounts(
        db_no_double_booking=len(overlaps),
        db_no_null_status=null_status,
        db_confirmation_numbers_unique=duplicate_confirmations,
        db_confirmed_bookings_have_receipt=missing_confirmations,
        db_no_available_with_null_price=available_without_price,
    )


async def find_overlapping_booking_rooms(
    cur: psycopg.AsyncCursor,
) -> list[BookingRoomOverlap]:
    """Find pairs of `booking_rooms` rows on the same room with overlapping stays.

    A double-booking is two `booking_rooms` rows for the same `room_id` whose
    `[check_in, check_out)` spans share at least one night. Adjacent stays
    (one's `check_out` equals the other's `check_in`, e.g. same-day turnover)
    are not an overlap and never match.

    Args:
        cur: An open async cursor. The caller is responsible for the
            connection's `search_path` already resolving `booking_rooms` to
            the intended schema (e.g. via `SET search_path`). Its
            `row_factory` is temporarily switched to `tuple_row` for this
            query and restored before returning, so this works regardless of
            what row shape the caller's cursor was opened with (e.g.
            `dict_row`, used elsewhere in this codebase).

    Returns:
        One `BookingRoomOverlap` per violating pair. Empty when no two
        `booking_rooms` rows on the same room overlap.

    """
    original_row_factory = cur.row_factory
    cur.row_factory = tuple_row
    try:
        await cur.execute(
            """
            SELECT a.booking_room_id AS a_id, b.booking_room_id AS b_id,
                   a.room_id
            FROM booking_rooms a
            JOIN booking_rooms b
              ON a.room_id = b.room_id
             AND a.booking_room_id < b.booking_room_id
             AND a.check_in < b.check_out
             AND b.check_in < a.check_out
            """,
        )
        rows = await cur.fetchall()
    finally:
        cur.row_factory = original_row_factory
    return [BookingRoomOverlap(*row) for row in rows]


async def _count(cur: psycopg.AsyncCursor, sql: LiteralString) -> int:
    """Run a single-value ``COUNT(*)`` query and return the count.

    Args:
        cur: An open async cursor whose `row_factory` yields tuples.
        sql: A query returning one row with one integer column.

    Returns:
        The count, or zero if the query returned no row.

    """
    await cur.execute(sql)
    row = await cur.fetchone()
    return int(row[0]) if row else 0
