"""Eval database access: point a run at the eval branch and check invariants.

Both the LangSmith eval (`eval.experiment`) and the stress test
(`eval.stress`) must run against the eval Neon branch, never the database the
application's own URLs name. A local ``.env`` points ``PGSQL_RW_DB_URL`` and
``PGSQL_RO_DB_URL`` at Production, and both harnesses book and cancel rows, so
there is deliberately no fallback to those URLs.

Both harnesses also check the booking tables after a run:
`eval.evaluators._booking` and `eval.stress.db` call
`count_invariant_violations`, which runs all five invariant checks:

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
agent usage. See `tests/agents/booking/test_db_invariants.py`, which tests the
constraint's own refusal directly, and separately proves the query would
still catch a violation by temporarily dropping the constraint inside a
rolled-back transaction.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, LiteralString, NamedTuple

from psycopg.rows import tuple_row
from psycopg_pool import AsyncConnectionPool

from blue_horizon.config import load_app_config

if TYPE_CHECKING:
    import psycopg

    from eval.core.config import EvalDbSettings

logger = logging.getLogger(__name__)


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


def use_eval_database(settings: EvalDbSettings) -> tuple[str, str]:
    """Point ``PGSQL_RW_DB_URL``/``PGSQL_RO_DB_URL`` at the eval branch.

    Copies ``PGSQL_RW_EVAL_DB_URL`` onto ``PGSQL_RW_DB_URL`` and
    ``PGSQL_RO_EVAL_DB_URL`` onto ``PGSQL_RO_DB_URL``, then clears the
    ``load_app_config`` cache so the orchestrator, the booking agent, and the
    evaluators all connect to the branch the run resets. Both URLs are
    checked before the environment is touched, so a refusal leaves it as it
    was. Call this before any Neon reset or ``load_app_config()`` call.

    Args:
        settings: Parsed eval settings carrying the eval database URLs read
            from the environment.

    Returns:
        A ``(read_write_url, read_only_url)`` tuple.

    Raises:
        RuntimeError: If ``PGSQL_RW_EVAL_DB_URL`` or ``PGSQL_RO_EVAL_DB_URL``
            is unset.

    """
    rw_db_url = settings.pgsql_rw_eval_db_url
    ro_db_url = settings.pgsql_ro_eval_db_url
    if not rw_db_url or not ro_db_url:
        msg = (
            "PGSQL_RW_EVAL_DB_URL and PGSQL_RO_EVAL_DB_URL must both be set; "
            "without them the run would use PGSQL_RW_DB_URL/PGSQL_RO_DB_URL, "
            "which point at Production locally."
        )
        raise RuntimeError(msg)
    os.environ["PGSQL_RW_DB_URL"] = rw_db_url
    os.environ["PGSQL_RO_DB_URL"] = ro_db_url
    load_app_config.cache_clear()
    logger.info(
        "Eval DB URL override applied: PGSQL_RW_DB_URL and PGSQL_RO_DB_URL updated.",
    )
    return rw_db_url, ro_db_url


async def open_pool(db_url: str, *, max_size: int = 2) -> AsyncConnectionPool[Any]:
    """Create and open an async Postgres connection pool.

    The pool keeps one connection warm and waits psycopg_pool's default
    30 seconds for a free connection.

    Args:
        db_url: The Postgres connection URL.
        max_size: The maximum number of connections in the pool.

    Returns:
        An open ``AsyncConnectionPool``.

    """
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=db_url,
        min_size=1,
        max_size=max_size,
        open=False,
    )
    await pool.open()
    return pool
