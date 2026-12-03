"""Read-only booking queries for display and reconciliation.

These functions only ever `SELECT`. They run on the read-write booking pool
(`bh_agent_rw`), because `customers`, `bookings`, and `booking_rooms` are
off the read-only role, but they add no write path: every booking write
still lives in `blue_horizon.agents.booking.write_ops`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

from psycopg.rows import dict_row

from blue_horizon.agents.booking.write_ops import (
    CommitResult,
    PricedRoomStay,
    reraise_operational_as_unavailable,
)

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from psycopg_pool import AsyncConnectionPool

    from blue_horizon.agents.booking.write_ops import RoomRequest


@dataclass(frozen=True, slots=True)
class CustomerSummary:
    """One guest available for automated assignment.

    Attributes:
        customer_id: Guest's primary key.
        first_name: Guest's first name.
        last_name: Guest's last name.

    """

    customer_id: int
    first_name: str
    last_name: str


@dataclass(frozen=True, slots=True)
class BookingSummary:
    """One booking and its room-stays, for display.

    Attributes:
        booking_id: Primary key of the `bookings` row.
        status: Current booking status (`confirmed`, `cancelled`, etc.).
        confirmation_number: App-authored receipt identifier, or ``None`` for
            a booking that was never committed through `commit_booking`.
        booked_at: Timestamp the booking was created.
        cancelled_at: Timestamp the booking was cancelled, or ``None``.
        rooms: This booking's room-stays.
        total_amount: Sum of every room-stay's `total_amount`.

    """

    booking_id: int
    status: str
    confirmation_number: str | None
    booked_at: dt.datetime
    cancelled_at: dt.datetime | None
    rooms: tuple[PricedRoomStay, ...]
    total_amount: Decimal


async def list_bookings(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
) -> list[BookingSummary]:
    """List every booking belonging to one guest, most recent first.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Server-injected identity of the requesting guest.

    Returns:
        list[BookingSummary]: One entry per booking, each carrying its
        room-stays. Bookings with no remaining `booking_rooms` rows (fully
        cancelled) are still included, with an empty `rooms` tuple.

    Raises:
        BookingUnavailableError: If the database could not be reached, so
            the API can answer 503 instead of an uncaught 500.

    """
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT booking_id, status, confirmation_number, booked_at, cancelled_at
                FROM bookings
                WHERE customer_id = %s
                ORDER BY booked_at DESC
                """,
                (customer_id,),
            )
            booking_rows = cast("list[dict[str, Any]]", await cur.fetchall())

            await cur.execute(
                """
                SELECT br.booking_id, br.booking_room_id, br.room_id, r.room_number,
                       br.check_in, br.check_out, br.total_amount
                FROM booking_rooms br
                JOIN rooms r ON r.room_id = br.room_id
                JOIN bookings b ON b.booking_id = br.booking_id
                WHERE b.customer_id = %s
                ORDER BY br.check_in
                """,
                (customer_id,),
            )
            room_rows = cast("list[dict[str, Any]]", await cur.fetchall())

    rooms_by_booking: dict[int, list[PricedRoomStay]] = {}
    for row in room_rows:
        rooms_by_booking.setdefault(row["booking_id"], []).append(
            PricedRoomStay(
                booking_room_id=row["booking_room_id"],
                room_id=row["room_id"],
                room_number=row["room_number"],
                check_in=row["check_in"],
                check_out=row["check_out"],
                total_amount=row["total_amount"],
            ),
        )

    summaries: list[BookingSummary] = []
    for row in booking_rows:
        stays = tuple(rooms_by_booking.get(row["booking_id"], []))
        total_amount = sum((stay.total_amount for stay in stays), Decimal("0.00"))
        summaries.append(
            BookingSummary(
                booking_id=row["booking_id"],
                status=row["status"],
                confirmation_number=row["confirmation_number"],
                booked_at=row["booked_at"],
                cancelled_at=row["cancelled_at"],
                rooms=stays,
                total_amount=total_amount,
            ),
        )
    return summaries


async def find_booking_for_rooms(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    rooms: Sequence[RoomRequest],
) -> CommitResult | None:
    """Look up an existing booking that exactly matches a set of room-stays.

    Reconciliation read for the confirm path's lost-ack case: after
    `commit_booking` raises `BookingUnavailableError`, the caller cannot tell
    whether the write landed before the connection was lost. This settles it
    exactly, not heuristically, because `booking_rooms_no_overlap` makes
    `(room_id, [check_in, check_out))` unique across the rows actually
    present in `booking_rooms` -- a cancelled room-stay's row is deleted (or,
    for a partial trim, updated in place), never soft-deleted, so a match
    here can only be the guest's own prior commit, not a stale row.

    Read-only, like `list_bookings`: this adds no new write path, so
    invariant 2 (`write_ops.py` is the only module that writes bookings)
    still holds.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Server-injected identity of the guest who proposed the
            booking.
        rooms: The exact room, date-range requests the proposal would have
            booked, in the same shape `commit_booking` would have received.

    Returns:
        CommitResult | None: The matching booking, shaped exactly like a
        fresh `commit_booking` return, when every requested room-stay is
        found on one booking owned by `customer_id`. `None` when no such
        booking exists, meaning the write did not land.

    Raises:
        BookingUnavailableError: If the database could not be reached at
            all, so the caller can tell "checked and found nothing" apart
            from "could not check" -- collapsing the two here would report a
            room as lost when the truth was never established.

    """
    if not rooms:
        return None

    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            booking_ids: set[int] = set()
            matched: list[PricedRoomStay] = []
            for room in rooms:
                await cur.execute(
                    """
                    SELECT br.booking_id, br.total_amount
                    FROM booking_rooms br
                    JOIN bookings b ON b.booking_id = br.booking_id
                    WHERE b.customer_id = %s AND br.room_id = %s
                      AND br.check_in = %s AND br.check_out = %s
                      AND b.status != 'cancelled'
                    """,
                    (customer_id, room.room_id, room.check_in, room.check_out),
                )
                row = await cur.fetchone()
                if row is None:
                    return None
                booking_ids.add(row["booking_id"])
                matched.append(
                    PricedRoomStay(
                        room_id=room.room_id,
                        room_number=room.room_number,
                        check_in=room.check_in,
                        check_out=room.check_out,
                        total_amount=row["total_amount"],
                    ),
                )

            if len(booking_ids) != 1:
                return None
            (booking_id,) = booking_ids

            await cur.execute(
                "SELECT confirmation_number FROM bookings WHERE booking_id = %s",
                (booking_id,),
            )
            booking_row = await cur.fetchone()

    if booking_row is None or booking_row["confirmation_number"] is None:
        return None

    total_amount = sum((stay.total_amount for stay in matched), Decimal("0.00"))
    return CommitResult(
        booking_id=booking_id,
        confirmation_number=booking_row["confirmation_number"],
        rooms=tuple(matched),
        total_amount=total_amount,
    )


async def list_customers(
    pool: AsyncConnectionPool[Any], *, seeded_customer_count: int,
) -> list[CustomerSummary]:
    """List the `seeded_customer_count` guests available for automated assignment.

    `customers` holds every source customer (see
    `blue_horizon.load_data.booking_prepare.prepare_customers_dataframe`), not
    just the assignable identities, so this deliberately limits to the
    lowest ids rather than selecting every row.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        seeded_customer_count: Number of lowest-id customers to return.
            Should be `AppConfig.load_data.booking_pgsql.seeded_customer_count`
            in every real call, so it stays in sync with how `customers` was
            loaded (see that field's docstring).

    Returns:
        list[CustomerSummary]: The seeded guests available for assignment,
            ordered by id.

    Raises:
        BookingUnavailableError: If the database could not be reached, so
            the API can answer 503 instead of an uncaught 500.

    """
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT customer_id, first_name, last_name "
                "FROM customers ORDER BY customer_id LIMIT %s",
                (seeded_customer_count,),
            )
            rows = cast("list[dict[str, Any]]", await cur.fetchall())
    return [CustomerSummary(**row) for row in rows]
