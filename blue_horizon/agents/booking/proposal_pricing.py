"""Price `propose_*` proposals for the guest's confirmation dialog.

Everything here reads and computes: nothing locks a row or writes one. The
prices it returns are a preview the guest reviews before confirming. The
commit in `blue_horizon.agents.booking.write_ops` re-validates and re-prices
every request under `SELECT ... FOR UPDATE`, so a preview that has gone stale
by the time the guest confirms is refused there rather than written. This
module only calls `write_ops` for its read-only pricing previews and its
validation helpers; `write_ops` stays the only module that writes bookings.
"""

from __future__ import annotations

# Kept out of the TYPE_CHECKING block despite TC003: the request TypedDicts'
# `dt.date` fields are resolved at runtime when `@tool` in `factory` builds
# each tool's schema from them.
import datetime as dt  # noqa: TC003
import itertools
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Required, TypedDict

from psycopg.rows import dict_row

from blue_horizon.agents._lifecycle import require
from blue_horizon.agents.booking import queries, serialization, write_ops
from blue_horizon.agents.booking.search import date_window_problem

if TYPE_CHECKING:
    from collections.abc import Sequence

    from psycopg_pool import AsyncConnectionPool

    from blue_horizon.agents.booking.resources import BookingSqlResources


class CancelRoomRequest(TypedDict, total=False):
    """One trim-or-cancel instruction as supplied by the model.

    Attributes:
        booking_room_id: Row to modify, from a prior `list_my_bookings` call.
        new_check_in: New (later) check-in date, ISO ``YYYY-MM-DD``, trimming
            from the front. Omit to leave the front untouched.
        new_check_out: New (earlier) check-out date, ISO ``YYYY-MM-DD``,
            trimming from the back. Omit to leave the back untouched.

    """

    booking_room_id: Required[int]
    new_check_in: dt.date
    new_check_out: dt.date


class ModifyRoomRequest(TypedDict):
    """One room-stay replacement as supplied by the model.

    Attributes:
        booking_room_id: Row to replace, from a prior `list_my_bookings` call.
        new_room_number: Room to book instead.
        new_check_in: First night of the replacement stay, ISO ``YYYY-MM-DD``.
        new_check_out: Departure date of the replacement stay, ISO
            ``YYYY-MM-DD``, exclusive of the final night.

    """

    booking_room_id: int
    new_room_number: int
    new_check_in: dt.date
    new_check_out: dt.date


def require_bookable_dates(
    resources: BookingSqlResources, stays: list[tuple[dt.date, dt.date]],
) -> None:
    """Refuse a stay outside the availability window, naming the window.

    Without this, a wrong year reaches pricing as missing nights and reads
    back as the room being taken, so the model never corrects the year.

    Args:
        resources: Supplies the rooms metadata read at startup.
        stays: `(check_in, check_out)` date pairs the model supplied.

    Raises:
        write_ops.BookingWriteError: If any stay falls outside the window.
        RuntimeError: If `startup_check()` has not run.

    """
    meta = require(resources.rooms_metadata, "BookingSqlResources")
    for check_in, check_out in stays:
        problem = date_window_problem(meta, check_in, check_out)
        if problem is not None:
            raise write_ops.BookingWriteError(problem)


def require_no_same_room_overlap(stays: list[tuple[int, dt.date, dt.date]]) -> None:
    """Refuse a request that books one room twice over overlapping dates.

    Pricing reads without locks, so both stays would price and the dialog
    would show a doubled total that the commit then refuses on the overlap
    constraint.

    Args:
        stays: `(room_number, check_in, check_out)` for every requested stay.

    Raises:
        write_ops.BookingWriteError: If two stays of one room overlap.

    """
    # Sorted by room then check-in, any overlap shows up between neighbours.
    for (room_a, _, out_a), (room_b, in_b, _) in itertools.pairwise(sorted(stays)):
        if room_a == room_b and in_b < out_a:
            msg = f"Room {room_a} is requested twice for overlapping dates."
            raise write_ops.BookingWriteError(msg)


async def find_owned_booking(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    booking_id: int,
) -> queries.BookingSummary:
    """Load one of a guest's bookings by id, refusing bookings they don't own.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Guest requesting the booking.
        booking_id: Booking to look up.

    Returns:
        queries.BookingSummary: The matching booking.

    Raises:
        write_ops.BookingWriteError: If no booking with that id belongs to
            this guest. The message deliberately does not echo `booking_id`
            back: it is an internal primary key, and there is no matching
            row to attach it to.

    """
    bookings = await queries.list_bookings(pool, customer_id=customer_id)
    for booking in bookings:
        if booking.booking_id == booking_id:
            return booking
    msg = "That booking does not belong to this guest."
    raise write_ops.BookingWriteError(msg)


async def price_cancellation(
    pool: AsyncConnectionPool[Any],
    *,
    booking: queries.BookingSummary,
    rooms: list[CancelRoomRequest] | None,
) -> tuple[list[write_ops.CancelRoomInstruction] | None, list[dict[str, Any]], Decimal]:
    """Price a cancellation without locking or writing, for the confirmation dialog.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        booking: The guest's existing booking.
        rooms: Requested trim instructions, or ``None`` for a full cancel.

    Returns:
        tuple: `(instructions, summary_rooms, total_refund)`, where
        `instructions` is the payload `write_ops.cancel_booking` expects.

    Raises:
        write_ops.BookingWriteError: If a referenced `booking_room_id` is not
            on this booking or appears twice, or a trim does not touch an
            original edge.

    """
    existing = {room.booking_room_id: room for room in booking.rooms}

    if rooms is None:
        summary_rooms = [
            serialization.serialize_priced_stay(room) for room in booking.rooms
        ]
        return None, summary_rooms, booking.total_amount

    write_ops.require_distinct_room_stays(r["booking_room_id"] for r in rooms)

    instructions: list[write_ops.CancelRoomInstruction] = []
    summary_rooms = []
    total = Decimal("0.00")
    for request in rooms:
        row = existing.get(request["booking_room_id"])
        if row is None:
            msg = "That room-stay is not on this booking."
            raise write_ops.BookingWriteError(msg)

        instruction = write_ops.drop_echoed_edges(
            write_ops.CancelRoomInstruction(
                booking_room_id=request["booking_room_id"],
                new_check_in=request.get("new_check_in"),
                new_check_out=request.get("new_check_out"),
            ),
            check_in=row.check_in,
            check_out=row.check_out,
        )
        refund = await write_ops.preview_refund(pool, row, instruction)
        instructions.append(instruction)
        total += refund
        summary_rooms.append(
            {
                "room_number": row.room_number,
                "amount": serialization.fmt_money(refund),
            },
        )

    return instructions, summary_rooms, total


async def price_modification(
    pool: AsyncConnectionPool[Any],
    *,
    booking: queries.BookingSummary,
    changes: list[ModifyRoomRequest],
) -> tuple[list[write_ops.ModifyRoomInstruction], list[dict[str, Any]], Decimal]:
    """Price a modification without locking or writing, for the confirmation dialog.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        booking: The guest's existing booking.
        changes: Requested replacements.

    Returns:
        tuple: `(instructions, summary_changes, new_total)`, where
        `instructions` is the payload `write_ops.modify_booking` expects.

    Raises:
        write_ops.BookingWriteError: If a referenced `booking_room_id` is not
            on this booking or appears twice, or a replacement room/range is
            unavailable.

    """
    write_ops.require_distinct_room_stays(c["booking_room_id"] for c in changes)
    existing = {room.booking_room_id: room for room in booking.rooms}
    changed_ids = {c["booking_room_id"] for c in changes}
    unchanged_total = sum(
        (
            room.total_amount
            for room in booking.rooms
            if room.booking_room_id not in changed_ids
        ),
        Decimal("0.00"),
    )

    instructions: list[write_ops.ModifyRoomInstruction] = []
    summary_changes: list[dict[str, Any]] = []
    changed_total = Decimal("0.00")
    for change in changes:
        before = existing.get(change["booking_room_id"])
        if before is None:
            msg = "That room-stay is not on this booking."
            raise write_ops.BookingWriteError(msg)

        new_room_id = await room_id_for_number(pool, change["new_room_number"])
        request = write_ops.RoomRequest(
            room_id=new_room_id,
            room_number=change["new_room_number"],
            check_in=change["new_check_in"],
            check_out=change["new_check_out"],
        )
        priced = await write_ops.price_modification_room(
            pool,
            existing_room_id=before.room_id,
            existing_check_in=before.check_in,
            existing_check_out=before.check_out,
            request=request,
        )

        instructions.append(
            write_ops.ModifyRoomInstruction(
                booking_room_id=change["booking_room_id"],
                new_room_id=new_room_id,
                new_room_number=change["new_room_number"],
                new_check_in=priced.check_in,
                new_check_out=priced.check_out,
            ),
        )
        changed_total += priced.total_amount
        summary_changes.append(
            {
                "before": serialization.serialize_priced_stay(before),
                "after": serialization.serialize_priced_stay(priced),
            },
        )

    return instructions, summary_changes, unchanged_total + changed_total


async def room_id_for_number(pool: AsyncConnectionPool[Any], room_number: int) -> int:
    """Resolve a guest-facing room number into its internal room_id.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        room_number: Room number as the guest/model refers to it.

    Returns:
        int: The room's primary key.

    Raises:
        write_ops.BookingWriteError: If no room has that number.
        write_ops.BookingUnavailableError: If the database could not be
            reached.

    """
    with write_ops.reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT room_id FROM rooms WHERE room_number = %s", (room_number,),
            )
            row = await cur.fetchone()
    if row is None:
        msg = f"Room {room_number} does not exist."
        raise write_ops.BookingWriteError(msg)
    return row["room_id"]


def room_nights(
    booking: queries.BookingSummary,
    instructions: Sequence[write_ops.ModifyRoomInstruction],
) -> int:
    """Count a booking's room-nights with a modification's changes applied.

    Args:
        booking: The booking as it stands.
        instructions: Replacement ranges, keyed by `booking_room_id`; an
            empty sequence counts the booking unchanged.

    Returns:
        int: Room-nights across the booking's room-stays, each replaced
        room-stay counted by its new range.

    """
    replaced: dict[int | None, write_ops.ModifyRoomInstruction] = {
        i.booking_room_id: i for i in instructions
    }
    nights = 0
    for stay in booking.rooms:
        change = replaced.get(stay.booking_room_id)
        if change is None:
            nights += stay.nights
        else:
            nights += (change.new_check_out - change.new_check_in).days
    return nights
