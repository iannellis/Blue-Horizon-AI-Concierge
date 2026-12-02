"""Server-owned booking write operations.

These functions are the only code paths permitted to mutate `bookings`,
`booking_rooms`, or `room_availability.status`. The LLM never calls them
directly: it can only create a *proposal* (see
`blue_horizon.agents.booking.proposals`), and only the `/v1/booking/confirm`
endpoint -- triggered by a human clicking Confirm -- invokes them.

Every function opens exactly one explicit transaction and leaves no partial
writes behind on failure. `price` is never written by any function here:
`commit_booking` only ever sets `status = 'Booked'`, `cancel_booking` only
ever sets it back to `'Available'`, and `modify_booking` does both. This
keeps the nightly rate intact across a book-then-cancel round trip and is why
ownership is tracked through `booking_rooms.booking_id`, not through a
`price IS NULL` heuristic.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, LiteralString, cast

import psycopg
from psycopg import errors as psycopg_errors
from psycopg.rows import dict_row
from psycopg_pool import PoolTimeout

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Iterator, Sequence

    from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)

# First key of the per-guest advisory lock taken before a write counts the
# guest's room-nights, so it cannot collide with any other advisory lock.
_ROOM_NIGHT_LOCK_NAMESPACE = 0x4248  # "BH"


class BookingWriteError(Exception):
    """Raised when a booking write cannot be completed as requested.

    Callers should treat this as a clean refusal: no partial writes are left
    behind, because every write_ops function performs its work inside one
    transaction and this exception is only ever raised before that
    transaction commits.
    """


_PRICING_MISMATCH_MSG = (
    "The price of this request changed before it could be confirmed, so "
    "nothing was changed. Shall I check again?"
)


class PricingMismatchError(BookingWriteError):
    """Raised when a write's total differs from the total the guest was shown.

    Prices are fixed and never written, so this can only fire on a bug in
    this codebase, such as preview pricing drifting from commit pricing. It
    is raised inside the write's transaction, before it commits, so the
    guest is never charged or refunded a number the confirmation dialog did
    not show. As a `BookingWriteError` it retires the proposal, since a
    retry would compute the same total again.

    Attributes:
        expected_total: Total shown in the confirmation dialog.
        computed_total: Total the write computed under lock.

    """

    def __init__(self, *, expected_total: Decimal, computed_total: Decimal) -> None:
        """Store both totals behind a guest-facing message.

        Args:
            expected_total: Total shown in the confirmation dialog.
            computed_total: Total the write computed under lock.

        """
        super().__init__(_PRICING_MISMATCH_MSG)
        self.expected_total = expected_total
        self.computed_total = computed_total


class BookingLimitError(BookingWriteError):
    """Raised when a write would take a guest past the room-night limit.

    Raised inside the write's transaction, before it commits, or by
    `check_room_night_limit` before a proposal is stored. As a
    `BookingWriteError` it retires the proposal, since a retry would count
    the same room-nights again.

    Attributes:
        max_room_nights: The limit, from `RoomNightLimit`.
        window_hours: The rolling window the limit applies to.
        total_room_nights: Room-nights the guest would hold in the window
            if the write went ahead.
        request_room_nights: Room-nights the write itself would count.

    """

    def __init__(
        self,
        *,
        max_room_nights: int,
        window_hours: int,
        total_room_nights: int,
        request_room_nights: int,
    ) -> None:
        """Store the counts behind a guest-facing message.

        A request over the limit on its own gets no advice to cancel, since
        no cancellation would make room for it.

        Args:
            max_room_nights: The limit, from `RoomNightLimit`.
            window_hours: The rolling window the limit applies to.
            total_room_nights: Room-nights the guest would hold in the
                window if the write went ahead.
            request_room_nights: Room-nights the write itself would count.

        """
        limit = (
            f"Each guest can book at most {max_room_nights} room-nights in "
            f"{window_hours} hours"
        )
        if request_room_nights > max_room_nights:
            msg = (
                f"{limit}, and this request alone is {request_room_nights} "
                "room-nights. Ask for fewer rooms or nights."
            )
        else:
            msg = (
                f"{limit}, and this request would bring this guest to "
                f"{total_room_nights}. To make room for it, cancel some of the "
                'most recent reservations, at the top of "Your reservations".'
            )
        super().__init__(msg)
        self.max_room_nights = max_room_nights
        self.window_hours = window_hours
        self.total_room_nights = total_room_nights
        self.request_room_nights = request_room_nights


class BookingUnavailableError(Exception):
    """Raised when a booking write cannot reach the database at all.

    Distinct from `BookingWriteError` on purpose: this means the request was
    never evaluated against `room_availability`, either because the pool
    could not hand back a connection or because the connection died before
    the transaction resolved. Nothing was decided either way, so retrying is
    safe -- see `ProposalStore.confirm`, which relies on exactly this
    distinction to decide whether a failed confirm should retire its
    proposal or leave it pending for another attempt.
    """


@dataclass(frozen=True, slots=True)
class RoomNightLimit:
    """How many room-nights one guest may book in a rolling window.

    A room-night is one room for one night, so a three-room, two-night stay
    is six. Only bookings made inside the window count, which leaves out the
    seeded guests' loaded history; cancelled bookings do not count, since
    they released their nights.

    Attributes:
        max_room_nights: Most room-nights a guest may hold across bookings
            made in the window.
        window_hours: Length of the rolling window, ending now.

    """

    max_room_nights: int
    window_hours: int


@dataclass(frozen=True, slots=True)
class RoomRequest:
    """One room, date range request used to build a booking.

    Attributes:
        room_id: Target room's primary key.
        room_number: Target room's number, carried along for display so
            callers never need a second lookup to render a receipt.
        check_in: First night of the stay (inclusive).
        check_out: Departure date (exclusive of the final night).

    """

    room_id: int
    room_number: int
    check_in: dt.date
    check_out: dt.date


@dataclass(frozen=True, slots=True)
class PricedRoomStay:
    """A priced, contiguous stay in a single room.

    Used both for a stay being priced and for an existing room-stay read
    back from `booking_rooms` for display.

    Attributes:
        booking_room_id: Primary key of the `booking_rooms` row, when one
            exists yet (unset -- ``None`` -- for a stay still being priced).
        room_id: Room's primary key.
        room_number: Room's number.
        check_in: First night of the stay (inclusive).
        check_out: Departure date (exclusive of the final night).
        total_amount: Sum of the nightly `price` across every night in range.

    """

    room_id: int
    room_number: int
    check_in: dt.date
    check_out: dt.date
    total_amount: Decimal
    booking_room_id: int | None = None

    @property
    def nights(self) -> int:
        """Count the nights in this stay, one room-night each.

        Returns:
            int: Number of nights between `check_in` and `check_out`.

        """
        return (self.check_out - self.check_in).days


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Outcome of a successful `commit_booking` call.

    Attributes:
        booking_id: Primary key of the new `bookings` row.
        confirmation_number: App-authored receipt identifier, ``BH######``.
        rooms: The priced room-stays that were booked.
        total_amount: Sum of every room-stay's `total_amount`.

    """

    booking_id: int
    confirmation_number: str
    rooms: tuple[PricedRoomStay, ...]
    total_amount: Decimal


@dataclass(frozen=True, slots=True)
class CancelRoomInstruction:
    """One trim-or-cancel instruction for a single `booking_rooms` row.

    Leaving both `new_check_in` and `new_check_out` unset cancels the room-stay
    entirely. Setting exactly one of them shrinks the stay from that end.
    Setting both, or setting a value that does not touch either original
    edge, is rejected: the `booking_rooms` shape is one contiguous range per
    row, so a mid-stay hole cannot be expressed without splitting it in two.

    Attributes:
        booking_room_id: Primary key of the `booking_rooms` row to modify.
        new_check_in: New (later) check-in date, trimming from the front.
        new_check_out: New (earlier) check-out date, trimming from the back.

    """

    booking_room_id: int
    new_check_in: dt.date | None = None
    new_check_out: dt.date | None = None


@dataclass(frozen=True, slots=True)
class TrimRanges:
    """The date ranges released and kept by trimming one edge of a room-stay.

    Returned by `resolve_trim` for a partial trim; a full cancellation is
    `None` instead, since nothing remains to describe.

    Attributes:
        released_start: First date returned to `Available` (inclusive).
        released_end: End of the released range (exclusive).
        remaining_in: New check-in date of the room-stay that remains.
        remaining_out: New check-out date of the room-stay that remains.

    """

    released_start: dt.date
    released_end: dt.date
    remaining_in: dt.date
    remaining_out: dt.date


@dataclass(frozen=True, slots=True)
class CancelResult:
    """Outcome of a successful `cancel_booking` call.

    Attributes:
        booking_id: Primary key of the affected `bookings` row.
        refunded_amount: Sum of the `price` of every night released.
        fully_cancelled: True when no `booking_rooms` rows remain for this
            booking, in which case `bookings.status` was set to `'cancelled'`.

    """

    booking_id: int
    refunded_amount: Decimal
    fully_cancelled: bool


@dataclass(frozen=True, slots=True)
class ModifyRoomInstruction:
    """One release-and-reacquire instruction for a single `booking_rooms` row.

    Attributes:
        booking_room_id: Primary key of the `booking_rooms` row to replace.
        new_room_id: Room to book instead.
        new_room_number: Room number, carried along for display.
        new_check_in: First night of the replacement stay (inclusive).
        new_check_out: Departure date of the replacement stay (exclusive).

    """

    booking_room_id: int
    new_room_id: int
    new_room_number: int
    new_check_in: dt.date
    new_check_out: dt.date


@dataclass(frozen=True, slots=True)
class ModifyResult:
    """Outcome of a successful `modify_booking` call.

    Attributes:
        booking_id: Primary key of the affected `bookings` row.
        rooms: The priced room-stays after modification.
        total_amount: Sum of every room-stay's `total_amount` after
            modification.

    """

    booking_id: int
    rooms: tuple[PricedRoomStay, ...]
    total_amount: Decimal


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


@dataclass(frozen=True, slots=True)
class _OwnedRange:
    """A room-stay range the caller already holds, priced as if released.

    Passed into `_price_one_room` so a modification preview can price a
    replacement range without requiring `status = 'Available'` on nights the
    guest already owns under the room-stay being replaced -- see
    `price_modification_room`.

    Attributes:
        room_id: Room id of the currently held stay.
        check_in: Start of the currently held range (inclusive).
        check_out: End of the currently held range (exclusive).

    """

    room_id: int
    check_in: dt.date
    check_out: dt.date


def _confirmation_number(booking_id: int) -> str:
    """Format the app-authored confirmation number for a booking.

    Args:
        booking_id: Primary key of the `bookings` row.

    Returns:
        str: Confirmation number of the form ``BH######``.

    """
    return f"BH{booking_id:06d}"


async def price_rooms(
    pool: AsyncConnectionPool[Any],
    rooms: Sequence[RoomRequest],
) -> list[PricedRoomStay]:
    """Price a set of room, date-range requests without locking or writing.

    Used by the `propose_booking` tool: a proposal reserves nothing, so this
    reads current availability and pricing without `FOR UPDATE`. The same
    nights are re-validated (this time under lock) inside `commit_booking`.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        rooms: Room, date-range requests to price.

    Returns:
        list[PricedRoomStay]: One priced stay per request, in the same order.

    Raises:
        BookingWriteError: If any requested night is not `Available` with a
            price set.
        BookingUnavailableError: If the database could not be reached.

    """
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return [await _price_one_room(cur, room, lock=False) for room in rooms]


async def price_modification_room(
    pool: AsyncConnectionPool[Any],
    *,
    existing_room_id: int,
    existing_check_in: dt.date,
    existing_check_out: dt.date,
    request: RoomRequest,
) -> PricedRoomStay:
    """Price a modification's replacement range without locking or writing.

    Used by the `propose_modification` tool. `modify_booking` releases the
    existing room-stay before pricing its replacement, so a same-room
    extension or any new range overlapping the guest's current nights prices
    cleanly at commit time. A preview must not write, so it cannot release
    first; instead, nights within `[existing_check_in, existing_check_out)`
    on `existing_room_id` are priced as already held by the guest rather than
    requiring `status = 'Available'`, mirroring that release-then-reacquire
    order without an intervening write.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        existing_room_id: Room id of the room-stay being replaced.
        existing_check_in: Start of the currently held range (inclusive).
        existing_check_out: End of the currently held range (exclusive).
        request: Replacement room, date-range request to price.

    Returns:
        PricedRoomStay: The replacement stay with its summed total.

    Raises:
        BookingWriteError: If any replacement night is neither `Available`
            nor already held by this room-stay, or has no price set.
        BookingUnavailableError: If the database could not be reached.

    """
    owned = _OwnedRange(
        room_id=existing_room_id,
        check_in=existing_check_in,
        check_out=existing_check_out,
    )
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return await _price_one_room(cur, request, lock=False, owned=owned)


async def preview_refund(
    pool: AsyncConnectionPool[Any],
    stay: PricedRoomStay,
    instruction: CancelRoomInstruction,
) -> Decimal:
    """Preview the refund a cancel instruction would produce, without locking.

    Used by the `propose_cancellation` tool. Shares `resolve_trim` and
    `_sum_released_price` with `_apply_cancel_instruction`, so the preview
    and the commit cannot diverge on which nights a trim releases or what
    they cost. Reads without `FOR UPDATE`, since a proposal never writes; the
    commit re-validates under lock.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        stay: The existing room-stay being cancelled or trimmed.
        instruction: The requested cancellation or trim.

    Returns:
        Decimal: The amount this instruction would refund.

    Raises:
        BookingWriteError: If the instruction would leave a mid-stay hole.
        BookingUnavailableError: If the database could not be reached.

    """
    trim = resolve_trim(
        instruction, check_in=stay.check_in, check_out=stay.check_out,
    )
    if trim is None:
        return stay.total_amount

    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return await _sum_released_price(cur, stay.room_id, trim)


async def check_room_night_limit(  # noqa: PLR0913
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    limit: RoomNightLimit,
    booking_id: int | None,
    nights_before: int,
    nights_after: int,
) -> None:
    """Refuse a proposal that would take the guest past the room-night limit.

    Used by the `propose_booking` and `propose_modification` tools, so the
    model can tell the guest before a confirmation dialog appears. Reads
    without locking; the write repeats the check under the guest's advisory
    lock, and that check is the one that counts.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Server-injected identity of the guest.
        limit: The room-night limit to apply.
        booking_id: Booking being modified, or ``None`` for a new booking.
        nights_before: Room-nights the booking holds now; 0 for a new one.
        nights_after: Room-nights the booking would hold after the write.

    Raises:
        BookingLimitError: If the write would add room-nights and take the
            guest past `limit`.
        BookingUnavailableError: If the database could not be reached.

    """
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await _require_room_night_allowance(
                cur,
                customer_id=customer_id,
                limit=limit,
                booking_id=booking_id,
                nights_before=nights_before,
                nights_after=nights_after,
            )


async def commit_booking(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    rooms: Sequence[RoomRequest],
    expected_total: Decimal | None = None,
    room_night_limit: RoomNightLimit | None = None,
) -> CommitResult:
    """Book every requested room-night, all-or-nothing, in one transaction.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Server-injected identity of the booking guest.
        rooms: Room, date-range requests to book.
        expected_total: Total the guest's confirmation dialog showed. When
            set, nothing is booked unless the total priced under lock
            matches it. ``None`` skips the check.
        room_night_limit: Limit on the room-nights the guest may book. When
            set, the guest's advisory lock is taken first, so two confirms
            for one guest cannot both pass the count. ``None`` skips it.

    Returns:
        CommitResult: The new booking's id, confirmation number, and priced
        room-stays.

    Raises:
        BookingWriteError: If any requested night is no longer `Available`
            with a price set, or the insert would violate `booking_rooms`'s
            no-overlap exclusion constraint (only reachable if
            `room_availability` and `booking_rooms` have drifted out of
            sync, since the `FOR UPDATE` lock above already re-validates
            availability). No partial writes are made either way.
        BookingLimitError: If `room_night_limit` is set and the booking
            would take the guest past it. Nothing is written.
        PricingMismatchError: If `expected_total` is set and differs from
            the total priced under lock. Nothing is written.
        BookingUnavailableError: If the database could not be reached at
            all. No statement was necessarily sent, so a retry is a clean
            first attempt (see `reraise_operational_as_unavailable`).

    """
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn:
            async with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
                if room_night_limit is not None:
                    await _lock_guest(cur, customer_id)
                priced = [
                    await _price_one_room(cur, room, lock=True) for room in rooms
                ]
                if room_night_limit is not None:
                    await _require_room_night_allowance(
                        cur,
                        customer_id=customer_id,
                        limit=room_night_limit,
                        booking_id=None,
                        nights_before=0,
                        nights_after=sum(stay.nights for stay in priced),
                    )
                total_amount = sum(
                    (stay.total_amount for stay in priced), Decimal("0.00"),
                )
                _require_expected_total(expected_total, total_amount)

                booking_id = await _insert_booking(cur, customer_id=customer_id)
                for stay in priced:
                    await _lock_and_book_nights(cur, stay)
                    with _refuse_on_overlap(stay.room_number):
                        await cur.execute(
                            """
                            INSERT INTO booking_rooms
                                (booking_id, room_id, check_in, check_out, total_amount)
                            VALUES (%s, %s, %s, %s, %s)
                            """,
                            (
                                booking_id,
                                stay.room_id,
                                stay.check_in,
                                stay.check_out,
                                stay.total_amount,
                            ),
                        )

                confirmation_number = _confirmation_number(booking_id)
                await cur.execute(
                    "UPDATE bookings SET confirmation_number = %s "
                    "WHERE booking_id = %s",
                    (confirmation_number, booking_id),
                )

            return CommitResult(
                booking_id=booking_id,
                confirmation_number=confirmation_number,
                rooms=tuple(priced),
                total_amount=total_amount,
            )


async def cancel_booking(
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    booking_id: int,
    rooms: Sequence[CancelRoomInstruction] | None = None,
    expected_total: Decimal | None = None,
) -> CancelResult:
    """Cancel whole room-stays, or shrink one from either end, in one transaction.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Server-injected identity; must own `booking_id`.
        booking_id: Booking to cancel or shrink.
        rooms: Per-room-stay instructions. ``None`` cancels every room-stay on
            the booking outright.
        expected_total: Refund the guest's confirmation dialog showed. When
            set, the transaction is rolled back unless the refund computed
            under lock matches it. ``None`` skips the check.

    Returns:
        CancelResult: Refunded amount and whether the booking is now fully
        cancelled.

    Raises:
        BookingWriteError: If the booking does not belong to `customer_id`,
            is already cancelled, references an unknown or repeated
            `booking_room_id`, or any instruction would leave a mid-stay
            hole. No partial writes are made.
        PricingMismatchError: If `expected_total` is set and differs from
            the refund computed under lock. The transaction is rolled back.
        BookingUnavailableError: If the database could not be reached at
            all. No statement was necessarily sent, so a retry is a clean
            first attempt (see `reraise_operational_as_unavailable`).

    """
    if rooms is not None:
        require_distinct_room_stays(room.booking_room_id for room in rooms)
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.transaction(), conn.cursor(
            row_factory=dict_row,
        ) as cur:
            existing = await _lock_booking_rooms(
                cur, booking_id=booking_id, customer_id=customer_id,
            )

            instructions = rooms if rooms is not None else [
                CancelRoomInstruction(booking_room_id=row["booking_room_id"])
                for row in existing.values()
            ]

            refunded = Decimal("0.00")
            for instruction in instructions:
                row = existing.get(instruction.booking_room_id)
                if row is None:
                    msg = "That room-stay is not on this booking."
                    raise BookingWriteError(msg)
                refunded += await _apply_cancel_instruction(cur, row, instruction)
            _require_expected_total(expected_total, refunded)

            await cur.execute(
                "SELECT COUNT(*) AS remaining FROM booking_rooms WHERE booking_id = %s",
                (booking_id,),
            )
            remaining = cast("dict[str, Any]", await cur.fetchone())["remaining"]
            fully_cancelled = remaining == 0
            if fully_cancelled:
                await cur.execute(
                    """
                    UPDATE bookings SET status = 'cancelled', cancelled_at = now()
                    WHERE booking_id = %s
                    """,
                    (booking_id,),
                )

        return CancelResult(
            booking_id=booking_id,
            refunded_amount=refunded,
            fully_cancelled=fully_cancelled,
        )


async def modify_booking(  # noqa: PLR0913
    pool: AsyncConnectionPool[Any],
    *,
    customer_id: int,
    booking_id: int,
    changes: Sequence[ModifyRoomInstruction],
    expected_total: Decimal | None = None,
    room_night_limit: RoomNightLimit | None = None,
) -> ModifyResult:
    """Release and reacquire room-stays atomically; nothing changes unless all succeed.

    Args:
        pool: Read-write booking database pool (`bh_agent_rw`).
        customer_id: Server-injected identity; must own `booking_id`.
        booking_id: Booking to modify.
        changes: Replacement room, date-range requests, one per existing
            `booking_rooms` row being changed.
        expected_total: Booking total after modification that the guest's
            confirmation dialog showed. When set, the transaction is rolled
            back unless the total after the changes matches it. ``None``
            skips the check.
        room_night_limit: Limit on the room-nights the guest may book,
            applied only when the change adds room-nights. ``None`` skips
            it.

    Returns:
        ModifyResult: The booking's priced room-stays after modification.

    Raises:
        BookingWriteError: If the booking does not belong to `customer_id`, a
            `booking_room_id` is unknown or repeated, any replacement night is not
            `Available` with a price set, or the replacement would violate
            `booking_rooms`'s no-overlap exclusion constraint (only
            reachable if `room_availability` and `booking_rooms` have
            drifted out of sync, since the `FOR UPDATE` lock above already
            re-validates availability). No partial writes are made either
            way.
        BookingLimitError: If `room_night_limit` is set and the change adds
            room-nights that take the guest past it. The transaction is
            rolled back.
        PricingMismatchError: If `expected_total` is set and differs from
            the booking's total after the changes. The transaction is
            rolled back.
        BookingUnavailableError: If the database could not be reached at
            all. No statement was necessarily sent, so a retry is a clean
            first attempt (see `reraise_operational_as_unavailable`).

    """
    require_distinct_room_stays(change.booking_room_id for change in changes)
    with reraise_operational_as_unavailable():
        async with pool.connection() as conn, conn.transaction(), conn.cursor(
            row_factory=dict_row,
        ) as cur:
            if room_night_limit is not None:
                await _lock_guest(cur, customer_id)
            existing = await _lock_booking_rooms(
                cur, booking_id=booking_id, customer_id=customer_id,
            )
            nights_before = sum(
                (row["check_out"] - row["check_in"]).days for row in existing.values()
            )

            for change in changes:
                row = existing.get(change.booking_room_id)
                if row is None:
                    msg = "That room-stay is not on this booking."
                    raise BookingWriteError(msg)
                await _release_nights(
                    cur,
                    room_id=row["room_id"],
                    check_in=row["check_in"],
                    check_out=row["check_out"],
                )

            for change in changes:
                request = RoomRequest(
                    room_id=change.new_room_id,
                    room_number=change.new_room_number,
                    check_in=change.new_check_in,
                    check_out=change.new_check_out,
                )
                stay = await _price_one_room(cur, request, lock=True)
                await _lock_and_book_nights(cur, stay)
                with _refuse_on_overlap(stay.room_number):
                    await cur.execute(
                        """
                        UPDATE booking_rooms
                        SET room_id = %s, check_in = %s, check_out = %s,
                            total_amount = %s
                        WHERE booking_room_id = %s
                        """,
                        (
                            stay.room_id,
                            stay.check_in,
                            stay.check_out,
                            stay.total_amount,
                            change.booking_room_id,
                        ),
                    )

            await cur.execute(
                """
                SELECT br.booking_room_id, br.room_id, r.room_number,
                       br.check_in, br.check_out, br.total_amount
                FROM booking_rooms br
                JOIN rooms r ON r.room_id = br.room_id
                WHERE br.booking_id = %s
                ORDER BY br.booking_room_id
                """,
                (booking_id,),
            )
            rows = cast("list[dict[str, Any]]", await cur.fetchall())
            rooms_out = tuple(
                PricedRoomStay(
                    booking_room_id=row["booking_room_id"],
                    room_id=row["room_id"],
                    room_number=row["room_number"],
                    check_in=row["check_in"],
                    check_out=row["check_out"],
                    total_amount=row["total_amount"],
                )
                for row in rows
            )
            if room_night_limit is not None:
                await _require_room_night_allowance(
                    cur,
                    customer_id=customer_id,
                    limit=room_night_limit,
                    booking_id=booking_id,
                    nights_before=nights_before,
                    nights_after=sum(stay.nights for stay in rooms_out),
                )
            total_amount = sum(
                (stay.total_amount for stay in rooms_out), Decimal("0.00"),
            )
            _require_expected_total(expected_total, total_amount)

        return ModifyResult(
            booking_id=booking_id, rooms=rooms_out, total_amount=total_amount,
        )


def require_distinct_room_stays(booking_room_ids: Iterable[int]) -> None:
    """Refuse a cancel or modify request that names one room-stay twice.

    Applying two instructions to one `booking_rooms` row would, for a trim,
    subtract its refund from `total_amount` twice. Checked by the
    `propose_*` tools before a dialog is shown, and again by the write.

    Args:
        booking_room_ids: The `booking_room_id` of every instruction.

    Raises:
        BookingWriteError: If any `booking_room_id` appears more than once.

    """
    ids = list(booking_room_ids)
    if len(ids) != len(set(ids)):
        msg = "Each room-stay can appear only once in a request."
        raise BookingWriteError(msg)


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

    Read-only, alongside `list_bookings`: this adds no new write path, so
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
    `blue_horizon.load_data.booking_pgsql.prepare_customers_dataframe`), not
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


def fmt_money(amount: Decimal) -> str:
    """Format a decimal amount as a fixed-2-decimal string for display.

    Args:
        amount: Amount to format.

    Returns:
        str: Amount formatted to exactly two decimal places.

    """
    return f"{amount:.2f}"


def serialize_priced_stay(stay: PricedRoomStay) -> dict[str, Any]:
    """Convert a priced room-stay into JSON-safe display fields.

    Args:
        stay: Priced room-stay to serialize.

    Returns:
        dict[str, Any]: `room_number`, `check_in`, `check_out`, `nights`, and
        `amount` (a fixed-2-decimal string).

    """
    return {
        "room_number": stay.room_number,
        "check_in": stay.check_in.isoformat(),
        "check_out": stay.check_out.isoformat(),
        "nights": stay.nights,
        "amount": fmt_money(stay.total_amount),
    }


def serialize_room_stay(stay: PricedRoomStay) -> dict[str, Any]:
    """Convert an existing room-stay into JSON-safe display fields.

    Args:
        stay: Existing room-stay, read back with its `booking_room_id`.

    Returns:
        dict[str, Any]: `booking_room_id`, `room_number`, `check_in`,
        `check_out`, and `total_amount` (a fixed-2-decimal string).

    """
    return {
        "booking_room_id": stay.booking_room_id,
        "room_number": stay.room_number,
        "check_in": stay.check_in.isoformat(),
        "check_out": stay.check_out.isoformat(),
        "total_amount": fmt_money(stay.total_amount),
    }


def serialize_booking(booking: BookingSummary) -> dict[str, Any]:
    """Convert a booking summary into JSON-safe display fields.

    Args:
        booking: Booking summary to serialize.

    Returns:
        dict[str, Any]: Booking fields plus a serialized `rooms` list.

    """
    return {
        "booking_id": booking.booking_id,
        "status": booking.status,
        "confirmation_number": booking.confirmation_number,
        "total_amount": fmt_money(booking.total_amount),
        "rooms": [serialize_room_stay(room) for room in booking.rooms],
    }


async def _price_one_room(
    cur: psycopg.AsyncCursor[dict[str, Any]],
    room: RoomRequest,
    *,
    lock: bool,
    owned: _OwnedRange | None = None,
) -> PricedRoomStay:
    """Read and sum the nightly prices for one room over one date range.

    Args:
        cur: Open cursor inside the caller's transaction (or an ad hoc
            connection for `lock=False`).
        room: Room, date-range request to price.
        lock: Whether to take `FOR UPDATE` row locks (commit path) or read
            without locking (proposal path).
        owned: A room-stay the caller already holds and will release as part
            of the same operation, or `None`. Nights that fall inside its
            range on its room are priced without requiring
            `status = 'Available'`, since they read back as `Booked` under
            the guest's own reservation until that release happens. Used by
            modification previews, which must not write, to mirror
            `modify_booking`'s release-then-reacquire order without an
            intervening release.

    Returns:
        PricedRoomStay: The requested stay with its summed total.

    Raises:
        BookingWriteError: If any night in range is missing, or is neither
            `Available` nor already held by the caller under `owned`, or has
            no price set.

    """
    nights = (room.check_out - room.check_in).days
    if nights <= 0:
        msg = "check_out must be after check_in."
        raise BookingWriteError(msg)

    query = (
        "SELECT id, date, status, price FROM room_availability "
        "WHERE room_id = %s AND date >= %s AND date < %s"
    )
    if lock:
        query += " ORDER BY date FOR UPDATE"
    else:
        query += " ORDER BY date"

    await cur.execute(
        cast("LiteralString", query),
        (room.room_id, room.check_in, room.check_out),
    )
    found = cast("list[dict[str, Any]]", await cur.fetchall())

    if len(found) != nights:
        msg = f"Room {room.room_number} is not available for every night requested."
        raise BookingWriteError(msg)

    total = Decimal("0.00")
    for night in found:
        already_owned = (
            owned is not None
            and owned.room_id == room.room_id
            and owned.check_in <= night["date"] < owned.check_out
        )
        if night["price"] is None or (
            night["status"] != "Available" and not already_owned
        ):
            msg = f"Room {room.room_number} is not available for every night requested."
            raise BookingWriteError(msg)
        total += night["price"]

    return PricedRoomStay(
        room_id=room.room_id,
        room_number=room.room_number,
        check_in=room.check_in,
        check_out=room.check_out,
        total_amount=total,
    )


@contextmanager
def reraise_operational_as_unavailable() -> Iterator[None]:
    """Translate a pool/driver-level failure into `BookingUnavailableError`.

    Wraps the pool-acquisition boundary of every write function
    (`commit_booking`, `cancel_booking`, `modify_booking`), of the reads and
    pricing previews behind the API and the booking tools, and of the
    booking factory's own queries. Before this, a
    Neon compute suspend/resume, an exhausted pool, or a connection that
    died mid-transaction escaped uncaught all the way to the API layer as a
    500. `BookingWriteError` is deliberately not among the caught types: it
    means the write was evaluated and refused, which is a different,
    non-retryable outcome that must keep propagating as itself.

    Yields:
        None. Wrap exactly one `pool.connection()` block.

    Raises:
        BookingUnavailableError: If the wrapped block raises a
            `psycopg.OperationalError`, `psycopg.InterfaceError`,
            `PoolTimeout`, or `TimeoutError`.

    """
    try:
        yield
    except (
        psycopg.OperationalError,
        psycopg.InterfaceError,
        PoolTimeout,
        TimeoutError,
    ) as exc:
        msg = "Could not reach the database to complete this request."
        raise BookingUnavailableError(msg) from exc


@contextmanager
def _refuse_on_overlap(room_number: int) -> Iterator[None]:
    """Translate a `booking_rooms` exclusion-constraint hit into `BookingWriteError`.

    `booking_rooms_no_overlap` (see `setup_schema`'s `schema.sql`) is the
    database's own backstop against two rows for one room holding
    overlapping nights. `_price_one_room`'s `FOR UPDATE` lock on
    `room_availability` is expected to catch every real double-booking
    attempt first, so this constraint should only ever fire if that table
    and `booking_rooms` have drifted out of sync -- but if it does fire, the
    guest should see the same clean refusal as any other unavailable-night
    rejection, not a raw `psycopg` error.

    Args:
        room_number: Room number to name in the refusal message.

    Yields:
        None. Wrap exactly one `booking_rooms` insert or update statement.

    Raises:
        BookingWriteError: If the wrapped statement violates
            `booking_rooms_no_overlap`.

    """
    try:
        yield
    except psycopg_errors.ExclusionViolation as exc:
        msg = f"Room {room_number} is not available for every night requested."
        raise BookingWriteError(msg) from exc


async def _lock_and_book_nights(
    cur: psycopg.AsyncCursor[dict[str, Any]],
    stay: PricedRoomStay,
) -> None:
    """Mark every night of a priced stay `Booked`.

    Args:
        cur: Open cursor inside the caller's transaction. The rows were
            already locked and validated by `_price_one_room(..., lock=True)`.
        stay: The priced stay whose nights should be marked `Booked`.

    """
    await cur.execute(
        """
        UPDATE room_availability
        SET status = 'Booked'
        WHERE room_id = %s AND date >= %s AND date < %s
        """,
        (stay.room_id, stay.check_in, stay.check_out),
    )


async def _release_nights(
    cur: psycopg.AsyncCursor[dict[str, Any]],
    *,
    room_id: int,
    check_in: dt.date,
    check_out: dt.date,
) -> None:
    """Return a range of nights to `Available`, leaving `price` untouched.

    Args:
        cur: Open cursor inside the caller's transaction.
        room_id: Room whose nights are being released.
        check_in: First night to release (inclusive).
        check_out: End of the range to release (exclusive).

    """
    await cur.execute(
        """
        UPDATE room_availability
        SET status = 'Available'
        WHERE room_id = %s AND date >= %s AND date < %s
        """,
        (room_id, check_in, check_out),
    )


async def _insert_booking(
    cur: psycopg.AsyncCursor[dict[str, Any]],
    *,
    customer_id: int,
) -> int:
    """Insert a new `bookings` row and return its id.

    Args:
        cur: Open cursor inside the caller's transaction.
        customer_id: Guest the booking belongs to.

    Returns:
        int: The new booking's primary key.

    """
    await cur.execute(
        "INSERT INTO bookings (customer_id) VALUES (%s) RETURNING booking_id",
        (customer_id,),
    )
    row = cast("dict[str, Any]", await cur.fetchone())
    return cast("int", row["booking_id"])


def _require_expected_total(
    expected_total: Decimal | None, computed_total: Decimal,
) -> None:
    """Refuse a write whose total differs from the one the guest was shown.

    Called inside the write's transaction, before it commits, so raising
    here rolls the whole write back.

    Args:
        expected_total: Total shown in the confirmation dialog, or ``None``
            to skip the check.
        computed_total: Total the write computed under lock.

    Raises:
        PricingMismatchError: If `expected_total` is set and differs from
            `computed_total`.

    """
    if expected_total is not None and computed_total != expected_total:
        raise PricingMismatchError(
            expected_total=expected_total, computed_total=computed_total,
        )


async def _lock_guest(
    cur: psycopg.AsyncCursor[dict[str, Any]], customer_id: int,
) -> None:
    """Take the guest's advisory lock for the rest of the transaction.

    Serialises a guest's writes so the room-night count each one reads
    includes any write that committed just before it. A lock on the guest's
    `customers` row would do the same, but `SELECT ... FOR UPDATE` needs
    `UPDATE` on `customers`, which `bh_agent_rw` deliberately lacks. Taken
    before any row lock, in every write that takes it, so it adds no new
    lock-order deadlock.

    Args:
        cur: Open cursor inside the caller's transaction.
        customer_id: Guest whose writes to serialise.

    """
    await cur.execute(
        "SELECT pg_advisory_xact_lock(%s, %s)",
        (_ROOM_NIGHT_LOCK_NAMESPACE, customer_id),
    )


async def _require_room_night_allowance(  # noqa: PLR0913
    cur: psycopg.AsyncCursor[dict[str, Any]],
    *,
    customer_id: int,
    limit: RoomNightLimit,
    booking_id: int | None,
    nights_before: int,
    nights_after: int,
) -> None:
    """Refuse a write that would add room-nights past the guest's limit.

    A write that adds no room-nights always passes, so a guest already over
    the limit (say, after it was lowered) can still shorten or cancel. The
    other bookings made in the window count in full. The booking being
    written counts in full when it was itself made in the window, and
    otherwise only for the nights this write adds: a booking made before the
    window, such as a seeded guest's loaded history, is not counted until it
    grows.

    Args:
        cur: Open cursor; inside the write's transaction for a write.
        customer_id: Guest whose room-nights to count.
        limit: The room-night limit to apply.
        booking_id: Booking being written, or ``None`` for a new booking.
        nights_before: Room-nights the booking held before the write.
        nights_after: Room-nights the booking holds after the write.

    Raises:
        BookingLimitError: If the write adds room-nights and the guest's
            total would exceed `limit.max_room_nights`.

    """
    added_nights = nights_after - nights_before
    if added_nights <= 0:
        return

    await cur.execute(
        """
        SELECT
            COALESCE(
                SUM(br.check_out - br.check_in)
                    FILTER (WHERE b.booking_id IS DISTINCT FROM %(booking_id)s),
                0
            ) AS other_nights,
            COALESCE(bool_or(b.booking_id = %(booking_id)s), false)
                AS booking_in_window
        FROM bookings b
        LEFT JOIN booking_rooms br ON br.booking_id = b.booking_id
        WHERE b.customer_id = %(customer_id)s
          AND b.status <> 'cancelled'
          AND b.booked_at > now() - %(window_hours)s * interval '1 hour'
        """,
        {
            "booking_id": booking_id,
            "customer_id": customer_id,
            "window_hours": limit.window_hours,
        },
    )
    row = cast("dict[str, Any]", await cur.fetchone())
    booking_nights = nights_after if row["booking_in_window"] else added_nights
    total_room_nights = row["other_nights"] + booking_nights
    if total_room_nights > limit.max_room_nights:
        raise BookingLimitError(
            max_room_nights=limit.max_room_nights,
            window_hours=limit.window_hours,
            total_room_nights=total_room_nights,
            request_room_nights=booking_nights,
        )


async def _lock_booking_rooms(
    cur: psycopg.AsyncCursor[dict[str, Any]],
    *,
    booking_id: int,
    customer_id: int,
) -> dict[int, dict[str, Any]]:
    """Lock and load a booking's room-stays, verifying ownership and status.

    Args:
        cur: Open cursor inside the caller's transaction.
        booking_id: Booking to load.
        customer_id: Expected owner of the booking.

    Returns:
        dict[int, dict[str, Any]]: Room-stay rows keyed by `booking_room_id`.

    Raises:
        BookingWriteError: If the booking does not exist, belongs to a
            different guest, or is already cancelled. None of these messages
            names `booking_id`: it is an internal primary key, and a guest
            who reaches this error has no row to attach it to anyway. The
            "already cancelled" case does have a stable reference worth
            giving back -- its `confirmation_number` -- since that is the
            same identifier the guest was already shown on the receipt.

    """
    await cur.execute(
        """
        SELECT customer_id, status, confirmation_number
        FROM bookings WHERE booking_id = %s FOR UPDATE
        """,
        (booking_id,),
    )
    booking_row = await cur.fetchone()
    if booking_row is None:
        msg = "That booking does not exist."
        raise BookingWriteError(msg)
    if booking_row["customer_id"] != customer_id:
        msg = "This booking does not belong to this guest."
        raise BookingWriteError(msg)
    if booking_row["status"] == "cancelled":
        confirmation_number = booking_row["confirmation_number"]
        msg = f"Booking {confirmation_number} is already cancelled."
        raise BookingWriteError(msg)

    await cur.execute(
        """
        SELECT booking_room_id, room_id, check_in, check_out, total_amount
        FROM booking_rooms
        WHERE booking_id = %s
        FOR UPDATE
        """,
        (booking_id,),
    )
    rows = cast("list[dict[str, Any]]", await cur.fetchall())
    return {row["booking_room_id"]: row for row in rows}


async def _apply_cancel_instruction(
    cur: psycopg.AsyncCursor[dict[str, Any]],
    row: dict[str, Any],
    instruction: CancelRoomInstruction,
) -> Decimal:
    """Apply one cancel-or-trim instruction to a locked `booking_rooms` row.

    Args:
        cur: Open cursor inside the caller's transaction.
        row: The locked `booking_rooms` row (`room_id`, `check_in`,
            `check_out`, `total_amount`).
        instruction: The requested cancellation or trim.

    Returns:
        Decimal: The amount refunded by this instruction.

    Raises:
        BookingWriteError: If the instruction would leave a mid-stay hole
            (neither edge of the original range is preserved, or both are
            changed at once).

    """
    check_in, check_out = row["check_in"], row["check_out"]
    trim = resolve_trim(instruction, check_in=check_in, check_out=check_out)

    if trim is None:
        await _release_nights(
            cur, room_id=row["room_id"], check_in=check_in, check_out=check_out,
        )
        await cur.execute(
            "DELETE FROM booking_rooms WHERE booking_room_id = %s",
            (row["booking_room_id"],),
        )
        return cast("Decimal", row["total_amount"])

    refund = await _sum_released_price(cur, row["room_id"], trim)
    await _release_nights(
        cur,
        room_id=row["room_id"],
        check_in=trim.released_start,
        check_out=trim.released_end,
    )
    await cur.execute(
        """
        UPDATE booking_rooms
        SET check_in = %s, check_out = %s, total_amount = total_amount - %s
        WHERE booking_room_id = %s
        """,
        (trim.remaining_in, trim.remaining_out, refund, row["booking_room_id"]),
    )
    return refund


def resolve_trim(
    instruction: CancelRoomInstruction,
    *,
    check_in: dt.date,
    check_out: dt.date,
) -> TrimRanges | None:
    """Resolve a cancel-or-trim instruction into the ranges it releases and keeps.

    An edge that merely echoes the room-stay's current `check_in` or
    `check_out` is dropped first: a caller describing "shorten to
    <check-in> through <new check-out>" naturally repeats the unchanged edge
    alongside the edge that actually moved, and should not be rejected for
    restating a date it did not intend to change. What remains after that
    determines the outcome: neither edge set means the whole stay is
    released (`None`); exactly one edge set means a trim from that end; both
    edges set is rejected, since the `booking_rooms` shape is one contiguous
    range per row and a mid-stay hole cannot be expressed without splitting
    it in two.

    Shared by `_apply_cancel_instruction`, which locks and writes under
    `FOR UPDATE`, and `preview_refund`, which only reads for the
    confirmation dialog -- so the two can never diverge on which nights a
    trim releases.

    Args:
        instruction: The requested trim/cancel instruction, as supplied.
        check_in: The room-stay's current check-in date.
        check_out: The room-stay's current check-out date.

    Returns:
        TrimRanges | None: The released and remaining ranges for a partial
        trim, or `None` when the whole stay is released.

    Raises:
        BookingWriteError: If both edges are changed at once, or a changed
            edge does not fall strictly within the existing stay.

    """
    new_check_in = instruction.new_check_in
    new_check_out = instruction.new_check_out
    if new_check_in == check_in:
        new_check_in = None
    if new_check_out == check_out:
        new_check_out = None

    if new_check_in is None and new_check_out is None:
        return None
    if new_check_in is not None and new_check_out is not None:
        msg = "Cancelling a range from both ends at once is not supported."
        raise BookingWriteError(msg)

    if new_check_in is not None:
        if not (check_in < new_check_in < check_out):
            msg = "Trim start must fall strictly within the existing stay."
            raise BookingWriteError(msg)
        return TrimRanges(
            released_start=check_in,
            released_end=new_check_in,
            remaining_in=new_check_in,
            remaining_out=check_out,
        )

    new_out = cast("dt.date", new_check_out)
    if not (check_in < new_out < check_out):
        msg = "Trim end must fall strictly within the existing stay."
        raise BookingWriteError(msg)
    return TrimRanges(
        released_start=new_out,
        released_end=check_out,
        remaining_in=check_in,
        remaining_out=new_out,
    )


async def _sum_released_price(
    cur: psycopg.AsyncCursor[dict[str, Any]], room_id: int, trim: TrimRanges,
) -> Decimal:
    """Sum the nightly prices of the nights a trim releases.

    Args:
        cur: Open cursor; inside the write's transaction for a write.
        room_id: Room whose nights are being released.
        trim: The ranges `resolve_trim` computed for the instruction.

    Returns:
        Decimal: The refund for the released nights.

    """
    await cur.execute(
        """
        SELECT COALESCE(SUM(price), 0) AS refund
        FROM room_availability
        WHERE room_id = %s AND date >= %s AND date < %s
        """,
        (room_id, trim.released_start, trim.released_end),
    )
    row = cast("dict[str, Any]", await cur.fetchone())
    return cast("Decimal", row["refund"])
