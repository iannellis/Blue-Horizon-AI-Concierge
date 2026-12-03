"""JSON-safe display serializers for booking data.

Pure formatting helpers shared by the booking tools, the receipts, the API,
and the read-only room search. They live apart from
`blue_horizon.agents.booking.write_ops` so that a read-only consumer, such as
`blue_horizon.agents.booking.search` and the MCP server built on it, can
format money without loading the module that writes bookings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decimal import Decimal

    from blue_horizon.agents.booking.queries import BookingSummary
    from blue_horizon.agents.booking.write_ops import PricedRoomStay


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
