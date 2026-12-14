"""Tests for `receipts`, the app-authored receipt and refusal wording."""

# ruff: noqa: PLR2004

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from blue_horizon.agents.booking import receipts, write_ops

if TYPE_CHECKING:
    from blue_horizon.agents.booking import proposals

_STAY = write_ops.PricedRoomStay(
    booking_room_id=5,
    room_id=1,
    room_number=101,
    check_in=dt.date(2026, 3, 1),
    check_out=dt.date(2026, 3, 4),
    total_amount=Decimal("300.5"),
)


def _outcome(result: proposals.WriteResult) -> proposals.ConfirmOutcome:
    """Build a stand-in confirm outcome carrying only a result.

    Args:
        result: The write result the outcome should hold.

    Returns:
        proposals.ConfirmOutcome: Object exposing `result`.

    """
    return cast("proposals.ConfirmOutcome", SimpleNamespace(result=result))


class TestSerializeWriteResult:
    """Each result type maps to its own JSON-safe field set."""

    def test_commit_result_pads_money_to_two_decimals(self) -> None:
        """A commit carries the confirmation number and a 2-decimal total."""
        result = write_ops.CommitResult(
            booking_id=1,
            confirmation_number="BH000001",
            rooms=(_STAY,),
            total_amount=Decimal("300.5"),
        )

        payload = receipts.serialize_write_result(result)

        assert payload["confirmation_number"] == "BH000001"
        assert payload["total_amount"] == "300.50"
        assert payload["rooms"][0]["nights"] == 3

    def test_cancel_result_has_refund_and_no_rooms(self) -> None:
        """A cancel reports the refund and whether the booking is gone."""
        result = write_ops.CancelResult(
            booking_id=1, refunded_amount=Decimal(90), fully_cancelled=False,
        )

        assert receipts.serialize_write_result(result) == {
            "booking_id": 1,
            "refunded_amount": "90.00",
            "fully_cancelled": False,
        }

    def test_modify_result_has_rooms_and_total_only(self) -> None:
        """A modification has no confirmation number or refund."""
        result = write_ops.ModifyResult(
            booking_id=1, rooms=(_STAY,), total_amount=Decimal("300.5"),
        )

        payload = receipts.serialize_write_result(result)

        assert set(payload) == {"booking_id", "rooms", "total_amount"}


class TestReceiptMessage:
    """The receipt text is authored from the result, never the model."""

    def test_commit_receipt_quotes_number_and_total(self) -> None:
        """A commit receipt names the confirmation number and total."""
        result = write_ops.CommitResult(
            booking_id=1,
            confirmation_number="BH000001",
            rooms=(_STAY,),
            total_amount=Decimal("300.5"),
        )

        assert receipts.receipt_message(_outcome(result)) == (
            "Booking confirmed. Confirmation number BH000001. "
            "Total charged: $300.50."
        )

    def test_cancel_receipt_quotes_refund(self) -> None:
        """A cancel receipt states the refunded amount."""
        result = write_ops.CancelResult(
            booking_id=1, refunded_amount=Decimal("0.5"), fully_cancelled=True,
        )

        assert receipts.receipt_message(_outcome(result)) == (
            "Cancellation confirmed. $0.50 refunded."
        )

    def test_modify_receipt_quotes_new_total(self) -> None:
        """A modification receipt states the new total."""
        result = write_ops.ModifyResult(
            booking_id=1, rooms=(_STAY,), total_amount=Decimal(120),
        )

        assert receipts.receipt_message(_outcome(result)) == (
            "Modification confirmed. New total: $120.00."
        )


def test_refusal_message_says_closed_without_claiming_a_change() -> None:
    """A refusal embeds the reason and states the request is closed."""
    exc = write_ops.BookingWriteError("Room 101 is no longer available.")

    message = receipts.refusal_message(exc)

    assert message.startswith("Not confirmed: Room 101 is no longer available.")
    assert "closed" in message
