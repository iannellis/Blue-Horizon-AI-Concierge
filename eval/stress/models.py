"""Dataclasses for stress-test per-user and per-operation state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class UserState:
    """Track best-effort booking state for a simulated user thread.

    Attributes:
        last_room_number: The last room number used by the user, if any.
        last_check_in: The last check-in date as an ISO string, if any.
        last_check_out: The last check-out date as an ISO string, if any.

    """

    last_room_number: int | None = None
    last_check_in: str | None = None
    last_check_out: str | None = None

    @property
    def has_booking(self) -> bool:
        """Whether the user likely has an active booking.

        Between operations, ``last_room_number`` is set exactly when a
        booking is held: a failed BOOK or MODIFY reverts it and a successful
        CANCEL clears it.

        Returns:
            ``True`` when ``last_room_number`` is set.

        """
        return self.last_room_number is not None


@dataclass(frozen=True)
class OperationBuildResult:
    """Container for a prepared operation prompt and context.

    Attributes:
        op_type: The requested operation type label.
        prompt: The user prompt to send to the agent.
        target_used: The target dict used for the operation, if any.
        old_room: The prior room number before the operation.
        old_check_in: The prior check-in date before the operation.
        old_check_out: The prior check-out date before the operation.

    """

    op_type: str
    prompt: str
    target_used: dict[str, object] | None
    old_room: int | None
    old_check_in: str | None
    old_check_out: str | None
