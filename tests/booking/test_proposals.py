"""Tests for `ProposalStore`, the human-in-the-loop proposal mechanism.

These tests are DB-independent: `confirm()`'s dispatch to `write_ops` and
`queries.find_booking_for_rooms` is exercised with those functions replaced by
autospecced mocks, since their correctness against a live database is covered
by `tests/booking/test_write_ops.py` (`db_integration`). Under test is the
store's own contract: single confirm-use, ownership, supersession,
invalidation-on-new-turn, TTL expiry, the pricing-mismatch refusal, and the
reconciliation read that settles a lost commit ack.
"""
# ruff: noqa: S101

from __future__ import annotations

import asyncio
import logging
import time
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

import pytest

from blue_horizon.agents.booking import proposals as proposals_module
from blue_horizon.agents.booking import queries, write_ops
from blue_horizon.agents.booking.proposals import (
    ConfirmOutcome,
    ProposalNotFoundError,
    ProposalOwnershipError,
    ProposalStore,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from unittest.mock import AsyncMock

    from psycopg_pool import AsyncConnectionPool

_THREAD_ID = "thread-1"
_OTHER_THREAD_ID = "thread-2"
_CUSTOMER_ID = 7
_OTHER_CUSTOMER_ID = 9
_DEFAULT_TTL_S = 1800.0
_PROPOSALS_LOGGER = "blue_horizon.agents.booking.proposals"
_ROOM_NIGHT_LIMIT = write_ops.RoomNightLimit(max_room_nights=60, window_hours=24)
_UNAVAILABLE = write_ops.BookingUnavailableError(
    "Could not reach the database to complete this request.",
)

# confirm() only forwards the pool to mocked functions, so it is never used.
_UNUSED_WRITE_POOL = cast("AsyncConnectionPool[Any]", None)


def _commit_result(*, booking_id: int = 1) -> write_ops.CommitResult:
    """Build a real `CommitResult` for a mocked commit to return.

    Args:
        booking_id: Booking the result refers to.

    Returns:
        A `CommitResult` with no rooms and a 100.00 total.

    """
    return write_ops.CommitResult(
        booking_id=booking_id,
        confirmation_number=f"BH{booking_id:06d}",
        rooms=(),
        total_amount=Decimal("100.00"),
    )


def _confirm(
    store: ProposalStore,
    proposal: proposals_module.Proposal,
    *,
    customer_id: int = _CUSTOMER_ID,
) -> Coroutine[Any, Any, ConfirmOutcome]:
    """Start `store.confirm()` for a proposal with the unused write pool.

    Args:
        store: Store holding the proposal.
        proposal: Proposal to confirm.
        customer_id: Guest attempting the confirm.

    Returns:
        The `confirm()` coroutine, for `asyncio.run`.

    """
    return store.confirm(
        proposal_id=proposal.proposal_id,
        customer_id=customer_id,
        write_pool=_UNUSED_WRITE_POOL,
    )


def _make_store(
    *,
    ttl_s: float = _DEFAULT_TTL_S,
    room_night_limit: write_ops.RoomNightLimit | None = None,
) -> ProposalStore:
    """Build an empty `ProposalStore`.

    Args:
        ttl_s: TTL passed through to the store.
        room_night_limit: Room-night limit passed through to the store.

    Returns:
        A fresh, empty `ProposalStore`.

    """
    return ProposalStore(ttl_s=ttl_s, room_night_limit=room_night_limit)


def _create_book_proposal(
    store: ProposalStore,
    *,
    thread_id: str = _THREAD_ID,
    customer_id: int = _CUSTOMER_ID,
    total: str = "100.00",
) -> proposals_module.Proposal:
    """Create a `book` proposal with a minimal, valid summary/details pair.

    Args:
        store: Store to create the proposal in.
        thread_id: Conversation thread.
        customer_id: Guest the proposal belongs to.
        total: Fixed-2-decimal total string stored in `summary["total"]`.

    Returns:
        The newly created proposal.

    """
    return store.create(
        thread_id=thread_id,
        customer_id=customer_id,
        action="book",
        summary={"rooms": [], "total": total},
        details=[],
    )


class TestCreateAndLookup:
    """`create()` and `get_pending_for_thread()`."""

    def test_create_returns_proposal_with_expected_fields(self) -> None:
        """A created proposal round-trips its own fields."""
        store = _make_store()
        proposal = _create_book_proposal(store)
        assert proposal.thread_id == _THREAD_ID
        assert proposal.customer_id == _CUSTOMER_ID
        assert proposal.action == "book"
        assert proposal.summary["total"] == "100.00"
        assert proposal.proposal_id

    def test_get_pending_for_thread_returns_none_when_absent(self) -> None:
        """A thread with no proposal returns `None`, not an error."""
        store = _make_store()
        assert store.get_pending_for_thread(_THREAD_ID) is None

    def test_get_pending_for_thread_returns_created_proposal(self) -> None:
        """A just-created proposal is immediately visible as pending."""
        store = _make_store()
        proposal = _create_book_proposal(store)
        assert store.get_pending_for_thread(_THREAD_ID) == proposal

    def test_second_proposal_supersedes_first_on_same_thread(self) -> None:
        """Creating a second proposal on a thread retires the first."""
        store = _make_store()
        first = _create_book_proposal(store, total="100.00")
        second = _create_book_proposal(store, total="200.00")

        assert store.get_pending_for_thread(_THREAD_ID) == second
        with pytest.raises(ProposalNotFoundError):
            store.dismiss(proposal_id=first.proposal_id, customer_id=_CUSTOMER_ID)

    def test_proposals_on_different_threads_do_not_interfere(self) -> None:
        """Two threads each keep their own pending proposal independently."""
        store = _make_store()
        first = _create_book_proposal(store, thread_id=_THREAD_ID)
        second = _create_book_proposal(store, thread_id=_OTHER_THREAD_ID)

        assert store.get_pending_for_thread(_THREAD_ID) == first
        assert store.get_pending_for_thread(_OTHER_THREAD_ID) == second


class TestInvalidateThread:
    """`invalidate_thread()` -- called on every new user turn."""

    def test_invalidate_thread_clears_pending_proposal(self) -> None:
        """A pending proposal disappears once its thread is invalidated."""
        store = _make_store()
        proposal = _create_book_proposal(store)

        store.invalidate_thread(_THREAD_ID)

        assert store.get_pending_for_thread(_THREAD_ID) is None
        with pytest.raises(ProposalNotFoundError):
            store.dismiss(proposal_id=proposal.proposal_id, customer_id=_CUSTOMER_ID)

    def test_invalidate_thread_with_no_pending_proposal_is_a_no_op(self) -> None:
        """Invalidating an already-empty thread raises nothing."""
        store = _make_store()
        store.invalidate_thread(_THREAD_ID)
        assert store.get_pending_for_thread(_THREAD_ID) is None


class TestDismiss:
    """`dismiss()` -- the Cancel-button path."""

    def test_dismiss_pending_proposal_succeeds(self) -> None:
        """Dismissing a pending proposal returns it and clears it."""
        store = _make_store()
        proposal = _create_book_proposal(store)

        dismissed = store.dismiss(
            proposal_id=proposal.proposal_id, customer_id=_CUSTOMER_ID,
        )

        assert dismissed == proposal
        assert store.get_pending_for_thread(_THREAD_ID) is None

    def test_dismiss_unknown_proposal_raises_not_found(self) -> None:
        """An unrecognized proposal id raises `ProposalNotFoundError`."""
        store = _make_store()
        with pytest.raises(ProposalNotFoundError):
            store.dismiss(proposal_id="does-not-exist", customer_id=_CUSTOMER_ID)

    def test_dismiss_wrong_customer_raises_ownership_error(self) -> None:
        """Dismissing another guest's proposal raises `ProposalOwnershipError`."""
        store = _make_store()
        proposal = _create_book_proposal(store, customer_id=_CUSTOMER_ID)
        with pytest.raises(ProposalOwnershipError):
            store.dismiss(
                proposal_id=proposal.proposal_id, customer_id=_OTHER_CUSTOMER_ID,
            )

    def test_dismiss_twice_raises_not_found_on_second_call(self) -> None:
        """Dismiss is not idempotent: a repeat dismiss finds nothing pending."""
        store = _make_store()
        proposal = _create_book_proposal(store)
        store.dismiss(proposal_id=proposal.proposal_id, customer_id=_CUSTOMER_ID)
        with pytest.raises(ProposalNotFoundError):
            store.dismiss(proposal_id=proposal.proposal_id, customer_id=_CUSTOMER_ID)


class TestTtlExpiry:
    """TTL-bounded purge of never-confirmed proposals."""

    def test_expired_proposal_is_not_returned_as_pending(self) -> None:
        """A proposal older than the TTL stops being pending."""
        store = _make_store(ttl_s=0.05)
        _create_book_proposal(store)
        time.sleep(0.1)
        assert store.get_pending_for_thread(_THREAD_ID) is None

    def test_expired_proposal_cannot_be_dismissed(self) -> None:
        """A proposal older than the TTL raises `ProposalNotFoundError` on dismiss."""
        store = _make_store(ttl_s=0.05)
        proposal = _create_book_proposal(store)
        time.sleep(0.1)
        with pytest.raises(ProposalNotFoundError):
            store.dismiss(proposal_id=proposal.proposal_id, customer_id=_CUSTOMER_ID)


class TestConfirm:
    """`confirm()` -- single-use commit dispatch.

    No pytest-asyncio plugin is installed in this project, so each test wraps
    its coroutine in `asyncio.run(...)`.
    """

    def test_confirm_book_dispatches_to_commit_booking(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A `book` proposal's confirm calls `write_ops.commit_booking`."""
        store = _make_store(room_night_limit=_ROOM_NIGHT_LIMIT)
        proposal = _create_book_proposal(store, total="100.00")
        result = _commit_result()
        commit = mock_op(write_ops, "commit_booking", return_value=result)

        outcome = asyncio.run(_confirm(store, proposal))

        assert outcome.result is result
        assert outcome.already_confirmed is False
        commit.assert_awaited_once_with(
            _UNUSED_WRITE_POOL,
            customer_id=_CUSTOMER_ID,
            rooms=[],
            expected_total=Decimal("100.00"),
            room_night_limit=_ROOM_NIGHT_LIMIT,
        )

    def test_confirm_cancel_dispatches_to_cancel_booking(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A `cancel` proposal's confirm calls `write_ops.cancel_booking`."""
        store = _make_store()
        proposal = store.create(
            thread_id=_THREAD_ID,
            customer_id=_CUSTOMER_ID,
            action="cancel",
            summary={"rooms": [], "total": "50.00"},
            details=(123, None),
        )
        result = write_ops.CancelResult(
            booking_id=123, refunded_amount=Decimal("50.00"), fully_cancelled=True,
        )
        cancel = mock_op(write_ops, "cancel_booking", return_value=result)

        outcome = asyncio.run(_confirm(store, proposal))

        assert outcome.result is result
        cancel.assert_awaited_once_with(
            _UNUSED_WRITE_POOL,
            customer_id=_CUSTOMER_ID,
            booking_id=123,
            rooms=None,
            expected_total=Decimal("50.00"),
        )

    def test_confirm_modify_dispatches_to_modify_booking(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A `modify` proposal's confirm calls `write_ops.modify_booking`."""
        store = _make_store(room_night_limit=_ROOM_NIGHT_LIMIT)
        # A bare string stands in for a ModifyRoomInstruction: confirm()
        # only forwards `details` opaquely, never inspecting its structure.
        changes = cast("list[write_ops.ModifyRoomInstruction]", ["fake-instruction"])
        proposal = store.create(
            thread_id=_THREAD_ID,
            customer_id=_CUSTOMER_ID,
            action="modify",
            summary={"changes": [], "total": "75.00"},
            details=(456, changes),
        )
        result = write_ops.ModifyResult(
            booking_id=456, rooms=(), total_amount=Decimal("75.00"),
        )
        modify = mock_op(write_ops, "modify_booking", return_value=result)

        outcome = asyncio.run(_confirm(store, proposal))

        assert outcome.result is result
        modify.assert_awaited_once_with(
            _UNUSED_WRITE_POOL,
            customer_id=_CUSTOMER_ID,
            booking_id=456,
            changes=changes,
            expected_total=Decimal("75.00"),
            room_night_limit=_ROOM_NIGHT_LIMIT,
        )

    def test_second_confirm_replays_cached_result_without_recommitting(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A double confirm of the same proposal is a no-op, not a double-write.

        This is the guarantee that stops a double-clicked Confirm button from
        double-booking.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        commit = mock_op(write_ops, "commit_booking", return_value=_commit_result())

        async def confirm_twice() -> tuple[ConfirmOutcome, ConfirmOutcome]:
            return await _confirm(store, proposal), await _confirm(store, proposal)

        first, second = asyncio.run(confirm_twice())

        assert first.already_confirmed is False
        assert second.already_confirmed is True
        assert second.result is first.result
        commit.assert_awaited_once()

    def test_concurrent_confirms_write_once(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """Two confirms in flight at once write once; the second replays.

        Without the per-proposal lock, both pass the pending check before
        either retires the proposal, and both write.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        result = _commit_result()

        async def commit_after_yield(*_args: object, **_kwargs: object) -> object:
            await asyncio.sleep(0)
            return result

        commit = mock_op(write_ops, "commit_booking", side_effect=commit_after_yield)

        async def confirm_concurrently() -> list[ConfirmOutcome]:
            return list(
                await asyncio.gather(*(_confirm(store, proposal) for _ in range(2))),
            )

        outcomes = asyncio.run(confirm_concurrently())

        commit.assert_awaited_once()
        assert sorted(o.already_confirmed for o in outcomes) == [False, True]

    def test_booking_write_error_retires_proposal_and_second_confirm_404s(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A deterministic refusal retires the proposal; a retry then 404s.

        `BookingWriteError` means the write was evaluated and refused (for
        example, the nights were taken in the meantime), so nothing about a
        second attempt could change the outcome.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(
            write_ops,
            "commit_booking",
            side_effect=write_ops.BookingWriteError("Room 101 is not available."),
        )

        with pytest.raises(write_ops.BookingWriteError):
            asyncio.run(_confirm(store, proposal))

        assert store.get_pending_for_thread(_THREAD_ID) is None
        with pytest.raises(ProposalNotFoundError):
            asyncio.run(_confirm(store, proposal))

    def test_booking_unavailable_error_leaves_proposal_pending_for_retry(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A database-unreachable failure leaves the proposal pending.

        Unlike `BookingWriteError`, `BookingUnavailableError` means the
        write was never evaluated, so the guest must be able to press
        Confirm again on the same proposal. The reconciliation read finds
        nothing here, since nothing was committed.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(write_ops, "commit_booking", side_effect=_UNAVAILABLE)
        mock_op(queries, "find_booking_for_rooms", return_value=None)

        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(_confirm(store, proposal))

        assert store.get_pending_for_thread(_THREAD_ID) is proposal

    def test_reconciliation_finds_the_commit_and_reports_success(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """The lost-ack case: the commit landed, only the ack was lost.

        `commit_booking` raises `BookingUnavailableError` (the connection
        died after COMMIT but before the ack returned), but
        `find_booking_for_rooms` then finds the guest's own booking. That
        must report success and cache it, not leave the guest thinking the
        room was lost when they actually have it.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        reconciled = _commit_result()
        mock_op(write_ops, "commit_booking", side_effect=_UNAVAILABLE)
        find = mock_op(queries, "find_booking_for_rooms", return_value=reconciled)

        outcome = asyncio.run(_confirm(store, proposal))

        assert outcome.already_confirmed is False
        assert outcome.result is reconciled
        find.assert_awaited_once_with(
            _UNUSED_WRITE_POOL, customer_id=_CUSTOMER_ID, rooms=[],
        )
        # Retired and cached exactly as a normal successful commit would be,
        # so a second confirm replays it instead of re-attempting the write.
        assert store.get_pending_for_thread(_THREAD_ID) is None
        replay = asyncio.run(_confirm(store, proposal))
        assert replay.already_confirmed is True
        assert replay.result is reconciled

    def test_reconciliation_read_failure_leaves_proposal_pending(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A reconciliation read that cannot reach the database is not a guess.

        The read itself failing must not be read as "the commit did not
        land". The proposal stays pending either way, exactly as if no
        reconciliation had been attempted.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(write_ops, "commit_booking", side_effect=_UNAVAILABLE)
        mock_op(queries, "find_booking_for_rooms", side_effect=_UNAVAILABLE)

        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(_confirm(store, proposal))

        assert store.get_pending_for_thread(_THREAD_ID) is proposal

    def test_reconciliation_is_skipped_for_cancel_proposals(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """`cancel`/`modify` proposals never call `find_booking_for_rooms`.

        The uniqueness that makes the reconciliation read exact is specific
        to a fresh `book`. `cancel` and `modify` already describe their own
        outcome through `BookingWriteError`, so the read is scoped to
        `action == "book"`.
        """
        store = _make_store()
        proposal = store.create(
            thread_id=_THREAD_ID,
            customer_id=_CUSTOMER_ID,
            action="cancel",
            summary={"rooms": [], "total": "50.00"},
            details=(123, None),
        )
        mock_op(write_ops, "cancel_booking", side_effect=_UNAVAILABLE)
        find = mock_op(queries, "find_booking_for_rooms", return_value=None)

        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(_confirm(store, proposal))

        find.assert_not_awaited()
        assert store.get_pending_for_thread(_THREAD_ID) is proposal

    def test_retry_after_unavailable_error_succeeds_and_caches(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A retry that lands after an unavailable failure commits and caches.

        Re-attempting on the retained-pending proposal is what makes
        invariant 6 (double-booking is structurally impossible) the thing
        keeping this retry safe: the second call re-prices under
        `FOR UPDATE` exactly as a first attempt would, it is never skipped.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        result = _commit_result()
        commit = mock_op(
            write_ops, "commit_booking", side_effect=[_UNAVAILABLE, result],
        )
        mock_op(queries, "find_booking_for_rooms", return_value=None)

        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(_confirm(store, proposal))

        outcome = asyncio.run(_confirm(store, proposal))

        assert commit.await_count == 2  # noqa: PLR2004
        assert outcome.already_confirmed is False
        assert outcome.result is result
        assert store.get_pending_for_thread(_THREAD_ID) is None

    def test_retained_pending_proposal_dies_on_invalidate_thread(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A new turn on the thread still kills a retry-pending proposal.

        Retention across `BookingUnavailableError` is bounded by the
        guest's next utterance, exactly like any other pending proposal:
        `manager.ainvoke*` calls `invalidate_thread` at the start of every
        turn.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(write_ops, "commit_booking", side_effect=_UNAVAILABLE)
        mock_op(queries, "find_booking_for_rooms", return_value=None)

        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(_confirm(store, proposal))

        store.invalidate_thread(_THREAD_ID)

        assert store.get_pending_for_thread(_THREAD_ID) is None
        with pytest.raises(ProposalNotFoundError):
            asyncio.run(_confirm(store, proposal))

    def test_retained_pending_proposal_still_expires_on_ttl(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """A retry-pending proposal is not exempt from the TTL purge.

        Only a *confirmed* proposal (present in `_results`) is exempt from
        `_purge_expired`. A proposal left pending after
        `BookingUnavailableError` was never confirmed, so it still expires.
        """
        store = _make_store(ttl_s=0.05)
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(write_ops, "commit_booking", side_effect=_UNAVAILABLE)
        mock_op(queries, "find_booking_for_rooms", return_value=None)

        with pytest.raises(write_ops.BookingUnavailableError):
            asyncio.run(_confirm(store, proposal))

        time.sleep(0.1)

        assert store.get_pending_for_thread(_THREAD_ID) is None

    def test_confirm_unknown_proposal_raises_not_found(self) -> None:
        """Confirming an unrecognized proposal id raises `ProposalNotFoundError`."""
        store = _make_store()
        with pytest.raises(ProposalNotFoundError):
            asyncio.run(
                store.confirm(
                    proposal_id="does-not-exist",
                    customer_id=_CUSTOMER_ID,
                    write_pool=_UNUSED_WRITE_POOL,
                ),
            )

    def test_confirm_wrong_customer_raises_ownership_error(self) -> None:
        """Confirming another guest's pending proposal raises an ownership error."""
        store = _make_store()
        proposal = _create_book_proposal(store, customer_id=_CUSTOMER_ID)
        with pytest.raises(ProposalOwnershipError):
            asyncio.run(_confirm(store, proposal, customer_id=_OTHER_CUSTOMER_ID))

    def test_confirm_wrong_customer_on_already_confirmed_proposal_raises(
        self, mock_op: Callable[..., AsyncMock],
    ) -> None:
        """Ownership is re-checked on the cached-result replay path too."""
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(write_ops, "commit_booking", return_value=_commit_result())

        asyncio.run(_confirm(store, proposal))

        with pytest.raises(ProposalOwnershipError):
            asyncio.run(_confirm(store, proposal, customer_id=_OTHER_CUSTOMER_ID))

    def test_pricing_mismatch_retires_proposal_and_logs_an_error(
        self,
        mock_op: Callable[..., AsyncMock],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A write refused for a pricing mismatch retires the proposal loudly.

        The write raises `PricingMismatchError` before it commits, so nothing
        was charged. Prices are fixed, so only a bug can cause it: the
        proposal is retired like any other refusal, but the line is an error
        rather than the info line an ordinary refusal gets.
        """
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(
            write_ops,
            "commit_booking",
            side_effect=write_ops.PricingMismatchError(
                expected_total=Decimal("100.00"), computed_total=Decimal("999.00"),
            ),
        )

        with (
            caplog.at_level(logging.INFO, logger=_PROPOSALS_LOGGER),
            pytest.raises(write_ops.PricingMismatchError),
        ):
            asyncio.run(_confirm(store, proposal))

        assert store.get_pending_for_thread(_THREAD_ID) is None
        records = [r for r in caplog.records if "pricing mismatch" in r.getMessage()]
        assert len(records) == 1
        assert records[0].levelno == logging.ERROR
        assert "computed_total=999.00" in records[0].getMessage()


class TestAuditLogging:
    """Each proposal lifecycle event logs one self-contained line."""

    def test_create_logs_the_proposal(self, caplog: pytest.LogCaptureFixture) -> None:
        """A created proposal is logged with its id, action, thread, and guest."""
        store = _make_store()
        with caplog.at_level(logging.INFO, logger=_PROPOSALS_LOGGER):
            proposal = _create_book_proposal(store)
        message = _only_message(caplog, "Proposal created")
        assert f"proposal_id={proposal.proposal_id}" in message
        assert f"thread_id={_THREAD_ID}" in message
        assert f"customer_id={_CUSTOMER_ID}" in message

    def test_confirm_logs_the_booking_it_wrote(
        self,
        mock_op: Callable[..., AsyncMock],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A confirmed proposal's line names the booking the write produced."""
        store = _make_store()
        proposal = _create_book_proposal(store, total="100.00")
        mock_op(write_ops, "commit_booking", return_value=_commit_result(booking_id=42))

        with caplog.at_level(logging.INFO, logger=_PROPOSALS_LOGGER):
            asyncio.run(_confirm(store, proposal))

        message = _only_message(caplog, "Proposal confirmed")
        assert f"proposal_id={proposal.proposal_id}" in message
        assert "booking_id=42" in message
        assert "duration_ms=" in message
        (record,) = [
            r for r in caplog.records if r.getMessage().startswith("Proposal confirmed")
        ]
        # Attributes, so a shipped line can be grouped and aggregated.
        assert record.__dict__["action"] == "book"
        assert isinstance(record.__dict__["duration_ms"], int)

    def test_wrong_guest_is_logged_as_a_warning(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Another guest's attempt on a proposal is a warning naming both guests."""
        store = _make_store()
        proposal = _create_book_proposal(store, customer_id=_CUSTOMER_ID)
        with (
            caplog.at_level(logging.INFO, logger=_PROPOSALS_LOGGER),
            pytest.raises(ProposalOwnershipError),
        ):
            store.dismiss(
                proposal_id=proposal.proposal_id, customer_id=_OTHER_CUSTOMER_ID,
            )
        records = [r for r in caplog.records if "different guest" in r.getMessage()]
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING
        assert f"customer_id={_OTHER_CUSTOMER_ID} attempted" in records[0].getMessage()


def _only_message(caplog: pytest.LogCaptureFixture, prefix: str) -> str:
    """Return the one captured message starting with `prefix`.

    Args:
        caplog: Pytest log capture fixture.
        prefix: Start of the message to find.

    Returns:
        str: The formatted message.

    """
    messages = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)
    ]
    assert len(messages) == 1
    return messages[0]
