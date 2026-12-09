"""`TestClient` coverage of the FastAPI app against the real live stack.

Triggers the real `lifespan` startup, so it needs a reachable Postgres and an
`OPENAI_API_KEY`. A few tests drive one real chat turn; the confirm/dismiss
tests create proposals through `ProposalStore` directly to avoid LLM calls.

Marked `db_integration`; see `.github/workflows/ci.yml`.
"""
# ruff: noqa: S101

from __future__ import annotations

import datetime as dt
import json
import os
import time
import uuid
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from psycopg.rows import dict_row

from blue_horizon.agents.booking import queries, serialization, write_ops
from tests.booking.conftest import first_customer_ids, small_pool
from tests.selector_loop import SELECTOR_LOOP, run_on_selector_loop

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastapi.testclient import TestClient

    from blue_horizon.agents.booking.proposals import Proposal

pytestmark = pytest.mark.db_integration


_READY_TIMEOUT_S = 90.0
_READY_POLL_INTERVAL_S = 1.0


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Start the real app once for the module and wait for it to be ready.

    Yields:
        A `TestClient` with the app's `lifespan` startup already complete.

    """
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set; skipping db_integration test.")

    from fastapi.testclient import TestClient as _TestClient  # noqa: PLC0415

    from blue_horizon.api.app import app  # noqa: PLC0415

    # The app's pool runs on the loop of TestClient's portal thread, so that loop
    # must be a selector loop too.
    with _TestClient(
        app, backend_options={"loop_factory": SELECTOR_LOOP},
    ) as test_client:
        deadline = time.monotonic() + _READY_TIMEOUT_S
        last_status_code = None
        while time.monotonic() < deadline:
            response = test_client.get("/v1/health")
            last_status_code = response.status_code
            if response.status_code == 200:  # noqa: PLR2004
                break
            time.sleep(_READY_POLL_INTERVAL_S)
        else:
            pytest.fail(
                f"App did not become ready within {_READY_TIMEOUT_S}s "
                f"(last /v1/health status: {last_status_code}).",
            )
        yield test_client


def _unique_thread_id() -> str:
    """Build a thread id unique to one test, so tests never share history.

    Returns:
        A fresh UUID4 hex string.

    """
    return f"test-app-{uuid.uuid4().hex}"


@pytest.fixture(scope="module")
def customer_id() -> int:
    """Return the lowest seeded customer id.

    Returns:
        A `customer_id`.

    """

    async def _fetch() -> int:
        async with small_pool(os.environ["PGSQL_RW_DB_URL"]) as pool:
            return (await first_customer_ids(pool))[0]

    return run_on_selector_loop(_fetch())


async def _find_available_room_request() -> write_ops.RoomRequest:
    """Find one room and a single currently-bookable night.

    Returns:
        write_ops.RoomRequest: A one-night request that `commit_booking`
        will accept.

    Raises:
        RuntimeError: If no bookable night is found among a bounded search.

    """
    async with (
        small_pool(os.environ["PGSQL_RW_DB_URL"]) as pool,
        pool.connection() as conn,
        conn.cursor(row_factory=dict_row) as cur,
    ):
        await cur.execute(
            "SELECT room_id, room_number FROM rooms ORDER BY room_number LIMIT 30",
        )
        candidates = await cur.fetchall()
        for candidate in candidates:
            await cur.execute(
                """
                SELECT date FROM room_availability
                WHERE room_id = %s AND status = 'Available' AND price IS NOT NULL
                ORDER BY date LIMIT 1
                """,
                (candidate["room_id"],),
            )
            row = await cur.fetchone()
            if row is not None:
                return write_ops.RoomRequest(
                    room_id=candidate["room_id"],
                    room_number=candidate["room_number"],
                    check_in=row["date"],
                    check_out=row["date"] + dt.timedelta(days=1),
                )
    msg = "No available room-night found among the first 30 rooms."
    raise RuntimeError(msg)


def _create_proposal(
    customer_id: int, request: write_ops.RoomRequest | None = None,
) -> Proposal:
    """Create a pending `book` proposal directly in the app's store.

    Args:
        customer_id: Guest the proposal is for.
        request: A real room-night to price into the proposal, or `None` for an
            empty placeholder (enough for ownership and lifecycle tests).

    Returns:
        The stored proposal, on a fresh thread.

    """
    from blue_horizon.api.app import orchestrator  # noqa: PLC0415

    summary: dict[str, Any] = {"rooms": [], "total": "0.00"}
    if request is not None:

        async def _price() -> write_ops.PricedRoomStay:
            async with small_pool(os.environ["PGSQL_RW_DB_URL"]) as pool:
                return (await write_ops.price_rooms(pool, [request]))[0]

        priced = run_on_selector_loop(_price())
        summary = {
            "rooms": [serialization.serialize_priced_stay(priced)],
            "total": serialization.fmt_money(priced.total_amount),
        }
    return orchestrator.get_booking_resources().proposals.create(
        thread_id=_unique_thread_id(),
        customer_id=customer_id,
        action="book",
        summary=summary,
        details=[] if request is None else [request],
    )


class TestCustomers:
    """`GET /v1/customers` -- backs the UI's automated guest assignment."""

    def test_returns_seeded_guests(self, client: TestClient) -> None:
        """The endpoint returns a non-empty list of guest summaries."""
        response = client.get("/v1/customers")
        assert response.status_code == 200  # noqa: PLR2004
        customers = response.json()
        assert len(customers) > 0
        first = customers[0]
        assert {"customer_id", "first_name", "last_name"} <= first.keys()


class TestBookingsScoping:
    """`GET /v1/bookings` -- scoped strictly to the requested guest."""

    def test_only_returns_the_requested_customers_bookings(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """A booking made for one guest never appears under another's id."""

        async def _setup() -> write_ops.CommitResult:
            async with small_pool(os.environ["PGSQL_RW_DB_URL"]) as pool:
                request = await _find_available_room_request()
                priced = await write_ops.price_rooms(pool, [request])
                return await write_ops.commit_booking(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=sum(
                        (stay.total_amount for stay in priced), Decimal("0.00"),
                    ),
                )

        committed = run_on_selector_loop(_setup())
        try:
            owner_response = client.get(
                "/v1/bookings", params={"customer_id": customer_id},
            )
            assert owner_response.status_code == 200  # noqa: PLR2004
            owner_ids = {b["booking_id"] for b in owner_response.json()["bookings"]}
            assert committed.booking_id in owner_ids

            other_customer_id = customer_id + 1
            other_response = client.get(
                "/v1/bookings", params={"customer_id": other_customer_id},
            )
            assert other_response.status_code == 200  # noqa: PLR2004
            other_ids = {b["booking_id"] for b in other_response.json()["bookings"]}
            assert committed.booking_id not in other_ids
        finally:
            run_on_selector_loop(_cancel_booking(customer_id, committed.booking_id))


class TestChatContentNegotiation:
    """`POST /v1/chat` -- one endpoint, negotiated by `Accept`."""

    def test_default_accept_returns_json(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """Without an SSE `Accept` header, the endpoint returns one JSON body."""
        response = client.post(
            "/v1/chat",
            json={
                "thread_id": _unique_thread_id(),
                "customer_id": customer_id,
                "text": "Hello",
            },
        )
        assert response.status_code == 200  # noqa: PLR2004
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        assert "messages" in body
        ai_messages = [m for m in body["messages"] if m["type"] == "ai"]
        assert len(ai_messages) == 1

    def test_sse_accept_streams_events(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """An SSE `Accept` header streams `data:` lines ending in a `done` event."""
        payload = {
            "thread_id": _unique_thread_id(),
            "customer_id": customer_id,
            "text": "Hello",
        }
        events: list[dict[str, Any]] = []
        with client.stream(
            "POST",
            "/v1/chat",
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as response:
            assert response.status_code == 200  # noqa: PLR2004
            assert "text/event-stream" in response.headers["content-type"]
            events.extend(
                json.loads(line.removeprefix("data: "))
                for line in response.iter_lines()
                if line.startswith("data: ")
            )

        assert events
        assert events[-1]["type"] == "done"


class TestThreadCustomerBinding:
    """A `thread_id` is bound to whichever guest first uses it."""

    def test_mismatched_customer_on_bound_thread_is_rejected(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """A second guest reusing another guest's thread id gets 409."""
        thread_id = _unique_thread_id()

        first = client.post(
            "/v1/chat",
            json={
                "thread_id": thread_id,
                "customer_id": customer_id,
                "text": "Hello",
            },
        )
        assert first.status_code == 200  # noqa: PLR2004

        second = client.post(
            "/v1/chat",
            json={
                "thread_id": thread_id,
                "customer_id": customer_id + 1,
                "text": "Hello again",
            },
        )
        assert second.status_code == 409  # noqa: PLR2004


class TestBookingConfirmDismiss:
    """`POST /v1/booking/confirm` and `POST /v1/booking/dismiss`."""

    def test_confirm_unknown_proposal_returns_404(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """Confirming a proposal id that was never created returns 404."""
        response = client.post(
            "/v1/booking/confirm",
            json={"proposal_id": "does-not-exist", "customer_id": customer_id},
        )
        assert response.status_code == 404  # noqa: PLR2004

    def test_confirm_wrong_customer_returns_403(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """Confirming another guest's pending proposal returns 403."""
        proposal = _create_proposal(customer_id)
        response = client.post(
            "/v1/booking/confirm",
            json={"proposal_id": proposal.proposal_id, "customer_id": customer_id + 1},
        )
        assert response.status_code == 403  # noqa: PLR2004

    def test_dismiss_then_confirm_returns_dismissed_then_404(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """A dismissed proposal reports success, then can never be confirmed."""
        proposal = _create_proposal(customer_id)
        body = {"proposal_id": proposal.proposal_id, "customer_id": customer_id}

        dismiss_response = client.post("/v1/booking/dismiss", json=body)
        assert dismiss_response.status_code == 200  # noqa: PLR2004
        assert dismiss_response.json() == {"status": "dismissed"}

        confirm_response = client.post("/v1/booking/confirm", json=body)
        assert confirm_response.status_code == 404  # noqa: PLR2004

    def test_confirm_unavailable_returns_503_with_retry_after(
        self,
        client: TestClient,
        customer_id: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A dead pool at confirm time returns 503 and leaves the proposal pending."""
        from blue_horizon.api.app import orchestrator  # noqa: PLC0415

        proposal = _create_proposal(customer_id)
        body = {"proposal_id": proposal.proposal_id, "customer_id": customer_id}

        async def _dead_pool(
            *_args: object, **_kwargs: object,
        ) -> write_ops.CommitResult:
            """Simulate a connection pool that cannot be reached."""
            msg = "Could not reach the database to complete this request."
            raise write_ops.BookingUnavailableError(msg)

        monkeypatch.setattr(write_ops, "commit_booking", _dead_pool)
        try:
            response = client.post("/v1/booking/confirm", json=body)
        finally:
            monkeypatch.undo()

        assert response.status_code == 503  # noqa: PLR2004
        assert response.headers.get("retry-after")

        resources = orchestrator.get_booking_resources()
        still_pending = resources.proposals.get_pending_for_thread(proposal.thread_id)
        assert still_pending is not None
        assert still_pending.proposal_id == proposal.proposal_id

        dismiss_response = client.post("/v1/booking/dismiss", json=body)
        assert dismiss_response.status_code == 200  # noqa: PLR2004

    def test_confirm_conflict_returns_409_with_refusal_detail(
        self,
        client: TestClient,
        customer_id: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A second confirm for the same nights returns 409 naming the room.

        The detail refuses by room number, never by raw `booking_id`, and the
        refusal is appended to the refused proposal's thread.
        """
        from blue_horizon.agents.orchestration import (  # noqa: PLC0415
            OrchestrationManager,
        )

        append_spy = AsyncMock()
        monkeypatch.setattr(
            OrchestrationManager, "append_assistant_message", append_spy,
        )

        request = run_on_selector_loop(_find_available_room_request())
        first_proposal = _create_proposal(customer_id, request)
        second_proposal = _create_proposal(customer_id, request)

        first_response = client.post(
            "/v1/booking/confirm",
            json={
                "proposal_id": first_proposal.proposal_id,
                "customer_id": customer_id,
            },
        )
        assert first_response.status_code == 200  # noqa: PLR2004
        booking_id = first_response.json()["booking_id"]

        try:
            second_response = client.post(
                "/v1/booking/confirm",
                json={
                    "proposal_id": second_proposal.proposal_id,
                    "customer_id": customer_id,
                },
            )
            assert second_response.status_code == 409  # noqa: PLR2004
            detail = second_response.json()["detail"]
            assert "not available" in detail
            assert str(booking_id) not in detail
            refusal_note = append_spy.await_args_list[-1].kwargs
            assert refusal_note["thread_id"] == second_proposal.thread_id
            assert refusal_note["text"].startswith("Not confirmed:")
        finally:
            run_on_selector_loop(_cancel_booking(customer_id, booking_id))

    def test_confirm_success_commits_and_returns_receipt_fields(
        self, client: TestClient, customer_id: int,
    ) -> None:
        """A confirmed `book` proposal returns a real confirmation number.

        The proposal must carry the room's true price: the commit checks its
        real total against `summary["total"]`.
        """
        request = run_on_selector_loop(_find_available_room_request())
        proposal = _create_proposal(customer_id, request)

        response = client.post(
            "/v1/booking/confirm",
            json={"proposal_id": proposal.proposal_id, "customer_id": customer_id},
        )
        assert response.status_code == 200  # noqa: PLR2004
        body = response.json()
        try:
            assert body["status"] == "confirmed"
            assert body["already_confirmed"] is False
            assert body["confirmation_number"] == f"BH{body['booking_id']:06d}"
            assert body["total_amount"] == proposal.summary["total"]
        finally:
            run_on_selector_loop(_cancel_booking(customer_id, body["booking_id"]))


async def _cancel_booking(customer_id: int, booking_id: int) -> None:
    """Cancel a booking through the same real write path, for test cleanup.

    Args:
        customer_id: Owner of the booking.
        booking_id: Booking to cancel.

    """
    async with small_pool(os.environ["PGSQL_RW_DB_URL"]) as pool:
        bookings = await queries.list_bookings(pool, customer_id=customer_id)
        held = next(b for b in bookings if b.booking_id == booking_id)
        await write_ops.cancel_booking(
            pool,
            customer_id=customer_id,
            booking_id=booking_id,
            expected_total=held.total_amount,
        )
