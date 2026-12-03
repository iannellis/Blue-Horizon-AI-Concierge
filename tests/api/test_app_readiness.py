"""Unit tests for the not-ready gates in `blue_horizon.api.app`.

Unlike `tests/api/test_app.py` (`db_integration`-marked, drives the real
stack), the gates covered here are pure: `chat()`, `list_customers()`, and
`list_bookings()` each check readiness before doing any I/O, so a mocked
`orchestrator` is sufficient and no real Postgres/OpenAI is needed.
The same mocked orchestrator also covers how `/v1/chat` reports a turn the
orchestrator says failed or refused as busy, and that a replayed confirm
writes no second receipt.
"""
# ruff: noqa: S101

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

import blue_horizon.api.app as app_module
from blue_horizon.agents.orchestration import Readiness, ThreadBusyError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

_HTTP_OK = 200
_HTTP_CONFLICT = 409
_HTTP_UNPROCESSABLE = 422
_HTTP_BAD_GATEWAY = 502
_HTTP_SERVICE_UNAVAILABLE = 503
_HTTP_GATEWAY_TIMEOUT = 504


@pytest.fixture
def mock_orchestrator(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the module-level `orchestrator` singleton with a mock.

    `app_module`'s route handlers close over the module-global `orchestrator`
    name, so patching that attribute is enough for every handler to see the
    mock without touching how the app is constructed.

    Args:
        monkeypatch: Pytest fixture for reversible attribute patches.

    Returns:
        The `MagicMock` now installed as `blue_horizon.api.app.orchestrator`,
        with `start`/`stop` stubbed so the real `lifespan` can run harmlessly.

    """
    mock = MagicMock()
    mock.start = AsyncMock()
    mock.stop = AsyncMock()
    monkeypatch.setattr(app_module, "orchestrator", mock)
    return mock


@pytest.fixture
def client(mock_orchestrator: MagicMock) -> Iterator[TestClient]:  # noqa: ARG001
    """Build a `TestClient` around the app with its orchestrator mocked.

    Args:
        mock_orchestrator: Only depended on for fixture ordering -- the
            patch must be installed before `lifespan` runs `start()`.

    Yields:
        TestClient: Ready to issue requests against the mocked app.

    """
    with TestClient(app_module.app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# /v1/chat readiness gate
# ---------------------------------------------------------------------------


class TestChatNotReady:
    """`/v1/chat` returns 503 on both content-negotiated branches when not ready."""

    def test_json_branch_returns_503_with_retry_after(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The plain-JSON branch is gated before `ainvoke` is ever called."""
        mock_orchestrator.is_ready = False
        mock_orchestrator.readiness = Readiness.STARTING
        mock_orchestrator.get_readiness_message.return_value = "Still starting up."

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        body = response.json()
        assert body["status"] == "starting"
        assert body["message"] == "Still starting up."
        assert body["retry_after_s"] > 0
        mock_orchestrator.ainvoke.assert_not_called()

    def test_sse_branch_returns_503_json_not_a_stream(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The SSE branch gets the same plain 503 body, never a `done` event."""
        mock_orchestrator.is_ready = False
        mock_orchestrator.readiness = Readiness.STARTING
        mock_orchestrator.get_readiness_message.return_value = "Still starting up."

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
            headers={"Accept": "text/event-stream"},
        )

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        assert not response.headers["content-type"].startswith("text/event-stream")
        body = response.json()
        assert body["status"] == "starting"
        assert "done" not in response.text
        mock_orchestrator.ainvoke_stream.assert_not_called()

    def test_failed_readiness_reports_failed_status(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A permanently failed orchestrator is reported as `failed`, not `starting`."""
        mock_orchestrator.is_ready = False
        mock_orchestrator.readiness = Readiness.FAILED
        mock_orchestrator.get_readiness_message.return_value = "Won't recover."

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.json()["status"] == "failed"


# ---------------------------------------------------------------------------
# /v1/customers and /v1/bookings readiness gates
# ---------------------------------------------------------------------------


class TestDataEndpointsNotReady:
    """`/v1/customers`, `/v1/bookings`, and confirm return 503, not a 500."""

    def test_list_customers_returns_503(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A not-yet-initialized write pool is reported as 503."""
        mock_orchestrator.get_readiness_message.return_value = "Still starting up."
        booking_resources = mock_orchestrator.get_booking_resources.return_value
        booking_resources.get_write_pool.side_effect = RuntimeError(
            "BookingSqlResources is not initialized; call await startup_check() first",
        )

        response = client.get("/v1/customers")

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        assert response.json()["detail"] == "Still starting up."

    def test_list_bookings_returns_503(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A not-yet-initialized write pool is reported as 503."""
        mock_orchestrator.get_readiness_message.return_value = "Still starting up."
        booking_resources = mock_orchestrator.get_booking_resources.return_value
        booking_resources.get_write_pool.side_effect = RuntimeError(
            "BookingSqlResources is not initialized; call await startup_check() first",
        )

        response = client.get("/v1/bookings", params={"customer_id": 1})

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        assert response.json()["detail"] == "Still starting up."

    def test_confirm_returns_503(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A confirm during startup, such as from a pre-restart dialog, is a 503."""
        mock_orchestrator.get_readiness_message.return_value = "Still starting up."
        booking_resources = mock_orchestrator.get_booking_resources.return_value
        booking_resources.get_write_pool.side_effect = RuntimeError(
            "BookingSqlResources is not initialized; call await startup_check() first",
        )

        response = client.post(
            "/v1/booking/confirm", json={"proposal_id": "p1", "customer_id": 1},
        )

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        assert response.json()["detail"] == "Still starting up."


class TestDataEndpointsDatabaseUnreachable:
    """`/v1/customers` and `/v1/bookings` return 503 when the database is unreachable.

    The pool exists (startup finished) but a connection cannot be obtained,
    as during a network outage. Previously an uncaught 500.
    """

    _UNREACHABLE = "Could not reach the database to complete this request."

    def test_list_customers_returns_503(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An unreachable database is reported as 503 with `Retry-After`."""
        monkeypatch.setattr(
            app_module.queries,
            "list_customers",
            AsyncMock(side_effect=app_module.write_ops.BookingUnavailableError(
                self._UNREACHABLE,
            )),
        )

        response = client.get("/v1/customers")

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        assert response.json()["detail"] == self._UNREACHABLE

    def test_list_bookings_returns_503(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An unreachable database is reported as 503 with `Retry-After`."""
        monkeypatch.setattr(
            app_module.queries,
            "list_bookings",
            AsyncMock(side_effect=app_module.write_ops.BookingUnavailableError(
                self._UNREACHABLE,
            )),
        )

        response = client.get("/v1/bookings", params={"customer_id": 1})

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        assert response.json()["detail"] == self._UNREACHABLE


# ---------------------------------------------------------------------------
# /v1/chat failed turns
# ---------------------------------------------------------------------------


class TestChatMessageLength:
    """`/v1/chat` rejects a message over `[chat].max_message_chars` unsent."""

    @pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
    def test_oversized_message_returns_422_before_any_model_call(
        self, client: TestClient, mock_orchestrator: MagicMock, accept: str,
    ) -> None:
        """Both branches refuse it before readiness or the orchestrator."""
        mock_orchestrator.is_ready = True
        max_chars = app_module.load_app_config().chat.max_message_chars

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "x" * (max_chars + 1)},
            headers={"Accept": accept},
        )

        assert response.status_code == _HTTP_UNPROCESSABLE
        assert str(max_chars) in response.json()["detail"]
        mock_orchestrator.ainvoke.assert_not_called()
        mock_orchestrator.ainvoke_stream.assert_not_called()

    def test_message_at_the_cap_is_accepted(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The cap is inclusive: a message of exactly that length is sent."""
        mock_orchestrator.is_ready = True
        mock_orchestrator.ainvoke = AsyncMock(
            return_value={"messages": [], "turn_error": "internal"},
        )
        max_chars = app_module.load_app_config().chat.max_message_chars

        client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "x" * max_chars},
        )

        mock_orchestrator.ainvoke.assert_awaited_once()


class TestChatFailedTurn:
    """A turn the orchestrator reports as failed never looks like a reply."""

    def test_json_branch_timeout_returns_504(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A timed-out turn is a 504 carrying the code, not a 200 apology."""
        mock_orchestrator.is_ready = True
        mock_orchestrator.ainvoke = AsyncMock(
            return_value={"messages": [], "turn_error": "timeout"},
        )

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_GATEWAY_TIMEOUT
        body = response.json()
        assert body["code"] == "timeout"
        assert body["message"]
        assert "messages" not in body

    def test_json_branch_internal_returns_502(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """Any other failed turn is a 502 carrying the code."""
        mock_orchestrator.is_ready = True
        mock_orchestrator.ainvoke = AsyncMock(
            return_value={"messages": [], "turn_error": "internal"},
        )

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_BAD_GATEWAY
        assert response.json()["code"] == "internal"

    def test_json_branch_unavailable_returns_503_with_retry_after(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A turn a database outage failed is a 503 the client can wait out."""
        mock_orchestrator.is_ready = True
        mock_orchestrator.ainvoke = AsyncMock(
            return_value={"messages": [], "turn_error": "unavailable"},
        )

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]
        body = response.json()
        assert body["code"] == "unavailable"
        assert body["message"] == (
            app_module.load_app_config().orchestration.messages.database_unavailable
        )
        assert body["retry_after_s"] > 0

    def test_json_branch_quota_returns_503_without_retry_after(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """A spent model budget is a 503 with no promise of when to retry."""
        mock_orchestrator.is_ready = True
        mock_orchestrator.ainvoke = AsyncMock(
            return_value={"messages": [], "turn_error": "quota"},
        )

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert "retry-after" not in response.headers
        body = response.json()
        assert body["code"] == "quota"
        assert body["message"] == (
            app_module.load_app_config().orchestration.messages.quota_exhausted
        )
        assert "retry_after_s" not in body

    def test_sse_branch_forwards_error_event_without_done(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The orchestrator's own error event reaches the client unchanged."""
        mock_orchestrator.is_ready = True
        failure = {"type": "error", "code": "internal", "message": "Could not."}

        async def _stream(**_kwargs: object) -> AsyncGenerator[dict[str, Any]]:
            """Yield the failure event a failed turn produces.

            Args:
                **_kwargs: Ignored `ainvoke_stream` arguments.

            Yields:
                dict[str, Any]: The single error event.

            """
            yield failure

        mock_orchestrator.ainvoke_stream = _stream

        with client.stream(
            "POST",
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
            headers={"Accept": "text/event-stream"},
        ) as response:
            assert response.status_code == _HTTP_OK
            events = [
                json.loads(line.removeprefix("data: "))
                for line in response.iter_lines()
                if line.startswith("data: ")
            ]

        assert events == [failure]


# ---------------------------------------------------------------------------
# /v1/booking/window
# ---------------------------------------------------------------------------


class TestBookingWindow:
    """`/v1/booking/window` reports the bookable dates once they are known."""

    def test_returns_503_before_dates_are_read(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """No metadata yet (the startup window) is reported as 503."""
        mock_orchestrator.get_readiness_message.return_value = "Still starting up."
        mock_orchestrator.get_booking_resources.return_value.rooms_metadata = None

        response = client.get("/v1/booking/window")

        assert response.status_code == _HTTP_SERVICE_UNAVAILABLE
        assert response.headers["retry-after"]

    def test_returns_first_night_and_exclusive_check_out(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The last check-out is the day after the last night."""
        meta = mock_orchestrator.get_booking_resources.return_value.rooms_metadata
        meta.first_night = dt.date(2025, 12, 1)
        meta.last_check_out = dt.date(2026, 4, 1)

        response = client.get("/v1/booking/window")

        assert response.status_code == _HTTP_OK
        assert response.json() == {
            "first_night": "2025-12-01",
            "last_check_out": "2026-04-01",
        }


# ---------------------------------------------------------------------------
# /v1/chat on a thread with a turn in flight
# ---------------------------------------------------------------------------


class TestChatThreadBusy:
    """A turn refused as busy is a 409, or an SSE `thread_busy` error event."""

    def test_json_branch_returns_409(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The plain-JSON branch maps `ThreadBusyError` to 409."""
        mock_orchestrator.is_ready = True
        mock_orchestrator.ainvoke = AsyncMock(side_effect=ThreadBusyError("busy"))

        response = client.post(
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
        )

        assert response.status_code == _HTTP_CONFLICT
        assert response.json()["detail"] == "busy"

    def test_sse_branch_emits_thread_busy_error_event(
        self, client: TestClient, mock_orchestrator: MagicMock,
    ) -> None:
        """The SSE branch streams one `error` event with code `thread_busy`."""
        mock_orchestrator.is_ready = True

        async def _stream(**_kwargs: object) -> AsyncGenerator[dict[str, Any]]:
            """Refuse the turn as the manager does for a busy thread.

            Args:
                **_kwargs: Ignored `ainvoke_stream` arguments.

            Yields:
                dict[str, Any]: Nothing; raises before the first event.

            Raises:
                ThreadBusyError: Always.

            """
            msg = "busy"
            raise ThreadBusyError(msg)
            yield {}  # pragma: no cover

        mock_orchestrator.ainvoke_stream = _stream

        with client.stream(
            "POST",
            "/v1/chat",
            json={"thread_id": "t1", "customer_id": 1, "text": "hi"},
            headers={"Accept": "text/event-stream"},
        ) as response:
            assert response.status_code == _HTTP_OK
            events = [
                json.loads(line.removeprefix("data: "))
                for line in response.iter_lines()
                if line.startswith("data: ")
            ]

        assert len(events) == 1
        assert events[0]["type"] == "error"
        assert events[0]["code"] == "thread_busy"


# ---------------------------------------------------------------------------
# /v1/booking/confirm receipt
# ---------------------------------------------------------------------------


class TestConfirmReceipt:
    """Only a fresh confirm writes its receipt into the thread."""

    @pytest.mark.parametrize("already_confirmed", [False, True])
    def test_receipt_appended_only_when_not_replayed(
        self,
        client: TestClient,
        mock_orchestrator: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        already_confirmed: bool,  # noqa: FBT001
    ) -> None:
        """A replayed confirm returns the receipt but leaves history alone."""
        outcome = MagicMock(already_confirmed=already_confirmed)
        outcome.proposal.thread_id = "t1"
        proposals = mock_orchestrator.get_booking_resources.return_value.proposals
        proposals.confirm = AsyncMock(return_value=outcome)
        mock_orchestrator.append_assistant_message = AsyncMock()
        monkeypatch.setattr(app_module, "receipt_message", lambda _o: "Receipt.")
        monkeypatch.setattr(app_module, "serialize_write_result", lambda _r: {})

        response = client.post(
            "/v1/booking/confirm",
            json={"proposal_id": "p1", "customer_id": 1},
        )

        assert response.status_code == _HTTP_OK
        assert response.json()["already_confirmed"] is already_confirmed
        assert response.json()["message"] == "Receipt."
        append = mock_orchestrator.append_assistant_message
        assert append.await_count == (0 if already_confirmed else 1)
