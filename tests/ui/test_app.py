"""Tests for the Streamlit UI helper functions.

Covers the pure/semi-pure functions in ui/app.py that do not require a live
Streamlit runtime: health polling, the unified chat stream (including
its `proposal` and `error` events), SSE line parsing, HTTP error translation,
the proposal-summary renderers that back the confirmation dialog, and
`_fetch_bookings`'s None/empty-list distinction, and Axiom log shipping, with
the OTLP exporter replaced by the SDK's in-memory one so nothing is sent.

The confirmation dialog's Confirm button runs under Streamlit's `AppTest`,
and `_render_guest_assignment`'s conversation reset on losing a guest runs
against a stand-in session state. Not covered here: the other
session-state-driven widgets (`_render_reservations`, `_render_chat`).
The guest claim registry `_render_guest_assignment` calls into
(`_try_claim_guest`, `_preferred_guest`, `_touch_claim`, `_release_claim`)
is process state guarded by a lock, with no widget dependency, so it is covered here
directly, as is the hourly turn limit registry (`_reserve_turn`,
`_turn_limit_reset_at`) built the same way. Both are also checked across
two executions of the script, since Streamlit runs it in a fresh module on
every rerun and state in a plain global would not survive.

The entire module is skipped if streamlit is not installed in the current
environment (it lives in the optional ``ui`` dependency group).
"""

# ruff: noqa: S101

import logging
import sys
import types
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter

from blue_horizon.config import AxiomLoggingConfig

if TYPE_CHECKING:
    from opentelemetry.sdk._logs import LoggerProvider
    from streamlit.testing.v1 import AppTest

streamlit = pytest.importorskip("streamlit", reason="streamlit not installed")

from ui.app import (  # noqa: E402
    _AMBIGUOUS_REFUSAL_MSG,
    _GUEST_CLAIM_TTL_S,
    ChatTurnResult,
    _app_config,
    _axiom_exporter,
    _chat_limits,
    _check_health,
    _configure_logging,
    _confirm_proposal,
    _fetch_bookings,
    _guest_claim_registry,
    _guest_list_failure_message,
    _GuestClaim,
    _handle_stream_event,
    _http_error_message,
    _init_session_state,
    _log_api_failure,
    _not_from_export_thread,
    _parse_sse_line,
    _persist_session_id,
    _preferred_guest,
    _release_claim,
    _render_book_summary,
    _render_cancel_summary,
    _render_guest_assignment,
    _render_modify_summary,
    _reserve_turn,
    _shipping_handler,
    _stream_message,
    _touch_claim,
    _try_claim_guest,
    _turn_limit_reset_at,
    _turn_registry,
    _visitor_key,
)

# ---------------------------------------------------------------------------
# _check_health
# ---------------------------------------------------------------------------


class TestCheckHealth:
    """_check_health polls /v1/health and returns True only on HTTP 200."""

    def test_returns_true_on_200(self) -> None:
        """HTTP 200 response → True."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        with patch("ui.app.httpx2.get", return_value=mock_response):
            assert _check_health() is True

    def test_returns_false_on_503(self) -> None:
        """HTTP 503 response → False (agent still starting up)."""
        mock_response = MagicMock()
        mock_response.status_code = 503
        with patch("ui.app.httpx2.get", return_value=mock_response):
            assert _check_health() is False

    def test_returns_false_on_500(self) -> None:
        """Any non-200 status code → False."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        with patch("ui.app.httpx2.get", return_value=mock_response):
            assert _check_health() is False

    def test_returns_false_on_connection_error(self) -> None:
        """Network errors (ConnectError) → False."""
        with patch(
            "ui.app.httpx2.get",
            side_effect=httpx2.ConnectError("refused"),
        ):
            assert _check_health() is False

    def test_returns_false_on_timeout(self) -> None:
        """Request timeout → False."""
        with patch(
            "ui.app.httpx2.get",
            side_effect=httpx2.TimeoutException("timeout"),
        ):
            assert _check_health() is False


# ---------------------------------------------------------------------------
# _guest_list_failure_message
# ---------------------------------------------------------------------------


class TestGuestListFailureMessage:
    """An unloadable guest list is blamed on startup or on the database."""

    def test_api_starting_says_the_page_refreshes_itself(self) -> None:
        """While the API is down, the recovery poll will rerun the page."""
        message = _guest_list_failure_message(api_online=False)
        assert "starting up" in message
        assert "refresh on its own" in message

    def test_api_ready_blames_the_database_and_asks_for_a_reload(self) -> None:
        """A ready API with no guests means Postgres is unreachable."""
        message = _guest_list_failure_message(api_online=True)
        assert "database" in message
        assert "reload" in message
        assert "starting up" not in message


# ---------------------------------------------------------------------------
# API failure logging
# ---------------------------------------------------------------------------


class TestApiFailureLogging:
    """An unreachable API logs one line; an unexpected error keeps its traceback."""

    def test_connect_error_logs_one_line(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A refused connection logs a warning naming the error, with no traceback."""
        with (
            patch("ui.app.httpx2.get", side_effect=httpx2.ConnectError("refused")),
            caplog.at_level(logging.WARNING, logger="ui.app"),
        ):
            assert _fetch_bookings(13) is None
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.exc_info is None
        assert "customer_id=13" in record.getMessage()
        assert "refused" in record.getMessage()

    def test_malformed_body_keeps_traceback(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A response that is not the expected JSON is a defect, logged in full."""
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.side_effect = ValueError("not JSON")
        with (
            patch("ui.app.httpx2.get", return_value=mock_response),
            caplog.at_level(logging.WARNING, logger="ui.app"),
        ):
            assert _fetch_bookings(13) is None
        assert len(caplog.records) == 1
        assert caplog.records[0].exc_info is not None

    def test_context_is_named_and_attached(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The thread and guest appear in the text and as the API's field names."""
        with caplog.at_level(logging.WARNING, logger="ui.app"):
            _log_api_failure(
                httpx2.ReadTimeout("slow"),
                "Chat request timed out",
                thread_id="t-1",
                customer_id=13,
            )
        (record,) = caplog.records
        assert record.getMessage() == (
            "Chat request timed out thread_id=t-1 customer_id=13: ReadTimeout('slow')"
        )
        assert record.__dict__["thread_id"] == "t-1"
        assert record.__dict__["customer_id"] == 13  # noqa: PLR2004

    def test_unknown_context_is_left_off(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A call made for no guest carries neither field."""
        with caplog.at_level(logging.WARNING, logger="ui.app"):
            _log_api_failure(
                httpx2.ConnectError("refused"), "Could not fetch the guest list",
            )
        (record,) = caplog.records
        assert record.getMessage() == (
            "Could not fetch the guest list: ConnectError('refused')"
        )
        assert "thread_id" not in record.__dict__
        assert "customer_id" not in record.__dict__


# ---------------------------------------------------------------------------
# _fetch_bookings
# ---------------------------------------------------------------------------


class TestFetchBookings:
    """_fetch_bookings distinguishes "could not load" from "genuinely none".

    `None` and `[]` are deliberately different return values -- collapsing
    them would render a backend outage in `_render_reservations` as "No
    reservations yet.", indistinguishable from a guest with no bookings.
    """

    def test_returns_list_on_success(self) -> None:
        """A successful response returns its bookings list, even if empty."""
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"bookings": [{"booking_id": 1}]}
        with patch("ui.app.httpx2.get", return_value=mock_response):
            assert _fetch_bookings(7) == [{"booking_id": 1}]

    def test_returns_empty_list_when_guest_has_no_bookings(self) -> None:
        """A successful response with no bookings returns `[]`, not `None`."""
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"bookings": []}
        with patch("ui.app.httpx2.get", return_value=mock_response):
            assert _fetch_bookings(7) == []

    def test_returns_none_on_connection_error(self) -> None:
        """A network failure returns `None`, distinct from an empty list."""
        with patch(
            "ui.app.httpx2.get", side_effect=httpx2.ConnectError("refused"),
        ):
            assert _fetch_bookings(7) is None

    def test_returns_none_on_http_error(self) -> None:
        """A non-2xx response returns `None`, distinct from an empty list."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx2.HTTPStatusError(
            "error", request=MagicMock(), response=mock_response,
        )
        with patch("ui.app.httpx2.get", return_value=mock_response):
            assert _fetch_bookings(7) is None


# ---------------------------------------------------------------------------
# _parse_sse_line
# ---------------------------------------------------------------------------


class TestParseSseLine:
    """_parse_sse_line decodes 'data: ' lines and ignores everything else."""

    def test_decodes_data_line(self) -> None:
        """A well-formed data line decodes to its JSON payload."""
        assert _parse_sse_line('data: {"type": "done", "response": "ok"}') == {
            "type": "done",
            "response": "ok",
        }

    def test_non_data_line_returns_none(self) -> None:
        """A keepalive comment line (no 'data: ' prefix) returns None."""
        assert _parse_sse_line(": keepalive") is None

    def test_blank_line_returns_none(self) -> None:
        """A blank line returns None."""
        assert _parse_sse_line("") is None

    def test_malformed_json_returns_none(self) -> None:
        """A 'data: ' line with invalid JSON returns None rather than raising."""
        assert _parse_sse_line("data: not-json") is None


# ---------------------------------------------------------------------------
# _handle_stream_event
# ---------------------------------------------------------------------------


class TestHandleStreamEvent:
    """_handle_stream_event applies one SSE event to the status widget."""

    def test_stage_event_updates_status_and_continues(self) -> None:
        """A stage event updates the label and returns no result yet."""
        status = MagicMock()
        pending, result = _handle_stream_event(
            {"type": "stage", "label": "Routing…"}, status, None,
        )
        status.update.assert_called_with(label="Routing…", state="running")
        assert pending is None
        assert result is None

    def test_proposal_event_is_carried_forward(self) -> None:
        """A proposal event is captured but does not end the turn."""
        status = MagicMock()
        pending, result = _handle_stream_event(
            {
                "type": "proposal",
                "proposal_id": "p1",
                "action": "book",
                "summary": {"total": "100.00"},
            },
            status,
            None,
        )
        assert pending == {
            "proposal_id": "p1",
            "action": "book",
            "summary": {"total": "100.00"},
        }
        assert result is None

    def test_malformed_proposal_event_is_ignored(self) -> None:
        """A proposal event missing a required key is dropped, not indexed raw.

        A raw `event["proposal_id"]` index would raise `KeyError`, which the
        generic exception handler in `_stream_message` would otherwise report
        as an unhelpful "Could not reach the API".
        """
        status = MagicMock()
        pending, result = _handle_stream_event(
            {"type": "proposal", "action": "book", "summary": {}},
            status,
            None,
        )
        assert pending is None
        assert result is None

    def test_done_event_returns_response_and_pending_proposal(self) -> None:
        """A done event ends the turn, returning the response and any proposal."""
        status = MagicMock()
        proposal = {"proposal_id": "p1", "action": "book", "summary": {}}
        pending, result = _handle_stream_event(
            {"type": "done", "response": "All set."}, status, proposal,
        )
        status.update.assert_called_with(label="Done", state="complete")
        assert pending == proposal
        assert result == ChatTurnResult(ok=True, text="All set.", proposal=proposal)

    def test_done_event_without_proposal(self) -> None:
        """A done event with no prior proposal returns None as the proposal half."""
        status = MagicMock()
        _pending, result = _handle_stream_event(
            {"type": "done", "response": "Hi!"}, status, None,
        )
        assert result == ChatTurnResult(ok=True, text="Hi!", proposal=None)

    def test_error_event_ends_the_turn(self) -> None:
        """An error event marks the status widget as errored and ends the turn."""
        status = MagicMock()
        pending, result = _handle_stream_event(
            {"type": "error", "message": "Something broke."}, status, None,
        )
        status.update.assert_called_with(label="Error", state="error")
        assert pending is None
        assert result == ChatTurnResult(
            ok=False, text="Something broke.", proposal=None,
        )

    @pytest.mark.parametrize("code", ["quota", "thread_mismatch", "thread_busy"])
    def test_unfixable_error_event_is_not_resendable(self, code: str) -> None:
        """An error a resend cannot fix ends the turn without offering Send again.

        Args:
            code: The `error` event's code.

        """
        status = MagicMock()
        _pending, result = _handle_stream_event(
            {"type": "error", "message": "Usage limit.", "code": code},
            status,
            None,
        )
        assert result == ChatTurnResult(
            ok=False, text="Usage limit.", proposal=None, resendable=False,
        )


# ---------------------------------------------------------------------------
# _http_error_message
# ---------------------------------------------------------------------------


class TestHttpErrorMessage:
    """_http_error_message translates HTTP errors into guest-facing copy."""

    def test_503_returns_starting_up_message(self) -> None:
        """HTTP 503 maps to the 'still starting up' message."""
        response = MagicMock()
        response.status_code = 503
        exc = httpx2.HTTPStatusError(
            "unavailable", request=MagicMock(), response=response,
        )
        assert "starting up" in _http_error_message(exc).lower()

    def test_other_status_includes_code(self) -> None:
        """Any other status code is echoed back in the message."""
        response = MagicMock()
        response.status_code = 500
        exc = httpx2.HTTPStatusError("error", request=MagicMock(), response=response)
        assert "500" in _http_error_message(exc)


# ---------------------------------------------------------------------------
# _stream_message
# ---------------------------------------------------------------------------


class TestStreamMessage:
    """_stream_message connects to the unified /v1/chat endpoint via SSE."""

    def _make_stream_ctx(
        self,
        lines: list[str],
        *,
        raise_for_status: Exception | None = None,
    ) -> MagicMock:
        """Build a mock for ``httpx2.stream`` used as a context manager.

        Args:
            lines: Lines returned by ``response.iter_lines()``.
            raise_for_status: If set, raised when ``raise_for_status()`` is called.

        Returns:
            MagicMock suitable for use as the return value of ``httpx2.stream``.

        """
        mock_response = MagicMock()
        if raise_for_status is not None:
            mock_response.raise_for_status.side_effect = raise_for_status
        else:
            mock_response.raise_for_status.return_value = None
        mock_response.iter_lines.return_value = iter(lines)
        ctx = MagicMock()
        ctx.__enter__.return_value = mock_response
        ctx.__exit__.return_value = False
        return ctx

    def test_returns_response_on_done_event(self) -> None:
        """The done event's response field is returned as the reply."""
        ctx = self._make_stream_ctx([
            'data: {"type": "stage", "label": "Routing…"}',
            'data: {"type": "done", "response": "Hello!"}',
        ])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result == ChatTurnResult(ok=True, text="Hello!", proposal=None)

    def test_proposal_event_is_returned_alongside_response(self) -> None:
        """A proposal captured mid-stream is returned with the done response."""
        ctx = self._make_stream_ctx([
            (
                'data: {"type": "proposal", "proposal_id": "p1", '
                '"action": "book", "summary": {"total": "100.00"}}'
            ),
            'data: {"type": "done", "response": "Review below."}',
        ])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "book it")
        assert result == ChatTurnResult(
            ok=True,
            text="Review below.",
            proposal={
                "proposal_id": "p1", "action": "book", "summary": {"total": "100.00"},
            },
        )

    def test_error_event_returns_message_with_no_proposal(self) -> None:
        """An error event returns its message and drops any pending proposal."""
        ctx = self._make_stream_ctx([
            'data: {"type": "error", "message": "Something went wrong."}',
        ])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result == ChatTurnResult(
            ok=False, text="Something went wrong.", proposal=None,
        )
        assert result.ok is False

    def test_request_body_includes_customer_id(self) -> None:
        """The POST body carries thread_id, customer_id, and text."""
        ctx = self._make_stream_ctx(['data: {"type": "done", "response": "ok"}'])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx) as mock_stream,
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            _stream_message("thread-1", 7, "hi")
        _, kwargs = mock_stream.call_args
        assert kwargs["json"] == {
            "thread_id": "thread-1",
            "customer_id": 7,
            "text": "hi",
        }
        assert kwargs["headers"] == {"Accept": "text/event-stream"}

    def test_stage_events_update_status_label(self) -> None:
        """Each stage event calls status.update() with the stage label."""
        ctx = self._make_stream_ctx([
            'data: {"type": "stage", "label": "Step 1"}',
            'data: {"type": "stage", "label": "Step 2"}',
            'data: {"type": "done", "response": "ok"}',
        ])
        mock_status = MagicMock()
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=mock_status),
        ):
            _stream_message("thread-1", 7, "hi")
        labels = [
            call.kwargs["label"]
            for call in mock_status.update.call_args_list
            if "label" in call.kwargs
        ]
        assert "Step 1" in labels
        assert "Step 2" in labels

    def test_done_event_marks_status_complete(self) -> None:
        """A done event collapses the status widget to the complete state."""
        ctx = self._make_stream_ctx([
            'data: {"type": "done", "response": "ok"}',
        ])
        mock_status = MagicMock()
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=mock_status),
        ):
            _stream_message("thread-1", 7, "hi")
        mock_status.update.assert_called_with(label="Done", state="complete")

    def test_non_data_lines_skipped(self) -> None:
        """Lines without the 'data: ' prefix are ignored."""
        ctx = self._make_stream_ctx([
            "comment line",
            "",
            'data: {"type": "done", "response": "ok"}',
        ])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result == ChatTurnResult(ok=True, text="ok", proposal=None)

    def test_malformed_json_lines_skipped(self) -> None:
        """Lines with invalid JSON are skipped without raising."""
        ctx = self._make_stream_ctx([
            "data: not-json",
            'data: {"type": "done", "response": "ok"}',
        ])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result == ChatTurnResult(ok=True, text="ok", proposal=None)

    def test_stream_ending_without_done_is_a_resendable_failure(self) -> None:
        """A stream that ends before `done` or `error` is a failed turn, not a reply."""
        ctx = self._make_stream_ctx([
            'data: {"type": "stage", "label": "Step"}',
        ])
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result.ok is False
        assert result.resendable is True
        assert result.proposal is None

    def test_503_returns_starting_up_message(self) -> None:
        """HTTP 503 returns the 'still starting up' message, and is not ok.

        Not `ok` is what tells `_submit_chat_message` to keep the guest's own
        message standing alone in history rather than appending a fabricated
        assistant reply -- see `_render_pending_resend`.
        """
        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_response.json.side_effect = ValueError("not JSON")
        exc = httpx2.HTTPStatusError(
            "Service Unavailable",
            request=MagicMock(),
            response=mock_response,
        )
        ctx = self._make_stream_ctx([], raise_for_status=exc)
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result.ok is False
        assert "starting up" in result.text.lower()
        assert result.proposal is None

    def test_other_http_error_returns_server_error_message(self) -> None:
        """Non-503 HTTP errors return a generic message containing the status code."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        exc = httpx2.HTTPStatusError(
            "Internal Server Error",
            request=MagicMock(),
            response=mock_response,
        )
        ctx = self._make_stream_ctx([], raise_for_status=exc)
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result.ok is False
        assert "500" in result.text

    def test_timeout_returns_timeout_message(self) -> None:
        """A TimeoutException returns the timeout copy, with no retry instruction.

        The copy renders above the "Send again" button, which is the retry
        affordance, so the text itself must not tell the guest to try again.
        """
        ctx = MagicMock()
        ctx.__enter__.side_effect = httpx2.TimeoutException("timed out")
        ctx.__exit__.return_value = False
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result.ok is False
        assert "too long" in result.text.lower()
        assert "try again" not in result.text.lower()

    def test_connection_error_returns_api_unreachable_message(self) -> None:
        """Network errors return fixed copy, never the raw exception text."""
        ctx = MagicMock()
        ctx.__enter__.side_effect = httpx2.ConnectError("some raw socket detail")
        ctx.__exit__.return_value = False
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=MagicMock()),
        ):
            result = _stream_message("thread-1", 7, "hi")
        assert result.ok is False
        assert "reach" in result.text.lower()
        assert "some raw socket detail" not in result.text

    def test_error_branch_marks_status_error(self) -> None:
        """All error paths set the status widget to the error state."""
        ctx = MagicMock()
        ctx.__enter__.side_effect = httpx2.ConnectError("refused")
        ctx.__exit__.return_value = False
        mock_status = MagicMock()
        with (
            patch("ui.app.httpx2.stream", return_value=ctx),
            patch("ui.app.st.status", return_value=mock_status),
        ):
            _stream_message("thread-1", 7, "hi")
        assert any(
            c.kwargs.get("state") == "error"
            for c in mock_status.update.call_args_list
        )


# ---------------------------------------------------------------------------
# _confirm_proposal
# ---------------------------------------------------------------------------


def _mock_response(
    status_code: int, body: dict[str, object] | None = None,
) -> MagicMock:
    """Build a mock `httpx2.Response` for `_confirm_proposal` tests.

    Args:
        status_code: HTTP status code the mock should report.
        body: JSON body the mock's `.json()` should return. `None` produces
            a response whose `.json()` raises, matching a body that is not
            JSON at all.

    Returns:
        A `MagicMock` standing in for an `httpx2.Response`.

    """
    response = MagicMock()
    response.status_code = status_code
    if body is None:
        response.json.side_effect = ValueError("not JSON")
    else:
        response.json.return_value = body
    return response


class TestConfirmProposal:
    """`_confirm_proposal` maps each HTTP outcome to a `ConfirmOutcome`.

    Per the plan's Phase 1 table: `confirmed`/`refused`/`expired`/
    `wrong_guest` are terminal (`keep_pending=False`); `unavailable` and
    `unreachable` are not (`keep_pending=True`), since in both cases the
    write was never evaluated and a retry is safe.
    """

    def test_200_is_confirmed_and_not_kept_pending(self) -> None:
        """A 200 response reports `confirmed` with the server's own message."""
        response = _mock_response(200, {"status": "confirmed", "message": "Booked!"})
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "confirmed"
        assert outcome.message == "Booked!"
        assert outcome.keep_pending is False

    def test_409_is_refused_and_not_kept_pending(self) -> None:
        """A 409 response reports `refused` with the write's own refusal detail."""
        response = _mock_response(
            409, {"detail": "Room 204 is not available for every night requested."},
        )
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "refused"
        assert outcome.message == "Room 204 is not available for every night requested."
        assert outcome.keep_pending is False

    def test_404_is_expired_and_not_kept_pending(self) -> None:
        """A 404 response reports `expired`."""
        response = _mock_response(404, {"detail": "That request has expired."})
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "expired"
        assert outcome.keep_pending is False

    def test_403_is_wrong_guest_and_not_kept_pending(self) -> None:
        """A 403 response reports `wrong_guest`."""
        response = _mock_response(403, {"detail": "Not your request."})
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "wrong_guest"
        assert outcome.keep_pending is False

    def test_503_is_unavailable_and_kept_pending(self) -> None:
        """A 503 response reports `unavailable` and keeps the dialog open."""
        response = _mock_response(
            503, {"detail": "Could not reach the database to complete this request."},
        )
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "unavailable"
        assert outcome.keep_pending is True

    def test_503_with_no_detail_falls_back_to_fixed_copy(self) -> None:
        """A 503 with a non-JSON body still yields safe, non-raw copy."""
        response = _mock_response(503, body=None)
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "unavailable"
        assert outcome.keep_pending is True
        assert "still pending" in outcome.message

    def test_network_failure_is_unreachable_and_kept_pending(self) -> None:
        """A connection error reports `unreachable` and keeps the dialog open.

        No raw exception text leaks into the message -- see the fixed copy
        used here, unlike the pre-fix `f"Could not reach the API: {exc}"`.
        """
        with patch(
            "ui.app.httpx2.post", side_effect=httpx2.ConnectError("refused"),
        ):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "unreachable"
        assert outcome.keep_pending is True
        assert "refused" not in outcome.message

    def test_unexpected_status_code_falls_back_to_unreachable(self) -> None:
        """An unmapped status code is treated as unknown, not as a refusal.

        The safest default when the outcome is genuinely unknown is that a
        retry is still safe, never that the write already happened.
        """
        response = _mock_response(500, {"detail": "Internal Server Error"})
        with patch("ui.app.httpx2.post", return_value=response):
            outcome = _confirm_proposal("prop-1", 7)
        assert outcome.status == "unreachable"
        assert outcome.keep_pending is True


# ---------------------------------------------------------------------------
# Proposal-dialog summary renderers
# ---------------------------------------------------------------------------


class TestSummaryRenderers:
    """The summary renderers draw strictly from `proposal["summary"]`.

    This is the load-bearing detail behind the confirmation dialog: the
    numbers shown must be the ones the application priced, never LLM text.
    """

    def test_book_summary_renders_each_room_and_total(self) -> None:
        """Book summary lists every room-stay and the headline total."""
        summary = {
            "rooms": [
                {
                    "room_number": 204,
                    "check_in": "2025-03-03",
                    "check_out": "2025-03-05",
                    "nights": 2,
                    "amount": "300.00",
                },
            ],
            "total": "300.00",
        }
        with patch("ui.app.st") as mock_st:
            _render_book_summary(summary)
        mock_st.write.assert_called_once()
        written = mock_st.write.call_args[0][0]
        assert "204" in written
        assert "300.00" in written
        mock_st.markdown.assert_called_once()
        assert "300.00" in mock_st.markdown.call_args[0][0]

    def test_cancel_summary_renders_refund_per_room(self) -> None:
        """Cancel summary lists each room's refund and the total refund."""
        summary = {
            "rooms": [{"room_number": 204, "amount": "150.00"}],
            "total": "150.00",
        }
        with patch("ui.app.st") as mock_st:
            _render_cancel_summary(summary)
        written = mock_st.write.call_args[0][0]
        assert "204" in written
        assert "150.00" in written
        assert "refund" in mock_st.markdown.call_args[0][0].lower()

    def test_modify_summary_renders_before_and_after(self) -> None:
        """Modify summary shows each room-stay's before/after side by side."""
        summary = {
            "changes": [
                {
                    "before": {
                        "room_number": 101,
                        "check_in": "2025-03-01",
                        "check_out": "2025-03-03",
                    },
                    "after": {
                        "room_number": 202,
                        "check_in": "2025-03-05",
                        "check_out": "2025-03-07",
                    },
                },
            ],
            "total": "400.00",
        }
        with patch("ui.app.st") as mock_st:
            _render_modify_summary(summary)
        written = mock_st.write.call_args[0][0]
        assert "101" in written
        assert "202" in written
        assert "400.00" in mock_st.markdown.call_args[0][0]


# ---------------------------------------------------------------------------
# Guest claim registry
# ---------------------------------------------------------------------------


class TestGuestClaimRegistry:
    """_try_claim_guest / _touch_claim / _release_claim keep guests exclusive."""

    def setup_method(self) -> None:
        """Start each test with an empty claim registry."""
        _guest_claim_registry().claims.clear()

    def teardown_method(self) -> None:
        """Leave no claims behind for the next test."""
        _guest_claim_registry().claims.clear()

    def test_claims_an_available_guest(self) -> None:
        """An unclaimed candidate is assigned to the requesting visitor."""
        customer_id = _try_claim_guest("session-a", [1, 2, 3])
        assert customer_id in {1, 2, 3}
        assert _guest_claim_registry().claims[customer_id].holder == "session-a"

    def test_returns_the_guest_the_visitor_already_holds(self) -> None:
        """A refresh or second tab gets the visitor's guest, not a new one."""
        first = _try_claim_guest("user:a@example.com", [1, 2, 3])
        again = _try_claim_guest("user:a@example.com", [1, 2, 3])
        assert again == first
        assert len(_guest_claim_registry().claims) == 1

    def test_ignores_a_held_guest_no_longer_seeded(self) -> None:
        """A claim on a guest missing from the list is not handed back."""
        _try_claim_guest("session-a", [9])
        assert _try_claim_guest("session-a", [1]) == 1

    def test_returns_none_when_all_claimed(self) -> None:
        """No candidate is left unclaimed → None, not a collision."""
        _try_claim_guest("session-a", [1])
        assert _try_claim_guest("session-b", [1]) is None

    def test_visitor_without_a_claim_gets_their_preferred_guest(self) -> None:
        """A visitor whose claim was lost, e.g. to a restart, lands on it again."""
        preferred = _preferred_guest("user:a@example.com", [1, 2, 3, 4, 5])
        assert _try_claim_guest("user:a@example.com", [1, 2, 3, 4, 5]) == preferred
        _guest_claim_registry().claims.clear()
        assert _try_claim_guest("user:a@example.com", [1, 2, 3, 4, 5]) == preferred

    def test_preferred_guest_held_by_another_falls_back_to_a_free_one(self) -> None:
        """Someone else holding the preferred guest is not displaced."""
        preferred = _preferred_guest("user:a@example.com", [1, 2, 3])
        _try_claim_guest("session-b", [preferred])
        customer_id = _try_claim_guest("user:a@example.com", [1, 2, 3])
        assert customer_id in {1, 2, 3} - {preferred}
        assert _guest_claim_registry().claims[preferred].holder == "session-b"

    def test_preferred_guest_ignores_the_order_guests_are_listed_in(self) -> None:
        """The API listing guests in a new order does not move the preference."""
        assert _preferred_guest("session-a", [3, 1, 2]) == _preferred_guest(
            "session-a",
            [1, 2, 3],
        )

    def test_expired_claim_is_swept_and_reclaimable(self) -> None:
        """A claim idle past the TTL is dropped and its guest reassignable."""
        _guest_claim_registry().claims[1] = _GuestClaim(
            holder="session-a",
            last_seen=datetime.now(UTC) - timedelta(seconds=_GUEST_CLAIM_TTL_S + 1),
        )
        customer_id = _try_claim_guest("session-b", [1])
        assert customer_id == 1
        assert _guest_claim_registry().claims[1].holder == "session-b"

    def test_touch_refreshes_own_claim(self) -> None:
        """Touching a claim this session holds refreshes it and returns its id."""
        _try_claim_guest("session-a", [1])
        before = _guest_claim_registry().claims[1].last_seen
        result = _touch_claim(1, "session-a")
        assert result == 1
        assert _guest_claim_registry().claims[1].last_seen >= before

    def test_touch_recreates_missing_claim(self) -> None:
        """A claim missing entirely (e.g. released by another tab) is recreated."""
        result = _touch_claim(1, "session-a")
        assert result == 1
        assert _guest_claim_registry().claims[1].holder == "session-a"

    def test_touch_refuses_to_steal_another_visitors_claim(self) -> None:
        """A claim now held by a different visitor is left alone, not stolen.

        If the guest was reassigned while this session was away, touching it
        must not silently take it back.
        """
        _try_claim_guest("session-a", [1])
        result = _touch_claim(1, "session-b")
        assert result is None
        assert _guest_claim_registry().claims[1].holder == "session-a"

    def test_release_drops_the_claim(self) -> None:
        """Releasing a held claim removes it from the registry."""
        _try_claim_guest("session-a", [1])
        _release_claim(1)
        assert 1 not in _guest_claim_registry().claims

    def test_release_none_is_a_no_op(self) -> None:
        """Releasing `None` (no claim ever held) does not raise."""
        _release_claim(None)


# ---------------------------------------------------------------------------
# Turn limit registry
# ---------------------------------------------------------------------------


class TestTurnLimitRegistry:
    """_reserve_turn / _turn_limit_reset_at cap each visitor's hourly turns."""

    def setup_method(self) -> None:
        """Start each test with an empty turn registry."""
        _turn_registry().sent.clear()

    def teardown_method(self) -> None:
        """Leave no turns behind for the next test."""
        _turn_registry().sent.clear()

    def test_limits_come_from_the_api_config(self) -> None:
        """The UI reads the same `[chat]` section the API's typed config does."""
        limits = _chat_limits()
        assert limits.max_message_chars > 0
        assert limits.max_turns_per_hour > 0

    def test_reserves_up_to_the_limit_then_refuses(self) -> None:
        """Exactly `max_turns_per_hour` turns are granted within the window."""
        limit = _chat_limits().max_turns_per_hour
        granted = [_reserve_turn("visitor-a") for _ in range(limit)]
        assert all(granted)
        assert _reserve_turn("visitor-a") is False
        assert len(_turn_registry().sent["visitor-a"]) == limit

    def test_reset_at_is_when_the_oldest_turn_ages_out(self) -> None:
        """A visitor at the limit gets a turn back an hour after their oldest."""
        assert _turn_limit_reset_at("visitor-a") is None
        oldest = datetime.now(UTC) - timedelta(minutes=50)
        limit = _chat_limits().max_turns_per_hour
        _turn_registry().sent["visitor-a"] = [oldest] * limit
        assert _turn_limit_reset_at("visitor-a") == oldest + timedelta(hours=1)

    def test_turns_older_than_an_hour_are_swept(self) -> None:
        """Turns outside the window no longer count, and empty visitors are dropped."""
        stale = datetime.now(UTC) - timedelta(hours=1, seconds=1)
        _turn_registry().sent["visitor-a"] = [stale] * _chat_limits().max_turns_per_hour
        _turn_registry().sent["visitor-b"] = [stale]
        assert _reserve_turn("visitor-a") is True
        assert len(_turn_registry().sent["visitor-a"]) == 1
        assert "visitor-b" not in _turn_registry().sent

    def test_visitors_are_counted_separately(self) -> None:
        """One visitor at the limit does not limit another."""
        limit = _chat_limits().max_turns_per_hour
        _turn_registry().sent["visitor-a"] = [datetime.now(UTC)] * limit
        assert _reserve_turn("visitor-b") is True

    def test_signed_in_visitor_is_keyed_by_account(self) -> None:
        """With auth on, every tab of one Google account shares one allowance."""
        with (
            patch("ui.app._AUTH_ENABLED", new=True),
            patch("ui.app.st") as mock_st,
        ):
            mock_st.user.is_logged_in = True
            mock_st.user.iss = "https://huggingface.co"
            mock_st.user.sub = "12345"
            mock_st.session_state.session_id = "session-a"
            assert _visitor_key() == "user:https://huggingface.co:12345"

    def test_anonymous_visitor_is_keyed_by_session(self) -> None:
        """Without auth, the session id is all there is to count by."""
        with (
            patch("ui.app._AUTH_ENABLED", new=False),
            patch("ui.app.st") as mock_st,
        ):
            mock_st.session_state.session_id = "session-a"
            assert _visitor_key() == "session:session-a"


# ---------------------------------------------------------------------------
# Registries across reruns
# ---------------------------------------------------------------------------


_RERUN_MODULE_NAME = "ui_app_rerun"


@pytest.fixture
def rerun_app(monkeypatch: pytest.MonkeyPatch) -> Iterator[types.ModuleType]:
    """Execute ui/app.py in a fresh module, as Streamlit does on every rerun.

    The tests above import the module once, so its globals live as long as
    the test session and cannot show state lost between reruns. A test gets
    the next rerun by calling `_execute_app_source` again.

    Args:
        monkeypatch: Registers the module in `sys.modules` for the test, as
            Streamlit registers its `__main__` module, so dataclasses can
            resolve the module's string annotations.

    Yields:
        types.ModuleType: The first run's module.

    """
    module = _execute_app_source(monkeypatch)
    yield module
    module._guest_claim_registry.clear()  # noqa: SLF001
    module._turn_registry.clear()  # noqa: SLF001


def _execute_app_source(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Run ui/app.py's source in a new module, without calling `main`.

    Args:
        monkeypatch: Used to register the module in `sys.modules`.

    Returns:
        types.ModuleType: The freshly executed module.

    """
    path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    module = types.ModuleType(_RERUN_MODULE_NAME)
    module.__file__ = str(path)
    monkeypatch.setitem(sys.modules, _RERUN_MODULE_NAME, module)
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, module.__dict__)  # noqa: S102
    return module


class TestRegistriesSurviveReruns:
    """Claims and turns recorded in one rerun are still there in the next.

    Streamlit runs the script in a new module on every rerun, so state held
    in a plain module global starts empty each time. The registries live in
    `st.cache_resource` to avoid that.
    """

    def test_turns_counted_in_one_rerun_still_count_in_the_next(
        self,
        rerun_app: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A visitor who used their allowance is still limited after a rerun."""
        for _ in range(_chat_limits().max_turns_per_hour):
            assert rerun_app._reserve_turn("visitor-a") is True  # noqa: SLF001
        next_run = _execute_app_source(monkeypatch)
        assert next_run._reserve_turn("visitor-a") is False  # noqa: SLF001
        assert next_run._turn_limit_reset_at("visitor-a") is not None  # noqa: SLF001

    def test_a_claimed_guest_stays_claimed_in_the_next_rerun(
        self,
        rerun_app: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Another session cannot be handed a guest claimed in an earlier rerun."""
        assert rerun_app._try_claim_guest("session-a", [1]) == 1  # noqa: SLF001
        next_run = _execute_app_source(monkeypatch)
        assert next_run._try_claim_guest("session-b", [1]) is None  # noqa: SLF001


# ---------------------------------------------------------------------------
# Session id in the URL
# ---------------------------------------------------------------------------


class _SessionState(dict):
    """Dict with attribute access, standing in for `st.session_state`."""

    def __getattr__(self, name: str) -> object:
        """Read a key as an attribute.

        Args:
            name: Key to read.

        Returns:
            object: The stored value.

        Raises:
            AttributeError: If the key is absent.

        """
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: object) -> None:
        """Write a key as an attribute.

        Args:
            name: Key to write.
            value: Value to store.

        """
        self[name] = value


class TestSessionIdInUrl:
    """Only an anonymous session's id travels in the URL, never a guest id."""

    def test_writes_sid_without_auth(self) -> None:
        """Without auth the session id lands in `st.query_params`."""
        with (
            patch("ui.app._AUTH_ENABLED", new=False),
            patch("ui.app.st") as mock_st,
        ):
            mock_st.session_state.session_id = "session-a"
            _persist_session_id()
        mock_st.query_params.__setitem__.assert_called_once_with("sid", "session-a")

    def test_writes_nothing_with_auth(self) -> None:
        """A signed-in visitor's claim is found by account, not by URL."""
        with (
            patch("ui.app._AUTH_ENABLED", new=True),
            patch("ui.app.st") as mock_st,
        ):
            mock_st.session_state.session_id = "session-a"
            _persist_session_id()
        mock_st.query_params.__setitem__.assert_not_called()

    def test_restores_sid_without_auth(self) -> None:
        """A hard refresh keeps an anonymous session's id."""
        with (
            patch("ui.app._AUTH_ENABLED", new=False),
            patch("ui.app.st") as mock_st,
        ):
            mock_st.session_state = _SessionState()
            mock_st.query_params = {"sid": "session-a", "cid": "7"}
            _init_session_state()
        assert mock_st.session_state.session_id == "session-a"
        assert mock_st.session_state.customer_id is None

    def test_ignores_url_with_auth(self) -> None:
        """A shared link does not carry the sender's session or guest."""
        with (
            patch("ui.app._AUTH_ENABLED", new=True),
            patch("ui.app.st") as mock_st,
        ):
            mock_st.session_state = _SessionState()
            mock_st.query_params = {"sid": "session-a", "cid": "7"}
            _init_session_state()
        assert mock_st.session_state.session_id != "session-a"
        assert mock_st.session_state.customer_id is None


# ---------------------------------------------------------------------------
# Losing the guest
# ---------------------------------------------------------------------------


_GUEST_2 = {"customer_id": 2, "first_name": "Ada", "last_name": "Lovelace"}


def _session_with_old_conversation() -> _SessionState:
    """Build session state for a visitor mid-conversation as guest 1.

    Returns:
        _SessionState: State holding a thread, history, a pending proposal,
        and a pending resend, all addressed to guest 1.

    """
    state = _SessionState()
    state.update(
        session_id="session-a",
        thread_id="old-thread",
        customer_id=1,
        messages=[{"role": "user", "content": "hi"}],
        pending_proposal={"proposal_id": "prop-1"},
        pending_resend=("Failed.", "hi"),
    )
    return state


class TestLosingTheGuestResetsTheConversation:
    """A session moved to a new guest drops the conversation bound to the old one.

    The API binds a thread to its first guest, so keeping the thread would
    fail every turn with `thread_mismatch`, and the old proposal's Confirm
    would return 403.
    """

    def _render(self, state: _SessionState, customers: list[dict[str, object]]) -> None:
        """Run `_render_guest_assignment` against `state` with the API mocked.

        Args:
            state: Session state to render with.
            customers: The guest list `_fetch_customers` returns.

        """
        with (
            patch("ui.app.st") as mock_st,
            patch("ui.app._fetch_customers", return_value=customers),
            patch("ui.app._try_claim_guest", return_value=2),
            patch("ui.app._dismiss_proposal") as dismiss,
        ):
            mock_st.session_state = state
            _render_guest_assignment(api_online=True)
        dismiss.assert_called_once_with("prop-1", 1)

    @staticmethod
    def _assert_conversation_reset(state: _SessionState) -> None:
        """Check that nothing from the old guest's conversation remains.

        Args:
            state: Session state after the render.

        """
        assert state.thread_id != "old-thread"
        assert state.messages == []
        assert state.pending_proposal is None
        assert state.pending_resend is None

    def test_guest_taken_by_another_visitor(self) -> None:
        """A claim lost to another visitor resets the conversation."""
        state = _session_with_old_conversation()
        _guest_claim_registry().claims[1] = _GuestClaim(
            holder="session:other", last_seen=datetime.now(UTC),
        )
        try:
            self._render(state, [{"customer_id": 1}, _GUEST_2])
        finally:
            _release_claim(1)
        self._assert_conversation_reset(state)
        assert state.customer_id == 2  # noqa: PLR2004

    def test_guest_no_longer_listed(self) -> None:
        """A guest dropped from the list resets the conversation."""
        state = _session_with_old_conversation()
        try:
            self._render(state, [_GUEST_2])
        finally:
            _release_claim(1)
        self._assert_conversation_reset(state)
        assert state.customer_id is None


# ---------------------------------------------------------------------------
# Confirmation dialog
# ---------------------------------------------------------------------------


def _dialog_script() -> None:
    """Render the pending proposal's dialog, as `_render_chat` does.

    Run by `AppTest.from_function`, which executes this body as its script.
    """
    import streamlit as st  # noqa: PLC0415

    from ui.app import _render_proposal_dialog  # noqa: PLC0415

    if st.session_state.pending_proposal is not None:
        _render_proposal_dialog(st.session_state.pending_proposal)


class TestConfirmDialog:
    """Confirm keeps, closes, or words the dialog by the API's answer."""

    def _start(self) -> "AppTest":
        """Open the dialog on a pending booking for guest 7.

        Returns:
            AppTest: The app after its first run.

        """
        from streamlit.testing.v1 import AppTest  # noqa: PLC0415

        app = AppTest.from_function(_dialog_script)
        app.session_state["customer_id"] = 7
        app.session_state["messages"] = []
        app.session_state["pending_proposal"] = {
            "proposal_id": "prop-1",
            "action": "book",
            "summary": {"rooms": [], "total": "100.00"},
        }
        return app.run()

    @staticmethod
    def _confirm(app: "AppTest", response: MagicMock) -> None:
        """Click Confirm with the API answering `response`.

        Args:
            app: The running app.
            response: What `POST /v1/booking/confirm` returns.

        """
        confirm = next(b for b in app.button if b.label == "Confirm")
        with patch("ui.app.httpx2.post", return_value=response):
            confirm.click().run()

    def test_503_keeps_the_dialog_pending(self) -> None:
        """An unavailable write leaves the proposal open for a retry."""
        app = self._start()
        self._confirm(app, _mock_response(503, {"detail": "Try again."}))
        assert app.session_state["pending_proposal"]["had_operational_failure"]
        assert app.session_state["messages"] == []
        assert [w.value for w in app.warning] == ["Try again."]

    def test_503_then_409_is_reported_as_ambiguous(self) -> None:
        """A refusal after an unavailable attempt does not blame another guest."""
        app = self._start()
        self._confirm(app, _mock_response(503, {"detail": "Try again."}))
        self._confirm(app, _mock_response(409, {"detail": "Room taken."}))
        assert app.session_state["pending_proposal"] is None
        assert app.session_state["messages"] == [
            {"role": "assistant", "content": _AMBIGUOUS_REFUSAL_MSG},
        ]

    def test_200_appends_the_receipt(self) -> None:
        """A confirmed write closes the dialog and records the API's message."""
        app = self._start()
        self._confirm(app, _mock_response(200, {"message": "Booked! BH-1."}))
        assert app.session_state["pending_proposal"] is None
        assert app.session_state["messages"] == [
            {"role": "assistant", "content": "Booked! BH-1."},
        ]


# ---------------------------------------------------------------------------
# Log shipping
# ---------------------------------------------------------------------------


def _shipping_handlers() -> list[LoggingHandler]:
    """List the root logger's shipping handlers.

    Returns:
        list[LoggingHandler]: Every OpenTelemetry handler on the root logger.

    """
    return [h for h in logging.getLogger().handlers if isinstance(h, LoggingHandler)]


def _shut_down(handler: LoggingHandler) -> None:
    """Send what `handler` has queued and stop its batch processor thread.

    Args:
        handler: A handler built by `_shipping_handler`.

    """
    cast("LoggerProvider", handler._logger_provider).shutdown()  # noqa: SLF001


@pytest.fixture
def restore_root_logger() -> Iterator[None]:
    """Restore the root logger's handlers and level after a test.

    Any shipping handler the test added is shut down first, so no batch
    processor thread outlives the test.

    Yields:
        None, while the test runs.

    """
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in _shipping_handlers():
        _shut_down(handler)
    root.handlers[:] = handlers
    root.setLevel(level)


class TestLogShipping:
    """The UI ships its records to Axiom only when both variables are set."""

    def test_record_ships_as_the_ui_service_with_its_context(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A shipped record keeps its message, level, guest, and thread."""
        exporter = InMemoryLogRecordExporter()
        handler = _shipping_handler(_app_config()["logging"]["axiom"], exporter)
        ui_logger = logging.getLogger("ui.app")
        monkeypatch.setattr(ui_logger, "handlers", [handler])
        monkeypatch.setattr(ui_logger, "propagate", False)
        _log_api_failure(
            httpx2.ConnectError("refused"),
            "Chat request failed",
            thread_id="t-1",
            customer_id=13,
        )
        _shut_down(handler)

        (record,) = exporter.get_finished_logs()
        attributes = record.log_record.attributes or {}
        assert str(record.log_record.body).startswith(
            "Chat request failed thread_id=t-1 customer_id=13:",
        )
        # OpenTelemetry's name for Python's WARNING level.
        assert record.log_record.severity_text == "WARN"
        assert attributes["thread_id"] == "t-1"
        assert attributes["customer_id"] == 13  # noqa: PLR2004
        assert record.resource.attributes["service.name"] == "blue-horizon-ui"

    @pytest.mark.usefixtures("restore_root_logger")
    def test_reruns_add_one_shipping_handler(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Configuring on every Streamlit rerun still leaves one shipping handler."""
        monkeypatch.setenv("AXIOM_API_KEY", "key")
        monkeypatch.setenv("AXIOM_DATASET", "dataset")
        monkeypatch.setattr(
            "ui.app._axiom_exporter", lambda *_args: InMemoryLogRecordExporter(),
        )
        _configure_logging()
        _configure_logging()
        assert len(_shipping_handlers()) == 1

    @pytest.mark.usefixtures("restore_root_logger")
    @pytest.mark.parametrize(("api_key", "dataset"), [("key", ""), ("", "dataset")])
    def test_ships_nothing_without_both_variables(
        self, monkeypatch: pytest.MonkeyPatch, api_key: str, dataset: str,
    ) -> None:
        """A key without a dataset, or a dataset without a key, ships nothing."""
        monkeypatch.setenv("AXIOM_API_KEY", api_key)
        monkeypatch.setenv("AXIOM_DATASET", dataset)
        _configure_logging()
        assert not _shipping_handlers()

    @pytest.mark.usefixtures("restore_root_logger")
    def test_quiets_the_http_client_request_lines(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The UI's own HTTP client logs a line per request only at WARNING."""
        monkeypatch.delenv("AXIOM_API_KEY", raising=False)
        client_logger = logging.getLogger("httpx2")
        monkeypatch.setattr(client_logger, "level", logging.NOTSET)
        _configure_logging()
        assert client_logger.getEffectiveLevel() == logging.WARNING

    def test_reads_the_same_settings_the_api_types(self) -> None:
        """The file's keys are exactly the API's, so a rename cannot go unnoticed."""
        config = _app_config()["logging"]["axiom"]
        assert set(config) == set(AxiomLoggingConfig.model_fields)
        AxiomLoggingConfig.model_validate(config)

    def test_exporter_sends_the_token_and_dataset(self) -> None:
        """The exporter targets the shared endpoint with Axiom's two headers.

        Checked at the constructor call rather than on the built exporter,
        whose attribute layout is private to OpenTelemetry and changes
        between releases.
        """
        config = _app_config()["logging"]["axiom"]
        with patch("ui.app.OTLPLogExporter") as exporter_class:
            _axiom_exporter(config, "xaat-key", "ds")
        exporter_class.assert_called_once_with(
            endpoint=config["otlp_endpoint"],
            headers={"Authorization": "Bearer xaat-key", "X-Axiom-Dataset": "ds"},
            timeout=config["export_timeout_s"],
        )

    def test_export_thread_records_are_not_shipped(self) -> None:
        """A record logged on the SDK's export thread is kept off the pipeline."""
        record = logging.LogRecord("t", logging.WARNING, __file__, 1, "x", None, None)
        record.threadName = "OtelBatchLogRecordProcessor"
        assert _not_from_export_thread(record) is False
        record.threadName = "MainThread"
        assert _not_from_export_thread(record) is True
