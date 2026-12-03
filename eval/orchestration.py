"""Driving an OrchestrationManager from a harness.

Shared by the LangSmith target (`eval.langsmith_target`) and the stress test
(`eval.stress`), which both talk to an `OrchestrationManager` directly with no
FastAPI app in between. Three jobs live here:

* `start_orchestration` constructs a manager, starts it, waits until it is
  ready, and stops it again if it never gets there.
* `auto_confirm_pending_proposal` is the harnesses' stand-in for a Confirm
  click. Neither harness drives a browser, so neither can click the UI's
  Confirm button. It performs the same write the button would, through the
  same `ProposalStore.confirm()` code path `POST /v1/booking/confirm` uses,
  never a shortcut that bypasses it, and injects the outcome into the turn's
  `EvalCaptureCallback`, since `confirm()` is not a LangChain-tracked runnable
  and `on_tool_end` never observes it on its own.
* `extract_assistant_text_from_result` reads a turn's final reply out of an
  orchestration result.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage

from blue_horizon.agents.booking import proposals as proposals_module
from blue_horizon.agents.booking import write_ops
from blue_horizon.agents.booking.receipts import (
    receipt_message,
    refusal_message,
    serialize_write_result,
)
from blue_horizon.agents.orchestration import OrchestrationManager

if TYPE_CHECKING:
    from eval.langsmith_target import EvalCaptureCallback


async def start_orchestration(
    *,
    rw_db_url: str,
    ro_db_url: str,
    ready_timeout_s: float,
    poll_interval_s: float = 0.2,
) -> OrchestrationManager:
    """Start an orchestration manager and wait until it is ready.

    The booking agent's write pool uses ``rw_db_url``, and `search_rooms`
    reads through the read-only role at ``ro_db_url``. Both should name the
    same eval database, so the harness's own pools see the agent's writes.

    Args:
        rw_db_url: Read-write Postgres URL (`bh_agent_rw`) for the booking
            agent.
        ro_db_url: Read-only Postgres URL (`bh_agent_ro`) for `search_rooms`.
        ready_timeout_s: Maximum number of seconds to wait for readiness.
        poll_interval_s: Delay between readiness checks.

    Returns:
        A started, ready ``OrchestrationManager``. The caller owns it and
        must ``stop()`` it.

    Raises:
        TimeoutError: If the manager is not ready within ``ready_timeout_s``.
            The manager is stopped before this propagates.

    """
    orchestration = OrchestrationManager(
        pgsql_rw_db_url=rw_db_url, pgsql_ro_db_url=ro_db_url,
    )
    await orchestration.start()
    try:
        await _wait_until_ready(
            orchestration,
            timeout_s=ready_timeout_s,
            poll_interval_s=poll_interval_s,
        )
    except BaseException:
        await orchestration.stop()
        raise
    return orchestration


async def _wait_until_ready(
    orchestration: OrchestrationManager,
    *,
    timeout_s: float,
    poll_interval_s: float,
) -> None:
    """Poll an orchestration manager until it reports readiness.

    Args:
        orchestration: The started manager to poll.
        timeout_s: Maximum number of seconds to wait before failing.
        poll_interval_s: Delay between readiness checks.

    Raises:
        TimeoutError: If readiness is not reached within ``timeout_s``.

    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not orchestration.is_ready:
        if loop.time() >= deadline:
            msg = f"OrchestrationManager did not become ready within {timeout_s:.1f}s."
            raise TimeoutError(msg)
        await asyncio.sleep(poll_interval_s)


async def auto_confirm_pending_proposal(
    orchestration: OrchestrationManager,
    *,
    thread_id: str,
    customer_id: int,
    callback: EvalCaptureCallback,
) -> None:
    """Confirm any proposal left pending after a turn, then record the outcome.

    A no-op when the turn made no `propose_*` call. On success, also appends
    an app-authored receipt to the thread's state via
    `OrchestrationManager.append_assistant_message`, and on a refused write an
    app-authored refusal note, exactly as `POST /v1/booking/confirm` does, so
    the agent's next turn knows what happened. The model is never the one
    reporting it, in eval either.

    Args:
        orchestration: Shared orchestration manager reached directly by the
            harness, with no FastAPI app involved.
        thread_id: Conversation thread whose pending proposal, if any, should
            be confirmed.
        customer_id: Guest the harness is impersonating for this case.
        callback: The turn's capture callback, mutated in place with the
            confirm outcome.

    """
    resources = orchestration.get_booking_resources()
    proposal = resources.proposals.get_pending_for_thread(thread_id)
    if proposal is None:
        return

    try:
        outcome = await resources.proposals.confirm(
            proposal_id=proposal.proposal_id,
            customer_id=customer_id,
            write_pool=resources.get_write_pool(),
        )
    except proposals_module.ProposalError as exc:
        callback.capture_confirm_error(action=proposal.action, error=str(exc))
        return
    except write_ops.BookingWriteError as exc:
        callback.capture_confirm_error(action=proposal.action, error=str(exc))
        await orchestration.append_assistant_message(
            thread_id=thread_id, text=refusal_message(exc),
        )
        return

    receipt_text = receipt_message(outcome)
    callback.capture_confirm_result(
        action=outcome.proposal.action,
        already_confirmed=outcome.already_confirmed,
        result=serialize_write_result(outcome.result),
        receipt_text=receipt_text,
    )
    # A replayed confirm already wrote its receipt the first time.
    if not outcome.already_confirmed:
        await orchestration.append_assistant_message(
            thread_id=thread_id, text=receipt_text,
        )


def extract_assistant_text_from_result(result: object) -> str:
    """Extract the final assistant text from an orchestration result object.

    A failed turn (``turn_error`` set) yields an empty string. The failed
    turn is absent from ``messages``, so the last AI message there belongs
    to an earlier turn, and scoring it would credit this turn with a reply
    it never produced.

    Args:
        result: Orchestration result object, typically a mapping containing a
            ``"messages"`` entry.

    Returns:
        Final assistant message text, or an empty string when unavailable or
        when the turn failed.

    """
    if not isinstance(result, Mapping):
        return ""
    if result.get("turn_error") is not None:
        return ""

    messages = result.get("messages", [])
    if not isinstance(messages, Sequence):
        return ""

    return _extract_assistant_text(messages)


def _extract_assistant_text(messages: Sequence[object]) -> str:
    """Extract the last assistant message content from a list of messages.

    Args:
        messages: Ordered list of LangChain messages.

    Returns:
        The last assistant message content, or an empty string if none found.

    """
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return _stringify_message_content(message.content)
        role = getattr(message, "type", None) or getattr(message, "role", None)
        if role in {"ai", "assistant"}:
            return _stringify_message_content(getattr(message, "content", ""))
    return ""


def _stringify_message_content(content: object) -> str:
    """Normalize assistant message content into plain text.

    Args:
        content: Message content, which may be a string or a list of blocks.

    Returns:
        Text content with non-text blocks omitted.

    """
    if isinstance(content, str):
        return content.strip()

    if not isinstance(content, list):
        return str(content).strip()

    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
            continue
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)

    return " ".join(parts).strip()
