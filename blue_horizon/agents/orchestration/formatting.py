"""API response formatting utilities for the orchestration agent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from blue_horizon.agents.booking.proposals import Proposal
    from blue_horizon.config import MessagesConfig


def format_chat_response(result: dict[str, Any]) -> dict[str, Any]:
    """Extract and format the human/AI message history from an orchestrator result.

    Strips internal LangChain message metadata, tool messages, and reasoning blocks,
    returning only the fields needed by the chat API client.

    Args:
        result: Raw state dict returned by ``OrchestrationManager.ainvoke``.

    Returns:
        Dict with a ``messages`` key containing only human and AI messages, each
        normalised to ``{"type": str, "content": str}``.

    """
    messages = result.get("messages", [])
    formatted = []
    for msg in messages:
        msg_type = getattr(msg, "type", None)
        if msg_type not in {"human", "ai"}:
            continue
        formatted.append(
            {
                "type": msg_type,
                "content": _extract_text_content(getattr(msg, "content", "")),
            },
        )
    return {"messages": formatted}


def _extract_text_content(content: str | list[Any]) -> str:
    """Normalise a LangChain message content value to a plain string.

    When a model is configured with a reasoning effort parameter, the content
    field is a list that may contain reasoning blocks alongside text blocks.
    This function discards non-text blocks and joins the remaining text.

    Args:
        content: Either a plain string or a list of content block dicts as
            returned by LangChain/OpenAI messages.

    Returns:
        Plain text string with text blocks joined by a single space.

    """
    if isinstance(content, str):
        return content
    return " ".join(
        item["text"]
        for item in content
        if isinstance(item, dict) and item.get("type") == "text"
    )


def proposal_event(proposal: Proposal) -> dict[str, Any]:
    """Build the wire-format proposal payload shared by JSON and SSE responses.

    Args:
        proposal: Pending proposal to serialize.

    Returns:
        dict[str, Any]: `proposal_id`, `action`, and `summary`.

    """
    return {
        "proposal_id": proposal.proposal_id,
        "action": proposal.action,
        "summary": proposal.summary,
    }


def turn_error_message(messages: MessagesConfig, turn_error: str) -> str:
    """Return the guest-facing copy for a failed turn or a failed part.

    Shared by the streaming ``error`` event, the JSON branch's failure
    body, and the join node's copy for one failed part of a turn that
    otherwise succeeded, so they cannot drift apart.

    Args:
        messages: Configured orchestration message strings.
        turn_error: The failed turn's code.

    Returns:
        ``messages.database_unavailable`` for ``"unavailable"``,
        ``messages.quota_exhausted`` for ``"quota"``, otherwise
        ``messages.error``.

    """
    if turn_error == "unavailable":
        return messages.database_unavailable
    if turn_error == "quota":
        return messages.quota_exhausted
    return messages.error
