"""Shared chat-model construction for agent LLM clients.

The info responder/parser, the booking agent, and the orchestration router
each build a `ChatOpenAI` client from the same `LlmConfig` fields. This
module gives that construction one home instead of four call sites that must
be kept in sync by hand.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_openai import ChatOpenAI

if TYPE_CHECKING:
    from blue_horizon.config import LlmConfig


def build_chat_model(cfg: LlmConfig) -> ChatOpenAI:
    """Build a `ChatOpenAI` client from an agent's LLM configuration section.

    Args:
        cfg: The agent's LLM configuration section.

    Returns:
        ChatOpenAI: Configured chat model client.

    """
    return ChatOpenAI(
        model=cfg.model,
        reasoning={"effort": cfg.reasoning_effort},
        timeout=cfg.timeout_s,
        max_retries=cfg.max_retries,
        # Sent as the Responses API's `max_output_tokens`. The timeout alone
        # does not bound cost: it only stops the client waiting, and each
        # retry asks for another full-length response.
        max_completion_tokens=cfg.max_output_tokens,
    )
