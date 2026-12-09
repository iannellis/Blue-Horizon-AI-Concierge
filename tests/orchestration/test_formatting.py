"""Tests for orchestration response formatting helpers.

format_chat_response is a pure function.
LangChain message objects are instantiated directly; no LLM calls are made.
"""

# ruff: noqa: S101

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from blue_horizon.agents.orchestration.formatting import format_chat_response

# ---------------------------------------------------------------------------
# format_chat_response
# ---------------------------------------------------------------------------

_THINKING_AND_TEXT: list[str | dict[str, Any]] = [
    {"type": "thinking", "thinking": "private reasoning"},
    {"type": "text", "text": "Public answer."},
]


class TestFormatChatResponse:
    """format_chat_response strips internal messages and normalises content."""

    @pytest.mark.parametrize(
        "result_state",
        [{"messages": []}, {}],
        ids=["empty_messages", "missing_key"],
    )
    def test_no_messages_returns_empty_list(self, result_state: dict[str, Any]) -> None:
        """An empty or absent messages list formats to an empty list.

        Args:
            result_state: Graph output with no messages.

        """
        assert format_chat_response(result_state) == {"messages": []}

    def test_tool_messages_filtered_out(self) -> None:
        """ToolMessage objects do not appear in the formatted output."""
        messages = [
            HumanMessage(content="book a room"),
            ToolMessage(content="[tool output]", tool_call_id="tc1"),
            AIMessage(content="Done!"),
        ]
        result = format_chat_response({"messages": messages})
        types = [m["type"] for m in result["messages"]]
        assert "tool" not in types
        assert len(result["messages"]) == 2  # noqa: PLR2004

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            (HumanMessage(content="Is the pool open?"), "Is the pool open?"),
            (AIMessage(content="Yes, it is."), "Yes, it is."),
            (AIMessage(content=[{"type": "text", "text": "Rooms."}]), "Rooms."),
            (AIMessage(content=_THINKING_AND_TEXT), "Public answer."),
        ],
        ids=["human", "ai_string", "ai_text_block", "ai_reasoning_stripped"],
    )
    def test_content_is_extracted(self, message: BaseMessage, expected: str) -> None:
        """Plain, text-block, and reasoning-stripped content reduce to the reply.

        Args:
            message: The message to format.
            expected: The content the formatted message must carry.

        """
        result = format_chat_response({"messages": [message]})
        assert result["messages"][0]["content"] == expected

    def test_turns_kept_in_order_with_only_type_and_content(self) -> None:
        """Human and AI turns keep their order; each carries only type and content."""
        messages = [
            HumanMessage(content="Q1"),
            AIMessage(content="A1"),
            HumanMessage(content="Q2"),
            AIMessage(content="A2"),
        ]
        result = format_chat_response({"messages": messages})
        assert result == {
            "messages": [
                {"type": "human", "content": "Q1"},
                {"type": "ai", "content": "A1"},
                {"type": "human", "content": "Q2"},
                {"type": "ai", "content": "A2"},
            ],
        }
