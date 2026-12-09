"""Tests for orchestration response formatting helpers.

format_chat_response is a pure function.
LangChain message objects are instantiated directly; no LLM calls are made.
"""

# ruff: noqa: S101

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from blue_horizon.agents.orchestration.formatting import format_chat_response

# ---------------------------------------------------------------------------
# format_chat_response
# ---------------------------------------------------------------------------


class TestFormatChatResponse:
    """format_chat_response strips internal messages and normalises content."""

    def test_empty_messages_returns_empty_list(self) -> None:
        """Result with no messages produces an empty messages list."""
        result = format_chat_response({"messages": []})
        assert result == {"messages": []}

    def test_missing_messages_key_returns_empty_list(self) -> None:
        """A result dict without a 'messages' key is handled gracefully."""
        result = format_chat_response({})
        assert result == {"messages": []}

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

    def test_human_and_ai_messages_kept(self) -> None:
        """HumanMessage and AIMessage are both retained."""
        messages = [HumanMessage(content="hi"), AIMessage(content="hello")]
        result = format_chat_response({"messages": messages})
        types = [m["type"] for m in result["messages"]]
        assert types == ["human", "ai"]

    def test_human_content_extracted(self) -> None:
        """Human message content is correctly extracted."""
        messages = [HumanMessage(content="Is the pool open?")]
        result = format_chat_response({"messages": messages})
        assert result["messages"][0]["content"] == "Is the pool open?"

    def test_ai_string_content_extracted(self) -> None:
        """AI message with a plain string content is extracted directly."""
        messages = [AIMessage(content="Yes, the pool is open.")]
        result = format_chat_response({"messages": messages})
        assert result["messages"][0]["content"] == "Yes, the pool is open."

    def test_ai_list_content_text_extracted(self) -> None:
        """AI message with list content has text blocks extracted."""
        messages = [
            AIMessage(content=[{"type": "text", "text": "Rooms available."}]),
        ]
        result = format_chat_response({"messages": messages})
        assert result["messages"][0]["content"] == "Rooms available."

    def test_ai_reasoning_block_stripped(self) -> None:
        """Reasoning blocks in AI list content are stripped from output."""
        messages = [
            AIMessage(
                content=[
                    {"type": "thinking", "thinking": "private reasoning"},
                    {"type": "text", "text": "Public answer."},
                ],
            ),
        ]
        result = format_chat_response({"messages": messages})
        assert result["messages"][0]["content"] == "Public answer."

    def test_multi_turn_conversation(self) -> None:
        """Multiple turns are all kept in order."""
        messages = [
            HumanMessage(content="Q1"),
            AIMessage(content="A1"),
            HumanMessage(content="Q2"),
            AIMessage(content="A2"),
        ]
        result = format_chat_response({"messages": messages})
        assert len(result["messages"]) == 4  # noqa: PLR2004
        assert [m["content"] for m in result["messages"]] == ["Q1", "A1", "Q2", "A2"]

    def test_output_schema_has_type_and_content_keys(self) -> None:
        """Every formatted message dict has exactly 'type' and 'content' keys."""
        messages = [HumanMessage(content="test"), AIMessage(content="reply")]
        result = format_chat_response({"messages": messages})
        for msg in result["messages"]:
            assert set(msg.keys()) == {"type", "content"}
