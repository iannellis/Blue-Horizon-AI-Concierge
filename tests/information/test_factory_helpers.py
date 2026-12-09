"""Tests for pure helper functions inside the information agent factory.

_best_by_text, _build_context_block, and _latest_user_text are module-level
helpers with no I/O or LLM calls.
"""

# ruff: noqa: S101

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from blue_horizon.agents.information.factory import (
    _best_by_text,
    _build_context_block,
    _latest_user_text,
    _not_searched_note,
)
from blue_horizon.agents.information.models import RetrievalItem, Source


def _item(text: str, score: float, source: Source = Source.FAQ) -> RetrievalItem:
    """Build a RetrievalItem with empty metadata.

    Args:
        text: Item text content.
        score: Similarity score.
        source: Knowledge source (defaults to FAQ).

    Returns:
        The item.

    """
    return RetrievalItem(source=source, text=text, score=score, metadata={})



class TestBestByText:
    """_best_by_text deduplicates retrieval results, keeping the highest score."""

    @pytest.mark.parametrize(
        "batches",
        [[[], [], []], []],
        ids=["empty_batches", "no_batches"],
    )
    def test_no_items_returns_empty(self, batches: list[list[RetrievalItem]]) -> None:
        """Empty or absent batches produce an empty output list.

        Args:
            batches: Per-query result lists, all empty or none at all.

        """
        assert _best_by_text(batches) == []

    @pytest.mark.parametrize(
        ("batches", "expected_texts"),
        [
            ([[_item("a", 0.9), _item("b", 0.8)]], {"a", "b"}),
            (
                [
                    [_item("a", 0.9), _item("b", 0.8)],
                    [_item("c", 0.7)],
                    [_item("d", 0.6), _item("e", 0.5)],
                ],
                {"a", "b", "c", "d", "e"},
            ),
        ],
        ids=["single_batch", "multiple_batches"],
    )
    def test_unique_texts_are_all_kept(
        self,
        batches: list[list[RetrievalItem]],
        expected_texts: set[str],
    ) -> None:
        """Unique texts survive merging, in one batch or across several.

        Args:
            batches: Per-query result lists with no repeated text.
            expected_texts: The texts the merged result must contain.

        """
        result = _best_by_text(batches)
        assert len(result) == len(expected_texts)
        assert {r.text for r in result} == expected_texts

    @pytest.mark.parametrize(
        ("batches", "expected_score"),
        [
            ([[_item("dup", 0.9), _item("dup", 0.5)]], 0.9),
            ([[_item("shared", 0.6)], [_item("shared", 0.85)]], 0.85),
            ([[_item("x", 0.95)], [_item("x", 0.2)]], 0.95),
        ],
        ids=["same_batch", "across_batches", "lower_later_ignored"],
    )
    def test_duplicate_text_keeps_highest_score(
        self,
        batches: list[list[RetrievalItem]],
        expected_score: float,
    ) -> None:
        """A repeated text collapses to one item carrying the highest score.

        Args:
            batches: Per-query result lists with one repeated text.
            expected_score: The score the surviving item must have.

        """
        result = _best_by_text(batches)
        assert len(result) == 1
        assert result[0].score == expected_score

    def test_result_preserves_metadata(self) -> None:
        """The winning item's metadata is kept unchanged."""
        item = RetrievalItem(
            source=Source.AMENITIES,
            text="pool",
            score=0.99,
            metadata={"price": 0.0},
        )
        result = _best_by_text([[item]])
        assert result[0].metadata == {"price": 0.0}



class TestNotSearchedNote:
    """_not_searched_note names the sub-queries cut by max_queries."""

    def test_no_dropped_queries_adds_nothing(self) -> None:
        """An uncut parse leaves the context block unchanged."""
        assert _not_searched_note([]) == ""

    def test_dropped_queries_are_named(self) -> None:
        """Every dropped sub-query appears on the note line."""
        note = _not_searched_note(["golf", "kayaks"])
        assert note == "\n\nNot searched: golf; kayaks"



class TestBuildContextBlock:
    """_build_context_block serialises RetrievalItems into a prompt context."""

    def test_empty_list_returns_empty_string(self) -> None:
        """No items produces an empty string."""
        assert _build_context_block([]) == ""

    def test_single_item_renders_exact_block(self) -> None:
        """One item renders as its source, score, text, and metadata lines."""
        item = _item("pool", 0.42, source=Source.AMENITIES)
        assert _build_context_block([item]) == (
            "source=amenities\nscore=0.42\ntext=pool\nmetadata={}"
        )

    def test_multiple_items_separated_by_double_newline(self) -> None:
        """Multiple items are joined by one blank line."""
        block = _build_context_block([_item("a", 0.9), _item("b", 0.7)])
        assert len(block.split("\n\n")) == 2  # noqa: PLR2004



class TestLatestUserText:
    """_latest_user_text finds the most recent HumanMessage content."""

    @pytest.mark.parametrize(
        ("messages", "expected"),
        [
            ([HumanMessage(content="Wifi password?")], "Wifi password?"),
            (
                [
                    HumanMessage(content="First question"),
                    AIMessage(content="First answer"),
                    HumanMessage(content="Second question"),
                ],
                "Second question",
            ),
            (
                [
                    HumanMessage(content="Pool towels?"),
                    AIMessage(content="Yes, we have towels."),
                ],
                "Pool towels?",
            ),
        ],
        ids=["single", "most_recent", "ignores_trailing_ai"],
    )
    def test_returns_most_recent_human_message(
        self,
        messages: list[BaseMessage],
        expected: str,
    ) -> None:
        """The last HumanMessage is returned, ignoring AI messages after it.

        Args:
            messages: Conversation messages, oldest first.
            expected: The content of the newest human message.

        """
        assert _latest_user_text(messages) == expected

    def test_no_user_message_returns_empty_string(self) -> None:
        """An empty list, or one with only AI and system messages, yields ''."""
        assert _latest_user_text([]) == ""
        no_user = [AIMessage(content="Hello"), SystemMessage(content="Prompt")]
        assert _latest_user_text(no_user) == ""
