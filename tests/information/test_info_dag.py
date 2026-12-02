"""Tests for the information DAG's wiring, with the LLMs and database faked.

The parse node embeds the sub-queries once and every retriever searches with
those vectors; an embedding failure leaves every retriever empty. Catalog
retrievers filter each item's search by that item's own constraints.
"""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from blue_horizon.agents.exceptions import OperationalError
from blue_horizon.agents.information.factory import build_info_agent
from blue_horizon.agents.information.models import (
    ParsedItem,
    ParsedRequest,
    RetrievalItem,
    Source,
)

_VECTORS = [[0.1], [0.2]]


def _fake_resources(*, embed_error: bool = False) -> MagicMock:
    """Build resources whose embedding and search calls are recorded.

    Args:
        embed_error: Make `embed_queries` raise OperationalError.

    Returns:
        MagicMock: A mock standing in for `InfoRagResources`.

    """
    resources = MagicMock()
    resources.get_parser_prompt.return_value = "parse"
    resources.get_system_prompt.return_value = "respond"
    if embed_error:
        resources.embed_queries = AsyncMock(side_effect=OperationalError("down"))
    else:
        resources.embed_queries = AsyncMock(return_value=_VECTORS)

    async def retrieve(
        source: Source, vector: list[float], _filters: object,
    ) -> list[RetrievalItem]:
        """Return one item naming the source and vector searched.

        Args:
            source: Source searched.
            vector: Query vector searched with.
            _filters: SQL filter, unused.

        Returns:
            list[RetrievalItem]: One item.

        """
        return [
            RetrievalItem(
                source=source, text=f"{source}:{vector}", metadata={}, score=0.5,
            ),
        ]

    resources.retrieve = AsyncMock(side_effect=retrieve)
    return resources


def _run(
    resources: MagicMock, items: list[ParsedItem] | None = None,
) -> dict[str, Any]:
    """Build the DAG with fake LLMs and run one turn.

    Args:
        resources: Fake resources from `_fake_resources`.
        items: Items the fake parser returns; defaults to unconstrained gym, spa.

    Returns:
        dict[str, Any]: Final graph state.

    """
    parser = MagicMock()
    parser.ainvoke = AsyncMock(
        return_value=ParsedRequest(
            items=items or [ParsedItem(query="gym"), ParsedItem(query="spa")],
        ),
    )
    model = MagicMock()
    model.with_structured_output.return_value = parser
    model.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
    config = MagicMock()
    config.retrieval.max_queries = 5
    config.retrieval.max_context_items = 50
    with patch(
        "blue_horizon.agents.information.factory.build_chat_model",
        return_value=model,
    ):
        graph = build_info_agent(resources=resources, config=config)
    return asyncio.run(graph.ainvoke({"messages": [HumanMessage("gym and spa?")]}))


class TestEmbedOnce:
    """Sub-queries are embedded once per turn, not once per retriever."""

    def test_one_embedding_call_shared_by_all_retrievers(self) -> None:
        """Every retriever searches every vector from the single embed call."""
        resources = _fake_resources()

        state = _run(resources)

        resources.embed_queries.assert_awaited_once_with(["gym", "spa"])
        searched = {
            (call.args[0], tuple(call.args[1]))
            for call in resources.retrieve.await_args_list
        }
        assert searched == {
            (source, tuple(vector)) for source in Source for vector in _VECTORS
        }
        assert len(state["top_results"]) == len(Source) * len(_VECTORS)

    def test_embedding_failure_leaves_retrievers_empty(self) -> None:
        """A failed embedding still answers, with nothing retrieved."""
        resources = _fake_resources(embed_error=True)

        state = _run(resources)

        resources.retrieve.assert_not_awaited()
        assert state["top_results"] == []
        assert state["messages"][-1].content == "ok"


class TestPerItemFilters:
    """Each item's constraints filter only that item's catalog search."""

    def test_constraint_on_one_item_does_not_filter_another(self) -> None:
        """A price cap on gym filters the gym search, not the spa search."""
        resources = _fake_resources()

        items = [ParsedItem(query="gym", max_price=20), ParsedItem(query="spa")]
        _run(resources, items)

        filters = {
            (call.args[0], tuple(call.args[1])): call.args[2].as_string(None)
            for call in resources.retrieve.await_args_list
        }
        gym, spa = (tuple(vector) for vector in _VECTORS)
        assert "price" in filters[Source.SERVICES, gym]
        assert filters[Source.SERVICES, spa] == "TRUE"
        assert filters[Source.FAQ, gym] == "TRUE"
