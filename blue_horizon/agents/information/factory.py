"""Factory for building the information RAG agent DAG."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, cast

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from psycopg import sql

from blue_horizon.agents._llm import build_chat_model
from blue_horizon.agents.exceptions import OperationalError
from blue_horizon.agents.information.models import (
    InfoState,
    ParsedQuery,
    ParsedRequest,
    ParsedState,
    RetrievalItem,
    Source,
    merge_items,
)
from blue_horizon.agents.information.retrieval import build_filters

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from langgraph.graph.state import CompiledStateGraph

    from blue_horizon.agents.information.resources import InfoRagResources
    from blue_horizon.config import InfoRagConfig

logger = logging.getLogger(__name__)


def _latest_user_text(messages: Sequence[BaseMessage]) -> str:
    """Return the most recent user message content as a string.

    Args:
        messages: Ordered conversation messages to scan from newest to oldest.

    Returns:
        Most recent user message content, or an empty string if none exists.

    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _build_context_block(items: list[RetrievalItem]) -> str:
    """Build a plain-text context block from retrieved items.

    Args:
        items: Retrieval items to serialize into a context block.

    Returns:
        Context block string with one section per item.

    """
    return "\n\n".join(
        "\n".join([
            f"source={item.source}",
            f"score={item.score}",
            f"text={item.text}",
            f"metadata={item.metadata}",
        ])
        for item in items
    )


def _not_searched_note(queries: list[str]) -> str:
    """Build the context line naming sub-queries that were never searched.

    Without it, a topic cut by `max_queries` looks like an empty retrieval,
    which the prompt reads as the hotel not offering it.

    Args:
        queries: Sub-queries dropped by the `max_queries` cap.

    Returns:
        A line to append to the context block, or an empty string if none.

    """
    if not queries:
        return ""
    return "\n\nNot searched: " + "; ".join(queries)


def _best_by_text(batches: list[list[RetrievalItem]]) -> list[RetrievalItem]:
    """Merge batched retrieval results, keeping the highest-scoring item per text.

    When the same text appears across multiple query batches, the item with the
    highest score is retained and duplicates are discarded.

    Args:
        batches: List of per-query retrieval result lists.

    Returns:
        Deduplicated list of retrieval items, one per unique text.

    """
    best: dict[str, RetrievalItem] = {}
    for batch in batches:
        for item in batch:
            if item.text not in best or item.score > best[item.text].score:
                best[item.text] = item
    return list(best.values())


def build_info_agent(  # noqa: C901, PLR0915
    *,
    resources: InfoRagResources,
    config: InfoRagConfig,
) -> CompiledStateGraph:
    """Build and return a compiled info retrieval agent graph.

    Wires together configuration, shared async retrieval resources, and
    prompt templates. The resulting agent performs a single retrieval round
    in a fixed DAG.

    Args:
        resources: Shared async resources (read-only pool, embedding client).
        config: Parsed TOML configuration.

    Returns:
        CompiledStateGraph: A compiled LangGraph DAG for info retrieval.

    """
    max_context_items = config.retrieval.max_context_items
    max_queries = config.retrieval.max_queries

    llm_cfg = config.llm
    parser_llm = build_chat_model(llm_cfg).with_structured_output(
        ParsedRequest, method="function_calling",
    )
    responder_llm = build_chat_model(llm_cfg)

    def _log_node_failure(node_name: str, exc: Exception) -> None:
        """Log a node failure with traceback.

        Args:
            node_name: Name of the failing node.
            exc: Exception that was raised.

        """
        logger.error("Info DAG node %s failed", node_name, exc_info=exc)

    def _make_retrieval_node(
        source: Source,
        state_key: str,
    ) -> Callable[..., Awaitable[dict[str, Any]]]:
        """Create a retrieval node for one information source.

        FAQ has no metadata filters; amenities and services build filters
        from the parsed query's constraints before retrieving. Each node
        searches with the vectors the parse node embedded.

        Args:
            source: Which source to query (FAQ, AMENITIES, or SERVICES).
            state_key: State dict key for the results (e.g. "faq_results").

        Returns:
            Async node function suitable for LangGraph.

        """
        tool_name = f"query_{source.value}"

        async def _node(state: ParsedState) -> dict[str, Any]:
            """Retrieve `source` for every embedded sub-query, deduplicated by text.

            Each query vector is searched independently; results are merged,
            keeping the highest-scoring item when the same text is returned
            by multiple queries.

            Args:
                state: Parsed state with the query vectors and constraints.

            Returns:
                State patch with deduplicated results for the given source.

            """
            parsed = state["parsed"]
            filters = sql.SQL("TRUE")
            if source is not Source.FAQ:
                filters = build_filters(
                    booking_required=parsed.booking_required,
                    min_price=parsed.min_price,
                    max_price=parsed.max_price,
                    max_notice_hours=parsed.max_notice_hours,
                    min_duration_minutes=parsed.min_duration_minutes,
                    max_duration_minutes=parsed.max_duration_minutes,
                )
            pending = [
                resources.retrieve(source, vector, filters)
                for vector in state["query_vectors"]
            ]
            try:
                batches = cast(
                    "list[list[RetrievalItem]]",
                    await asyncio.gather(*pending),
                )
            except OperationalError as exc:
                logger.warning("%s operational failure: %s", tool_name, exc)
                return {state_key: []}
            except Exception as exc:  # noqa: BLE001
                _log_node_failure(tool_name, exc)
                return {state_key: []}
            return {state_key: _best_by_text(batches)}

        _node.__name__ = _node.__qualname__ = tool_name + "_node"
        _node.__doc__ = (
            f"Retrieve {source.value} for the parsed query and constraints."
        )
        return _node

    async def parse_node(state: InfoState) -> dict[str, Any]:
        """Parse the user request into sub-queries and constraints, then embed them.

        The parser extracts constraints per topic; `merge_items` combines them
        into the one filter set the retrievers apply.

        Sub-queries past `max_queries` are cut from the search and kept in
        `dropped_queries` so the reply can name them. The kept sub-queries are
        embedded here, once, so the three retrievers share the vectors. If
        embedding fails, no vectors are passed on and every retriever returns
        nothing, as each would have had it embedded the queries itself.

        Args:
            state: Current info state with conversation messages.

        Returns:
            State patch with the parsed query, its query vectors, and any
            dropped sub-queries.

        """
        try:
            request = cast(
                "ParsedRequest",
                await parser_llm.ainvoke(
                    [
                        SystemMessage(content=resources.get_parser_prompt()),
                        *state["messages"],
                    ],
                ),
            )
            parsed = merge_items(request.items)
        except Exception as exc:  # noqa: BLE001
            _log_node_failure("parse", exc)
            parsed = ParsedQuery(queries=[_latest_user_text(state["messages"])])

        dropped = parsed.queries[max_queries:]
        if dropped:
            # Counts only: the topics are the guest's own words.
            logger.info(
                "Info parse: searching %d of %d topics",
                max_queries,
                len(parsed.queries),
            )
            parsed = parsed.model_copy(
                update={"queries": parsed.queries[:max_queries]},
            )
        try:
            vectors = await resources.embed_queries(parsed.queries)
        except OperationalError as exc:
            logger.warning("Info query embedding failed: %s", exc)
            vectors = []
        return {
            "parsed": parsed,
            "query_vectors": vectors,
            "dropped_queries": dropped,
        }

    query_faq_node = _make_retrieval_node(Source.FAQ, "faq_results")
    query_amenities_node = _make_retrieval_node(Source.AMENITIES, "amenities_results")
    query_services_node = _make_retrieval_node(Source.SERVICES, "services_results")

    def merge_results_node(state: InfoState) -> dict[str, Any]:
        """Merge results from all sources and sort by score descending.

        All deduplicated results from FAQ, amenities, and services are passed
        to the LLM in score order. The LLM is instructed via the system prompt
        to present at most top_k cards, selecting the most relevant ones.

        Args:
            state: Current state with retrieval results.

        Returns:
            State patch with ``top_results`` populated, sorted by score.

        """
        faq = state.get("faq_results", [])
        amenities = state.get("amenities_results", [])
        services = state.get("services_results", [])
        # Counts only: an empty retrieval is a correct answer, and the count
        # is what lets an audit tell "nothing matched" from a bad reply.
        logger.info(
            "Info retrieval: faq=%d amenities=%d services=%d",
            len(faq),
            len(amenities),
            len(services),
        )
        all_results = [*faq, *amenities, *services]
        ranked = sorted(all_results, key=lambda x: x.score, reverse=True)
        return {"top_results": ranked[:max_context_items]}

    async def respond_node(state: InfoState) -> dict[str, Any]:
        """Generate the final response using retrieved context.

        Args:
            state: Current state with merged results.

        Returns:
            State patch with the LLM response appended to messages.

        """
        top_items = state.get("top_results", [])
        context_block = _build_context_block(top_items) + _not_searched_note(
            state.get("dropped_queries", []),
        )
        system_prompt = resources.get_system_prompt()
        try:
            response = await responder_llm.ainvoke(
                [
                    SystemMessage(
                        content=(f"{system_prompt}{context_block}"),
                    ),
                    *state["messages"],
                ],
            )
        except Exception as exc:
            _log_node_failure("respond", exc)
            raise
        return {"messages": [response]}

    graph = StateGraph(InfoState)
    graph.add_node("parse", parse_node)
    graph.add_node("query_faq", query_faq_node)
    graph.add_node("query_amenities", query_amenities_node)
    graph.add_node("query_services", query_services_node)
    graph.add_node("merge", merge_results_node)
    graph.add_node("respond", respond_node)

    graph.add_edge(START, "parse")
    graph.add_edge("parse", "query_faq")
    graph.add_edge("parse", "query_amenities")
    graph.add_edge("parse", "query_services")
    graph.add_edge("query_faq", "merge")
    graph.add_edge("query_amenities", "merge")
    graph.add_edge("query_services", "merge")
    graph.add_edge("merge", "respond")
    graph.add_edge("respond", END)

    return graph.compile()
