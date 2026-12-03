"""Factory for building the information RAG agent DAG."""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from psycopg import sql

from blue_horizon.agents._llm import build_chat_model
from blue_horizon.agents.exceptions import OperationalError
from blue_horizon.agents.information.models import (
    InfoState,
    ParsedItem,
    ParsedRequest,
    ParsedState,
    RetrievalItem,
    Source,
)
from blue_horizon.agents.information.retrieval import build_filters

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable
    from langchain_openai import ChatOpenAI
    from langgraph.graph.state import CompiledStateGraph
    from pydantic import BaseModel

    from blue_horizon.agents.information.resources import InfoRagResources
    from blue_horizon.config import InfoRagConfig

logger = logging.getLogger(__name__)


def build_info_agent(
    *,
    resources: InfoRagResources,
    config: InfoRagConfig,
) -> CompiledStateGraph:
    """Build and return a compiled info retrieval agent graph.

    Wires together configuration, shared async retrieval resources, and
    prompt templates. The resulting agent performs a single retrieval round
    in a fixed DAG.

    Each node is a module-level function. Its dependencies are bound here with
    `functools.partial` as keyword-only arguments. LangGraph cannot infer a
    partial's input schema from its annotations, so the retrievers, which
    read the parse node's ``items`` and ``query_vectors``, name `ParsedState`
    explicitly.

    Args:
        resources: Shared async resources (read-only pool, embedding client).
        config: Parsed TOML configuration.

    Returns:
        CompiledStateGraph: A compiled LangGraph DAG for info retrieval.

    """
    parser_llm = build_chat_model(config.llm).with_structured_output(
        ParsedRequest, method="function_calling",
    )
    responder_llm = build_chat_model(config.llm)

    graph = StateGraph(InfoState)
    graph.add_node(
        "parse",
        partial(
            parse_node,
            resources=resources,
            parser_llm=parser_llm,
            max_queries=config.retrieval.max_queries,
        ),
    )
    for node_name, source, state_key in (
        ("query_faq", Source.FAQ, "faq_results"),
        ("query_amenities", Source.AMENITIES, "amenities_results"),
        ("query_services", Source.SERVICES, "services_results"),
    ):
        graph.add_node(
            node_name,
            partial(
                retrieval_node,
                resources=resources,
                source=source,
                state_key=state_key,
            ),
            input_schema=ParsedState,
        )
    graph.add_node(
        "merge",
        partial(
            merge_results_node,
            max_context_items=config.retrieval.max_context_items,
        ),
    )
    graph.add_node(
        "respond",
        partial(respond_node, resources=resources, responder_llm=responder_llm),
    )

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


async def parse_node(
    state: InfoState,
    *,
    resources: InfoRagResources,
    parser_llm: Runnable[LanguageModelInput, dict | BaseModel],
    max_queries: int,
) -> dict[str, Any]:
    """Parse the user request into sub-queries and constraints, then embed them.

    The parser extracts constraints per topic, and each kept item is
    searched with its own.

    Items past `max_queries` are cut from the search and kept in
    `dropped_queries` so the reply can name them. The kept items are
    embedded here, once, so the three retrievers share the vectors. If
    embedding fails, no vectors are passed on and every retriever returns
    nothing, as each would have had it embedded the queries itself.

    Args:
        state: Current info state with conversation messages.
        resources: Shared async resources, for the parser prompt and the
            embedding client.
        parser_llm: Model bound to the `ParsedRequest` structured output.
        max_queries: How many sub-queries to search; the rest are dropped.

    Returns:
        State patch with the kept items, their query vectors, and any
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
        items = request.items
    except Exception as exc:  # noqa: BLE001
        _log_node_failure("parse", exc)
        items = [ParsedItem(query=_latest_user_text(state["messages"]))]

    dropped = [item.query for item in items[max_queries:]]
    if dropped:
        # Counts only: the topics are the guest's own words.
        logger.info(
            "Info parse: searching %d of %d topics",
            max_queries,
            len(items),
        )
        items = items[:max_queries]
    try:
        vectors = await resources.embed_queries([item.query for item in items])
    except OperationalError as exc:
        logger.warning("Info query embedding failed: %s", exc)
        vectors = []
    return {
        "items": items,
        "query_vectors": vectors,
        "dropped_queries": dropped,
    }


def _log_node_failure(node_name: str, exc: Exception) -> None:
    """Log a node failure with traceback.

    Args:
        node_name: Name of the failing node.
        exc: Exception that was raised.

    """
    logger.error("Info DAG node %s failed", node_name, exc_info=exc)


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


async def retrieval_node(
    state: ParsedState,
    *,
    resources: InfoRagResources,
    source: Source,
    state_key: str,
) -> dict[str, Any]:
    """Retrieve one source for every embedded item, deduplicated by text.

    Registered once per information source. FAQ has no metadata filters;
    amenities and services search each item's vector with that item's own
    constraints, so a bound the user put on one topic never filters
    another. Results are merged, keeping the highest-scoring item when the
    same text is returned by multiple items.

    Args:
        state: Parsed state with the items and their query vectors.
        resources: Shared async resources, for the read-only search.
        source: Which source to query (FAQ, AMENITIES, or SERVICES).
        state_key: State dict key for the results (e.g. "faq_results").

    Returns:
        State patch with deduplicated results for the given source.

    """
    tool_name = f"query_{source.value}"
    pending = [
        resources.retrieve(
            source,
            vector,
            sql.SQL("TRUE")
            if source is Source.FAQ
            else build_filters(**item.model_dump(exclude={"query"})),
        )
        for item, vector in zip(
            state["items"], state["query_vectors"], strict=False,
        )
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


def merge_results_node(
    state: InfoState,
    *,
    max_context_items: int,
) -> dict[str, Any]:
    """Merge results from all sources and sort by score descending.

    All deduplicated results from FAQ, amenities, and services are passed
    to the LLM in score order. The LLM is instructed via the system prompt
    to present at most top_k cards, selecting the most relevant ones.

    Args:
        state: Current state with retrieval results.
        max_context_items: How many of the top-scoring results to keep.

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


async def respond_node(
    state: InfoState,
    *,
    resources: InfoRagResources,
    responder_llm: ChatOpenAI,
) -> dict[str, Any]:
    """Generate the final response using retrieved context.

    Args:
        state: Current state with merged results.
        resources: Shared async resources, for the responder system prompt.
        responder_llm: Chat model that writes the reply.

    Returns:
        State patch with the LLM response appended to messages.

    Raises:
        Exception: Whatever the responder model raised, re-raised after it
            is logged.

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
