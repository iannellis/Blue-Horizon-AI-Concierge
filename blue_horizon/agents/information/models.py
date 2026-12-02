"""Domain models for the information RAG agent."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


class Source(StrEnum):
    """Enumeration of knowledge sources.

    Values correspond to:
        - Values of the ``info_docs`` table's ``source`` column
        - The ``source`` field in retrieval results

    """

    FAQ = "faq"
    AMENITIES = "amenities"
    SERVICES = "services"


class RetrievalItem(BaseModel):
    """Retrieval result containing text and metadata.

    Attributes:
        source: Origin source of the item (faq/amenities/services).
        metadata: Metadata payload associated with the node.
        text: Human-readable text for the node.
        score: Similarity score used for ranking.

    """

    source: Source = Field(..., description="Which retriever produced this item")
    metadata: dict[str, Any] = Field(
        ...,
        description="Metadata associated with the text",
    )
    text: str = Field(..., description="The item name and description")
    score: float = Field(..., description="Similarity score; higher is more relevant")


class ParsedQuery(BaseModel):
    """Structured interpretation of a user request for retrieval tools.

    This model captures one or more atomic search strings plus optional constraints
    that map directly to the amenity/service filter columns of ``info_docs``. The
    rules for setting each field live in the parser system prompt
    (``information_parser.txt``), not in these descriptions.
    """

    queries: list[str] = Field(
        ...,
        min_length=1,
        description="Short noun-phrase search strings, one per distinct topic.",
    )
    booking_required: bool | None = Field(
        default=None,
        description="Whether the matches must (True) or must not (False) need booking.",
    )
    min_price: float | None = Field(
        default=None,
        description="Minimum acceptable price in USD (inclusive).",
    )
    max_price: float | None = Field(
        default=None,
        description="Maximum acceptable price in USD (inclusive).",
    )
    max_notice_hours: int | None = Field(
        default=None,
        description="Most advance notice the user can give, in hours (inclusive).",
    )
    min_duration_minutes: int | None = Field(
        default=None,
        description="Minimum duration in minutes (inclusive).",
    )
    max_duration_minutes: int | None = Field(
        default=None,
        description="Maximum duration in minutes (inclusive).",
    )


class InfoState(MessagesState, total=False):
    """LangGraph state for the information DAG.

    Attributes:
        faq_results: Retrieved FAQ items.
        amenities_results: Retrieved amenity items.
        services_results: Retrieved service items.
        top_results: Merged items across sources, sorted by score.
        dropped_queries: Parsed sub-queries past `max_queries`, never searched.

    """

    faq_results: list[RetrievalItem]
    amenities_results: list[RetrievalItem]
    services_results: list[RetrievalItem]
    top_results: list[RetrievalItem]
    dropped_queries: list[str]


class ParsedState(InfoState):
    """State after the parse node: the parsed query and its embeddings.

    Attributes:
        parsed: Sub-queries and constraints parsed from the guest's message.
        query_vectors: One embedding per searched sub-query, shared by the
            three retrievers. Empty if embedding failed.

    """

    parsed: ParsedQuery
    query_vectors: list[list[float]]


