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


class ParsedItem(BaseModel):
    """One topic of the user's request with the constraints the user put on it.

    The rules for setting each field live in the parser system prompt
    (``information_parser.txt``), not in these descriptions.
    """

    query: str = Field(..., description="Short noun-phrase search string.")
    booking_required: bool | None = Field(
        default=None,
        description="Whether this item must (True) or must not (False) need booking.",
    )
    min_price: float | None = Field(
        default=None,
        description="Minimum acceptable price for this item in USD (inclusive).",
    )
    max_price: float | None = Field(
        default=None,
        description="Maximum acceptable price for this item in USD (inclusive).",
    )
    max_notice_hours: int | None = Field(
        default=None,
        description="Most advance notice the user can give for this item, in hours.",
    )
    min_duration_minutes: int | None = Field(
        default=None,
        description="Minimum duration of this item in minutes (inclusive).",
    )
    max_duration_minutes: int | None = Field(
        default=None,
        description="Maximum duration of this item in minutes (inclusive).",
    )


class ParsedRequest(BaseModel):
    """The parser's raw output: one entry per distinct topic."""

    items: list[ParsedItem] = Field(
        ...,
        min_length=1,
        description="One entry per distinct topic the user asks about.",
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
    """State after the parse node: the searched topics and their embeddings.

    Attributes:
        items: The searched topics, each with the constraints its search uses.
        query_vectors: One embedding per item, shared by the three retrievers.
            Empty if embedding failed.

    """

    items: list[ParsedItem]
    query_vectors: list[list[float]]

