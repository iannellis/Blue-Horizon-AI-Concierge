"""Domain models for the information RAG agent."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from collections.abc import Callable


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
    """State after the parse node: the parsed query and its embeddings.

    Attributes:
        parsed: Sub-queries and merged constraints, the summary the eval scores.
        items: The searched topics, each with the constraints its search uses.
        query_vectors: One embedding per item, shared by the three retrievers.
            Empty if embedding failed.

    """

    parsed: ParsedQuery
    items: list[ParsedItem]
    query_vectors: list[list[float]]


def merge_items(items: list[ParsedItem]) -> ParsedQuery:
    """Combine per-item constraints into one request-wide summary.

    Retrieval filters each item by its own constraints; this summary is what
    the eval compares with its labels. A bound survives only if every item has
    it, and where all items have one, the loosest is kept.

    Args:
        items: Parsed topics, each with its own constraints.

    Returns:
        ParsedQuery: One search string per item and the combined constraints.

    """
    booking = {item.booking_required for item in items}
    return ParsedQuery(
        queries=[item.query for item in items],
        booking_required=booking.pop() if len(booking) == 1 else None,
        min_price=_loosest(min, [item.min_price for item in items]),
        max_price=_loosest(max, [item.max_price for item in items]),
        max_notice_hours=_loosest(max, [item.max_notice_hours for item in items]),
        min_duration_minutes=_loosest(
            min, [item.min_duration_minutes for item in items],
        ),
        max_duration_minutes=_loosest(
            max, [item.max_duration_minutes for item in items],
        ),
    )


def _loosest[T: (int, float)](
    pick: Callable[[list[T]], T],
    values: list[T | None],
) -> T | None:
    """Return the loosest bound if every item has one, else None.

    Args:
        pick: ``min`` for lower bounds, ``max`` for upper bounds.
        values: One bound per item, None where the item has none.

    Returns:
        The picked bound, or None if any item lacks one.

    """
    present = [value for value in values if value is not None]
    return pick(present) if len(present) == len(values) else None
