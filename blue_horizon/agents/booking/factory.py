"""Factory for building the booking agent.

Every tool built here is read-only or propose-only. The one read tool,
`search_rooms`, takes typed filter values rather than SQL. Nothing the model calls
mutates `bookings`, `booking_rooms`, or `room_availability` -- that authority
belongs entirely to `blue_horizon.agents.booking.write_ops`, reached only
through a human confirming a proposal via `POST /v1/booking/confirm`.
`customer_id` and `thread_id` arrive through the injected `RunnableConfig`,
which LangChain excludes from the model-facing tool schema: the model can
neither see nor set them.
"""

from __future__ import annotations

# Kept out of the TYPE_CHECKING block despite TC003, for the same reason as
# `RunnableConfig` below: the request TypedDicts' `dt.date` fields are
# resolved at runtime when `@tool` builds each tool's schema.
import datetime as dt  # noqa: TC003
import json
import logging
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import HumanMessage, ToolMessage

# Kept out of the TYPE_CHECKING block despite TC002: `@tool` resolves its
# schema at runtime via `get_type_hints()`, which needs `RunnableConfig` to
# exist in this module's globals -- a TYPE_CHECKING-only import raises
# `NameError` the first time a tool with a `config: RunnableConfig`
# parameter is built.
from langchain_core.runnables import RunnableConfig  # noqa: TC002
from langchain_core.tools import StructuredTool, tool
from pydantic import Field

from blue_horizon.agents._llm import build_chat_model
from blue_horizon.agents.booking import (
    proposal_pricing,
    queries,
    serialization,
    write_ops,
)

# Kept out of the TYPE_CHECKING block despite TC001, for the same reason as
# `RunnableConfig` above: `@tool` resolves these annotations at runtime.
from blue_horizon.agents.booking.proposal_pricing import (  # noqa: TC001
    CancelRoomRequest,
    ModifyRoomRequest,
)
from blue_horizon.agents.booking.search import SEARCH_TOOL_DESCRIPTION
from blue_horizon.agents.booking.search_runner import sql_error_result

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.messages import BaseMessage
    from langgraph.graph.state import CompiledStateGraph
    from pydantic import ValidationError

    from blue_horizon.agents.booking.resources import BookingSqlResources
    from blue_horizon.config import BookingSqlConfig

logger = logging.getLogger(__name__)

_SEARCH_TOOL_NAME = "search_rooms"


class BookingRoomRequest(TypedDict):
    """One room, date-range request as supplied by the model.

    Attributes:
        room_number: Room the guest wants.
        check_in: First night of the stay, ISO ``YYYY-MM-DD``.
        check_out: Departure date, ISO ``YYYY-MM-DD``, exclusive of the final
            night.

    """

    room_number: int
    check_in: dt.date
    check_out: dt.date


def _identity_from_config(config: RunnableConfig) -> tuple[int, str]:
    """Read the server-injected customer and thread identity from tool config.

    Args:
        config: `RunnableConfig` LangChain injects into the tool call, never
            exposed to the model.

    Returns:
        tuple[int, str]: `(customer_id, thread_id)`.

    Raises:
        RuntimeError: If either value is missing, which indicates a wiring
            bug upstream (the API layer failed to set them), not a request
            the model could have caused.

    """
    configurable = config.get("configurable", {})
    customer_id = configurable.get("customer_id")
    thread_id = configurable.get("thread_id")
    if customer_id is None or thread_id is None:
        msg = "Booking tool invoked without a server-injected customer_id/thread_id."
        raise RuntimeError(msg)
    return customer_id, thread_id


def build_booking_agent(
    *,
    config: BookingSqlConfig,
    resources: BookingSqlResources,
) -> CompiledStateGraph:
    """Build and return a compiled booking agent.

    Args:
        config: Parsed configuration loaded from TOML.
        resources: Initialized resources instance.

    Returns:
        Compiled LangGraph agent.

    Raises:
        RuntimeError: If resources were not initialized.

    """
    system_prompt = resources.get_system_prompt()
    llm = build_chat_model(config.llm)
    search_args_model = resources.get_search_args_model()

    async def _search_rooms(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        """Run a room search with arguments LangChain has already validated.

        Args:
            **kwargs: The search arguments the model supplied.

        Returns:
            The result of `BookingSqlResources.search_rooms`.

        """
        return await resources.search_rooms(search_args_model.model_validate(kwargs))

    search_rooms = StructuredTool.from_function(
        coroutine=_search_rooms,
        name=_SEARCH_TOOL_NAME,
        description=SEARCH_TOOL_DESCRIPTION,
        args_schema=search_args_model,
        handle_validation_error=_invalid_arguments_result,
    )

    @tool(parse_docstring=True)
    async def list_my_bookings(config: RunnableConfig) -> dict[str, Any]:
        """List the current guest's bookings, including cancelled ones.

        Use this to find `booking_id` and `booking_room_id` values before
        proposing a cancellation or modification.

        Args:
            config: Server-injected identity, hidden from the model.

        Returns:
            Dict with key `bookings`: a list of booking summaries, each
            with `booking_id`, `status`, `confirmation_number`, `rooms`
            (each with `booking_room_id`, `room_number`, `check_in`,
            `check_out`, `total_amount`), and `total_amount`.

        """
        customer_id, _ = _identity_from_config(config)
        bookings = await queries.list_bookings(
            resources.get_write_pool(), customer_id=customer_id,
        )
        logger.info("list_my_bookings returned %d bookings", len(bookings))
        return {"bookings": [serialization.serialize_booking(b) for b in bookings]}

    @tool(parse_docstring=True)
    async def propose_booking(
        rooms: Annotated[list[BookingRoomRequest], Field(min_length=1)],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Price a booking and store it for the guest to review and confirm.

        This does not book anything. The application shows the guest a
        confirmation dialog built from the prices this call computes; the
        booking only happens if they click Confirm.

        Args:
            rooms: Rooms and date ranges to book.
            config: Server-injected identity, hidden from the model.

        Returns:
            Dict with `proposal_id` on success, or `status: "error"` and
            `error` if any requested night is unavailable, a room is
            requested twice for overlapping dates, or the booking would take
            the guest past the room-night limit.

        """
        customer_id, thread_id = _identity_from_config(config)
        try:
            proposal_pricing.require_bookable_dates(
                resources, [(r["check_in"], r["check_out"]) for r in rooms],
            )
            proposal_pricing.require_no_same_room_overlap(
                [(r["room_number"], r["check_in"], r["check_out"]) for r in rooms],
            )
            requests = [
                write_ops.RoomRequest(
                    room_id=await proposal_pricing.room_id_for_number(
                        resources.get_write_pool(), r["room_number"],
                    ),
                    room_number=r["room_number"],
                    check_in=r["check_in"],
                    check_out=r["check_out"],
                )
                for r in rooms
            ]
            priced = await write_ops.price_rooms(
                resources.get_write_pool(), requests,
            )
            await write_ops.check_room_night_limit(
                resources.get_write_pool(),
                customer_id=customer_id,
                limit=resources.room_night_limit,
                booking_id=None,
                nights_before=0,
                nights_after=sum(stay.nights for stay in priced),
            )
        except write_ops.BookingWriteError as exc:
            return _tool_refusal("propose_booking", exc)

        total = sum((stay.total_amount for stay in priced), Decimal("0.00"))
        summary = {
            "rooms": [serialization.serialize_priced_stay(stay) for stay in priced],
            "total": serialization.fmt_money(total),
        }
        proposal = resources.proposals.create(
            thread_id=thread_id,
            customer_id=customer_id,
            action="book",
            summary=summary,
            details=requests,
        )
        return {"proposal_id": proposal.proposal_id, "status": "proposed"}

    @tool(parse_docstring=True)
    async def propose_cancellation(
        booking_id: int,
        config: RunnableConfig,
        rooms: list[CancelRoomRequest] | None = None,
    ) -> dict[str, Any]:
        """Price a cancellation (or partial trim) and store it for review.

        This does not cancel anything. A stay can be cancelled outright
        (omit `rooms`) or shortened from either end. A gap in the middle
        of a stay is not supported.

        Args:
            booking_id: Booking to cancel or shrink, from
                `list_my_bookings`.
            config: Server-injected identity, hidden from the model.
            rooms: Per-room-stay trim instructions. Omit to cancel every
                room-stay on the booking outright.

        Returns:
            Dict with `proposal_id` on success, or `status: "error"` and
            `error` if the booking is not found or a trim is invalid.

        """
        customer_id, thread_id = _identity_from_config(config)
        try:
            booking = await proposal_pricing.find_owned_booking(
                resources.get_write_pool(),
                customer_id=customer_id,
                booking_id=booking_id,
            )
            (
                instructions,
                summary_rooms,
                total,
            ) = await proposal_pricing.price_cancellation(
                resources.get_write_pool(), booking=booking, rooms=rooms,
            )
        except write_ops.BookingWriteError as exc:
            return _tool_refusal("propose_cancellation", exc, booking_id=booking_id)

        summary = {"rooms": summary_rooms, "total": serialization.fmt_money(total)}
        proposal = resources.proposals.create(
            thread_id=thread_id,
            customer_id=customer_id,
            action="cancel",
            summary=summary,
            details=(booking_id, instructions),
        )
        return {"proposal_id": proposal.proposal_id, "status": "proposed"}

    @tool(parse_docstring=True)
    async def propose_modification(
        booking_id: int,
        changes: Annotated[list[ModifyRoomRequest], Field(min_length=1)],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Price a room/date change and store it for the guest to review.

        This does not change anything. Each room-stay is released and
        reacquired together: nothing changes unless every replacement is
        available.

        Args:
            booking_id: Booking to modify, from `list_my_bookings`.
            changes: Replacement room and date range for each room-stay
                being changed.
            config: Server-injected identity, hidden from the model.

        Returns:
            Dict with `proposal_id` on success, or `status: "error"` and
            `error` if the booking is not found, a replacement is
            unavailable, or the change would take the guest past the
            room-night limit.

        """
        customer_id, thread_id = _identity_from_config(config)
        try:
            proposal_pricing.require_bookable_dates(
                resources,
                [(c["new_check_in"], c["new_check_out"]) for c in changes],
            )
            booking = await proposal_pricing.find_owned_booking(
                resources.get_write_pool(),
                customer_id=customer_id,
                booking_id=booking_id,
            )
            (
                instructions,
                summary_changes,
                total,
            ) = await proposal_pricing.price_modification(
                resources.get_write_pool(), booking=booking, changes=changes,
            )
            await write_ops.check_room_night_limit(
                resources.get_write_pool(),
                customer_id=customer_id,
                limit=resources.room_night_limit,
                booking_id=booking_id,
                nights_before=proposal_pricing.room_nights(booking, []),
                nights_after=proposal_pricing.room_nights(booking, instructions),
            )
        except write_ops.BookingWriteError as exc:
            return _tool_refusal("propose_modification", exc, booking_id=booking_id)

        summary = {"changes": summary_changes, "total": serialization.fmt_money(total)}
        proposal = resources.proposals.create(
            thread_id=thread_id,
            customer_id=customer_id,
            action="modify",
            summary=summary,
            details=(booking_id, instructions),
        )
        return {"proposal_id": proposal.proposal_id, "status": "proposed"}

    # Typed as a list of `AgentMiddleware[Any, Any]` because the two
    # middlewares carry different state types, which pyright cannot unify.
    middleware: list[AgentMiddleware[Any, Any]] = [
        # Bounds a turn's search cost in code, not only in the prompt. Calls
        # past the limit get an error result and the model must answer.
        ToolCallLimitMiddleware(
            tool_name=_SEARCH_TOOL_NAME,
            run_limit=config.agent.max_search_calls_per_turn,
            exit_behavior="continue",
        ),
        # Bounds the whole loop, which the search cap does not: refused
        # searches and the other tools each cost another model call. "error"
        # fails the turn; "end" would send the guest a canned limit message
        # as if it were the reply.
        ModelCallLimitMiddleware(
            run_limit=config.agent.max_model_calls_per_turn,
            exit_behavior="error",
        ),
    ]
    return create_agent(
        model=llm,
        tools=[
            search_rooms,
            list_my_bookings,
            propose_booking,
            propose_cancellation,
            propose_modification,
        ],
        system_prompt=system_prompt,
        middleware=middleware,
    )


def _invalid_arguments_result(exc: ValidationError) -> str:
    """Turn rejected search arguments into a result the model can act on.

    Args:
        exc: The validation failure LangChain caught before the search ran.

    Returns:
        A JSON `search_rooms` error result with ``error_kind`` set to
        ``"invalid_arguments"`` and one line per problem.

    """
    problems = "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or 'arguments'}: {err['msg']}"
        for err in exc.errors()
    )
    logger.info("search_rooms rejected arguments: %s", problems)
    return json.dumps(
        sql_error_result(
            f"Invalid search arguments. {problems}", error_kind="invalid_arguments",
        ),
    )


def database_unavailable_this_turn(messages: Sequence[BaseMessage]) -> bool:
    """Report whether this turn's `search_rooms` found the database unreachable.

    Scans back from the end of the history to the most recent
    `HumanMessage`, so an outage in an earlier turn is not counted again. A
    `search_rooms` result reaches the history as a `ToolMessage` whose content is
    the tool's return dict encoded as JSON. Its `error_kind` is what is
    checked, never the model's prose.

    Args:
        messages: Message history returned by the booking agent.

    Returns:
        bool: True if any `search_rooms` result since the last guest message
        carries ``error_kind == "unavailable"``.

    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return False
        if (
            isinstance(message, ToolMessage)
            and message.name == _SEARCH_TOOL_NAME
            and _error_kind(message.content) == "unavailable"
        ):
            return True
    return False


def _error_kind(content: object) -> object:
    """Read `error_kind` from a `search_rooms` tool message's JSON content.

    Args:
        content: The tool message content.

    Returns:
        object: The decoded `error_kind`, or None if the content is not a
        JSON object carrying one.

    """
    if not isinstance(content, str):
        return None
    try:
        payload = json.loads(content)
    except ValueError:
        return None
    return payload.get("error_kind") if isinstance(payload, dict) else None


def _tool_refusal(
    tool_name: str,
    exc: write_ops.BookingWriteError,
    *,
    booking_id: int | None = None,
) -> dict[str, Any]:
    """Log a `propose_*` tool's refusal and build the result the model sees.

    A refusal that names a `booking_id` the guest does not own is how a
    model reaching for another guest's reservation shows up, so the id the
    model supplied is logged even though the model-facing message omits it.

    Args:
        tool_name: The refusing tool, such as ``"propose_booking"``.
        exc: The refusal raised while pricing the proposal.
        booking_id: The booking the model named, for tools that take one.

    Returns:
        dict[str, Any]: ``{"status": "error", "error": str(exc)}``.

    """
    logger.info(
        "%s refused: booking_id=%s reason=%r", tool_name, booking_id, str(exc),
    )
    return {"status": "error", "error": str(exc)}
