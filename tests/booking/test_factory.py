"""Tests for `build_booking_agent()`.

These tests are deliberately DB-independent: `build_booking_agent()` never
touches either connection pool, it only decorates and schema-builds the
`@tool` closures and compiles the LangGraph agent around them. That
schema-building step is where two real bugs lived undetected until manual
verification caught them -- `RunnableConfig` imported only under
`TYPE_CHECKING` (raises `NameError` the first time a tool with a `config:
RunnableConfig` parameter is built) and a missing `Args:` entry in a
Google-style docstring (raises `ValueError: Found invalid Google-Style
docstring.`) -- so simply calling `build_booking_agent()` without it raising
is itself the regression test for both. The additional assertions below pin
down exactly what a correct build looks like, so a future variant of either
bug (e.g. on a newly added tool) fails loudly instead of silently shipping a
broken tool schema.
"""
# ruff: noqa: S101

from __future__ import annotations

import asyncio
import datetime as dt
import itertools
import json
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

import pytest
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from blue_horizon.agents.booking import (
    factory,
    proposal_pricing,
    queries,
    write_ops,
)
from blue_horizon.agents.booking.factory import build_booking_agent
from blue_horizon.agents.booking.search import build_search_args_model
from blue_horizon.config import BookingSqlConfig
from tests.booking._search_fixtures import (
    DEFAULT_RESULTS,
    MAX_RESULTS,
    MAX_ROOM_NUMBERS,
    make_rooms_metadata,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable
    from langgraph.graph.state import CompiledStateGraph
    from psycopg_pool import AsyncConnectionPool
    from pydantic import BaseModel

    from blue_horizon.agents.booking.resources import BookingSqlResources

# Every tool the factory is expected to expose to the model, and which of
# them carry a server-injected `config: RunnableConfig` parameter that must
# never appear in the model-facing schema.
_EXPECTED_TOOL_NAMES = frozenset({
    "search_rooms",
    "list_my_bookings",
    "propose_booking",
    "propose_cancellation",
    "propose_modification",
})
_TOOLS_WITH_INJECTED_CONFIG = frozenset({
    "list_my_bookings",
    "propose_booking",
    "propose_cancellation",
    "propose_modification",
})

_BOOKING_CONFIG_DICT: dict[str, Any] = {
    "llm": {
        "model": "gpt-5-mini",
        "reasoning_effort": "low",
        "timeout_s": 20.0,
        "max_retries": 2,
        "max_output_tokens": 8000,
    },
    "prompts": {
        "folder": "system_prompts",
        "system_prompt_filename": "rooms_sql_prompt.txt",
    },
    "agent": {
        "default_search_results": 4,
        "max_search_results": 15,
        "max_search_calls_per_turn": 4,
        "max_model_calls_per_turn": 8,
        "max_search_room_numbers": 10,
    },
    "db": {
        "pool": {
            "min_size": 0,
            "max_size": 10,
            "timeout_s": 10.0,
            "max_idle_s": 240.0,
            "reconnect_timeout_s": 30.0,
        },
        "retry": {"max_transient_retries": 1, "transient_retry_backoff_s": 0.15},
    },
    "proposals": {"ttl_s": 1800.0},
    "limits": {"max_room_nights_per_guest": 60, "room_night_window_hours": 24},
}


class _StubBookingSqlResources:
    """Stand-in for `BookingSqlResources` that never opens a DB connection.

    `build_booking_agent()` only calls `get_system_prompt()` and
    `get_search_args_model()` directly; every other resource
    (`search_rooms`, `write_pool`, `proposals`) is captured by
    closures that run inside a tool body, never during the build itself, so
    this stub does not need to implement them for these tests.

    """

    rooms_metadata = make_rooms_metadata()

    def get_system_prompt(self) -> str:
        """Return a fixed stand-in system prompt.

        Returns:
            A short fixed prompt string.

        """
        return "You are a test booking assistant."

    def get_search_args_model(self) -> type[BaseModel]:
        """Return a search argument model built from hand-made metadata.

        Returns:
            The `search_rooms` argument model.

        """
        return build_search_args_model(
            make_rooms_metadata(),
            max_room_numbers=MAX_ROOM_NUMBERS,
            default_results=DEFAULT_RESULTS,
            max_results=MAX_RESULTS,
        )


@pytest.fixture
def booking_config() -> BookingSqlConfig:
    """Build a minimal, valid `BookingSqlConfig` for factory tests.

    Returns:
        Parsed `BookingSqlConfig`.

    """
    return BookingSqlConfig.model_validate(_BOOKING_CONFIG_DICT)


@pytest.fixture(autouse=True)
def _dummy_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure `ChatOpenAI` construction never depends on a real API key.

    `build()` constructs a `ChatOpenAI` client but never calls it, so a
    syntactically valid dummy key is sufficient.

    Args:
        monkeypatch: Pytest fixture used to set the environment variable.

    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")


def _build_graph(booking_config: BookingSqlConfig) -> CompiledStateGraph:
    """Build the booking agent graph against the stub resources.

    Args:
        booking_config: Parsed booking configuration.

    Returns:
        The compiled LangGraph agent.

    """
    # _StubBookingSqlResources implements only what build_booking_agent()
    # actually calls (see its docstring); the cast documents that the
    # substitution is safe despite not structurally matching the real
    # BookingSqlResources.
    return build_booking_agent(
        config=booking_config,
        resources=cast("BookingSqlResources", _StubBookingSqlResources()),
    )


def _tools_by_name(graph: CompiledStateGraph) -> dict[str, Any]:
    """Extract the built `@tool` objects, keyed by name, from a compiled graph.

    Args:
        graph: A graph produced by `build_booking_agent()`.

    Returns:
        Mapping of tool name to the LangChain tool object.

    Raises:
        TypeError: If the "tools" node is not bound to a `ToolNode`.

    """
    bound = graph.nodes["tools"].bound
    if not isinstance(bound, ToolNode):
        msg = (
            f"Expected the 'tools' node to bind a ToolNode, got {type(bound).__name__}"
        )
        raise TypeError(msg)
    return bound.tools_by_name


def test_build_succeeds_and_exposes_expected_tools(
    booking_config: BookingSqlConfig,
) -> None:
    """`build()` compiles without error and exposes exactly the five tools.

    This is the regression test for both startup-blocking bugs: either one
    raises inside `build()`, before this assertion is ever reached.

    Args:
        booking_config: Parsed booking configuration fixture.

    """
    graph = _build_graph(booking_config)
    assert set(_tools_by_name(graph)) == _EXPECTED_TOOL_NAMES


def test_tool_schemas_exclude_server_injected_config(
    booking_config: BookingSqlConfig,
) -> None:
    """`config: RunnableConfig` never appears in a tool's model-facing schema.

    Args:
        booking_config: Parsed booking configuration fixture.

    """
    tools = _tools_by_name(_build_graph(booking_config))
    for name in _TOOLS_WITH_INJECTED_CONFIG:
        schema_properties = tools[name].args_schema.model_json_schema()["properties"]
        assert "config" not in schema_properties


def test_search_rooms_schema_is_typed_filters(
    booking_config: BookingSqlConfig,
) -> None:
    """`search_rooms` takes typed filters: no SQL, no injected config.

    Args:
        booking_config: Parsed booking configuration fixture.

    """
    tools = _tools_by_name(_build_graph(booking_config))
    schema = tools["search_rooms"].args_schema.model_json_schema()
    properties = schema["properties"]
    assert "query" not in properties
    assert "config" not in properties
    assert {"check_in", "check_out", "amenities", "view_types", "max_floor"} <= set(
        properties,
    )


def test_search_rooms_rejects_bad_arguments_as_a_result(
    booking_config: BookingSqlConfig,
) -> None:
    """Invalid arguments come back as an `invalid_arguments` result, not a raise.

    Args:
        booking_config: Parsed booking configuration fixture.

    """
    tools = _tools_by_name(_build_graph(booking_config))
    content = asyncio.run(
        tools["search_rooms"].ainvoke(
            {
                "type": "tool_call",
                "id": "call-1",
                "name": "search_rooms",
                "args": {"check_in": "2026-01-03", "check_out": "2026-01-06"},
            },
        ),
    ).content
    result = json.loads(content)
    assert result["status"] == "error"
    assert result["error_kind"] == "invalid_arguments"
    assert "2026-01-04" in result["error"]


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        (
            "propose_booking",
            {"rooms": [{
                "room_number": 429,
                "check_in": "2026-02-18", "check_out": "2026-02-20",
            }]},
        ),
        (
            "propose_modification",
            {"booking_id": 1, "changes": [{
                "booking_room_id": 1, "new_room_number": 429,
                "new_check_in": "2026-02-18", "new_check_out": "2026-02-20",
            }]},
        ),
    ],
)
def test_propose_tools_name_the_window_for_out_of_range_dates(
    booking_config: BookingSqlConfig, tool_name: str, args: dict[str, Any],
) -> None:
    """A wrong year is refused with the window, before any DB access.

    The stub has no pools, so reaching the database would raise instead.

    Args:
        booking_config: Parsed booking configuration fixture.
        tool_name: The `propose_*` tool under test.
        args: Model-supplied arguments with dates past the window.

    """
    tools = _tools_by_name(_build_graph(booking_config))
    result = asyncio.run(
        tools[tool_name].ainvoke(
            args, config={"configurable": {"customer_id": 1, "thread_id": "t"}},
        ),
    )
    assert result["status"] == "error"
    assert "out of range" in result["error"]
    assert "2026-01-03" in result["error"]


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("propose_booking", {"rooms": []}),
        ("propose_modification", {"booking_id": 1, "changes": []}),
        (
            "propose_booking",
            {"rooms": [{
                "room_number": 429,
                "check_in": "2027-02-30", "check_out": "2027-03-02",
            }]},
        ),
    ],
)
def test_propose_tools_return_invalid_arguments_to_the_model(
    booking_config: BookingSqlConfig, tool_name: str, args: dict[str, Any],
) -> None:
    """An empty request or an impossible date is a tool error, not a failed turn.

    Args:
        booking_config: Parsed booking configuration fixture.
        tool_name: The `propose_*` tool under test.
        args: Model-supplied arguments the tool schema rejects.

    """
    tools = _tools_by_name(_build_graph(booking_config))
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": tool_name, "args": args}],
    )
    # A one-node graph, since a bare `ToolNode` has no runtime to run in.
    graph = (
        StateGraph(MessagesState)
        .add_node("tools", ToolNode([tools[tool_name]]))
        .add_edge(START, "tools")
        .compile()
    )
    result = asyncio.run(
        graph.ainvoke(
            {"messages": [call]},
            config={"configurable": {"customer_id": 1, "thread_id": "t"}},
        ),
    )
    message = result["messages"][-1]
    assert isinstance(message, ToolMessage)
    assert message.status == "error"


def test_price_cancellation_refuses_a_repeated_room_stay() -> None:
    """A room-stay listed twice is refused before any dialog is priced.

    The pool is never touched, so `None` stands in for it.
    """
    stay = write_ops.PricedRoomStay(
        booking_room_id=5,
        room_id=1,
        room_number=101,
        check_in=dt.date(2026, 3, 1),
        check_out=dt.date(2026, 3, 4),
        total_amount=Decimal("300.00"),
    )
    booking = queries.BookingSummary(
        booking_id=1,
        status="confirmed",
        confirmation_number="BH000001",
        booked_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        cancelled_at=None,
        rooms=(stay,),
        total_amount=stay.total_amount,
    )
    trim: proposal_pricing.CancelRoomRequest = {
        "booking_room_id": 5, "new_check_out": dt.date(2026, 3, 2),
    }
    with pytest.raises(write_ops.BookingWriteError, match="only once"):
        asyncio.run(
            proposal_pricing.price_cancellation(
                cast("AsyncConnectionPool[Any]", None),
                booking=booking,
                rooms=[trim, trim],
            ),
        )


def test_every_tool_has_a_non_empty_description(
    booking_config: BookingSqlConfig,
) -> None:
    """Every tool built by the factory carries a non-empty model-facing description.

    `parse_docstring=True` derives this from each tool's Google-style
    docstring; an empty or missing description would mean the docstring
    failed to parse in a way that did not raise.

    Args:
        booking_config: Parsed booking configuration fixture.

    """
    tools = _tools_by_name(_build_graph(booking_config))
    for name, tool_obj in tools.items():
        assert tool_obj.description, f"{name} has no description"


class _LoopingChatModel(GenericFakeChatModel):
    """Fake model that answers every call with another tool call.

    `GenericFakeChatModel` has no `bind_tools`, which `create_agent` calls, so
    this subclass returns itself unchanged.

    """

    def bind_tools(
        self,
        tools: Sequence[Any],
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Accept the agent's tools without changing the model.

        Args:
            tools: The tools the agent binds. Ignored.
            **kwargs: Binding options. Ignored.

        Returns:
            This model.

        """
        del tools
        return self


def _endless_search_calls() -> Iterator[AIMessage]:
    """Yield `search_rooms` calls with arguments the tool rejects, forever.

    Yields:
        An assistant message holding one invalid `search_rooms` call.

    """
    for index in itertools.count():
        yield AIMessage(
            content="",
            tool_calls=[{
                "id": f"call-{index}",
                "name": "search_rooms",
                "args": {"check_in": "2026-01-03", "check_out": "2026-01-06"},
            }],
        )


def test_model_call_cap_fails_a_looping_turn(
    booking_config: BookingSqlConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that never stops calling tools fails at the model-call cap.

    The search cap alone does not stop it: refused searches return a result
    and the model is called again.

    Args:
        booking_config: Parsed booking configuration fixture.
        monkeypatch: Pytest fixture used to substitute the chat model.

    """
    model = _LoopingChatModel(messages=_endless_search_calls())
    monkeypatch.setattr(factory, "build_chat_model", lambda _cfg: model)
    graph = _build_graph(booking_config)
    with pytest.raises(ModelCallLimitExceededError) as exc_info:
        asyncio.run(graph.ainvoke({"messages": [HumanMessage("Find me a room")]}))
    assert exc_info.value.run_count == booking_config.agent.max_model_calls_per_turn
