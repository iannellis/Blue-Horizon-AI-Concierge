"""The MCP server's own wiring, against a real database.

The search, its retry, and the read-only probe are tested in `tests/booking/`.
These tests cover what only `mcp_server/mcp_booking.py` decides: that it
exposes `search_rooms` and nothing else, that the room count caps a request,
that a failed search returns the server's own message, and that startup
refuses a role that can write.

The module checks credentials and reads room metadata when imported, so it is
imported inside a fixture rather than at the top of this file: a skipped run
then never touches the database. Run with the `_EVAL` variables set so
`tests/conftest.py` points it at the Development branch, never Production.
"""

# ruff: noqa: S101

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from fastmcp import Client

from blue_horizon.agents.booking import search_runner
from blue_horizon.agents.exceptions import ConfigurationError
from tests.selector_loop import run_on_selector_loop

if TYPE_CHECKING:
    from types import ModuleType

    from fastmcp.client.client import CallToolResult

pytestmark = pytest.mark.db_integration


@pytest.fixture(scope="module")
def server() -> ModuleType:
    """Import the MCP server module once, after conftest has set the URLs.

    Returns:
        ModuleType: The imported `mcp_server.mcp_booking` module.

    """
    return importlib.import_module("mcp_server.mcp_booking")


def _call_search(server: ModuleType, args: dict[str, Any]) -> CallToolResult:
    """Call `search_rooms` through an in-memory MCP client.

    The client runs the server's real lifespan, so the call goes through the
    read-only pool and the startup probe like a deployed one.

    Args:
        server: The imported `mcp_server.mcp_booking` module.
        args: The search filters, sent as the tool's ``args`` parameter.

    Returns:
        CallToolResult: The tool's result.

    """

    async def call() -> CallToolResult:
        async with Client(server.mcp) as client:
            return await client.call_tool("search_rooms", {"args": args})

    return run_on_selector_loop(call())


def _list_tools(server: ModuleType) -> list[Any]:
    """List the tools an in-memory MCP client sees.

    Args:
        server: The imported `mcp_server.mcp_booking` module.

    Returns:
        list[Any]: The server's tools, as the client receives them.

    """

    async def list_tools() -> list[Any]:
        async with Client(server.mcp) as client:
            return await client.list_tools()

    return run_on_selector_loop(list_tools())


class TestToolSurface:
    """What a client can see and ask for."""

    def test_exposes_only_search_rooms(self, server: ModuleType) -> None:
        """A second tool would be callable by any client, so there is one.

        Args:
            server: The imported `mcp_server.mcp_booking` module.

        """
        assert [tool.name for tool in _list_tools(server)] == ["search_rooms"]

    def test_room_count_caps_room_numbers(self, server: ModuleType) -> None:
        """A client can name every room, and no more.

        Args:
            server: The imported `mcp_server.mcp_booking` module.

        """
        (tool,) = _list_tools(server)
        properties = tool.input_schema["properties"]["args"]["properties"]
        room_numbers = _non_null_branch(properties["room_numbers"])

        assert room_numbers["maxItems"] == server.room_count

    def test_room_count_caps_rooms_returned(self, server: ModuleType) -> None:
        """A `limit` above the room count is clamped to it, with a note.

        `limit` has no schema maximum: the search clamps it, so this checks
        the rooms a client actually gets back.

        Args:
            server: The imported `mcp_server.mcp_booking` module.

        """
        limit = server.room_count + 50
        content = _call_search(server, {"limit": limit}).structured_content

        assert content is not None
        assert content["status"] == "ok"
        assert len(content["rooms"]) == server.room_count
        assert "limit_note" in content


def _non_null_branch(prop: dict[str, Any]) -> dict[str, Any]:
    """Return the non-null branch of an optional property's schema.

    Args:
        prop: A property schema, either plain or ``anyOf`` with ``null``.

    Returns:
        dict[str, Any]: The schema of the property's non-null value.

    """
    branches = [b for b in prop.get("anyOf", [prop]) if b.get("type") != "null"]
    (branch,) = branches
    return branch


class TestSearch:
    """A search through the MCP protocol, as a client makes one."""

    def test_failed_search_returns_the_servers_own_message(
        self, server: ModuleType, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failure carries text a client's own prompt can act on.

        The booking agent's ``DATABASE_UNAVAILABLE`` marker is keyed off by
        its system prompt, which an MCP client has never seen.

        Args:
            server: The imported `mcp_server.mcp_booking` module.
            monkeypatch: Pytest fixture for patching the search attempt.

        """
        async def broken_search(*_args: object, **_kwargs: object) -> None:
            msg = "simulated server bug"
            raise RuntimeError(msg)

        monkeypatch.setattr(search_runner, "_search_once", broken_search)

        content = _call_search(server, {}).structured_content

        assert content is not None
        assert content["status"] == "error"
        assert content["error_kind"] == "unexpected"
        assert content["error"] == server._SEARCH_FAILURE_MESSAGE  # noqa: SLF001


class TestStartup:
    """The lifespan's guard on the pool it opens."""

    def test_refuses_a_writable_role_and_stops_log_shipping(
        self, server: ModuleType, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pointing the server at a role that can write stops it booting.

        Uses the real read-write URL, so the probe write genuinely succeeds.
        Log shipping must still stop, or its worker outlives the server.

        Args:
            server: The imported `mcp_server.mcp_booking` module.
            monkeypatch: Pytest fixture for patching the URL and log
                shipping.

        """
        stop_log_shipping = MagicMock()
        # conftest skips this test unless the eval read-write URL is set.
        monkeypatch.setattr(server, "sql_ro_url", os.environ["PGSQL_RW_DB_URL"])
        monkeypatch.setattr(server, "stop_log_shipping", stop_log_shipping)

        async def start() -> None:
            async with server.lifespan(server.mcp):
                pytest.fail("the server started on a writable role")

        with pytest.raises(ConfigurationError):
            run_on_selector_loop(start())
        stop_log_shipping.assert_called_once_with()
