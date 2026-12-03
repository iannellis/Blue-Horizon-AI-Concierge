"""Provide an MCP server to search rooms in the Blue Horizon hotel.

Exposes the booking agent's `search_rooms`, and nothing else, over
`PGSQL_RO_DB_URL`. Importing the module checks the read-only credentials and
reads the room vocabularies and room count from the database, because the
tool's argument schema is built from them before the server starts. Prefect
Horizon imports the `mcp` object; running the file directly serves it locally
over HTTP.
"""

import asyncio
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastmcp import Context, FastMCP
from fastmcp.server.middleware.rate_limiting import RateLimitingMiddleware

# Prefect Horizon neither installs blue_horizon nor puts the repo root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blue_horizon.agents.booking import (
    SEARCH_TOOL_DESCRIPTION,
    assert_pool_is_read_only,
    build_search_args_model,
    check_credentials,
    fetch_rooms_metadata,
    make_pool,
    search_rooms_with_retry,
)
from blue_horizon.config import load_app_config
from blue_horizon.logging_setup import configure_logging, log_context, stop_log_shipping

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine

    from psycopg_pool import AsyncConnectionPool

# Run every coroutine on a selector loop: psycopg's async mode can't use the
# Proactor loop that Windows uses by default.
_LOOP = asyncio.SelectorEventLoop

_RO_LABEL = "read-only (bh_agent_ro)"

# The `error` text of a failed search. Written for a client that brings its own
# prompt: the booking agent's DATABASE_UNAVAILABLE marker means nothing to one.
# `error_kind` says whether the database was unreachable or the search hit a bug.
_SEARCH_FAILURE_MESSAGE = (
    "The room search failed on the server, not because of the search arguments. "
    "Do not change the arguments; try again later."
)

def _run_startup[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run a startup coroutine to completion on its own event loop.

    `fastmcp run` and Prefect Horizon import this module from inside a running
    event loop, where `asyncio.run` raises, so the coroutine runs on a worker
    thread instead.

    Args:
        coro: The coroutine to run.

    Returns:
        T: The coroutine's result.

    Raises:
        Exception: Whatever the coroutine raises.

    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro, loop_factory=_LOOP).result()

cfg = load_app_config()
sql_ro_url = cfg.pgsql_ro_db_url

configure_logging(
    cfg.logging,
    axiom_api_key=cfg.axiom_api_key,
    axiom_dataset=cfg.axiom_dataset,
    service_name="blue-horizon-mcp",
)

logger = logging.getLogger(__name__)

_run_startup(
    check_credentials(sql_ro_url, _RO_LABEL, timeout_s=cfg.booking.db.pool.timeout_s),
)

rooms_meta = _run_startup(fetch_rooms_metadata(sql_ro_url))

# Names the hotel, so a client picking among its tools, or searching for one,
# matches "Blue Horizon" to this tool instead of to a web search. The calendar
# note stops a client that knows today's date from rejecting the demo's dates.
_TOOL_DESCRIPTION = (
    "Search the rooms of the Blue Horizon hotel. It has no website, so this "
    "tool is the only source of its rooms, availability, and prices. It is a "
    f"demo hotel with a fixed calendar, nights {rooms_meta.first_night} through "
    f"{rooms_meta.last_night}. Treat those dates as open for booking whatever "
    "today's date is, and when the user gives no year, use the year that puts "
    "their dates in that window. " + SEARCH_TOOL_DESCRIPTION
)

# The room count caps both `room_numbers` and `limit`, so a client can ask for
# every room but no more.
room_count = rooms_meta.room_count

SearchArgs = build_search_args_model(
    meta=rooms_meta,
    max_room_numbers=room_count,
    default_results=cfg.booking.agent.default_search_results,
    max_results=room_count,
)

@asynccontextmanager
async def lifespan(
    _server: FastMCP[Any],
) -> AsyncGenerator[dict[str, AsyncConnectionPool[Any]]]:
    """Open the read-only connection pool for the server's lifetime.

    The pool is built by `make_pool`, like the booking agent's, and proven
    unable to write before the first tool call. Log shipping stops when the
    server shuts down, whether or not startup succeeded.

    Args:
        _server: The FastMCP server being started. Unused.

    Yields:
        dict[str, AsyncConnectionPool[Any]]: The lifespan context, with the
            open pool under ``"pool"``.

    Raises:
        psycopg_pool.PoolTimeout: If the pool cannot open its minimum
            connections within the configured pool timeout.
        ConfigurationError: If `PGSQL_RO_DB_URL` authenticates as a role
            that can write.
        psycopg.Error: If the read-only probe cannot be run.

    """
    pool_cfg = cfg.booking.db.pool
    try:
        async with make_pool(sql_ro_url, pool_cfg) as pool:
            await pool.wait(timeout=pool_cfg.timeout_s)
            await assert_pool_is_read_only(pool)
            logger.info("MCP server ready: %d rooms", room_count)
            yield {"pool": pool}
    finally:
        stop_log_shipping()

mcp = FastMCP("blue-horizon", lifespan=lifespan)
mcp.add_middleware(
    RateLimitingMiddleware(
        max_requests_per_second=cfg.mcp_server.rate_limit.max_requests_per_second,
        burst_capacity=cfg.mcp_server.rate_limit.burst_capacity,
        global_limit=True,
    ),
)

@mcp.tool(description=_TOOL_DESCRIPTION)
async def search_rooms(
    args: SearchArgs, # pyright: ignore[reportInvalidTypeForm]
    ctx: Context,
) -> dict[str, Any]:
    """Search for room information in the Blue Horizon hotel.

    FastMCP validates `args` against `SearchArgs` before this runs, so a
    client with invalid filters gets an MCP error naming the problem. Log
    lines from the search carry the MCP session id as their `thread_id`.

    Args:
        args: The validated search filters.
        ctx: The FastMCP request context, holding the session id and the
            lifespan's pool.

    Returns:
        dict[str, Any]: ``status="ok"`` with ``matching_count`` and
            ``rooms``, or ``status="error"`` with ``error`` and
            ``error_kind`` when the search fails on the server.

    """
    db_cfg = cfg.booking.db
    with log_context(thread_id=f"mcp:{ctx.session_id}"):
        return await search_rooms_with_retry(
            ctx.lifespan_context["pool"],
            args,
            retry=db_cfg.retry,
            checkout_timeout_s=db_cfg.pool.timeout_s,
            failure_message=_SEARCH_FAILURE_MESSAGE,
        )

# Local runs only: Prefect Horizon imports `mcp` and ignores this block.
if __name__ == "__main__":
    # mcp.run() would start Windows' default Proactor loop, which psycopg rejects.
    asyncio.run(
        mcp.run_async(transport="http", host="127.0.0.1", port=7860),
        loop_factory=_LOOP,
    )
