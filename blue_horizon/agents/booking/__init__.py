"""Booking agent package.

Re-exports only the read-only search surface the MCP server imports. Nothing
here may import `write_ops`, directly or through `factory` or `resources`, so
the MCP server never loads the booking write path. Import those submodules
directly.
"""

from blue_horizon.agents.booking.db_utils import (
    RO_LABEL,
    assert_pool_is_read_only,
    check_credentials,
    fetch_rooms_metadata,
    make_pool,
)
from blue_horizon.agents.booking.search import (
    SEARCH_TOOL_DESCRIPTION,
    build_search_args_model,
)
from blue_horizon.agents.booking.search_runner import search_rooms_with_retry

__all__ = [
    "RO_LABEL",
    "SEARCH_TOOL_DESCRIPTION",
    "assert_pool_is_read_only",
    "build_search_args_model",
    "check_credentials",
    "fetch_rooms_metadata",
    "make_pool",
    "search_rooms_with_retry",
]
