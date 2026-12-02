"""Booking agent package.

Re-exports only the names callers import through the package itself:

    from blue_horizon.agents.booking import BookingSqlResources, build_booking_agent
"""

from blue_horizon.agents.booking.db_utils import (
    assert_pool_is_read_only,
    check_credentials,
    fetch_rooms_metadata,
    make_pool,
)
from blue_horizon.agents.booking.factory import (
    build_booking_agent,
    database_unavailable_this_turn,
)
from blue_horizon.agents.booking.resources import BookingSqlResources
from blue_horizon.agents.booking.search import (
    SEARCH_TOOL_DESCRIPTION,
    build_search_args_model,
)
from blue_horizon.agents.booking.search_runner import search_rooms_with_retry

__all__ = [
    "SEARCH_TOOL_DESCRIPTION",
    "BookingSqlResources",
    "assert_pool_is_read_only",
    "build_booking_agent",
    "build_search_args_model",
    "check_credentials",
    "database_unavailable_this_turn",
    "fetch_rooms_metadata",
    "make_pool",
    "search_rooms_with_retry",
]
