"""Prompt rendering for the booking agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from string import Template

    from blue_horizon.agents.booking.search import RoomsMetadata


def render_system_prompt(*, template: Template, meta: RoomsMetadata) -> str:
    """Render the system prompt template with runtime substitutions.

    Only the availability window is rendered, for the prompt's date rules.
    How to search, the searchable values, the top floor, and the result
    limits are all in the `search_rooms` tool schema and description
    (`search.py`), which an MCP client also sees.

    Args:
        template: String Template loaded from the booking prompt resource.
        meta: Rooms metadata supplying the date window.

    Returns:
        Rendered system prompt string with all placeholders substituted.

    """
    return template.safe_substitute(
        first_night=meta.first_night.isoformat(),
        last_night=meta.last_night.isoformat(),
        last_check_out=meta.last_check_out.isoformat(),
        first_month_day=f"{meta.first_night:%B} {meta.first_night.day}",
        first_year=meta.first_night.year,
        last_year=meta.last_night.year,
    )
