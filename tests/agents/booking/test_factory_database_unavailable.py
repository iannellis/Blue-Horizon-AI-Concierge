"""Tests for `database_unavailable_this_turn`.

The booking dispatch node uses it to decide whether a booking turn that
returned normally must still be reported as failed. It reads `search_rooms`
results structurally, so these tests build the `ToolMessage` shape LangChain
produces for a dict-returning tool: the dict encoded as JSON.
"""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from blue_horizon.agents.booking.factory import database_unavailable_this_turn
from tests.agents._messages import search_result


class TestDatabaseUnavailableThisTurn:
    """Only an `unavailable` search result since the last guest message counts."""

    def test_unavailable_result_in_this_turn(self) -> None:
        """An unreachable database this turn is detected."""
        messages = [
            HumanMessage(content="Any suites free?"),
            search_result("unavailable"),
            AIMessage(content="Please try again shortly."),
        ]
        assert database_unavailable_this_turn(messages)

    def test_sql_error_is_not_an_outage(self) -> None:
        """A query error the model can rewrite is not reported as an outage."""
        messages = [
            HumanMessage(content="Any suites free?"),
            search_result("unexpected"),
            search_result(None),
            AIMessage(content="Suite 901 is free."),
        ]
        assert not database_unavailable_this_turn(messages)

    def test_outage_in_an_earlier_turn_is_ignored(self) -> None:
        """An outage before the latest guest message belongs to an earlier turn."""
        messages = [
            HumanMessage(content="Any suites free?"),
            search_result("unavailable"),
            AIMessage(content="Unavailable."),
            HumanMessage(content="How about now?"),
            search_result(None),
            AIMessage(content="Suite 901 is free."),
        ]
        assert not database_unavailable_this_turn(messages)

    def test_other_tools_and_non_json_content_are_ignored(self) -> None:
        """Only `search_rooms` results with a decodable JSON object are read."""
        messages = [
            HumanMessage(content="Show my bookings."),
            ToolMessage(
                content=json.dumps({"error_kind": "unavailable"}),
                name="list_my_bookings",
                tool_call_id="call-1",
            ),
            ToolMessage(content="not json", name="search_rooms", tool_call_id="call-2"),
        ]
        assert not database_unavailable_this_turn(messages)
