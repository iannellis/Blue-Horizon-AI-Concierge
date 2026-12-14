"""Tests for eval/models.py.

Covers the parsing contract every evaluator relies on: unknown keys survive
via `extra="allow"`, a malformed list entry is dropped rather than failing
the whole list, `contexts_used` is filtered to non-empty strings, and
`ExampleTurn.reference` resolves its legacy alias chain.
"""

# ruff: noqa: S101

from __future__ import annotations

import pytest

from eval.core.models import ExampleTurn, ToolSummaryEntry, TurnOutput, validate_list

_MATCHING_COUNT = 3
_K_VALUE = 5
_LATENCY_MS = 42


@pytest.mark.parametrize(
    ("model", "data", "attr"),
    [
        (ToolSummaryEntry, {"tool": "search_rooms"}, "search_args"),
        (ToolSummaryEntry, {"tool": "search_rooms"}, "limit_note"),
        (TurnOutput, {}, "route_pred"),
        (ExampleTurn, {"user": "hi"}, "reference"),
        (ExampleTurn, {"user": "hi"}, "expected_filters"),
        (ExampleTurn, {"user": "hi"}, "expected_search"),
    ],
    ids=[
        "search_args",
        "limit_note",
        "route_pred",
        "reference",
        "expected_filters",
        "expected_search",
    ],
)
def test_absent_optional_field_is_none(
    model: type[ToolSummaryEntry | TurnOutput | ExampleTurn],
    data: dict[str, str],
    attr: str,
) -> None:
    """An optional field missing from the input parses to None.

    Args:
        model: Model class to parse with.
        data: Input lacking the field under test.
        attr: Name of the optional field.

    """
    assert getattr(model.model_validate(data), attr) is None


def test_empty_turn_output_has_empty_lists() -> None:
    """A TurnOutput with no keys parses to empty lists, not an error."""
    turn = TurnOutput()
    assert turn.tool_summary == []
    assert turn.contexts_used == []


class TestToolSummaryEntry:
    """ToolSummaryEntry declares the fields evaluators read, allows the rest."""

    def test_declared_fields_parse(self) -> None:
        """Declared fields are typed and attribute-accessible."""
        entry = ToolSummaryEntry.model_validate(
            {
                "tool": "search_rooms",
                "status": "error",
                "matching_count": _MATCHING_COUNT,
                "error_kind": "unavailable",
            },
        )
        assert entry.tool == "search_rooms"
        assert entry.status == "error"
        assert entry.matching_count == _MATCHING_COUNT
        assert entry.error_kind == "unavailable"

    def test_unknown_key_survives_as_extra(self) -> None:
        """A key the callback captures but this model doesn't declare survives."""
        entry = ToolSummaryEntry.model_validate(
            {"tool": "search_rooms", "input_keys": ["min_floor"]},
        )
        assert entry.input_keys == ["min_floor"]  # type: ignore[attr-defined]

    def test_search_fields_parse(self) -> None:
        """search_args and limit_note are typed."""
        entry = ToolSummaryEntry.model_validate(
            {
                "tool": "search_rooms",
                "search_args": {"min_floor": 20},
                "limit_note": "clamped",
            },
        )
        assert entry.search_args == {"min_floor": 20}
        assert entry.limit_note == "clamped"

    def test_model_dump_includes_extras(self) -> None:
        """model_dump() round-trips extras -- _judge.py's transcript relies on it."""
        entry = ToolSummaryEntry.model_validate({"tool": "search_rooms", "k": _K_VALUE})
        dumped = entry.model_dump(mode="json", exclude_none=True)
        assert dumped["k"] == _K_VALUE
        assert dumped["tool"] == "search_rooms"


class TestTurnOutput:
    """TurnOutput best-effort parses tool_summary and contexts_used."""

    def test_malformed_tool_summary_entry_is_dropped(self) -> None:
        """A tool_summary entry that fails validation is dropped, not fatal."""
        turn = TurnOutput.model_validate(
            {
                "tool_summary": [
                    {"tool": "query_faq", "status": "ok"},
                    "not a dict",
                    {"matching_count": "not a number"},
                ],
            },
        )
        assert len(turn.tool_summary) == 1
        assert turn.tool_summary[0].tool == "query_faq"

    def test_non_list_tool_summary_becomes_empty(self) -> None:
        """A non-list tool_summary value is treated as absent."""
        turn = TurnOutput.model_validate({"tool_summary": "oops"})
        assert turn.tool_summary == []

    def test_contexts_used_drops_none_and_empty_and_non_str(self) -> None:
        """contexts_used keeps only non-empty strings."""
        turn = TurnOutput.model_validate(
            {"contexts_used": [None, "good", "", 5, "also good"]},
        )
        assert turn.contexts_used == ["good", "also good"]

    def test_non_list_contexts_used_becomes_empty(self) -> None:
        """A non-list contexts_used value is treated as absent."""
        turn = TurnOutput.model_validate({"contexts_used": "oops"})
        assert turn.contexts_used == []

    def test_unknown_key_survives_as_extra(self) -> None:
        """A key not declared on TurnOutput round-trips via extra='allow'."""
        turn = TurnOutput.model_validate({"latency_ms": _LATENCY_MS})
        assert turn.latency_ms == _LATENCY_MS  # type: ignore[attr-defined]

    def test_routed_to_matches_any_step_of_a_split_route(self) -> None:
        """A split route counts for each of its steps and no others."""
        turn = TurnOutput(route_pred="booking+info")
        assert turn.routed_to("booking")
        assert turn.routed_to("info")
        assert not turn.routed_to("refuse")
        assert not TurnOutput().routed_to("booking")


class TestExampleTurn:
    """ExampleTurn parses its reference and typed labels."""

    def test_reference_direct_key(self) -> None:
        """The 'reference' key populates .reference directly."""
        turn = ExampleTurn.model_validate({"reference": "R1"})
        assert turn.reference == "R1"

    def test_expected_filters_present(self) -> None:
        """A turn with expected_filters keeps the raw per-topic dicts."""
        turn = ExampleTurn.model_validate(
            {"user": "hi", "expected_filters": [{"max_price": 150}, {}]},
        )
        assert turn.expected_filters == [{"max_price": 150}, {}]

    def test_expected_search_single_spec(self) -> None:
        """A single spec dict is kept as a dict."""
        spec = {"room_types": ["Deluxe"], "check_in": None}
        turn = ExampleTurn.model_validate({"user": "hi", "expected_search": spec})
        assert turn.expected_search == spec

    def test_expected_search_alternatives(self) -> None:
        """A list of alternative specs is kept as a list."""
        specs = [{"view_types": ["Ocean View"]}, {"view_types": ["Sea View"]}]
        turn = ExampleTurn.model_validate({"user": "hi", "expected_search": specs})
        assert turn.expected_search == specs

    def test_unknown_key_survives_as_extra(self) -> None:
        """A key not declared on ExampleTurn round-trips via extra='allow'."""
        turn = ExampleTurn.model_validate({"tags": ["info", "filters"]})
        assert turn.tags == ["info", "filters"]  # type: ignore[attr-defined]


class TestValidateList:
    """validate_list is the shared best-effort list parser."""

    @pytest.mark.parametrize("value", [None, []], ids=["none", "empty"])
    def test_none_or_empty_returns_empty(self, value: object) -> None:
        """None and an empty list both parse to an empty list."""
        assert validate_list(ToolSummaryEntry, value) == []
