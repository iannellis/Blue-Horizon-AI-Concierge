"""Tests for `merge_items`, which combines per-item constraints into one filter set.

A bound survives only if every item has it, and then the loosest one is kept,
because one filter set serves every item's search.
"""

# ruff: noqa: S101, PLR2004

from __future__ import annotations

from blue_horizon.agents.information.models import ParsedItem, merge_items


class TestMergeItems:
    """Per-item constraints merge into the loosest bound every item shares."""

    def test_single_item_passes_through(self) -> None:
        """One item keeps its own query and constraints."""
        merged = merge_items([
            ParsedItem(query="massage", max_price=150, min_duration_minutes=60),
        ])

        assert merged.queries == ["massage"]
        assert merged.max_price == 150
        assert merged.min_duration_minutes == 60
        assert merged.max_duration_minutes is None

    def test_bounds_shared_by_all_items_keep_the_loosest(self) -> None:
        """Exact durations and floors keep the smallest min; caps the largest max."""
        merged = merge_items([
            ParsedItem(
                query="facial",
                min_duration_minutes=90,
                max_duration_minutes=90,
                max_price=100,
                max_notice_hours=2,
            ),
            ParsedItem(
                query="fitness class",
                min_duration_minutes=45,
                max_price=200,
                max_notice_hours=5,
            ),
        ])

        assert merged.queries == ["facial", "fitness class"]
        assert merged.min_duration_minutes == 45
        assert merged.max_duration_minutes is None
        assert merged.max_price == 200
        assert merged.max_notice_hours == 5

    def test_item_without_a_bound_clears_it(self) -> None:
        """An unconstrained item, such as a policy question, nulls every filter."""
        merged = merge_items([
            ParsedItem(
                query="lunch",
                max_price=40,
                max_duration_minutes=15,
                booking_required=False,
            ),
            ParsedItem(query="check-out time"),
        ])

        assert merged.model_dump(exclude={"queries"}) == dict.fromkeys(
            merged.model_dump(exclude={"queries"}),
        )

    def test_booking_kept_only_when_every_item_agrees(self) -> None:
        """Booking survives a unanimous value and clears on any disagreement."""
        agreed = merge_items([
            ParsedItem(query="yoga", booking_required=False),
            ParsedItem(query="pool", booking_required=False),
        ])
        mixed = merge_items([
            ParsedItem(query="yoga", booking_required=False),
            ParsedItem(query="pool", booking_required=True),
        ])

        assert agreed.booking_required is False
        assert mixed.booking_required is None
