"""Tests for information-agent retrieval helpers.

`build_filters` is a pure function returning a psycopg `Composable`; it is
rendered with `as_string()`, which needs no database connection.
"""

# ruff: noqa: S101

from blue_horizon.agents.information.retrieval import build_filters


def _render(**kwargs: float | bool) -> str:
    """Render `build_filters` output to a SQL string.

    Args:
        **kwargs: Keyword arguments forwarded to `build_filters`.

    Returns:
        str: The rendered SQL condition.

    """
    return build_filters(**kwargs).as_string(None)  # pyright: ignore[reportArgumentType]


class TestBuildFilters:
    """build_filters renders each constraint to the right column and operator."""

    def test_no_constraints_is_true(self) -> None:
        """With no constraints the condition is TRUE."""
        assert _render() == "TRUE"

    def test_booking_required_true(self) -> None:
        """booking_required=True renders an equality test against true."""
        assert _render(booking_required=True) == '"booking_required" = true'

    def test_booking_required_false(self) -> None:
        """booking_required=False renders false, not an omitted constraint."""
        assert _render(booking_required=False) == '"booking_required" = false'

    def test_price_bounds(self) -> None:
        """min_price and max_price map to inclusive bounds on price."""
        assert _render(min_price=10.0) == '"price" >= 10.0'
        assert _render(max_price=50.0) == '"price" <= 50.0'

    def test_notice_hours(self) -> None:
        """max_notice_hours maps to an upper bound on min_notice_hours."""
        assert _render(max_notice_hours=24) == '"min_notice_hours" <= 24'

    def test_duration_bounds(self) -> None:
        """Duration bounds map to inclusive bounds on duration."""
        assert _render(min_duration_minutes=30) == '"duration" >= 30'
        assert _render(max_duration_minutes=90) == '"duration" <= 90'

    def test_combined_constraints_joined_with_and(self) -> None:
        """Several constraints are joined with AND."""
        result = _render(booking_required=True, max_price=50.0)
        assert result == '"booking_required" = true AND "price" <= 50.0'
