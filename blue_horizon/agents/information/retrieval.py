"""SQL filter building for the information agent's pgvector retrieval."""

from __future__ import annotations

from psycopg import sql


def build_filters(  # noqa: PLR0913
    *,
    booking_required: bool | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    max_notice_hours: int | None = None,
    min_duration_minutes: int | None = None,
    max_duration_minutes: int | None = None,
) -> sql.Composable:
    """Build the SQL filter clause for amenity and service retrieval.

    All provided constraints are combined using logical AND. Each one tests
    a generated column of `info_docs`, so a row missing the field (NULL)
    never matches a constraint on it.

    Args:
        booking_required: If provided, filters on booking_required.
        min_price: Minimum price (inclusive).
        max_price: Maximum price (inclusive).
        max_notice_hours: Maximum notice hours a user can give (inclusive). Filters
            services whose required notice is at most this value.
        min_duration_minutes: Minimum duration minutes (inclusive).
        max_duration_minutes: Maximum duration minutes (inclusive).

    Returns:
        sql.Composable: The AND of the provided constraints, or TRUE when none
        are given.

    """
    bounds = [
        ("booking_required", "=", booking_required),
        ("price", ">=", min_price),
        ("price", "<=", max_price),
        ("min_notice_hours", "<=", max_notice_hours),
        ("duration", ">=", min_duration_minutes),
        ("duration", "<=", max_duration_minutes),
    ]
    conditions = [
        sql.SQL("{} {} {}").format(
            sql.Identifier(column), sql.SQL(op), sql.Literal(value),
        )
        for column, op, value in bounds
        if value is not None
    ]
    return sql.SQL(" AND ").join(conditions) if conditions else sql.SQL("TRUE")
