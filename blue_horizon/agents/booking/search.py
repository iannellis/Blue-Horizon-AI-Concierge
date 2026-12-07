"""Typed room search: the only way the booking model reads the rooms tables.

The model never writes SQL. It fills in a typed argument model whose allowed
values come from the database at startup, and this module runs one of two
fixed, parameterized queries with those values. Every result is bounded: the
model may ask for a number of rooms, but no more than a fixed maximum come
back, each with a fixed set of fields, plus a `matching_count` so "how many"
questions need no second query.

Nothing here imports LangChain, so a transport other than the booking agent's
tool-calling loop (an MCP server, for example) can wrap the same functions.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal

from psycopg import sql
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, create_model, model_validator

from blue_horizon.agents.booking.serialization import fmt_money

if TYPE_CHECKING:
    from collections.abc import Sequence

    from psycopg import AsyncConnection

SortBy = Literal[
    "price",
    "price_desc",
    "floor",
    "floor_desc",
    "square_feet",
    "square_feet_desc",
    "room_number",
    "room_number_desc",
]


@dataclass(frozen=True)
class RoomsMetadata:
    """Search vocabulary and bounds read from the database at startup.

    Attributes:
        enum_values: Mapping of Postgres enum type name to its values.
        amenities: Sorted union of basic and additional amenity values.
        view_types: Sorted distinct view type values.
        room_count: Number of rooms in the hotel.
        min_floor: Lowest floor in the hotel.
        max_floor: Highest (top) floor in the hotel.
        first_night: Earliest night with availability data.
        last_night: Latest night with availability data.

    """

    enum_values: dict[str, list[str]]
    amenities: tuple[str, ...]
    view_types: tuple[str, ...]
    room_count: int
    min_floor: int
    max_floor: int
    first_night: dt.date
    last_night: dt.date

    @property
    def last_check_out(self) -> dt.date:
        """Return the latest valid check-out date.

        Returns:
            The day after `last_night`, since check-out is exclusive.

        """
        return self.last_night + dt.timedelta(days=1)


class SearchArgsBase(BaseModel):
    """Base of every model `build_search_args_model` returns.

    The fields themselves are added at runtime, because their allowed values
    come from the database. What the base adds is the result cap, as a class
    attribute rather than a field: a field would appear in the JSON schema
    and be settable by the caller, and the cap is policy, not an argument.
    Keeping it on the model means the number quoted in `limit`'s description
    and the number `run_room_search` enforces cannot drift apart.

    Attributes:
        max_results: Most rooms one search returns, whatever `limit` asks
            for. Set by `build_search_args_model`; unset on this base.
        limit: Rooms requested. Declared here for type checkers only; the
            field itself is defined by `build_search_args_model`.

    """

    max_results: ClassVar[int]

    if TYPE_CHECKING:
        limit: int


# Room columns every search returns. Internal identifiers, the room-level
# status, rate columns, and renovation dates are deliberately absent.
_ROOM_COLUMNS: Final = sql.SQL("""
    r.room_number,
    r.floor,
    r.type::text AS type,
    r.bed_type::text AS bed_type,
    r.max_occupancy,
    r.square_feet,
    r.view_type AS view_types,
    array_remove(
        COALESCE(r.basic_amenities, '{}') || COALESCE(r.additional_amenities, '{}'),
        NULL
    ) AS amenities,
    r.accessibility AS accessible,
    COUNT(*) OVER () AS matching_count""")

# Each optional filter is a no-op when its parameter is NULL.
_ROOM_FILTERS: Final = sql.SQL("""
    (%(room_numbers)s::int[] IS NULL
        OR r.room_number = ANY(%(room_numbers)s::int[]))
    AND (%(room_types)s::text[] IS NULL OR r.type::text = ANY(%(room_types)s::text[]))
    AND (%(bed_types)s::text[] IS NULL
        OR r.bed_type::text = ANY(%(bed_types)s::text[]))
    AND (%(amenities)s::text[] IS NULL
        OR COALESCE(r.basic_amenities, '{}') || COALESCE(r.additional_amenities, '{}')
            @> %(amenities)s::text[])
    AND (%(view_types)s::text[] IS NULL OR r.view_type && %(view_types)s::text[])
    AND (%(min_floor)s::int IS NULL OR r.floor >= %(min_floor)s::int)
    AND (%(max_floor)s::int IS NULL OR r.floor <= %(max_floor)s::int)
    AND (%(min_occupancy)s::int IS NULL OR r.max_occupancy >= %(min_occupancy)s::int)
    AND (%(max_occupancy)s::int IS NULL OR r.max_occupancy <= %(max_occupancy)s::int)
    AND (%(min_square_feet)s::int IS NULL
        OR r.square_feet >= %(min_square_feet)s::int)
    AND (%(max_square_feet)s::int IS NULL
        OR r.square_feet <= %(max_square_feet)s::int)
    AND (%(accessible)s::boolean IS NULL
        OR r.accessibility = %(accessible)s::boolean)""")

# A room qualifies for a stay only when every night in [check_in, check_out)
# is Available and priced. UNIQUE(room_id, date) makes COUNT(*) the night count.
# MATERIALIZED stops the planner inlining the CTE into a nested loop that
# re-aggregates room_availability once per candidate room: 630 ms against
# 22 ms for a three-night top-floor search.
_DATED_SEARCH_SQL: Final = sql.SQL("""
WITH stay AS MATERIALIZED (
    SELECT
        ra.room_id,
        COUNT(*) AS nights,
        SUM(ra.price) AS total_price,
        MIN(ra.price) AS min_price,
        MAX(ra.price) AS max_price
    FROM room_availability AS ra
    WHERE ra.date >= %(check_in)s::date
        AND ra.date < %(check_out)s::date
        AND ra.status = 'Available'
        AND ra.price IS NOT NULL
    GROUP BY ra.room_id
    HAVING COUNT(*) = %(check_out)s::date - %(check_in)s::date
)
SELECT {columns}, s.nights, s.total_price
FROM rooms AS r
JOIN stay AS s ON s.room_id = r.room_id
WHERE {filters}
    AND (%(min_nightly_price)s::numeric IS NULL
        OR s.min_price >= %(min_nightly_price)s::numeric)
    AND (%(max_nightly_price)s::numeric IS NULL
        OR s.max_price <= %(max_nightly_price)s::numeric)
ORDER BY {order_by}
LIMIT %(limit)s""")

_UNDATED_SEARCH_SQL: Final = sql.SQL("""
SELECT {columns}
FROM rooms AS r
WHERE {filters}
ORDER BY {order_by}
LIMIT %(limit)s""")

# Sort key to (ascending, descending) ORDER BY term. square_feet is nullable,
# and Postgres puts NULLs first under DESC, so its descending term says
# NULLS LAST to keep unknown sizes at the end either way.
_SORT_TERMS: Final[dict[str, tuple[sql.SQL, sql.SQL]]] = {
    "price": (sql.SQL("s.total_price"), sql.SQL("s.total_price DESC")),
    "floor": (sql.SQL("r.floor"), sql.SQL("r.floor DESC")),
    "square_feet": (
        sql.SQL("r.square_feet"),
        sql.SQL("r.square_feet DESC NULLS LAST"),
    ),
    "room_number": (sql.SQL("r.room_number"), sql.SQL("r.room_number DESC")),
}

# (lower bound, upper bound) argument pairs that must not cross.
_RANGE_BOUNDS: Final = (
    ("min_floor", "max_floor"),
    ("min_occupancy", "max_occupancy"),
    ("min_square_feet", "max_square_feet"),
    ("min_nightly_price", "max_nightly_price"),
)

# How to use the search, for any caller. It lives here rather than in a system
# prompt because an MCP client brings its own prompt; `booking.txt` keeps only
# the concierge's own policy.
SEARCH_TOOL_DESCRIPTION: Final = (
    "Search the hotel's rooms. With check_in and check_out, returns only rooms "
    "free and priced for every night of the stay, with the stay's total price. "
    "Without dates, searches room attributes in general. Returns matching_count "
    "(every matching room) and a few example rooms, or up to `limit` rooms, so "
    "use matching_count to answer 'how many' questions. When the user refines "
    "or re-sorts earlier results ('of those', 'only the cheaper ones'), search "
    "again with the earlier search's filters and dates plus the new one, not "
    "by the room numbers already shown. An empty result is a "
    "valid answer: say no rooms matched, and offer to relax a filter. An "
    "invalid_arguments error names the problem: fix the arguments and search "
    "once more, or ask the user if the fix depends on what they want. Searches "
    "cannot answer analytical questions such as average prices, price trends, "
    "or which dates are cheapest."
)

# A user's broad request ("a suite", "an ocean view") also covers the values whose
# names contain it; the closest single value alone drops rooms they asked for.
_ANY_OF_COVERAGE: Final = (
    " List every value that is a kind of what the user asked for, including each "
    "value whose name contains the requested one, unless the user wants only that one."
)


def build_search_args_model(
    meta: RoomsMetadata,
    *,
    max_room_numbers: int,
    default_results: int,
    max_results: int,
) -> type[SearchArgsBase]:
    """Build the `search_rooms` argument model from database metadata.

    Categorical fields are `Literal` types over the values the database
    actually holds, so the JSON schema the model sees lists every legal value
    and an unknown one is rejected before any SQL runs.

    `limit` has no upper bound here. A request above `max_results` is clamped
    by `run_room_search`, which says so in its result, rather than rejected,
    so a user asking for "every room" still gets rooms back.

    Args:
        meta: Search vocabulary and bounds loaded at startup.
        max_room_numbers: Maximum length of the `room_numbers` list.
        default_results: Rooms returned when the model does not set `limit`.
        max_results: Most rooms one search returns. Quoted in `limit`'s
            description and stored as the model's `max_results`, which
            `run_room_search` enforces.

    Returns:
        A `SearchArgsBase` subclass whose instances are valid search
        arguments.

    """
    window = (
        f"Nights {meta.first_night} through {meta.last_night} can be searched; "
        f"the latest check-out is {meta.last_check_out}."
    )
    room_types = _optional_list_of(meta.enum_values.get("room_type", []))
    bed_types = _optional_list_of(meta.enum_values.get("room_bed_type", []))
    amenities = _optional_list_of(meta.amenities)
    view_types = _optional_list_of(meta.view_types)
    floor_bounds: dict[str, Any] = {"ge": meta.min_floor, "le": meta.max_floor}

    model = create_model(
        "SearchRoomsArgs",
        __base__=SearchArgsBase,
        __doc__="Filters for a room search. Omit a filter to leave it unrestricted.",
        __validators__={"_check_consistency": _consistency_validator(meta)},
        check_in=(
            dt.date | None,
            Field(
                default=None,
                description=(
                    f"First night of the stay (ISO date). {window} "
                    "Stays may cross into the next year. Requires check_out."
                ),
            ),
        ),
        check_out=(
            dt.date | None,
            Field(
                default=None,
                description=(
                    "Check-out date (ISO date), exclusive: the user does not stay "
                    "that night. Requires check_in. Omit both dates for questions "
                    "about rooms in general."
                ),
            ),
        ),
        room_numbers=(
            list[int] | None,
            Field(
                default=None,
                max_length=max_room_numbers,
                description=(
                    "Only these room numbers. Use only when the user picks out "
                    "specific rooms. To narrow or re-sort earlier results, repeat "
                    "that search's filters and dates plus the new filter instead: "
                    "earlier results are only the first few of matching_count, and "
                    "leaving out the dates skips the availability check."
                ),
            ),
        ),
        room_types=(
            room_types,
            Field(
                default=None,
                description="Any of these room types." + _ANY_OF_COVERAGE,
            ),
        ),
        bed_types=(
            bed_types,
            Field(
                default=None,
                description="Any of these bed types." + _ANY_OF_COVERAGE,
            ),
        ),
        amenities=(
            amenities,
            Field(default=None, description="The room must have all of these."),
        ),
        view_types=(
            view_types,
            Field(
                default=None,
                description="The room must have any of these." + _ANY_OF_COVERAGE,
            ),
        ),
        min_floor=(
            int | None,
            Field(
                default=None,
                **floor_bounds,
                description=(
                    f"Lowest acceptable floor. Floors run {meta.min_floor} to "
                    f"{meta.max_floor}."
                ),
            ),
        ),
        max_floor=(
            int | None,
            Field(
                default=None,
                **floor_bounds,
                description=(
                    f"Highest acceptable floor. The top floor is {meta.max_floor}; "
                    "set min_floor and max_floor to it for 'top floor'."
                ),
            ),
        ),
        min_occupancy=(
            int | None,
            Field(default=None, ge=1, description="Minimum guests the room sleeps."),
        ),
        max_occupancy=(
            int | None,
            Field(
                default=None,
                ge=1,
                description="The room sleeps at most this many guests.",
            ),
        ),
        min_square_feet=(
            int | None,
            Field(default=None, ge=1, description="Minimum room size in square feet."),
        ),
        max_square_feet=(
            int | None,
            Field(default=None, ge=1, description="Maximum room size in square feet."),
        ),
        accessible=(
            bool | None,
            Field(default=None, description="Require (true) or exclude (false)."),
        ),
        min_nightly_price=(
            float | None,
            Field(
                default=None,
                gt=0,
                description="Every night must cost at least this. Requires dates.",
            ),
        ),
        max_nightly_price=(
            float | None,
            Field(
                default=None,
                gt=0,
                description="Every night must cost at most this. Requires dates.",
            ),
        ),
        limit=(
            int,
            Field(
                default=default_results,
                ge=1,
                description=(
                    f"How many rooms to return, {default_results} by default, or "
                    "every room named in room_numbers. At "
                    f"most {max_results} come back; a larger value is reduced to "
                    f"{max_results}. matching_count always counts every match."
                ),
            ),
        ),
        sort_by=(
            SortBy,
            Field(
                default="price",
                description=(
                    "Result order: total stay price, floor, room size, or room "
                    "number, lowest first. Add '_desc' for highest first, e.g. "
                    "'price_desc' for the most expensive stay first. Price "
                    "ordering needs dates; without them results are in room "
                    "number order. 'Largest' is 'square_feet_desc', 'cheapest' "
                    "is 'price' and 'most expensive' is 'price_desc' (both with "
                    "dates), and 'high floor' is 'floor_desc' or a min_floor near "
                    "the top. A sort only orders the few rooms that come back; a "
                    "range the user gives (a price band, a size limit) belongs in "
                    "the matching min_ and max_ filters, which decide which rooms "
                    "match."
                ),
            ),
        ),
    )
    model.max_results = max_results
    return model


def _optional_list_of(values: Sequence[str]) -> Any:  # noqa: ANN401
    """Build an optional list-of-`Literal` type over values known at runtime.

    The whole annotation is built here, not at the `create_model` call site,
    because `list[x] | None` over a runtime variable `x` is a value expression
    whose static type is `UnionType`, which `create_model` does not accept as
    a field type.

    Args:
        values: Allowed string values; must be non-empty.

    Returns:
        The type `list[Literal[...]] | None` admitting exactly `values`.

    Raises:
        ValueError: If `values` is empty, since `Literal[()]` is not a type.

    """
    if not values:
        msg = "Cannot build a search vocabulary from an empty value list"
        raise ValueError(msg)
    allowed = Literal[tuple(values)]  # pyright: ignore[reportInvalidTypeArguments]
    return list[allowed] | None


def _consistency_validator(meta: RoomsMetadata) -> Any:  # noqa: ANN401
    """Build the cross-field validator for the search argument model.

    Args:
        meta: Supplies the bookable date window quoted in error messages.

    Returns:
        A Pydantic `model_validator(mode="after")` for `create_model`.

    """
    def check(args: Any) -> Any:  # noqa: ANN401
        """Reject argument combinations no query can honor.

        Args:
            args: The validated search arguments.

        Returns:
            `args`, unchanged.

        Raises:
            ValueError: If the dates are inconsistent, a price filter has no
                dates, or a lower bound is above its upper bound.

        """
        check_in: dt.date | None = args.check_in
        check_out: dt.date | None = args.check_out
        if (check_in is None) != (check_out is None):
            msg = "Give both check_in and check_out, or neither."
            raise ValueError(msg)
        if check_in is not None and check_out is not None:
            if check_out <= check_in:
                msg = "check_out must be after check_in."
                raise ValueError(msg)
            problem = date_window_problem(meta, check_in, check_out)
            if problem is not None:
                raise ValueError(problem)
        else:
            for price in ("min_nightly_price", "max_nightly_price"):
                if getattr(args, price) is not None:
                    msg = f"{price} needs check_in and check_out."
                    raise ValueError(msg)
        for lower, upper in _RANGE_BOUNDS:
            low, high = getattr(args, lower), getattr(args, upper)
            if low is not None and high is not None and low > high:
                msg = f"{lower} cannot be above {upper}."
                raise ValueError(msg)
        return args

    return model_validator(mode="after")(check)


def date_window_problem(
    meta: RoomsMetadata, check_in: dt.date, check_out: dt.date,
) -> str | None:
    """Describe why a stay falls outside the bookable window, if it does.

    Shared by `search_rooms` and the `propose_*` tools, so a wrong year gets
    the same message naming the window from either. When the same dates a year
    earlier or later fit the window, the message names them, so a model that
    guessed the year of a date given without one can retry without working
    the year out again.

    Args:
        meta: Supplies the bookable date window.
        check_in: First night of the stay.
        check_out: Check-out date (exclusive).

    Returns:
        A message naming the window, or None if the stay is inside it.

    """
    if _inside_window(meta, check_in, check_out):
        return None
    message = (
        f"Dates {check_in} to {check_out} are out of range. Availability covers "
        f"nights {meta.first_night} through {meta.last_night} "
        f"(latest check-out {meta.last_check_out})."
    )
    shifted = _same_dates_inside_window(meta, check_in, check_out)
    if shifted is None:
        return f"{message} No other year puts these dates inside that period."
    return (
        f"{message} If the user gave no year, use {shifted[0]} to {shifted[1]} "
        "instead: the same dates in the year that puts them inside that period."
    )


def _inside_window(
    meta: RoomsMetadata, check_in: dt.date, check_out: dt.date,
) -> bool:
    """Report whether a stay falls entirely inside the bookable window.

    Args:
        meta: Supplies the bookable date window.
        check_in: First night of the stay.
        check_out: Check-out date (exclusive).

    Returns:
        True if every night of the stay has availability data.

    """
    return meta.first_night <= check_in and check_out <= meta.last_check_out


def _same_dates_inside_window(
    meta: RoomsMetadata, check_in: dt.date, check_out: dt.date,
) -> tuple[dt.date, dt.date] | None:
    """Find the same stay one year earlier or later, if that fits the window.

    Args:
        meta: Supplies the bookable date window.
        check_in: First night of the stay.
        check_out: Check-out date (exclusive).

    Returns:
        The shifted check-in and check-out, or None if neither shift fits.
        A February 29 has no counterpart a year away, so a stay touching one
        is never shifted.

    """
    for years in (-1, 1):
        try:
            shifted_in = check_in.replace(year=check_in.year + years)
            shifted_out = check_out.replace(year=check_out.year + years)
        except ValueError:
            continue
        if _inside_window(meta, shifted_in, shifted_out):
            return shifted_in, shifted_out
    return None


async def run_room_search(
    conn: AsyncConnection[Any],
    args: SearchArgsBase,
) -> dict[str, Any]:
    """Run a room search on an open connection.

    Args:
        conn: Connection to run the query on. The caller owns its lifetime,
            transaction, and retry policy.
        args: An instance of the model from `build_search_args_model`. Its
            class's `max_results` caps the rooms returned, whatever
            `args.limit` asks for.

    Returns:
        `{"status": "ok", "matching_count": n, "rooms": [...]}`, where `n`
        counts every matching room and `rooms` holds at most
        `min(args.limit, max_results)` of them (with `limit` unset, at least
        as many as `room_numbers` names). Dated searches add `nights`
        and `total_price` to each room. When `args.limit` exceeds
        `max_results`, a `limit_note` says the result was cut to
        `max_results`.

    """
    max_results = args.max_results
    params = _query_params(args)
    dated = params["check_in"] is not None
    query = select_search_query(sort_by=params["sort_by"], dated=dated)
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(query, params)
        rows = await cur.fetchall()

    matching_count = int(rows[0]["matching_count"]) if rows else 0
    result: dict[str, Any] = {
        "status": "ok",
        "matching_count": matching_count,
        "rooms": [_room_result(row) for row in rows],
    }
    if args.limit > max_results:
        result["limit_note"] = _limit_note(args.limit, max_results)
    return result


def _query_params(args: SearchArgsBase) -> dict[str, Any]:
    """Turn search arguments into query parameters.

    An empty list means "no restriction", the same as an omitted filter. When
    the model names rooms without setting `limit`, the limit rises to the
    number of rooms named, so every named room comes back. The limit is then
    capped at the model's `max_results`.

    Args:
        args: Validated search arguments.

    Returns:
        Mapping of every named placeholder in the search SQL to its value.

    """
    params = args.model_dump()
    for key, value in params.items():
        if isinstance(value, list) and not value:
            params[key] = None
    if "limit" not in args.model_fields_set and params["room_numbers"]:
        # Named rooms all come back unless the model chose a smaller number.
        params["limit"] = max(params["limit"], len(params["room_numbers"]))
    params["limit"] = min(params["limit"], args.max_results)
    return params


def select_search_query(*, sort_by: SortBy, dated: bool) -> sql.Composed:
    """Compose the fixed search query for an ordering and date mode.

    Args:
        sort_by: Requested result order.
        dated: Whether the search has a check-in and check-out.

    Returns:
        The complete parameterized query.

    """
    template = _DATED_SEARCH_SQL if dated else _UNDATED_SEARCH_SQL
    return template.format(
        columns=_ROOM_COLUMNS,
        filters=_ROOM_FILTERS,
        order_by=_order_by(sort_by, dated=dated),
    )


def _order_by(sort_by: SortBy, *, dated: bool) -> sql.Composed:
    """Compose the ORDER BY list for a requested result order.

    Ties on the primary key break by cheapest stay (dated searches only),
    then by room number, so every ordering is total and repeatable. Room
    numbers are unique, so a room number ordering needs no tiebreak. Price
    ordering needs a stay, so without dates it falls back to room number.

    Args:
        sort_by: Requested result order; a `_desc` suffix means highest first.
        dated: Whether the search has a check-in and check-out.

    Returns:
        A comma-separated list of fixed ORDER BY terms.

    """
    key = sort_by.removesuffix("_desc")
    descending = sort_by.endswith("_desc")
    if key == "price" and not dated:
        key, descending = "room_number", False
    terms = [_SORT_TERMS[key][descending]]
    if dated and key not in {"price", "room_number"}:
        terms.append(_SORT_TERMS["price"][0])
    if key != "room_number":
        terms.append(_SORT_TERMS["room_number"][0])
    return sql.SQL(", ").join(terms)


def _room_result(row: dict[str, Any]) -> dict[str, Any]:
    """Shape one result row for the model.

    Args:
        row: A row from the search query.

    Returns:
        JSON-safe room fields, with `nights` and `total_price` on dated rows.

    """
    room = {k: v for k, v in row.items() if k not in {"matching_count", "total_price"}}
    if "total_price" in row:
        room["total_price"] = fmt_money(row["total_price"])
    return room


def _limit_note(requested: int, max_results: int) -> str:
    """Explain that a search returned fewer rooms than were asked for.

    The instruction to pass this on lives here, in the result, rather than in
    a system prompt, because an MCP client brings its own prompt.

    Args:
        requested: The `limit` the caller asked for.
        max_results: The most rooms one search returns.

    Returns:
        A note the calling model should relay to the user.

    """
    return (
        f"{requested} rooms were requested, but one search returns at most "
        f"{max_results}, so no more than {max_results} are listed. Tell the user "
        "that the list was cut to this maximum."
    )
