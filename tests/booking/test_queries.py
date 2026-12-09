"""Tests for `blue_horizon.agents.booking.queries` against a real database.

Bookings are created through `write_ops` and cancelled on exit.
"""
# ruff: noqa: S101

from __future__ import annotations

import pytest

from blue_horizon.agents.booking import queries
from tests.booking.conftest import first_customer_ids, small_pool
from tests.booking.test_write_ops import (
    _committed,
    _find_available_block,
)
from tests.selector_loop import run_on_selector_loop

pytestmark = pytest.mark.db_integration


class TestListCustomers:
    """`list_customers` -- the read path the UI's guest assignment relies on."""

    def test_result_is_capped_at_seeded_customer_count(self, rw_db_url: str) -> None:
        """`list_customers` caps its result at the `seeded_customer_count` given."""
        seeded_customer_count = 3

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                async with pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute("SELECT count(*) FROM customers;")
                    row = await cur.fetchone()
                total_customers = row[0] if row is not None else 0

                customers = await queries.list_customers(
                    pool, seeded_customer_count=seeded_customer_count,
                )

                expected_count = min(seeded_customer_count, total_customers)
                assert len(customers) == expected_count
                assert [c.customer_id for c in customers] == list(
                    range(1, expected_count + 1),
                )

        run_on_selector_loop(_run())


class TestListBookings:
    """`list_bookings` -- the read path the confirmation panel relies on."""

    def test_list_bookings_includes_a_freshly_committed_booking(
        self, rw_db_url: str,
    ) -> None:
        """A just-committed booking is immediately visible to `list_bookings`."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=1)
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                ) as committed:
                    bookings = await queries.list_bookings(
                        pool, customer_id=customer_id,
                    )
                    matching = [
                        b for b in bookings if b.booking_id == committed.booking_id
                    ]
                    assert len(matching) == 1
                    assert matching[0].total_amount == expected_total
                    assert matching[0].confirmation_number == (
                        committed.confirmation_number
                    )

        run_on_selector_loop(_run())


class TestFindBookingForRooms:
    """`find_booking_for_rooms` -- the confirm path's lost-ack reconciliation read."""

    def test_finds_a_freshly_committed_booking(self, rw_db_url: str) -> None:
        """A just-committed booking's exact room-stays are found and match."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, expected_total = await _find_available_block(pool, nights=2)
                async with _committed(
                    pool,
                    customer_id=customer_id,
                    rooms=[request],
                    expected_total=expected_total,
                ) as committed:
                    found = await queries.find_booking_for_rooms(
                        pool, customer_id=customer_id, rooms=[request],
                    )
                    assert found is not None
                    assert found.booking_id == committed.booking_id
                    assert found.confirmation_number == committed.confirmation_number
                    assert found.total_amount == expected_total

        run_on_selector_loop(_run())

    def test_returns_none_when_no_matching_booking_exists(
        self, rw_db_url: str,
    ) -> None:
        """A room-stay nobody has ever booked reconciles to nothing, not a guess."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                (customer_id,) = await first_customer_ids(pool)
                request, _ = await _find_available_block(pool, nights=1)

                found = await queries.find_booking_for_rooms(
                    pool, customer_id=customer_id, rooms=[request],
                )

                assert found is None

        run_on_selector_loop(_run())

    def test_returns_none_for_a_different_customers_booking(
        self, rw_db_url: str,
    ) -> None:
        """The reconciliation read enforces ownership too."""

        async def _run() -> None:
            async with small_pool(rw_db_url) as pool:
                owner_id, other_id = await first_customer_ids(pool, 2)
                request, total = await _find_available_block(pool, nights=1)
                async with _committed(
                    pool,
                    customer_id=owner_id,
                    rooms=[request],
                    expected_total=total,
                ):
                    found = await queries.find_booking_for_rooms(
                        pool, customer_id=other_id, rooms=[request],
                    )
                    assert found is None

        run_on_selector_loop(_run())
