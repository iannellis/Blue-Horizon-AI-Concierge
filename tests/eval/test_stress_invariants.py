"""Tests for the stress harness's database invariant summary.

No database connection is required: the shared invariant queries are replaced
by a stub returning fixed counts.
"""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from eval.core.db import InvariantViolationCounts
from eval.stress import db

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from eval.stress.config import StressConfig


class _FakeConnection:
    """Connection double exposing only what `check_invariants` touches."""

    async def execute(self, *_args: object) -> None:
        """Accept the search_path statement."""

    @asynccontextmanager
    async def cursor(self) -> AsyncIterator[object]:
        """Yield a placeholder cursor.

        Yields:
            object: A cursor stand-in the stubbed query function ignores.

        """
        yield object()


class _FakePool:
    """Pool double handing out one fake connection."""

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConnection]:
        """Yield a fake connection.

        Yields:
            _FakeConnection: The connection double.

        """
        yield _FakeConnection()


def _run_check(
    monkeypatch: pytest.MonkeyPatch, counts: InvariantViolationCounts,
) -> dict[str, object]:
    """Run `check_invariants` with the shared queries stubbed to ``counts``.

    Args:
        monkeypatch: Pytest fixture replacing the shared query function.
        counts: Violation counts the stub returns.

    Returns:
        dict[str, object]: The stress invariant summary.

    """

    async def _fake_count(_cur: object) -> InvariantViolationCounts:
        """Return the fixed counts.

        Args:
            _cur: Ignored cursor.

        Returns:
            InvariantViolationCounts: ``counts``.

        """
        return counts

    monkeypatch.setattr(db, "count_invariant_violations", _fake_count)
    cfg = cast(
        "StressConfig",
        SimpleNamespace(db=SimpleNamespace(db_retry_attempts=1, db_retry_delay_s=0.0)),
    )
    return asyncio.run(db.check_invariants(cast("Any", _FakePool()), cfg))


def test_all_zero_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every count zero reports each key as zero and passes.

    Args:
        monkeypatch: Pytest fixture replacing the shared query function.

    """
    result = _run_check(monkeypatch, InvariantViolationCounts(0, 0, 0, 0, 0))
    assert result == {
        "double_booking_violations": 0,
        "null_status_count": 0,
        "duplicate_confirmation_numbers": 0,
        "bookings_missing_confirmation_number": 0,
        "available_nights_without_price": 0,
        "passed": True,
    }


@pytest.mark.parametrize("failing_index", range(5))
def test_any_violation_fails(
    monkeypatch: pytest.MonkeyPatch, failing_index: int,
) -> None:
    """A single nonzero count, in any of the five checks, fails the run.

    Args:
        monkeypatch: Pytest fixture replacing the shared query function.
        failing_index: Which invariant reports a violation.

    """
    values = [0] * 5
    values[failing_index] = 2
    result = _run_check(monkeypatch, InvariantViolationCounts(*values))
    assert result["passed"] is False
    counts = [cast("int", v) for k, v in result.items() if k != "passed"]
    assert sorted(counts) == [0, 0, 0, 0, 2]
