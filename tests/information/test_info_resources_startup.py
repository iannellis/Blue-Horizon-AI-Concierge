"""Tests for `InfoRagResources` startup validation and retrieval error wrapping.

No database or embedding service is needed: the resources object is built
without `__init__` and its pool and embedding client are replaced by mocks.
"""

# ruff: noqa: S101, SLF001

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from psycopg import sql

from blue_horizon.agents.exceptions import ConfigurationError, OperationalError
from blue_horizon.agents.information.models import Source
from blue_horizon.agents.information.resources import InfoRagResources, _finite

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_DIMS = 1536
_SCORE = 0.7


def _make_resources(
    *,
    dims_row: tuple[int] | None,
    sources: list[str],
    categories: list[str | None] | None = None,
) -> InfoRagResources:
    """Build resources whose pool answers the validation queries.

    Args:
        dims_row: Row returned for the vector-dimension query.
        sources: Source names present in `info_docs`.
        categories: Category values returned by the catalog query.

    Returns:
        InfoRagResources: An instance with a fake pool and config.

    """
    resources = InfoRagResources.__new__(InfoRagResources)
    config = MagicMock()
    config.retrieval.vector_dims = _DIMS
    config.db.pool.timeout_s = 1.0
    resources._config = config
    resources._pgsql_ro_db_url = "postgresql://unused"
    resources.top_k = 3

    async def execute(query: str) -> MagicMock:
        """Return a cursor answering one of the three startup queries.

        Args:
            query: SQL text being executed.

        Returns:
            MagicMock: A cursor with async fetch methods.

        """
        cursor = MagicMock()
        if "pg_attribute" in query:
            cursor.fetchone = AsyncMock(return_value=dims_row)
        elif "DISTINCT source" in query:
            cursor.fetchall = AsyncMock(return_value=[(s,) for s in sources])
        else:
            cursor.fetchall = AsyncMock(
                return_value=[(c,) for c in categories or []],
            )
        return cursor

    conn = MagicMock()
    conn.execute = execute

    @asynccontextmanager
    async def connection() -> AsyncIterator[MagicMock]:
        """Yield the fake connection.

        Yields:
            MagicMock: The fake connection.

        """
        yield conn

    pool = MagicMock()
    pool.connection = connection
    resources.pool = pool
    return resources


class TestStartupCheck:
    """startup_check classifies configuration problems."""

    def test_credential_error_passes_through(self) -> None:
        """A rejected password stays a ConfigurationError."""
        resources = _make_resources(dims_row=(_DIMS,), sources=[])
        with (
            patch(
                "blue_horizon.agents.information.resources.check_credentials",
                AsyncMock(side_effect=ConfigurationError("bad password")),
            ),
            pytest.raises(ConfigurationError),
        ):
            asyncio.run(resources.startup_check())


class TestValidateTable:
    """_validate_table rejects a missing, mis-sized, or incomplete table."""

    def test_missing_table(self) -> None:
        """No dimension row means info_docs does not exist."""
        resources = _make_resources(dims_row=None, sources=[])
        with pytest.raises(OperationalError, match="missing"):
            asyncio.run(resources._validate_table())

    def test_dims_mismatch(self) -> None:
        """A different vector size is reported."""
        resources = _make_resources(
            dims_row=(8,), sources=[s.value for s in Source],
        )
        with pytest.raises(OperationalError, match="dims mismatch"):
            asyncio.run(resources._validate_table())

    def test_missing_source(self) -> None:
        """A source with no rows is reported by name."""
        present = [s.value for s in Source][1:]
        resources = _make_resources(dims_row=(_DIMS,), sources=present)
        with pytest.raises(OperationalError, match="no rows"):
            asyncio.run(resources._validate_table())

    def test_valid_table(self) -> None:
        """A complete table passes."""
        resources = _make_resources(
            dims_row=(_DIMS,), sources=[s.value for s in Source],
        )
        asyncio.run(resources._validate_table())


class TestCatalogCategories:
    """_fetch_catalog_categories sorts and drops empty values."""

    def test_sorted_without_empty(self) -> None:
        """Categories come back sorted with None and empty strings dropped."""
        resources = _make_resources(
            dims_row=(_DIMS,), sources=[], categories=["spa", None, "", "bar"],
        )
        assert asyncio.run(resources._fetch_catalog_categories()) == ["bar", "spa"]


class TestFinite:
    """_finite maps missing and non-finite scores to zero."""

    @pytest.mark.parametrize(
        "value", [None, float("nan"), float("inf"), float("-inf")],
    )
    def test_non_finite_is_zero(self, value: float | None) -> None:
        """None, NaN, and infinities become 0.0."""
        assert _finite(value) == 0.0

    def test_finite_unchanged(self) -> None:
        """An ordinary score is returned as is."""
        assert _finite(_SCORE) == _SCORE


class TestRetrieveErrors:
    """embed_queries and retrieve wrap failures in OperationalError."""

    def test_embedding_failure_wrapped(self) -> None:
        """An embedding error surfaces as OperationalError."""
        resources = _make_resources(dims_row=(_DIMS,), sources=[])
        embeddings: Any = MagicMock()
        embeddings.aembed_documents = AsyncMock(side_effect=RuntimeError("boom"))
        resources._embeddings = embeddings
        with pytest.raises(OperationalError):
            asyncio.run(resources.embed_queries(["hi"]))

    def test_embeds_all_queries_in_one_call(self) -> None:
        """Every sub-query goes in one request, with newlines as spaces."""
        resources = _make_resources(dims_row=(_DIMS,), sources=[])
        embeddings: Any = MagicMock()
        embeddings.aembed_documents = AsyncMock(return_value=[[1.0], [2.0]])
        resources._embeddings = embeddings

        vectors = asyncio.run(resources.embed_queries(["gym\nhours", "spa"]))

        assert vectors == [[1.0], [2.0]]
        embeddings.aembed_documents.assert_awaited_once_with(["gym hours", "spa"])

    def test_search_failure_wrapped(self) -> None:
        """A search error surfaces as OperationalError."""
        resources = _make_resources(dims_row=(_DIMS,), sources=[])
        with (
            patch.object(
                resources,
                "_search_with_retry",
                AsyncMock(side_effect=RuntimeError("boom")),
            ),
            pytest.raises(OperationalError),
        ):
            asyncio.run(resources.retrieve(Source.FAQ, [1.0], sql.SQL("TRUE")))
