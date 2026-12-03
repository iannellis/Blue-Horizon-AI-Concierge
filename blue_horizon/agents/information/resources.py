"""Shared async resources for the information RAG agent.

Owns the read-only PostgreSQL pool and the embedding client used to search
the pgvector `info_docs` table. Intended to be created once per process and
reused across requests.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import TYPE_CHECKING, Any

from langchain_openai import OpenAIEmbeddings
from psycopg import sql
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from blue_horizon.agents._lifecycle import require
from blue_horizon.agents.booking.db_utils import (
    check_credentials,
    is_retryable_conn_error,
    make_pool,
)
from blue_horizon.agents.exceptions import ConfigurationError, OperationalError
from blue_horizon.agents.information.models import RetrievalItem, Source
from blue_horizon.agents.information.prompts import build_system_prompt
from blue_horizon.agents.prompt_utils import load_packaged_text, prompt_resource_path

if TYPE_CHECKING:
    from psycopg_pool import AsyncConnectionPool

    from blue_horizon.config import InfoRagConfig

logger = logging.getLogger(__name__)

_RO_LABEL = "read-only (bh_agent_ro)"

# Score is 1 - cosine distance: higher is more similar.
_SEARCH_SQL = sql.SQL(
    "SELECT text, metadata, 1 - (embedding <=> %(q)s::vector) AS score "
    "FROM info_docs WHERE source = %(source)s AND {filters} "
    "ORDER BY embedding <=> %(q)s::vector LIMIT %(k)s",
)

# A vector column's type modifier is its dimension count.
_VECTOR_DIMS_SQL = (
    "SELECT atttypmod FROM pg_attribute "
    "WHERE attrelid = to_regclass('public.info_docs') AND attname = 'embedding'"
)

_CATALOG_CATEGORIES_SQL = (
    "SELECT metadata ->> 'category' FROM info_docs WHERE source = 'amenities' "
    "UNION "
    "SELECT metadata ->> 'service_type' FROM info_docs WHERE source = 'services'"
)


class InfoRagResources:
    """Shared, async-first resources used by the information agent's retrievers.

    This class owns:
        - an async connection pool authenticating as `bh_agent_ro`
        - the OpenAI embedding client used to embed queries

    It is intended to be created once per process and reused across requests.

    Attributes:
        top_k: Rows retrieved per query.
        pool: The read-only pool, or None until `startup_check` opens it.
        system_prompt: Rendered system prompt, or None until startup.
        parser_prompt: Parser system prompt, or None until startup.

    """

    def __init__(self, *, pgsql_ro_db_url: str, config: InfoRagConfig) -> None:
        """Store configuration and build the embedding client.

        Opens no connections. Call ``await startup_check()`` during startup to
        open the pool and validate the `info_docs` table.

        Args:
            pgsql_ro_db_url: Database URL authenticating as `bh_agent_ro`.
            config: Parsed TOML configuration.

        """
        self._config = config
        self._pgsql_ro_db_url = pgsql_ro_db_url
        self.top_k = config.retrieval.top_k
        self._embeddings = OpenAIEmbeddings(
            model=config.embeddings.model,
            chunk_size=config.embeddings.batch_size,
            timeout=config.embeddings.timeout_s,
            max_retries=config.embeddings.max_retries,
        )
        self.pool: AsyncConnectionPool[Any] | None = None
        self._system_prompt_resource = prompt_resource_path(
            config.prompts.folder, config.prompts.system_prompt_filename,
        )
        self._parser_prompt_resource = prompt_resource_path(
            config.prompts.folder, config.prompts.parser_prompt_filename,
        )
        self.system_prompt: str | None = None
        self.parser_prompt: str | None = None

    async def startup_check(self) -> None:
        """Open the pool, validate `info_docs`, and render the prompts.

        Raises:
            ConfigurationError: If the database rejects the read-only URL's
                password. A wrong password does not fix itself by retrying.
            OperationalError: If the database is unreachable, `info_docs` is
                missing, its vector dimensions differ from configuration, a
                source has no rows, or a prompt cannot be loaded.

        """
        try:
            await check_credentials(
                self._pgsql_ro_db_url,
                _RO_LABEL,
                timeout_s=self._config.db.pool.timeout_s,
            )
            await self._open_pool()
            await self._validate_table()
            catalog_categories = await self._fetch_catalog_categories()
            self.system_prompt = await asyncio.to_thread(
                build_system_prompt,
                top_k=self.top_k,
                catalog_categories=catalog_categories,
                prompt_resource=self._system_prompt_resource,
            )
            self.parser_prompt = await asyncio.to_thread(
                load_packaged_text, self._parser_prompt_resource,
            )
        except (ConfigurationError, OperationalError):
            raise
        except Exception as exc:
            msg = "Information agent resources failed during startup"
            raise OperationalError(msg) from exc

    async def _open_pool(self) -> None:
        """Open the read-only pool if it is not open yet.

        Built by `make_pool`, like the booking agent's pools, so a connection
        Neon dropped on compute suspension never reaches a query.

        """
        if self.pool is not None:
            return

        pool = make_pool(self._pgsql_ro_db_url, self._config.db.pool)
        await pool.open()
        self.pool = pool

    async def _validate_table(self) -> None:
        """Check `info_docs` exists, matches the vector dims, and has every source.

        Raises:
            OperationalError: If the table is missing, its embedding dimensions
                differ from configuration, or a source has no rows.

        """
        pool = require(self.pool, "Information DB pool")
        async with pool.connection() as conn:
            row = await (await conn.execute(_VECTOR_DIMS_SQL)).fetchone()
            if row is None:
                msg = "Table info_docs (or its embedding column) is missing"
                raise OperationalError(msg)
            cur = await conn.execute("SELECT DISTINCT source FROM info_docs")
            sources = {r[0] for r in await cur.fetchall()}
        expected = self._config.retrieval.vector_dims
        if row[0] != expected:
            msg = f"info_docs vector dims mismatch: expected={expected} actual={row[0]}"
            raise OperationalError(msg)
        missing = sorted(s.value for s in Source if s.value not in sources)
        if missing:
            msg = f"info_docs has no rows for: {', '.join(missing)}"
            raise OperationalError(msg)

    async def _fetch_catalog_categories(self) -> list[str]:
        """Read every amenity category and service type from `info_docs`.

        Top-k retrieval can never enumerate the whole catalog, so these names
        are what lets a "what do you offer?" question get a complete answer.

        Returns:
            list[str]: Sorted, deduplicated category and service type names.

        """
        pool = require(self.pool, "Information DB pool")
        async with pool.connection() as conn:
            rows = await (await conn.execute(_CATALOG_CATEGORIES_SQL)).fetchall()
        return sorted(r[0] for r in rows if r[0])

    async def aclose(self) -> None:
        """Close the pool. Safe to call more than once."""
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    def get_system_prompt(self) -> str:
        """Return the system prompt rendered by ``startup_check()``.

        Returns:
            str: Rendered system prompt.

        Raises:
            RuntimeError: If the system prompt has not been rendered yet.

        """
        return require(self.system_prompt, "System prompt")

    def get_parser_prompt(self) -> str:
        """Return the parser prompt loaded by ``startup_check()``.

        Returns:
            str: Parser system prompt text.

        Raises:
            RuntimeError: If the parser prompt has not been loaded yet.

        """
        return require(self.parser_prompt, "Parser prompt")

    async def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """Embed every sub-query in one request.

        Args:
            queries: Natural-language sub-queries.

        Returns:
            list[list[float]]: One vector per query, in input order.

        Raises:
            OperationalError: If the embedding request fails.

        """
        try:
            # Newlines become spaces, as they did for the embedded rows.
            return await self._embeddings.aembed_documents(
                [query.replace("\n", " ") for query in queries],
            )
        except Exception as exc:
            msg = "Query embedding failed"
            raise OperationalError(msg) from exc

    async def retrieve(
        self, source: Source, vector: list[float], filters: sql.Composable,
    ) -> list[RetrievalItem]:
        """Return the rows of one source nearest to a query vector.

        Args:
            source: Source whose rows are searched.
            vector: Embedded query, from `embed_queries`.
            filters: SQL condition the rows must satisfy, from `build_filters`
                (``sql.SQL("TRUE")`` for no constraint).

        Returns:
            list[RetrievalItem]: Up to `top_k` matches, most similar first.

        Raises:
            OperationalError: If the search fails.

        """
        try:
            params = {"q": str(vector), "source": source.value, "k": self.top_k}
            query_sql = _SEARCH_SQL.format(filters=filters)
            rows = await self._search_with_retry(query_sql, params)
        except Exception as exc:
            msg = f"{source} retrieval failed"
            raise OperationalError(msg) from exc
        return [
            RetrievalItem(
                source=source, text=text, metadata=metadata, score=_finite(score),
            )
            for text, metadata, score in rows
        ]

    async def _search_with_retry(
        self, query: sql.Composed, params: dict[str, Any],
    ) -> list[tuple[Any, ...]]:
        """Run a read-only search, retrying transient connection errors.

        Args:
            query: The composed search statement.
            params: Its bound parameters.

        Returns:
            list[tuple[Any, ...]]: The result rows.

        """
        pool = require(self.pool, "Information DB pool")
        retry = self._config.db.retry
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(is_retryable_conn_error),
            stop=stop_after_attempt(retry.max_transient_retries + 1),
            wait=wait_exponential(multiplier=retry.transient_retry_backoff_s),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        ):
            with attempt:
                async with (
                    pool.connection(timeout=self._config.db.pool.timeout_s) as conn,
                    conn.transaction(),
                ):
                    await conn.execute("SET TRANSACTION READ ONLY")
                    return await (await conn.execute(query, params)).fetchall()
        # Unreachable: AsyncRetrying returns from the body or reraises.
        msg = "search retry loop exited without a result"
        raise OperationalError(msg)


def _finite(score: float | None) -> float:
    """Map a missing or non-finite score to 0.0.

    A zero query vector makes cosine distance NaN.

    Args:
        score: Similarity from the database.

    Returns:
        float: The score, or 0.0 when it is None, NaN, or infinite.

    """
    if score is None or not math.isfinite(score):
        return 0.0
    return float(score)
