"""Shared configuration parsing for Blue Horizon.

By default, this module loads from ``app_config.toml`` in the package root.
"""

import tomllib
from functools import lru_cache
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    StringConstraints,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_PACKAGE = "blue_horizon"
_APP_CONFIG_RESOURCE = "app_config.toml"


class FrozenModel(BaseModel):
    """Base class for configuration sections that cannot be mutated after parsing."""

    model_config = {"frozen": True}


def clamp(minimum: float) -> BeforeValidator:
    """Build a before-validator that raises a value up to `minimum`.

    Used inline inside an ``Annotated[...]`` field type for the many
    tunables that were previously enforced by a per-class
    ``@field_validator(..., mode="before")`` calling ``max(minimum, value)``.
    A plain function returning a dynamically-built ``Annotated[...]`` type
    cannot be used as a field annotation itself -- pyright requires a type
    alias's right-hand side to be a literal type expression, not a call --
    so this returns only the validator, to be spliced into a literal
    ``Annotated[...]`` at each call site (see `PositiveInt`/`NonNegInt`
    below, and `eval.config.OrchestrationConfig.ready_timeout_s` for a
    one-off minimum not worth its own named alias).

    Args:
        minimum: Smallest value the field may hold. Raw values below it are
            raised to it before validation; values at or above it pass
            through unchanged.

    Returns:
        BeforeValidator: Validator metadata for use inside ``Annotated[...]``.

    """
    return BeforeValidator(lambda v: max(minimum, v))


PositiveInt = Annotated[int, clamp(1), Field(ge=1)]
NonNegInt = Annotated[int, clamp(0), Field(ge=0)]
# Rejects, rather than coerces, an empty or all-whitespace value: an
# environment variable set to "" passes plain `str` validation but can never
# name a reachable service.
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class InfoRetrievalConfig(FrozenModel):
    """Retrieval configuration used by the information agent.

    Attributes:
        top_k: Number of results returned per retriever invocation.
        max_context_items: Hard ceiling on the total number of retrieved items
            passed to the LLM after merging all sources. Acts as a safety cap
            against runaway context growth when many sub-queries are parsed.
        max_queries: Most sub-queries searched for one message. Any beyond it
            are not searched, and the reply names them to the guest.
        vector_dims: Dimensionality of the `info_docs` embedding column and the
            Redis vector index schema.
        retriever_cache_max: Maximum cached retrievers kept per process.

    """

    top_k: int
    max_context_items: int
    max_queries: int
    vector_dims: int
    retriever_cache_max: int


class InfoEmbeddingsConfig(FrozenModel):
    """Embedding generation configuration.

    Attributes:
        model: Embedding model name passed to OpenAI.
        batch_size: Number of records batched per embedding call.
        timeout_s: Network timeout in seconds for embedding requests.
        max_retries: Retry limit for transient embedding failures.

    """

    model: str
    batch_size: int
    timeout_s: float
    max_retries: int


class InfoLlmConfig(FrozenModel):
    """LLM configuration for the information response agent.

    Attributes:
        model: Chat model identifier.
        timeout_s: Client-side request timeout in seconds.
        max_retries: Retry budget for transient LLM failures.
        reasoning_effort: Reasoning effort hint (e.g., low, medium, high).
        max_output_tokens: Most tokens one response may generate, reasoning
            tokens included.

    """

    model: str
    timeout_s: float
    max_retries: int
    reasoning_effort: str
    max_output_tokens: int = Field(ge=1)


class InfoRedisConfig(FrozenModel):
    """Redis connectivity configuration.

    Attributes:
        connect_timeout_s: Timeout for establishing new Redis connections.
        socket_timeout_s: Socket read/write timeout in seconds.
        health_check_interval_s: Interval between health checks on idle connections.
        retry_max_retries: Retry count for transient Redis failures.
        retry_backoff_base_s: Base backoff (seconds) for Redis retries.
        retry_backoff_max_s: Maximum backoff (seconds) for Redis retries.
        max_connections: Most connections the client's pool opens. Kept
            below the Redis plan's client limit, which every process using
            the same database shares.
        pool_timeout_s: Seconds a command waits for a pooled connection to
            be released when all of them are busy, before failing.

    """

    connect_timeout_s: float
    socket_timeout_s: float
    health_check_interval_s: int
    retry_max_retries: int
    retry_backoff_base_s: float
    retry_backoff_max_s: float
    max_connections: int = Field(ge=1)
    pool_timeout_s: float = Field(gt=0)


class InfoPromptsConfig(FrozenModel):
    """Prompt template location configuration.

    Attributes:
        folder: Directory relative to the package root that contains prompts.
        system_prompt_filename: Filename for the information agent system prompt.
        parser_prompt_filename: Filename for the query-parser system prompt.

    """

    folder: str
    system_prompt_filename: str
    parser_prompt_filename: str


class InfoRagConfig(FrozenModel):
    """Top-level configuration for the information RAG agent.

    Attributes:
        retrieval: Retrieval configuration section.
        embeddings: Embedding generation settings.
        llm: Chat completion configuration.
        redis: Redis connection tuning.
        prompts: Prompt template metadata.

    """

    retrieval: InfoRetrievalConfig
    embeddings: InfoEmbeddingsConfig
    llm: InfoLlmConfig
    redis: InfoRedisConfig
    prompts: InfoPromptsConfig


class BookingLlmConfig(FrozenModel):
    """LLM settings for the booking agent.

    Attributes:
        model: Chat model identifier.
        reasoning_effort: Reasoning effort hint metadata.
        timeout_s: Timeout in seconds for LLM requests.
        max_retries: Retry count for transient LLM failures.
        max_output_tokens: Most tokens one response may generate, reasoning
            tokens included.

    """

    model: str
    reasoning_effort: str
    timeout_s: float
    max_retries: int
    max_output_tokens: int = Field(ge=1)


class BookingAgentConfig(FrozenModel):
    """Bounds on what one booking-agent turn can search.

    Attributes:
        default_search_results: Rooms one `search_rooms` call returns when the
            model does not set `limit`.
        max_search_results: Most rooms one `search_rooms` call returns; a
            larger `limit` is clamped to this, and the result says so.
        max_search_calls_per_turn: Maximum `search_rooms` calls in one guest
            turn; further calls are refused and the model must answer.
        max_model_calls_per_turn: Maximum model calls in one guest turn,
            counting every tool round and the final reply. A turn that would
            exceed it fails rather than answering.
        max_search_room_numbers: Maximum room numbers one search may name.

    """

    default_search_results: int = Field(ge=1)
    max_search_results: int = Field(ge=1)
    max_search_calls_per_turn: int = Field(ge=1)
    max_model_calls_per_turn: int = Field(ge=2)
    max_search_room_numbers: int = Field(ge=1)

    @model_validator(mode="after")
    def _limits_consistent(self) -> Self:
        """Reject a default above its maximum, or a model cap below the search cap.

        Every search takes one model call and the reply takes one more, so a
        model-call cap at or below the search cap would fail a turn that
        stayed within its searches.

        Returns:
            BookingAgentConfig: This config, unchanged.

        Raises:
            ValueError: If `default_search_results` exceeds
                `max_search_results`, or `max_model_calls_per_turn` does not
                exceed `max_search_calls_per_turn`.

        """
        if self.default_search_results > self.max_search_results:
            msg = "default_search_results cannot exceed max_search_results."
            raise ValueError(msg)
        if self.max_model_calls_per_turn <= self.max_search_calls_per_turn:
            msg = "max_model_calls_per_turn must exceed max_search_calls_per_turn."
            raise ValueError(msg)
        return self


class BookingPromptsConfig(FrozenModel):
    """Prompt template location for the booking agent.

    Attributes:
        folder: Directory relative to the package containing prompts.
        system_prompt_filename: Filename of the booking system prompt template.

    """

    folder: str
    system_prompt_filename: str


class DbPoolConfig(FrozenModel):
    """Client-side connection pool tuning.

    Attributes:
        min_size: Minimum pool connections maintained.  Use ``0`` for
            on-demand-only connections (recommended for Neon serverless so
            the pool does not proactively open connections that will idle
            and be dropped by the server).
        max_size: Maximum pool connections allowed.
        timeout_s: Timeout in seconds when acquiring a pooled connection.
        max_idle_s: Seconds after which an idle connection is closed and
            discarded.  Set below the hosting provider's compute-suspend
            threshold (e.g. ``240`` for Neon's 300-second window) so stale
            connections are removed before the server drops them.
        reconnect_timeout_s: Seconds the pool keeps retrying a failed
            background connect, with doubling delays, before giving up. The
            next checkout then starts a fresh attempt immediately. Kept short
            so that after an outage the pool is never sitting out a long
            backoff delay once the database is reachable again.

    """

    min_size: int
    max_size: int
    timeout_s: float
    max_idle_s: float
    reconnect_timeout_s: float


class DbRetryConfig(FrozenModel):
    """Transient retry configuration for DB operations.

    Attributes:
        max_transient_retries: Retry count after the initial attempt.
        transient_retry_backoff_s: Base backoff (seconds) per retry.

    """

    max_transient_retries: int
    transient_retry_backoff_s: float


class BookingProposalsConfig(FrozenModel):
    """Configuration for the human-in-the-loop proposal store.

    Attributes:
        ttl_s: Seconds after which an unconfirmed proposal is purged from the
            in-process store. A proposal reserves no inventory, so this
            bounds the store's size rather than releasing held rooms.

    """

    ttl_s: float


class BookingLimitsConfig(FrozenModel):
    """Configuration for the per-guest room-night limit on booking writes.

    Attributes:
        max_room_nights_per_guest: Most room-nights (one room for one night)
            a guest may hold across bookings made in the window. Checked when
            a booking or modification is proposed, and again inside its write.
        room_night_window_hours: Length of the rolling window, ending now,
            whose bookings count toward the limit.

    """

    max_room_nights_per_guest: int = Field(ge=1)
    room_night_window_hours: int = Field(ge=1)


class BookingDbConfig(FrozenModel):
    """Combined database configuration for the booking agent.

    Note:
        ``statement_timeout`` is set at the database role level
        (``ALTER ROLE ... SET ...``) rather than in code, so it applies
        consistently under connection pooling, where a per-connection ``SET``
        would not reliably survive. ``search_path`` is not: it is left at the
        PostgreSQL default of ``"$user", public``, and the paths that depend
        on it set it on their own connections.

    Attributes:
        pool: Client-side pool settings.
        retry: Transient retry policy.

    """

    pool: DbPoolConfig
    retry: DbRetryConfig


class BookingSqlConfig(FrozenModel):
    """Top-level configuration for the booking agent.

    Attributes:
        llm: Chat model configuration.
        agent: Search bounds.
        prompts: Prompt template paths.
        db: Database behavior configuration.
        proposals: Human-in-the-loop proposal store configuration.
        limits: Per-guest room-night limit.

    """

    llm: BookingLlmConfig
    agent: BookingAgentConfig
    prompts: BookingPromptsConfig
    db: BookingDbConfig
    proposals: BookingProposalsConfig
    limits: BookingLimitsConfig


class LoadDataInfoConfig(FrozenModel):
    """Data ingestion configuration for the information loaders (pgvector and Redis).

    Attributes:
        data_path: Relative path to the information pickle dataset folder.

    """

    data_path: Path


class LoadDataBookingConfig(FrozenModel):
    """Data ingestion configuration for PostgreSQL loaders.

    Attributes:
        data_path: Relative path to the booking pickle dataset folder.
        seeded_customer_count: Number of source customers -- the ones with
            the richest pre-existing booking history -- remapped to the
            dense low `customer_id` block ``[1, seeded_customer_count]`` and
            loaded first (see
            `blue_horizon.load_data.booking_pgsql.prepare_customers_dataframe`).
            Every other source customer is still loaded, just with a higher
            id. This is the single source of truth for that count: the UI's
            automated identity picker
            (`blue_horizon.agents.booking.write_ops.list_customers`) and the
            `eval`/stress harnesses' simulated-guest selection both assume
            this exact range, so it must never drift out of sync between
            them.

    """

    data_path: Path
    seeded_customer_count: int


class LoadDataConfig(FrozenModel):
    """Grouped data ingestion configuration.

    Attributes:
        information: Information (FAQ, amenities, services) loader configuration.
        booking_pgsql: PostgreSQL data loader configuration.

    """

    information: LoadDataInfoConfig
    booking_pgsql: LoadDataBookingConfig


class OrchestrationLlmConfig(FrozenModel):
    """LLM configuration for the router or the injection check.

    Attributes:
        model: Chat model identifier.
        reasoning_effort: Reasoning effort hint.
        timeout_s: Network timeout for one LLM call.
        max_retries: Retry budget for transient failures.
        max_output_tokens: Most tokens one response may generate.

    """

    model: str
    reasoning_effort: str
    timeout_s: float
    max_retries: int
    max_output_tokens: int = Field(ge=1)


class OrchestrationRuntimeConfig(FrozenModel):
    """Runtime controls for orchestration retries and timeouts.

    Attributes:
        init_retry_base_s: Initial backoff between initialization attempts.
        init_retry_max_s: Maximum backoff between retries.
        router_timeout_s: Timeout for the router decision step.
        injection_check_timeout_s: Timeout for the injection check node,
            which runs alongside the router.
        info_timeout_s: Timeout for the info agent node.
        booking_timeout_s: Timeout for the booking agent node.
        llm_concurrency: Maximum number of concurrent LLM pipeline executions.
            Limits simultaneous ainvoke calls to prevent token-per-minute
            exhaustion under high concurrency.
        unavailable_retry_after_s: `Retry-After` seconds returned with a
            `/v1/chat` 503 while the orchestrator is not ready (`STARTING`
            or `FAILED`). Short by design: the init loop keeps retrying in
            both states, so a client polling at this interval sees a
            transient outage recover on its own.
        max_history_turns: Most completed guest turns a thread's history
            keeps. Older turns are dropped when each turn finalizes, so the
            router and sub-agents see at most this many earlier turns plus
            the current message, which bounds the tokens a long
            conversation adds to every call.

    """

    init_retry_base_s: float
    init_retry_max_s: float
    router_timeout_s: float
    injection_check_timeout_s: float
    info_timeout_s: float
    booking_timeout_s: float
    llm_concurrency: Annotated[int, Field(ge=1)] = 10
    unavailable_retry_after_s: Annotated[float, Field(gt=0.0)] = 5.0
    max_history_turns: PositiveInt = 10


class OrchestrationModerationConfig(FrozenModel):
    """Settings for the moderation check on every guest message and reply.

    Attributes:
        model: OpenAI moderation model identifier.
        timeout_s: Network timeout for one moderation request.
        max_retries: Retry budget for transient moderation failures.

    """

    model: str
    timeout_s: Annotated[float, Field(gt=0)]
    max_retries: NonNegInt


class OrchestrationPromptsConfig(FrozenModel):
    """Prompt template location for orchestration.

    Attributes:
        folder: Directory relative to the package containing router prompts.
        orchestration_prompt_filename: Router system prompt filename.
        injection_check_prompt_filename: Injection check system prompt
            filename.

    """

    folder: str
    orchestration_prompt_filename: str
    injection_check_prompt_filename: str


class MessagesConfig(FrozenModel):
    """User-facing message strings for orchestration.

    Attributes:
        refusal: Response when the user request is refused.
        error: Response for a chat turn that failed mid-flight (router or
            sub-agent timeout/exception, an empty turn). The guest can send
            the message again; nothing here asserts that doing so will help.
        database_unavailable: Replaces `error` for a booking turn that failed
            because a booking tool could not reach the database. Names the cause
            and, like `error`, invites a resend without promising it helps.
        quota_exhausted: Replaces `error` for a turn that failed because the
            model provider refused it: the project's budget or prepaid credit
            is spent. A resend fails the same way until an operator raises
            the limit, so this string must not invite one.
        unavailable: Message shown while readiness is `STARTING`: the system
            is initializing and expected to recover on its own, so this
            carries no retry instruction.
        failed: Message shown while readiness is `FAILED`: the last startup
            attempt was classified permanent (see `ConfigurationError`). The
            init loop keeps retrying regardless, but this string must not
            offer a retry affordance the guest cannot act on.

    """

    refusal: str
    error: str
    database_unavailable: str
    quota_exhausted: str
    unavailable: str
    failed: str


class OrchestrationConfig(FrozenModel):
    """Top-level orchestration configuration.

    Attributes:
        llm: Router LLM settings.
        injection_check_llm: Injection check LLM settings.
        orchestration: Runtime retry/timeouts.
        moderation: Moderation check settings.
        prompts: Prompt file metadata.
        messages: Configured user-facing strings.

    """

    llm: OrchestrationLlmConfig
    injection_check_llm: OrchestrationLlmConfig
    orchestration: OrchestrationRuntimeConfig
    moderation: OrchestrationModerationConfig
    prompts: OrchestrationPromptsConfig
    messages: MessagesConfig


class ChatConfig(FrozenModel):
    """Limits on what one visitor may send through the chat.

    The UI reads this section straight from the TOML file, since it imports
    no `blue_horizon` code, so these keys are a contract with `ui/app.py`.

    Attributes:
        max_message_chars: Longest message `/v1/chat` accepts. The UI's
            input box stops at the same length, so a guest never reaches
            the API's rejection.
        max_turns_per_hour: Most messages one visitor may send in any
            rolling hour. Enforced by the UI, the only component that knows
            who the visitor is; the API never reads it.

    """

    max_message_chars: PositiveInt
    max_turns_per_hour: PositiveInt


class AxiomLoggingConfig(FrozenModel):
    """Endpoint and batching for the API's log shipping to Axiom.

    Shipping itself is switched on by the ``AXIOM_API_KEY`` and
    ``AXIOM_DATASET`` environment variables, not by this section.

    Attributes:
        otlp_endpoint: Axiom's OTLP logs URL for the organization's region.
        batch_size: Most records sent in one request. Must not exceed
            `max_queue_size`.
        max_queue_size: Most records held while Axiom is slow or
            unreachable. Past it, the oldest queued record is dropped.
        flush_interval_s: Seconds between scheduled sends. A full batch is
            sent sooner.
        export_timeout_s: Longest one send may take, retries included,
            before its batch is dropped. Also bounds how long shutdown waits
            on each remaining batch.

    """

    otlp_endpoint: str
    batch_size: PositiveInt
    max_queue_size: PositiveInt
    flush_interval_s: Annotated[float, Field(gt=0)]
    export_timeout_s: Annotated[float, Field(gt=0)]


class LoggingConfig(FrozenModel):
    """Process-wide logging configuration for the API.

    Attributes:
        level: Root logger level. At ``INFO`` the log records each turn's
            route and outcome, every `search_rooms` call, and every proposal
            created, confirmed, dismissed, or refused.
        quiet_loggers: Third-party loggers held at ``WARNING`` whatever
            `level` is, because at ``INFO`` they log every outbound HTTP
            request.
        axiom: Endpoint and batching for log shipping to Axiom.

    """

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    quiet_loggers: tuple[str, ...]
    axiom: AxiomLoggingConfig


class McpRateLimitConfig(FrozenModel):
    """One token bucket shared by every caller of the MCP server.

    Global rather than per caller, because Prefect Horizon's gateway hides the
    client address, so the server cannot tell callers apart.

    Attributes:
        max_requests_per_second: Sustained MCP requests per second admitted
            across all callers.
        burst_capacity: Most requests admitted at once after an idle spell.

    """

    max_requests_per_second: Annotated[float, Field(gt=0)]
    burst_capacity: PositiveInt


class McpServerConfig(FrozenModel):
    """Settings read only by `mcp_server/mcp_booking.py`.

    Attributes:
        rate_limit: The server-wide request rate limit.

    """

    rate_limit: McpRateLimitConfig


class AppConfig(BaseSettings):
    """Parsed application configuration container.

    TOML configuration is loaded via load_app_config(), which handles both
    packaged resources and custom file paths. Environment variables are loaded
    from .env files automatically.

    Attributes:
        orchestration: Router/orchestrator settings.
        chat: Per-message and per-visitor chat limits.
        info: Information agent settings.
        booking: Booking agent settings.
        load_data: Data ingestion settings for local loaders.
        logging: Log level and third-party loggers to quiet.
        mcp_server: Settings for the MCP server only.
        redis_url: Redis connection URL from environment. This and both
            booking database URLs are required and must be non-blank, so a
            missing or empty one fails configuration loading rather than a
            later connection attempt.
        pgsql_root_parent_db_url: PostgreSQL connection URL from environment
            (``PGSQL_ROOT_PARENT_DB_URL``), authenticated with schema-owner
            privileges against the Parent branch specifically -- the only
            branch `booking_pgsql.reload_sql_tables` may run against (see its
            docstring). Optional; ``None`` when unset (e.g. environments that
            never run the root-DB data loaders). Deliberately not named
            ``PGSQL_ROOT_DB_URL``: that name is reserved for whatever branch
            a `db_integration` test run targets (see
            `tests/booking/test_db_invariants.py`'s `root_db_url` fixture),
            which must never be the Parent branch.
        pgsql_rw_db_url: PostgreSQL connection URL from environment
            (``PGSQL_RW_DB_URL``) for branch DB, authenticated as the
            read-write booking agent role (``bh_agent_rw``). Used by
            write_ops, list_bookings, and the customers/bookings endpoints.
        pgsql_ro_db_url: PostgreSQL connection URL from environment,
            authenticated as the read-only booking agent role (``bh_agent_ro``).
            Used exclusively by the `search_rooms` tool the model can reach.
        axiom_api_key: Axiom API token with ingest permission, from
            ``AXIOM_API_KEY``. Logs are shipped to Axiom only when this and
            `axiom_dataset` are both non-empty.
        axiom_dataset: Axiom dataset the logs are shipped to, from
            ``AXIOM_DATASET``. An environment variable rather than a tunable
            so each deployment can choose its own.

    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    orchestration: OrchestrationConfig
    chat: ChatConfig
    info: InfoRagConfig
    booking: BookingSqlConfig
    load_data: LoadDataConfig
    logging: LoggingConfig
    mcp_server: McpServerConfig
    redis_url: NonBlankStr = Field(validation_alias="REDIS_URL")
    pgsql_root_parent_db_url: str | None = Field(
        default=None, validation_alias="PGSQL_ROOT_PARENT_DB_URL",
    )
    pgsql_rw_db_url: NonBlankStr = Field(validation_alias="PGSQL_RW_DB_URL")
    pgsql_ro_db_url: NonBlankStr = Field(validation_alias="PGSQL_RO_DB_URL")
    axiom_api_key: str | None = Field(default=None, validation_alias="AXIOM_API_KEY")
    axiom_dataset: str | None = Field(default=None, validation_alias="AXIOM_DATASET")


@lru_cache(maxsize=1)
def load_app_config(path: Path | str | None = None) -> AppConfig:
    """Load the merged app configuration.

    Args:
        path: Optional explicit path to a TOML file; defaults to the packaged resource.

    Returns:
        AppConfig: Parsed configuration containing all agent sections.

    Raises:
        RuntimeError: If the provided path is invalid or its contents cannot be parsed.

    """
    toml_data = tomllib.loads(app_config_source_text(path))
    return AppConfig.model_validate(toml_data)


def read_packaged_toml(
    path: Path | str | None,
    *,
    package: str,
    resource: str,
) -> str:
    """Read raw TOML source text from an explicit path or a packaged resource.

    Shared by `blue_horizon.config` and `eval.config`, whose TOML loaders were
    previously identical copies of this function differing only in which
    package/resource they defaulted to.

    Args:
        path: Optional explicit path to a TOML file; falls back to the named
            packaged resource when ``None``.
        package: Package to load the packaged resource from.
        resource: Filename of the packaged resource, used when ``path`` is
            ``None``.

    Returns:
        str: The raw, unparsed TOML text.

    Raises:
        RuntimeError: If ``path`` is provided but does not point to an
            existing file.

    """
    if path is None:
        return (
            importlib_resources.files(package)
            .joinpath(resource)
            .read_text(encoding="utf-8")
        )
    target_path = Path(path).expanduser().resolve()
    if not target_path.exists() or not target_path.is_file():
        msg = f"Config file not found: {target_path}"
        raise RuntimeError(msg)
    return target_path.read_text(encoding="utf-8")


def app_config_source_text(path: Path | str | None = None) -> str:
    """Read the raw TOML source text backing the application configuration.

    Exposed separately from ``load_app_config`` so callers that need to
    fingerprint the exact configuration in effect (e.g. attaching a content
    hash to eval-run metadata) can do so without re-parsing it.

    Args:
        path: Optional explicit path to a TOML file; defaults to the packaged resource.

    Returns:
        The raw, unparsed TOML text.

    Raises:
        RuntimeError: If ``path`` is provided but does not point to an existing file.

    """
    return read_packaged_toml(path, package=BASE_PACKAGE, resource=_APP_CONFIG_RESOURCE)
