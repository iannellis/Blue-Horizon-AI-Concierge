"""Configuration shared by the eval and stress harnesses.

Holds the eval database settings both harnesses read from the environment,
the Neon and orchestration sections both TOML files carry, and the path
resolver their output sections use. Each harness's own configuration lives
in `eval.experiment.config` and `eval.stress.config`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from blue_horizon.config import FrozenModel, NonBlankStr, PositiveInt

_BASE_DIR = Path(__file__).resolve().parents[2]


class EvalDbSettings(BaseSettings):
    """Shared read-write/read-only eval database URL overrides.

    Both `EvalConfig` and `StressEvalConfig` declare the same pair of
    optional Postgres URL overrides (plus the Neon API key), used to point
    the booking agent's pools at an eval-specific database branch instead of
    the application's default `PGSQL_RW_DB_URL`/`PGSQL_RO_DB_URL`.

    Attributes:
        pgsql_rw_eval_db_url: Read-write PostgreSQL database URL override
            (`bh_agent_rw`). When set, takes precedence over
            ``PGSQL_RW_DB_URL`` for the booking agent's write pool,
            propose/write tools, and evaluator pool connections.
        pgsql_ro_eval_db_url: Read-only PostgreSQL database URL override
            (`bh_agent_ro`), used exclusively by `search_rooms`. When set, takes
            precedence over ``PGSQL_RO_DB_URL``. Must be set alongside
            `pgsql_rw_eval_db_url` and point at the same database -- leaving
            it unset while overriding the read-write URL runs the model's
            searches against the write role, defeating the point of the
            split.

            Both reject an empty or all-whitespace value instead of
            treating it as unset. ``use_eval_database`` refuses to run unless
            both are set, so a blank override can never fall back to the
            application URL, which in a local ``.env`` is Production.
        neon_api_key: API key for authenticating with the Neon management
            API, required when resetting a Neon branch before a run.

    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    pgsql_rw_eval_db_url: NonBlankStr | None = Field(
        default=None,
        validation_alias="PGSQL_RW_EVAL_DB_URL",
    )
    pgsql_ro_eval_db_url: NonBlankStr | None = Field(
        default=None,
        validation_alias="PGSQL_RO_EVAL_DB_URL",
    )
    neon_api_key: str | None = Field(
        default=None,
        validation_alias="NEON_API_KEY",
    )


class OrchestrationConfig(FrozenModel):
    """Configuration for orchestration startup timing.

    Attributes:
        ready_timeout_s: Timeout (seconds) to wait for orchestration readiness.

    """

    ready_timeout_s: Annotated[float, Field(ge=0.1)]


class NeonConfig(FrozenModel):
    """Neon branch configuration for eval/stress branch resets.

    Consumed by `eval.core.neon.reset_branch` (and its `python -m eval.core.neon` CLI),
    which resets a named branch to its parent baseline before a
    `db_integration` test run, an eval, or a stress run. Lives in `eval/`,
    not `blue_horizon/`: the serving app never resets a branch itself.

    Attributes:
        project_id: Neon project ID (visible in the console URL).
        branch_name: Name of the branch to reset to its parent baseline.
        lock_retry_attempts: Retry attempts when the branch is locked (HTTP 423).
            Must be at least 1.
        lock_retry_delay_s: Seconds to wait between lock retry attempts.
        operation_poll_interval_s: Seconds to wait between polls of a restore
            operation's status. The restore API call returns as soon as Neon
            accepts the request, not once the branch is actually restored, so
            callers must poll until the operation reports "finished" before
            treating the branch as ready.
        operation_poll_timeout_s: Maximum seconds to wait for a restore
            operation to reach a terminal status before giving up.
        http_timeout_s: Timeout in seconds for each HTTP request to the Neon
            management API. An archived branch takes longer than the
            client's default timeout to wake up and respond, so this must be
            generous enough to cover that cold start.

    """

    project_id: str
    branch_name: str
    lock_retry_attempts: PositiveInt = 8
    lock_retry_delay_s: Annotated[float, Field(ge=0.0)] = 5.0
    operation_poll_interval_s: Annotated[float, Field(ge=0.0)] = 2.0
    operation_poll_timeout_s: Annotated[float, Field(gt=0.0)] = 120.0
    http_timeout_s: Annotated[float, Field(gt=0.0)] = 30.0


def resolve_path(value: object) -> Path:
    """Resolve a configured output/log path relative to the repository root.

    Shared `field_validator` body for `eval.experiment.config.ExperimentConfig`
    and `eval.stress.config.StressOutputConfig`.

    Args:
        value: Raw config value representing a path.

    Returns:
        Resolved Path instance.

    Raises:
        TypeError: If the value cannot be interpreted as a path.

    """
    if isinstance(value, Path):
        path = value.expanduser()
    elif isinstance(value, str):
        if not value.strip():
            msg = "Path values cannot be empty."
            raise TypeError(msg)
        path = Path(value).expanduser()
    else:
        msg = f"Invalid path value: {value!r}"
        raise TypeError(msg)
    if not path.is_absolute():
        path = _BASE_DIR / path
    return path.resolve()
