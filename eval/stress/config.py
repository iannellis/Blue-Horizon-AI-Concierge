"""Configuration for the stress test harness.

Parsed from the packaged ``stress_config.toml`` next to this module, plus the
eval database URLs from the environment.
"""

from __future__ import annotations

import tomllib
from datetime import date  # noqa: TC003
from functools import lru_cache
from pathlib import Path  # noqa: TC003
from typing import Annotated

from pydantic import Field, field_validator

from blue_horizon.config import (
    FrozenModel,
    NonNegInt,
    PositiveInt,
    read_packaged_toml,
)
from eval.core.config import (
    EvalDbSettings,
    NeonConfig,
    OrchestrationConfig,
    resolve_path,
)

_STRESS_CONFIG_PACKAGE = "eval.stress"
_STRESS_CONFIG_RESOURCE = "stress_config.toml"


class StressWorkloadConfig(FrozenModel):
    """Workload and operation-mix parameters for stress-test runs.

    Attributes:
        users: Number of concurrent simulated users.
        ops_per_user: Number of operations per user.
        max_concurrency: Maximum concurrent users.
        book_weight: Relative weight for BOOK operations in the op-type mix.
        modify_weight: Relative weight for MODIFY operations in the op-type mix.
        cancel_weight: Relative weight for CANCEL operations in the op-type mix.

    """

    users: PositiveInt
    ops_per_user: PositiveInt
    max_concurrency: PositiveInt
    book_weight: Annotated[float, Field(ge=0.0)] = 0.5
    modify_weight: Annotated[float, Field(ge=0.0)] = 0.25
    cancel_weight: Annotated[float, Field(ge=0.0)] = 0.25


class StressTargetsConfig(FrozenModel):
    """Availability target discovery parameters for stress-test runs.

    Attributes:
        stay_nights: Nights per booking in generated targets.
        num_targets: Number of available targets to precompute.
        hot_target_count: Hot contention target subset size.
        hot_target_probability: Probability of selecting a hot target vs any target.
        start_date: Search start date for availability targets.
        horizon_days: Search horizon in days from start_date.

    """

    stay_nights: PositiveInt
    num_targets: PositiveInt
    hot_target_count: NonNegInt
    hot_target_probability: Annotated[float, Field(ge=0.0, le=1.0)] = 0.8
    start_date: date
    horizon_days: PositiveInt


class StressDbConfig(FrozenModel):
    """Database connection and retry parameters for stress-test runs.

    Attributes:
        pool_max: Maximum size of the database connection pool.
        db_retry_attempts: Retry attempts on transient DB connection errors.
        db_retry_delay_s: Base delay in seconds between DB retry attempts.
        reconcile_max_detail: Maximum entries in reconciliation failure detail lists.

    """

    pool_max: PositiveInt
    db_retry_attempts: PositiveInt = 3
    db_retry_delay_s: Annotated[float, Field(ge=0.0)] = 2.0
    reconcile_max_detail: PositiveInt = 10


class StressOutputConfig(FrozenModel):
    """Output path configuration for stress-test runs.

    Attributes:
        output_dir: Base output directory for stress artifacts.
        log_dir: Directory for stress run logs.

    """

    output_dir: Path
    log_dir: Path

    _normalize_output_paths = field_validator(
        "output_dir", "log_dir", mode="before",
    )(resolve_path)


class StressConfig(FrozenModel):
    """Configuration for stress-test runs, composed from sub-sections.

    Attributes:
        workload: Workload and operation-mix parameters.
        targets: Availability target discovery parameters.
        db: Database connection and retry parameters.
        output: Output path configuration.

    """

    workload: StressWorkloadConfig
    targets: StressTargetsConfig
    db: StressDbConfig
    output: StressOutputConfig


class StressEvalConfig(EvalDbSettings):
    """Parsed stress-test configuration container.

    TOML configuration is loaded via ``load_stress_config()``.  Environment
    variables are read from the process environment or a ``.env`` file.

    Attributes:
        neon: Neon branch reset configuration for stress runs.
        orchestration: Orchestration readiness timing.
        stress: Stress-test workload, target, and database parameters.

    """

    neon: NeonConfig
    orchestration: OrchestrationConfig
    stress: StressConfig


@lru_cache(maxsize=1)
def load_stress_config(path: Path | str | None = None) -> StressEvalConfig:
    """Load stress-test configuration from a TOML file.

    Args:
        path: Optional explicit path to a TOML file; defaults to the packaged
            stress_config.toml resource.

    Returns:
        Parsed StressEvalConfig instance.

    Raises:
        RuntimeError: If the provided path is invalid or TOML cannot be parsed.

    """
    text = read_packaged_toml(
        path, package=_STRESS_CONFIG_PACKAGE, resource=_STRESS_CONFIG_RESOURCE,
    )
    return StressEvalConfig.model_validate(tomllib.loads(text))
