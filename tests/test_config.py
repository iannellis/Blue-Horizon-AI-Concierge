"""Tests for the shared configuration parsing."""
# ruff: noqa: S101

import copy
import importlib.resources as importlib_resources
import tomllib
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from blue_horizon.config import AppConfig, NonBlankStr, NonNegInt, PositiveInt
from blue_horizon.config import FrozenModel as _FrozenModel

EXPECTED_BATCH_SIZE = 64
EXPECTED_MAX_SEARCH_CALLS = 4
EXPECTED_DEFAULT_SEARCH_RESULTS = 4
EXPECTED_MAX_SEARCH_RESULTS = 15
EXPECTED_DATA_PATH = Path("data/pandas")
EXPECTED_PROPOSAL_TTL_S = 1800.0
EXPECTED_MAX_ROOM_NIGHTS = 60
EXPECTED_SEEDED_CUSTOMER_COUNT = 15
EXPECTED_MAX_MESSAGE_CHARS = 500
EXPECTED_MAX_TURNS_PER_HOUR = 7
EXPECTED_MAX_HISTORY_TURNS = 25

SAMPLE_APP_CONFIG: dict[str, object] = {
    "orchestration": {
        "llm": {
            "model": "gpt-5-nano",
            "reasoning_effort": "low",
            "timeout_s": 15.0,
            "max_retries": 2,
            "max_output_tokens": 8000,
        },
        "injection_check_llm": {
            "model": "gpt-5-nano",
            "reasoning_effort": "none",
            "timeout_s": 15.0,
            "max_retries": 2,
            "max_output_tokens": 100,
        },
        "orchestration": {
            "llm_concurrency": 25,
            "unavailable_retry_after_s": 5.0,
            "max_history_turns": EXPECTED_MAX_HISTORY_TURNS,
            "init_retry_base_s": 2.0,
            "init_retry_max_s": 10.0,
            "router_timeout_s": 30.0,
            "injection_check_timeout_s": 30.0,
            "info_timeout_s": 60,
            "booking_timeout_s": 60,
        },
        "moderation": {
            "model": "omni-moderation-latest",
            "timeout_s": 10.0,
            "max_retries": 2,
        },
        "prompts": {
            "folder": "system_prompts",
            "orchestration_prompt_filename": "orchestration_prompt.txt",
            "injection_check_prompt_filename": "injection_check.txt",
        },
        "messages": {
            "refusal": (
                "I'm sorry, I cannot help with that query. "
                "I can only provide information about the hotel and "
                "help with room bookings."
            ),
            "error": (
                "Sorry - there was a problem processing your request. Please try again."
            ),
            "database_unavailable": (
                "Sorry - the booking system could not be reached. "
                "You can send it again."
            ),
            "quota_exhausted": (
                "Sorry - this demo has reached its usage limit for now."
            ),
            "unavailable": (
                "Sorry - the system isn't available at the moment. "
                "Please try again shortly."
            ),
            "failed": (
                "Sorry - the system hit a problem that will not resolve on "
                "its own. Please check back later."
            ),
        },
    },
    "chat": {
        "max_message_chars": EXPECTED_MAX_MESSAGE_CHARS,
        "max_turns_per_hour": EXPECTED_MAX_TURNS_PER_HOUR,
    },
    "info": {
        "retrieval": {
            "top_k": 4,
            "vector_dims": 1536,
            "max_context_items": 20,
            "max_queries": 4,
        },
        "embeddings": {
            "model": "text-embedding-3-small",
            "batch_size": EXPECTED_BATCH_SIZE,
            "timeout_s": 20.0,
            "max_retries": 2,
        },
        "llm": {
            "model": "gpt-5.2",
            "reasoning_effort": "medium",
            "timeout_s": 20.0,
            "max_retries": 2,
            "max_output_tokens": 8000,
        },
        "db": {
            "pool": {
                "min_size": 0,
                "max_size": 10,
                "timeout_s": 10.0,
                "max_idle_s": 240.0,
                "reconnect_timeout_s": 30.0,
            },
            "retry": {
                "max_transient_retries": 1,
                "transient_retry_backoff_s": 0.15,
            },
        },
        "prompts": {
            "folder": "system_prompts",
            "system_prompt_filename": "information_prompt.txt",
            "parser_prompt_filename": "information_parser.txt",
        },
    },
    "booking": {
        "llm": {
            "model": "gpt-5-mini",
            "reasoning_effort": "low",
            "timeout_s": 20.0,
            "max_retries": 2,
            "max_output_tokens": 8000,
        },
        "prompts": {
            "folder": "system_prompts",
            "system_prompt_filename": "rooms_sql_prompt.txt",
        },
        "agent": {
            "default_search_results": EXPECTED_DEFAULT_SEARCH_RESULTS,
            "max_search_results": EXPECTED_MAX_SEARCH_RESULTS,
            "max_search_calls_per_turn": EXPECTED_MAX_SEARCH_CALLS,
            "max_model_calls_per_turn": 8,
            "max_search_room_numbers": 10,
        },
        "db": {
            "pool": {
                "min_size": 0,
                "max_size": 10,
                "timeout_s": 10.0,
                "max_idle_s": 240.0,
                "reconnect_timeout_s": 30.0,
            },
            "retry": {
                "max_transient_retries": 1,
                "transient_retry_backoff_s": 0.15,
            },
        },
        "proposals": {"ttl_s": EXPECTED_PROPOSAL_TTL_S},
        "limits": {
            "max_room_nights_per_guest": EXPECTED_MAX_ROOM_NIGHTS,
            "room_night_window_hours": 24,
        },
    },
    "load_data": {
        "information": {"data_path": str(EXPECTED_DATA_PATH)},
        "booking_pgsql": {
            "data_path": str(EXPECTED_DATA_PATH),
            "seeded_customer_count": EXPECTED_SEEDED_CUSTOMER_COUNT,
        },
    },
    "logging": {
        "level": "INFO",
        "quiet_loggers": ["httpx"],
        "axiom": {
            "otlp_endpoint": "https://example.invalid/v1/logs",
            "batch_size": 100,
            "max_queue_size": 1000,
            "flush_interval_s": 1.0,
            "export_timeout_s": 2.0,
        },
    },
    "mcp_server": {
        "rate_limit": {"max_requests_per_second": 2.0, "burst_capacity": 20},
    },
}


def test_parse_app_config_from_dict() -> None:
    """Verify dict-based parsing returns the expected values."""
    cfg = AppConfig.model_validate(SAMPLE_APP_CONFIG)
    assert cfg.orchestration.llm.model == "gpt-5-nano"
    assert cfg.info.embeddings.batch_size == EXPECTED_BATCH_SIZE
    assert cfg.booking.agent.max_search_calls_per_turn == EXPECTED_MAX_SEARCH_CALLS
    assert (
        cfg.booking.agent.default_search_results == EXPECTED_DEFAULT_SEARCH_RESULTS
    )
    assert cfg.booking.agent.max_search_results == EXPECTED_MAX_SEARCH_RESULTS
    assert cfg.booking.proposals.ttl_s == EXPECTED_PROPOSAL_TTL_S
    assert (
        cfg.booking.limits.max_room_nights_per_guest == EXPECTED_MAX_ROOM_NIGHTS
    )
    assert cfg.load_data.information.data_path == EXPECTED_DATA_PATH
    assert (
        cfg.load_data.booking_pgsql.seeded_customer_count
        == EXPECTED_SEEDED_CUSTOMER_COUNT
    )
    assert cfg.logging.quiet_loggers == ("httpx",)
    assert cfg.chat.max_message_chars == EXPECTED_MAX_MESSAGE_CHARS
    assert cfg.chat.max_turns_per_hour == EXPECTED_MAX_TURNS_PER_HOUR
    assert (
        cfg.orchestration.orchestration.max_history_turns
        == EXPECTED_MAX_HISTORY_TURNS
    )


def test_default_search_results_cannot_exceed_maximum() -> None:
    """A default above the maximum would make every search a clamped one."""
    config = copy.deepcopy(SAMPLE_APP_CONFIG)
    booking = cast("dict[str, dict[str, object]]", config["booking"])
    booking["agent"]["default_search_results"] = EXPECTED_MAX_SEARCH_RESULTS + 1
    with pytest.raises(ValidationError, match="cannot exceed max_search_results"):
        AppConfig.model_validate(config)


def test_model_call_cap_must_exceed_search_cap() -> None:
    """A model-call cap at the search cap leaves no call for the reply."""
    config = copy.deepcopy(SAMPLE_APP_CONFIG)
    booking = cast("dict[str, dict[str, object]]", config["booking"])
    booking["agent"]["max_model_calls_per_turn"] = EXPECTED_MAX_SEARCH_CALLS
    with pytest.raises(ValidationError, match="must exceed max_search_calls"):
        AppConfig.model_validate(config)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("load_data", "booking_pgsql", "seeded_customer_count"), 0),
        (("info", "db", "pool", "max_size"), 0),
    ],
)
def test_zero_count_fields_are_rejected(path: tuple[str, ...], value: int) -> None:
    """A zero customer count or pool size fails at load rather than later."""
    config = copy.deepcopy(SAMPLE_APP_CONFIG)
    section: dict[str, object] = config
    for key in path[:-1]:
        section = cast("dict[str, object]", section[key])
    section[path[-1]] = value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(config)


def test_load_packaged_app_config() -> None:
    """Load the packaged app_config via importlib.resources and parse it.

    Asserts shape/type sanity, not specific literal values. This test's job
    is to catch a schema-breaking change -- e.g. a typo'd TOML key that
    Pydantic would otherwise silently ignore -- not to pin today's tunables.
    A deliberate retune in app_config.toml (seeded_customer_count, a
    timeout, a retry count, ...) should never fail this test; that
    round-trip is already covered, against values this module controls, by
    `test_parse_app_config_from_dict`.
    """
    data = tomllib.loads(
        importlib_resources.files("blue_horizon")
        .joinpath("app_config.toml")
        .read_text(encoding="utf-8"),
    )
    cfg = AppConfig.model_validate(data)
    assert cfg.orchestration.messages.unavailable
    assert cfg.orchestration.messages.failed
    assert cfg.orchestration.orchestration.unavailable_retry_after_s > 0
    assert cfg.orchestration.orchestration.max_history_turns > 0
    assert cfg.chat.max_message_chars > 0
    assert cfg.chat.max_turns_per_hour > 0
    assert cfg.info.db.pool.max_size > 0
    assert (
        0
        < cfg.booking.agent.default_search_results
        <= cfg.booking.agent.max_search_results
    )
    assert cfg.booking.proposals.ttl_s > 0
    assert cfg.booking.limits.max_room_nights_per_guest > 0
    assert cfg.booking.limits.room_night_window_hours > 0
    assert isinstance(cfg.load_data.booking_pgsql.data_path, Path)
    assert cfg.load_data.booking_pgsql.seeded_customer_count > 0
    assert cfg.logging.level


class _PositiveModel(_FrozenModel):
    """Minimal model exercising `PositiveInt` in isolation."""

    a: PositiveInt


class _NonNegModel(_FrozenModel):
    """Minimal model exercising `NonNegInt` in isolation."""

    a: NonNegInt


class TestRangeCheckedTypes:
    """`PositiveInt`/`NonNegInt` reject out-of-range values instead of coercing them."""

    @pytest.mark.parametrize("value", [-5, 0])
    def test_positive_int_rejects_below_one(self, value: int) -> None:
        """Zero and negatives fail validation rather than becoming 1."""
        with pytest.raises(ValidationError):
            _PositiveModel(a=value)

    def test_positive_int_accepts_boundary(self) -> None:
        """One is the smallest valid value."""
        assert _PositiveModel(a=1).a == 1

    def test_positive_int_passes_through_in_range_value(self) -> None:
        """A value already >= 1 is left unchanged."""
        assert _PositiveModel(a=7).a == 7  # noqa: PLR2004

    def test_non_neg_int_rejects_negative(self) -> None:
        """A negative value fails validation rather than becoming 0."""
        with pytest.raises(ValidationError):
            _NonNegModel(a=-5)

    def test_non_neg_int_accepts_zero(self) -> None:
        """Zero is the smallest valid value."""
        assert _NonNegModel(a=0).a == 0


class _NonBlankModel(_FrozenModel):
    """Minimal model exercising `NonBlankStr` in isolation."""

    a: NonBlankStr


class TestNonBlankStr:
    """`NonBlankStr` rejects a value that could never name a reachable service.

    Like the integer range types it does not coerce: there is no
    sensible default URL to substitute for an empty one.
    """

    @pytest.mark.parametrize("value", ["", "   ", "\t\n"])
    def test_blank_value_is_rejected(self, value: str) -> None:
        """An empty or all-whitespace string fails validation."""
        with pytest.raises(ValidationError):
            _NonBlankModel(a=value)

    def test_surrounding_whitespace_is_stripped(self) -> None:
        """A value with stray whitespace, as from a hand-edited `.env`, is kept."""
        assert _NonBlankModel(a=" postgresql://x ").a == "postgresql://x"


class TestFrozenModel:
    """`FrozenModel` subclasses reject attribute mutation after construction."""

    def test_assignment_after_construction_raises(self) -> None:
        """Mutating a field on an already-built instance raises."""
        model = _PositiveModel(a=3)
        with pytest.raises(ValidationError):
            model.a = 9
