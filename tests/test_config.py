"""Tests for the shared configuration parsing."""
# ruff: noqa: S101

import tomllib
from typing import Any

import pytest
from pydantic import ValidationError

from blue_horizon.config import (
    AppConfig,
    NonBlankStr,
    PositiveInt,
    app_config_source_text,
)
from blue_horizon.config import FrozenModel as _FrozenModel


def _packaged_config_dict() -> dict[str, Any]:
    """Parse the packaged `app_config.toml` into a fresh, mutable dict.

    Returns:
        The raw config dict, safe for a test to override in place.

    """
    return tomllib.loads(app_config_source_text())


def test_default_search_results_cannot_exceed_maximum() -> None:
    """A default above the maximum would make every search a clamped one."""
    config = _packaged_config_dict()
    agent = config["booking"]["agent"]
    agent["default_search_results"] = agent["max_search_results"] + 1
    with pytest.raises(ValidationError, match="cannot exceed max_search_results"):
        AppConfig.model_validate(config)


def test_model_call_cap_must_exceed_search_cap() -> None:
    """A model-call cap at the search cap leaves no call for the reply."""
    config = _packaged_config_dict()
    agent = config["booking"]["agent"]
    agent["max_model_calls_per_turn"] = agent["max_search_calls_per_turn"]
    with pytest.raises(ValidationError, match="must exceed max_search_calls"):
        AppConfig.model_validate(config)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("load_data", "booking_pgsql", "seeded_customer_count"), 0),
        (("booking", "db", "pool", "max_size"), 0),
    ],
)
def test_zero_count_fields_are_rejected(path: tuple[str, ...], value: int) -> None:
    """A zero customer count or pool size fails at load rather than later."""
    config = _packaged_config_dict()
    section = config
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(config)


def test_packaged_app_config_validates() -> None:
    """The packaged TOML parses into `AppConfig`, catching typo'd keys."""
    assert AppConfig.model_validate(_packaged_config_dict()).chat.max_message_chars > 0


class _PositiveModel(_FrozenModel):
    """Minimal model exercising `PositiveInt` in isolation."""

    a: PositiveInt


def test_positive_int_rejects_zero() -> None:
    """`PositiveInt` fails validation on zero rather than coercing it."""
    with pytest.raises(ValidationError):
        _PositiveModel(a=0)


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
