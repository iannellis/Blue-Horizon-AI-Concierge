"""Tests for eval/langsmith_target/_text_utils.py secret redaction."""

# ruff: noqa: S101

from __future__ import annotations

from typing import TYPE_CHECKING

from eval.langsmith_target._text_utils import _preview, _redact_secrets

if TYPE_CHECKING:
    import pytest

_KEY_VALUE = "AbCdEf0123456789xyz"


def test_secret_env_var_value_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The value of a secret env var is removed, wherever it appears.

    Args:
        monkeypatch: Pytest fixture setting the secret.

    """
    monkeypatch.setenv("NEON_API_KEY", _KEY_VALUE)
    redacted = _redact_secrets(f"api_key={_KEY_VALUE} done")
    assert _KEY_VALUE not in redacted
    assert "[REDACTED]" in redacted
    assert _KEY_VALUE not in _preview({"key": _KEY_VALUE})


def test_secret_env_var_name_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Naming a variable leaks nothing, so the name itself is kept.

    Args:
        monkeypatch: Pytest fixture setting the secret.

    """
    monkeypatch.setenv("OPENAI_API_KEY", _KEY_VALUE)
    assert _redact_secrets("set OPENAI_API_KEY first") == "set OPENAI_API_KEY first"


def test_short_secret_value_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """A too-short value would mangle ordinary text, so it is skipped.

    Args:
        monkeypatch: Pytest fixture setting the secret.

    """
    monkeypatch.setenv("AXIOM_API_KEY", "a")
    assert _redact_secrets("a cat") == "a cat"
