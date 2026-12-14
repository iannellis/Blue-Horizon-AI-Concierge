"""Tests for eval/_utils.py helper functions.

All functions are pure; no I/O or mocking required. Also covers the secret
redaction in `eval.core.utils`.
"""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from eval.core.utils import (
    _redact_secrets,
    coerce_float,
    json_safe,
    json_value,
    preview,
    truncate,
)


@pytest.mark.parametrize(
    ("value", "limit", "expected"),
    [
        pytest.param(None, 100, "", id="none"),
        pytest.param("hello", 0, "", id="zero-limit"),
        pytest.param("hello", -1, "", id="negative-limit"),
        pytest.param("hi", 10, "hi", id="short"),
        pytest.param("hello", 5, "hello", id="exactly-at-limit"),
        pytest.param("abcdefgh", 6, "abc...", id="over-limit-ellipsis"),
        pytest.param("hello", 1, "h", id="limit-1-no-ellipsis"),
        pytest.param("hello", 2, "he", id="limit-2-no-ellipsis"),
        pytest.param("hello", 3, "hel", id="limit-3-no-ellipsis"),
        pytest.param("hello", 4, "h...", id="limit-4-ellipsis"),
        pytest.param(42, 10, "42", id="int-coerced"),
        pytest.param(123456789, 5, "12...", id="int-truncated"),
    ],
)
def test_truncate(value: object, limit: int, expected: str) -> None:
    """truncate() coerces to str and enforces the limit, ellipsis only above 3.

    Args:
        value: Value to truncate.
        limit: Maximum length of the result.
        expected: Expected result.

    """
    assert truncate(value, limit) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(3, 3.0, id="int"),
        pytest.param(1.5, 1.5, id="float"),
        pytest.param("3.14", pytest.approx(3.14), id="string-float"),
        pytest.param("1", 1.0, id="string-int"),
        pytest.param("  2.5  ", pytest.approx(2.5), id="whitespace"),
        pytest.param("abc", None, id="non-numeric"),
        pytest.param(None, None, id="none"),
        pytest.param(True, None, id="bool-true"),
        pytest.param(False, None, id="bool-false"),
        pytest.param(float("nan"), None, id="nan"),
        pytest.param(float("inf"), None, id="inf"),
        pytest.param(float("-inf"), None, id="neg-inf"),
        pytest.param("nan", None, id="nan-string"),
        pytest.param("inf", None, id="inf-string"),
    ],
)
def test_coerce_float(value: object, expected: float | None) -> None:
    """coerce_float() converts only unambiguous finite numbers.

    Args:
        value: Input value.
        expected: Expected float, or None when rejected.

    """
    assert coerce_float(value) == expected


class _Model(BaseModel):
    """Pydantic model with several fields for json_safe."""

    key: str = "route_accuracy"
    score: float | None = 1.0
    comment: str | None = None


@dataclass
class _Dataclass:
    """Dataclass for json_safe."""

    name: str = "test"
    value: int = 99


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, None, id="none"),
        pytest.param("hello", "hello", id="str"),
        pytest.param(42, 42, id="int"),
        pytest.param(1.5, 1.5, id="float"),
        pytest.param(True, True, id="bool"),
        pytest.param({"a": 1, "b": None}, {"a": 1, "b": None}, id="dict"),
        pytest.param([1, "two", None], [1, "two", None], id="list"),
        pytest.param({"o": [{"i": 42}]}, {"o": [{"i": 42}]}, id="nested"),
        # BaseModel is iterable, so model_dump() must win over the Iterable branch.
        pytest.param(
            _Model(),
            {"key": "route_accuracy", "score": 1.0, "comment": None},
            id="pydantic-model-dump",
        ),
        pytest.param(_Dataclass(), {"name": "test", "value": 99}, id="dataclass"),
        pytest.param(
            SimpleNamespace(foo="bar", num=7),
            {"foo": "bar", "num": 7},
            id="namespace",
        ),
    ],
)
def test_json_safe(value: object, expected: object) -> None:
    """json_safe() converts values to JSON-serialisable structures.

    Args:
        value: Input value.
        expected: Expected serialisable form.

    """
    assert json_safe(value) == expected


def test_json_safe_falls_back_to_str() -> None:
    """Bytes and objects with no known protocol become strings."""

    class Opaque:
        """Object with no __dict__, model_dump, or dict."""

        __slots__ = ()

    assert isinstance(json_safe(b"hello"), str)
    assert isinstance(json_safe(Opaque()), str)


@pytest.mark.parametrize(
    ("value", "max_len", "expected"),
    [
        pytest.param(None, None, "null", id="none"),
        pytest.param({"key": "val"}, None, '{"key": "val"}', id="dict"),
        pytest.param([1, 2, 3], None, "[1, 2, 3]", id="list"),
        pytest.param({"data": "hello world"}, 5, '{"dat...', id="truncated"),
        pytest.param(42, 100, "42", id="under-max-len"),
        pytest.param("hello", 0, '"hello"', id="zero-means-no-limit"),
    ],
)
def test_json_value(value: object, max_len: int | None, expected: str) -> None:
    """json_value() serialises to JSON with optional truncation.

    Args:
        value: Value to serialise.
        max_len: Optional length cap; 0 or None means no limit.
        expected: Expected JSON string.

    """
    kwargs: dict[str, Any] = {} if max_len is None else {"max_len": max_len}
    assert json_value(value, **kwargs) == expected


def test_json_value_without_max_len_keeps_everything() -> None:
    """Without max_len, a long payload round-trips whole."""
    long_str = "x" * 1000
    assert json.loads(json_value({"data": long_str})) == {"data": long_str}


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
    assert _KEY_VALUE not in preview({"key": _KEY_VALUE})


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
