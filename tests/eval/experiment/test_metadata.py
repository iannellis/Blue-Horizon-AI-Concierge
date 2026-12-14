"""Tests for `metadata`'s pure helpers."""

# ruff: noqa: SLF001, PLR2004

from __future__ import annotations

import hashlib

from eval.experiment import metadata


class TestDropEmpty:
    """`_drop_empty` drops None and empty strings but keeps falsy values."""

    def test_keeps_false_and_zero(self) -> None:
        """False and 0 are meaningful and survive the filter."""
        kept = {"dirty": False, "limit": 0, "name": "x"}

        assert metadata._drop_empty(kept) == kept

    def test_drops_none_and_empty_string(self) -> None:
        """None and an empty string are removed."""
        assert metadata._drop_empty({"a": None, "b": "", "c": 1}) == {"c": 1}


def test_hash_text_is_a_12_char_sha256_prefix() -> None:
    """The fingerprint is the first 12 hex digits of the SHA-256 digest."""
    expected = hashlib.sha256(b"abc").hexdigest()[:12]

    assert metadata._hash_text("abc") == expected
    assert len(metadata._hash_text("")) == 12
