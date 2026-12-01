"""Tests for the information pgvector loader helpers.

These tests stay pure with respect to PostgreSQL and embeddings. They cover
schema validation, record normalization, the embedded text layout, and the
Redis loader's node wrapper.
"""

# ruff: noqa: S101

from pathlib import Path

import pandas as pd
import pytest

from blue_horizon.agents.information.models import Source
from blue_horizon.load_data.information_pgsql import (
    _AMENITIES_SCHEMA,
    InfoDoc,
    embedding_text,
    get_amenities_docs,
    get_faq_docs,
    get_services_docs,
    load_dataframe,
)
from blue_horizon.load_data.information_redis import to_text_node


def _amenities_frame(index: list[object]) -> pd.DataFrame:
    """Build a one-row amenities frame whose optional fields are all missing.

    Args:
        index: Row index to give the frame.

    Returns:
        pd.DataFrame: Frame with a name and otherwise empty fields.

    """
    return pd.DataFrame(
        {
            "name": ["Spa Access"],
            "description": [None],
            "category": [None],
            "price": [None],
            "duration": [None],
            "availability": [None],
            "booking_required": [None],
            "min_notice_hours": [None],
        },
        index=index,
    )


def _services_frame(index: list[object]) -> pd.DataFrame:
    """Build a one-row services frame whose optional fields are all missing.

    Args:
        index: Row index to give the frame.

    Returns:
        pd.DataFrame: Frame with a name and otherwise empty fields.

    """
    return pd.DataFrame(
        {
            "name": ["Airport Transfer"],
            "description": [None],
            "service_type": [None],
            "duration_minutes": [None],
            "price": [None],
            "department": [None],
            "booking_required": [None],
            "min_notice_hours": [None],
        },
        index=index,
    )


class TestLoadDataFrame:
    """load_dataframe validates pickled datasets with Pandera schemas."""

    def test_invalid_numeric_value_exits(self, tmp_path: Path) -> None:
        """Pandera rejects non-coercible numeric values instead of defaulting them."""
        path = tmp_path / "amenities.pkl"
        pd.DataFrame(
            {
                "name": ["Spa Access"],
                "description": ["All day spa access"],
                "category": ["wellness"],
                "price": ["free"],
                "duration": [60],
                "availability": ["daily"],
                "booking_required": ["True"],
                "min_notice_hours": [2],
            },
        ).to_pickle(path)

        with pytest.raises(SystemExit):
            load_dataframe("Amenities", path, _AMENITIES_SCHEMA)


class TestFaqDocs:
    """get_faq_docs vectorizes string defaults before InfoDoc creation."""

    def test_missing_values_default_cleanly(self) -> None:
        """Missing FAQ string fields are filled with empty/general defaults."""
        df = pd.DataFrame(
            {
                "question": [None],
                "answer": [None],
                "category": [None],
                "subcategory": [None],
                "keywords": [None],
                "last_updated": [None],
            },
            index=["faq-1"],
        )

        doc = get_faq_docs(df)[0]

        assert doc.text == "Question:\n\n\nAnswer:\n"
        assert doc.metadata == {
            "category": "general",
            "subcategory": "general",
            "keywords": "",
            "last_updated": "",
        }

    def test_id_and_source(self) -> None:
        """The doc id is the stringified row index and the source is FAQ."""
        df = pd.DataFrame(
            {
                "question": ["Q"],
                "answer": ["A"],
                "category": ["c"],
                "subcategory": ["s"],
                "keywords": ["k"],
                "last_updated": ["2024-01-01"],
            },
            index=[7],
        )

        doc = get_faq_docs(df)[0]

        assert doc.doc_id == "7"
        assert doc.source is Source.FAQ


class TestAmenitiesDocs:
    """get_amenities_docs vectorizes defaults for text and numeric metadata."""

    def test_missing_values_default_cleanly(self) -> None:
        """Missing amenity values are defaulted without row-wise helper calls."""
        doc = get_amenities_docs(_amenities_frame(["amenity-1"]))[0]

        assert doc.text == "Name:Spa Access\n\nDescription:\n"
        assert doc.metadata == {
            "category": "general",
            "price": 0.0,
            "duration": 0.0,
            "availability": "",
            "booking_required": "False",
            "min_notice_hours": 0.0,
        }

    def test_id_and_source(self) -> None:
        """The doc id is the stringified row index and the source is amenities."""
        doc = get_amenities_docs(_amenities_frame([3]))[0]

        assert doc.doc_id == "3"
        assert doc.source is Source.AMENITIES


class TestServicesDocs:
    """get_services_docs vectorizes defaults and duration normalization."""

    def test_missing_values_default_cleanly(self) -> None:
        """Missing service values default cleanly and duration becomes numeric."""
        doc = get_services_docs(_services_frame(["service-1"]))[0]

        assert doc.text == "Name:Airport Transfer\n\nDescription:\n"
        assert doc.metadata == {
            "service_type": "general",
            "duration": 0.0,
            "price": 0.0,
            "department": "general",
            "booking_required": "False",
            "min_notice_hours": 0.0,
        }

    def test_id_and_source(self) -> None:
        """The doc id is the stringified row index and the source is services."""
        doc = get_services_docs(_services_frame([5]))[0]

        assert doc.doc_id == "5"
        assert doc.source is Source.SERVICES


class TestEmbeddingText:
    """embedding_text renders the single-line layout that gets embedded."""

    def test_metadata_lines_blank_line_then_text(self) -> None:
        """Metadata lines, a blank line, and the text join with newlines as spaces."""
        doc = InfoDoc(
            source=Source.FAQ,
            doc_id="1",
            text="Q:\nhi",
            metadata={"a": "x", "b": 1.0},
        )

        assert embedding_text(doc) == "a: x b: 1.0  Q: hi"


class TestToTextNode:
    """to_text_node wraps an InfoDoc for the Redis loader."""

    def test_maps_text_id_and_metadata(self) -> None:
        """The node carries the doc's text, id, and metadata."""
        doc = InfoDoc(
            source=Source.SERVICES,
            doc_id="9",
            text="Name:Spa",
            metadata={"price": 1.0},
        )

        node = to_text_node(doc)

        assert node.text == "Name:Spa"
        assert node.id_ == "9"
        assert node.metadata == {"price": 1.0}
