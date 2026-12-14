"""Tests for the information pgvector loader helpers.

These tests stay pure with respect to PostgreSQL and embeddings. They cover
schema validation, record building, and the embedded text layout.
"""


from typing import TYPE_CHECKING

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from blue_horizon.agents.information.models import Source
from blue_horizon.load_data.information_pgsql import (
    _AMENITIES_SCHEMA,
    _SERVICES_METADATA,
    _SERVICES_SCHEMA,
    InfoDoc,
    embedding_text,
    get_catalog_docs,
    get_faq_docs,
    load_dataframe,
)

if TYPE_CHECKING:
    from pathlib import Path


def _amenities_row(**overrides: object) -> dict[str, list[object]]:
    """Build the columns of a one-row amenities frame.

    Args:
        **overrides: Column values replacing the defaults.

    Returns:
        dict[str, list[object]]: Column name to a one-element value list.

    """
    row: dict[str, object] = {
        "name": "Spa Access",
        "description": "All day spa access",
        "category": "wellness",
        "price": 60,
        "duration": 60,
        "availability": "daily",
        "booking_required": True,
        "min_notice_hours": 2,
    }
    row.update(overrides)
    return {key: [value] for key, value in row.items()}


class TestLoadDataFrame:
    """load_dataframe validates pickled datasets with Pandera schemas."""

    def test_invalid_numeric_value_raises(self, tmp_path: Path) -> None:
        """Pandera rejects non-coercible numeric values instead of defaulting them.

        Args:
            tmp_path: Folder for the pickle.

        """
        path = tmp_path / "amenities.pkl"
        pd.DataFrame(_amenities_row(price="free")).to_pickle(path)

        with pytest.raises(SchemaErrors):
            load_dataframe(path, _AMENITIES_SCHEMA)

    def test_missing_price_raises(self, tmp_path: Path) -> None:
        """A missing price fails the load rather than becoming a $0 price.

        Args:
            tmp_path: Folder for the pickle.

        """
        path = tmp_path / "amenities.pkl"
        pd.DataFrame(_amenities_row(price=None)).to_pickle(path)

        with pytest.raises(SchemaErrors):
            load_dataframe(path, _AMENITIES_SCHEMA)

    def test_empty_frame_raises(self, tmp_path: Path) -> None:
        """A dataset with no rows fails the load.

        Args:
            tmp_path: Folder for the pickle.

        """
        path = tmp_path / "amenities.pkl"
        pd.DataFrame(_amenities_row()).iloc[0:0].to_pickle(path)

        with pytest.raises(ValueError, match="no rows"):
            load_dataframe(path, _AMENITIES_SCHEMA)

    def test_numbers_coerced_to_float(self, tmp_path: Path) -> None:
        """Integer prices load as floats, matching the embedded text layout.

        Args:
            tmp_path: Folder for the pickle.

        """
        path = tmp_path / "amenities.pkl"
        pd.DataFrame(_amenities_row()).to_pickle(path)

        df = load_dataframe(path, _AMENITIES_SCHEMA)

        assert df["price"].tolist() == [60.0]


class TestFaqDocs:
    """get_faq_docs builds one record per FAQ row."""

    def test_text_metadata_id_and_source(self) -> None:
        """The record carries the Q/A text, the metadata, and the row index."""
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

        assert doc.text == "Question:\nQ\n\nAnswer:\nA"
        assert doc.metadata == {
            "category": "c",
            "subcategory": "s",
            "keywords": "k",
            "last_updated": "2024-01-01",
        }
        assert doc.doc_id == "7"
        assert doc.source is Source.FAQ


class TestCatalogDocs:
    """get_catalog_docs maps source columns onto metadata keys."""

    def test_services_duration_renamed_and_typed(self, tmp_path: Path) -> None:
        """`duration_minutes` becomes `duration`, in embedding order, typed.

        Args:
            tmp_path: Folder for the pickle.

        """
        path = tmp_path / "services.pkl"
        pd.DataFrame(
            {
                "name": ["Airport Transfer"],
                "description": ["Car to the airport"],
                "service_type": ["transport"],
                "duration_minutes": [45],
                "price": [80.5],
                "department": ["concierge"],
                "booking_required": [True],
                "min_notice_hours": [4],
            },
            index=[5],
        ).to_pickle(path)
        df = load_dataframe(path, _SERVICES_SCHEMA)

        doc = get_catalog_docs(df, Source.SERVICES, _SERVICES_METADATA)[0]

        assert doc.text == "Name:Airport Transfer\n\nDescription:\nCar to the airport"
        assert list(doc.metadata.items()) == [
            ("service_type", "transport"),
            ("duration", 45.0),
            ("price", 80.5),
            ("department", "concierge"),
            ("booking_required", True),
            ("min_notice_hours", 4.0),
        ]
        assert type(doc.metadata["booking_required"]) is bool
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
