"""Load FAQ, services, and amenities datasets into the pgvector `info_docs` table.

All three sources share one table, told apart by its `source` column. Each record
is embedded with OpenAI and stored with its text, its metadata as jsonb, and its
vector. The numeric and boolean metadata fields that the information agent filters
on are STORED generated columns, so the filters stay typed SQL comparisons while
the jsonb remains the single copy of the metadata.

The table is rebuilt on the Parent branch only, in one transaction that also
reapplies the agent role grants, for the same reason `reload_sql_tables` does:
dropping a table drops its grants, and a branch reset copies Parent's state to
every child branch.

"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandera.pandas as pa
import psycopg
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from psycopg import sql
from psycopg.types.json import Jsonb

from blue_horizon.agents.information.models import Source
from blue_horizon.config import load_app_config
from blue_horizon.load_data import _repo_root
from blue_horizon.load_data.booking_pgsql import (
    get_pgsql_conn_string,
    regrant_booking_agent_role,
)
from blue_horizon.load_data.booking_prepare import read_pickle_dataframe

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

    from blue_horizon.config import InfoEmbeddingsConfig


logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TABLE_NAME = "info_docs"

# No column is nullable: a gap fails the load instead of being defaulted, since
# a price defaulted to 0 would pass every max_price filter.
_FAQ_SCHEMA = pa.DataFrameSchema(
    columns={
        "question": pa.Column(str),
        "answer": pa.Column(str),
        "category": pa.Column(str),
        "subcategory": pa.Column(str),
        "keywords": pa.Column(str),
        "last_updated": pa.Column(str),
    },
    coerce=True,
)
_AMENITIES_SCHEMA = pa.DataFrameSchema(
    columns={
        "name": pa.Column(str),
        "description": pa.Column(str),
        "category": pa.Column(str),
        "price": pa.Column(float),
        "duration": pa.Column(float),
        "availability": pa.Column(str),
        "booking_required": pa.Column(bool),
        "min_notice_hours": pa.Column(float),
    },
    coerce=True,
)
_SERVICES_SCHEMA = pa.DataFrameSchema(
    columns={
        "name": pa.Column(str),
        "description": pa.Column(str),
        "service_type": pa.Column(str),
        "duration_minutes": pa.Column(float),
        "price": pa.Column(float),
        "department": pa.Column(str),
        "booking_required": pa.Column(bool),
        "min_notice_hours": pa.Column(float),
    },
    coerce=True,
)

_FAQ_METADATA = ("category", "subcategory", "keywords", "last_updated")

# Metadata key to source column, in the order the keys are embedded.
_AMENITIES_METADATA = {
    "category": "category",
    "price": "price",
    "duration": "duration",
    "availability": "availability",
    "booking_required": "booking_required",
    "min_notice_hours": "min_notice_hours",
}
_SERVICES_METADATA = {
    "service_type": "service_type",
    "duration": "duration_minutes",
    "price": "price",
    "department": "department",
    "booking_required": "booking_required",
    "min_notice_hours": "min_notice_hours",
}


@dataclass(frozen=True)
class InfoDoc:
    """One retrievable record, ready to embed and insert.

    Attributes:
        source: Knowledge source the record belongs to.
        doc_id: Identifier unique within its source (the source row's index).
        text: Main text shown to the responder model.
        metadata: Structured fields, stored as jsonb and prefixed to the text
            that gets embedded.

    """

    source: Source
    doc_id: str
    text: str
    metadata: dict[str, Any]


def main() -> None:
    """Embed the three information datasets and rebuild `info_docs` on Parent.

    Embeddings are computed before the database connection opens, so the
    transaction that drops and rebuilds the table stays short and holds no
    locks during network calls to OpenAI.

    Raises:
        Exception: Any data, embedding, or database failure, after logging
            it. The transaction rolls back, leaving the previous table in
            place.

    """
    load_dotenv()
    cfg = load_app_config()
    try:
        conn_string = get_pgsql_conn_string()
        data_path = (_repo_root() / cfg.load_data.information.data_path).resolve()
        docs = load_info_docs(data_path)
        vectors = embed_docs(docs, cfg.info.embeddings)
        with psycopg.connect(conn_string) as conn:
            conn.execute("SET search_path TO public;")
            setup_info_docs_table(conn, cfg.info.retrieval.vector_dims)
            insert_info_docs(conn, docs, vectors)
            regrant_booking_agent_role(conn)
        logger.info("Loaded %d rows into %s", len(docs), TABLE_NAME)
    except Exception:
        logger.exception("Failed to rebuild %s", TABLE_NAME)
        raise


def load_info_docs(data_path: Path) -> list[InfoDoc]:
    """Read and validate all three information datasets as records.

    Args:
        data_path: Folder holding the FAQ, amenities, and services pickles.

    Returns:
        list[InfoDoc]: FAQ, then amenities, then services records.

    Raises:
        FileNotFoundError: If a pickle is missing.
        TypeError: If a pickle does not hold a DataFrame.
        pandera.errors.SchemaErrors: If a dataset fails its schema.
        ValueError: If a dataset is empty.

    """
    df_faq = load_dataframe(data_path / "faq_knowledge_base.pkl", _FAQ_SCHEMA)
    df_amenities = load_dataframe(data_path / "amenities.pkl", _AMENITIES_SCHEMA)
    df_services = load_dataframe(data_path / "services.pkl", _SERVICES_SCHEMA)
    return [
        *get_faq_docs(df_faq),
        *get_catalog_docs(df_amenities, Source.AMENITIES, _AMENITIES_METADATA),
        *get_catalog_docs(df_services, Source.SERVICES, _SERVICES_METADATA),
    ]


def load_dataframe(path: Path, schema: pa.DataFrameSchema) -> pd.DataFrame:
    """Read a pickle file and validate it with a Pandera schema.

    Args:
        path: Path pointing to the pickle to load.
        schema: Pandera schema used to validate and coerce the loaded DataFrame.

    Returns:
        pd.DataFrame: The validated, coerced DataFrame.

    Raises:
        FileNotFoundError: If the file is missing.
        TypeError: If the pickle does not hold a DataFrame.
        pandera.errors.SchemaErrors: If a column is missing, null, or not
            coercible to its type.
        ValueError: If the file holds no rows.

    """
    df = schema.validate(read_pickle_dataframe(path), lazy=True)
    if df.empty:
        msg = f"{path} holds no rows"
        raise ValueError(msg)
    return df


def get_faq_docs(df_faq: pd.DataFrame) -> list[InfoDoc]:
    """Convert each FAQ row into an `InfoDoc`.

    Args:
        df_faq: Validated FAQ DataFrame.

    Returns:
        list[InfoDoc]: One record per FAQ row.

    """
    return [
        InfoDoc(
            source=Source.FAQ,
            doc_id=str(idx),
            text=f"Question:\n{row['question']}\n\nAnswer:\n{row['answer']}",
            metadata={key: row[key] for key in _FAQ_METADATA},
        )
        for idx, row in zip(df_faq.index, df_faq.to_dict("records"), strict=True)
    ]


def get_catalog_docs(
    df: pd.DataFrame,
    source: Source,
    metadata_columns: dict[str, str],
) -> list[InfoDoc]:
    """Convert each amenity or service row into an `InfoDoc`.

    Args:
        df: Validated amenities or services DataFrame.
        source: Source.AMENITIES or Source.SERVICES.
        metadata_columns: Metadata key to source column, in embedding order.

    Returns:
        list[InfoDoc]: One record per row.

    """
    return [
        InfoDoc(
            source=source,
            doc_id=str(idx),
            text=f"Name:{row['name']}\n\nDescription:\n{row['description']}",
            metadata={key: row[column] for key, column in metadata_columns.items()},
        )
        for idx, row in zip(df.index, df.to_dict("records"), strict=True)
    ]


def embed_docs(docs: list[InfoDoc], cfg: InfoEmbeddingsConfig) -> list[list[float]]:
    """Embed every record's metadata-prefixed text.

    Args:
        docs: Records to embed.
        cfg: Embedding model and request settings.

    Returns:
        list[list[float]]: One vector per record, in input order.

    """
    embeddings = OpenAIEmbeddings(
        model=cfg.model,
        chunk_size=cfg.batch_size,
        timeout=cfg.timeout_s,
        max_retries=cfg.max_retries,
    )
    return embeddings.embed_documents([embedding_text(doc) for doc in docs])


def embedding_text(doc: InfoDoc) -> str:
    """Build the text that gets embedded for one record.

    A "key: value" line per metadata field, a blank line, then the main text,
    with every newline replaced by a space. This is the layout LlamaIndex
    embedded for the Redis indices, kept so retrieval rankings do not shift in
    the migration.

    Args:
        doc: Record to render.

    Returns:
        str: Single-line text to embed.

    """
    header = "\n".join(f"{key}: {value}" for key, value in doc.metadata.items())
    return f"{header}\n\n{doc.text}".replace("\n", " ")


def setup_info_docs_table(conn: psycopg.Connection, vector_dims: int) -> None:
    """Drop and recreate `info_docs`, creating the `vector` extension if needed.

    No vector index is built. The table holds about 80 rows, and an exact
    scan over them is both faster and exact, where an approximate index would
    trade recall for speed it cannot deliver at this size.

    Args:
        conn: Root connection to the Parent branch.
        vector_dims: Dimensionality of the embedding column.

    """
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(TABLE_NAME)))
    conn.execute(
        sql.SQL("""
            CREATE TABLE {table} (
                source text NOT NULL,
                doc_id text NOT NULL,
                text text NOT NULL,
                metadata jsonb NOT NULL,
                price float8
                    GENERATED ALWAYS AS ((metadata ->> 'price')::float8) STORED,
                duration float8
                    GENERATED ALWAYS AS ((metadata ->> 'duration')::float8) STORED,
                min_notice_hours float8
                    GENERATED ALWAYS AS ((metadata ->> 'min_notice_hours')::float8)
                    STORED,
                booking_required boolean
                    GENERATED ALWAYS AS ((metadata ->> 'booking_required')::boolean)
                    STORED,
                embedding vector({dims}) NOT NULL,
                PRIMARY KEY (source, doc_id)
            )
        """).format(table=sql.Identifier(TABLE_NAME), dims=sql.Literal(vector_dims)),
    )


def insert_info_docs(
    conn: psycopg.Connection,
    docs: list[InfoDoc],
    vectors: list[list[float]],
) -> None:
    """Insert every record with its embedding.

    Args:
        conn: Root connection to the Parent branch.
        docs: Records to insert.
        vectors: One embedding per record, in the same order as `docs`.

    """
    with conn.cursor() as cur:
        cur.executemany(
            sql.SQL(
                "INSERT INTO {} (source, doc_id, text, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector)",
            ).format(sql.Identifier(TABLE_NAME)),
            [
                (doc.source.value, doc.doc_id, doc.text, Jsonb(doc.metadata), str(vec))
                for doc, vec in zip(docs, vectors, strict=True)
            ],
        )


if __name__ == "__main__":
    main()
