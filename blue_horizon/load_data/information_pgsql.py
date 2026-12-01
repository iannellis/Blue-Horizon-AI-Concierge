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
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import pandera.pandas as pa
import psycopg
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pandera.errors import SchemaError, SchemaErrors
from psycopg import sql
from psycopg.types.json import Jsonb

from blue_horizon.agents.information.models import Source
from blue_horizon.config import load_app_config
from blue_horizon.load_data import _repo_root
from blue_horizon.load_data.booking_pgsql import (
    get_pgsql_conn_string,
    regrant_booking_agent_role,
)

if TYPE_CHECKING:
    from pathlib import Path

    from blue_horizon.config import InfoEmbeddingsConfig


logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TABLE_NAME = "info_docs"

_FAQ_SCHEMA = pa.DataFrameSchema(
    columns={
        "question": pa.Column(str, nullable=True, coerce=True),
        "answer": pa.Column(str, nullable=True, coerce=True),
        "category": pa.Column(str, nullable=True, coerce=True),
        "subcategory": pa.Column(str, nullable=True, coerce=True),
        "keywords": pa.Column(str, nullable=True, coerce=True),
        "last_updated": pa.Column(str, nullable=True, coerce=True),
    },
    strict=False,
    coerce=True,
)
_AMENITIES_SCHEMA = pa.DataFrameSchema(
    columns={
        "name": pa.Column(str, nullable=True, coerce=True),
        "description": pa.Column(str, nullable=True, coerce=True),
        "category": pa.Column(str, nullable=True, coerce=True),
        "price": pa.Column(float, nullable=True, coerce=True),
        "duration": pa.Column(float, nullable=True, coerce=True),
        "availability": pa.Column(str, nullable=True, coerce=True),
        "booking_required": pa.Column(str, nullable=True, coerce=True),
        "min_notice_hours": pa.Column(float, nullable=True, coerce=True),
    },
    strict=False,
    coerce=True,
)
_SERVICES_SCHEMA = pa.DataFrameSchema(
    columns={
        "name": pa.Column(str, nullable=True, coerce=True),
        "description": pa.Column(str, nullable=True, coerce=True),
        "service_type": pa.Column(str, nullable=True, coerce=True),
        "duration_minutes": pa.Column(float, nullable=True, coerce=True),
        "price": pa.Column(float, nullable=True, coerce=True),
        "department": pa.Column(str, nullable=True, coerce=True),
        "booking_required": pa.Column(str, nullable=True, coerce=True),
        "min_notice_hours": pa.Column(float, nullable=True, coerce=True),
    },
    strict=False,
    coerce=True,
)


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
        Exception: Any embedding or database failure, after logging it. The
            transaction rolls back, leaving the previous table in place.

    """
    load_dotenv()
    cfg = load_app_config()
    try:
        conn_string = get_pgsql_conn_string()
        docs = load_info_docs(get_data_path())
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


def get_data_path() -> Path:
    """Return the configured information data path.

    Returns:
        Path: Absolute path to the information data folder.

    """
    app_config = load_app_config()
    return (_repo_root() / app_config.load_data.information.data_path).resolve()


def load_info_docs(data_path: Path) -> list[InfoDoc]:
    """Read, validate, and normalize all three information datasets.

    Args:
        data_path: Folder holding the FAQ, amenities, and services pickles.

    Returns:
        list[InfoDoc]: FAQ, then amenities, then services records.

    """
    df_faq = load_dataframe("FAQ", data_path / "faq_knowledge_base.pkl", _FAQ_SCHEMA)
    df_amenities = load_dataframe(
        "Amenities", data_path / "amenities.pkl", _AMENITIES_SCHEMA,
    )
    df_services = load_dataframe(
        "Services", data_path / "services.pkl", _SERVICES_SCHEMA,
    )
    return [
        *get_faq_docs(df_faq),
        *get_amenities_docs(df_amenities),
        *get_services_docs(df_services),
    ]


def load_dataframe(name: str, path: Path, schema: pa.DataFrameSchema) -> pd.DataFrame:
    """Read a pickle file and validate it with a Pandera schema.

    Args:
        name: Friendly dataset name used in logging messages.
        path: Path pointing to the pickle to load.
        schema: Pandera schema used to validate and coerce the loaded DataFrame.

    Returns:
        The loaded DataFrame.

    Raises:
        SystemExit: If the file is missing, unreadable, missing columns, or empty.

    """
    if not path.is_file():
        logger.error("%s data file not found at %s", name, path)
        sys.exit(1)
    try:
        df = pd.read_pickle(path)  # noqa: S301
    except (FileNotFoundError, OSError):
        logger.exception("Unable to read %s data from %s", name, path)
        sys.exit(1)
    if not isinstance(df, pd.DataFrame):
        logger.error(
            "%s data (%s) is not a DataFrame, got %s", name, path, type(df).__name__,
        )
        sys.exit(1)

    try:
        validated_df = schema.validate(df, lazy=True)
    except (SchemaError, SchemaErrors):
        logger.exception("%s data failed schema validation", name)
        sys.exit(1)
    if validated_df.empty:
        logger.error("%s data (%s) is empty", name, path)
        sys.exit(1)
    return validated_df


def get_faq_docs(df_faq: pd.DataFrame) -> list[InfoDoc]:
    """Convert each FAQ row into an `InfoDoc`, defaulting missing fields.

    Args:
        df_faq: Validated FAQ DataFrame.

    Returns:
        list[InfoDoc]: One record per FAQ row.

    """
    normalized = df_faq.assign(
        question=df_faq["question"].fillna("").astype(str),
        answer=df_faq["answer"].fillna("").astype(str),
        category=df_faq["category"].fillna("general").astype(str),
        subcategory=df_faq["subcategory"].fillna("general").astype(str),
        keywords=df_faq["keywords"].fillna("").astype(str),
        last_updated=df_faq["last_updated"].fillna("").astype(str),
    )
    return [
        InfoDoc(
            source=Source.FAQ,
            doc_id=str(idx),
            text=f"Question:\n{row['question']}\n\nAnswer:\n{row['answer']}",
            metadata={
                "category": row["category"],
                "subcategory": row["subcategory"],
                "keywords": row["keywords"],
                "last_updated": row["last_updated"],
            },
        )
        for idx, row in zip(
            normalized.index, normalized.to_dict("records"), strict=True,
        )
    ]


def get_amenities_docs(df_amenities: pd.DataFrame) -> list[InfoDoc]:
    """Convert each amenities row into an `InfoDoc`, defaulting missing fields.

    Args:
        df_amenities: Validated amenities DataFrame.

    Returns:
        list[InfoDoc]: One record per amenities row.

    """
    normalized = df_amenities.assign(
        name=df_amenities["name"].fillna("").astype(str),
        description=df_amenities["description"].fillna("").astype(str),
        category=df_amenities["category"].fillna("general").astype(str),
        price=_coerce_numeric_series(df_amenities["price"]).fillna(0.0),
        duration=_coerce_numeric_series(df_amenities["duration"]).fillna(0.0),
        availability=df_amenities["availability"].fillna("").astype(str),
        booking_required=df_amenities["booking_required"].fillna("False").astype(str),
        min_notice_hours=_coerce_numeric_series(
            df_amenities["min_notice_hours"],
        ).fillna(0.0),
    )
    return [
        InfoDoc(
            source=Source.AMENITIES,
            doc_id=str(idx),
            text=f"Name:{row['name']}\n\nDescription:\n{row['description']}",
            metadata={
                "category": row["category"],
                "price": _to_float(row["price"]),
                "duration": _to_float(row["duration"]),
                "availability": row["availability"],
                "booking_required": row["booking_required"],
                "min_notice_hours": _to_float(row["min_notice_hours"]),
            },
        )
        for idx, row in zip(
            normalized.index, normalized.to_dict("records"), strict=True,
        )
    ]


def _coerce_numeric_series(series: object) -> pd.Series:
    """Coerce a column to numeric, turning unparseable values into NaN.

    Takes ``object`` rather than ``pd.Series`` because ``DataFrame.__getitem__``
    is stubbed to also allow a ``DataFrame`` back (to cover duplicate-labelled
    columns, not a case that applies to this fixed, flat column layout), and
    ``pd.to_numeric`` has no input/output type stubs of its own, so pyright
    infers an overly broad return type from its implementation; this checks
    the actual runtime type once and casts back to what a Series input with
    ``errors="coerce"`` always actually produces.

    Args:
        series: Column to coerce, expected to be a Series.

    Returns:
        pd.Series: Numeric column, with unparseable values as NaN.

    Raises:
        TypeError: If `series` is not actually a `pd.Series`.

    """
    if not isinstance(series, pd.Series):
        msg = f"Expected a Series, got {type(series).__name__}"
        raise TypeError(msg)
    return cast("pd.Series", pd.to_numeric(series, errors="coerce"))


def _to_float(value: object) -> float:
    """Convert a pandas scalar-like value into a Python float.

    Args:
        value: Scalar value produced by pandas normalization.

    Returns:
        float: Converted numeric value.

    Raises:
        TypeError: If the value is not float-convertible.

    """
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        return float(value)

    msg = f"Value is not float-convertible: {value!r}"
    raise TypeError(msg)


def get_services_docs(df_services: pd.DataFrame) -> list[InfoDoc]:
    """Convert each services row into an `InfoDoc`, defaulting missing fields.

    Args:
        df_services: Validated services DataFrame.

    Returns:
        list[InfoDoc]: One record per services row.

    """
    normalized = df_services.assign(
        name=df_services["name"].fillna("").astype(str),
        description=df_services["description"].fillna("").astype(str),
        service_type=df_services["service_type"].fillna("general").astype(str),
        duration=_coerce_numeric_series(
            df_services["duration_minutes"],
        ).fillna(0.0),
        price=_coerce_numeric_series(df_services["price"]).fillna(0.0),
        department=df_services["department"].fillna("general").astype(str),
        booking_required=df_services["booking_required"].fillna("False").astype(str),
        min_notice_hours=_coerce_numeric_series(
            df_services["min_notice_hours"],
        ).fillna(0.0),
    )
    return [
        InfoDoc(
            source=Source.SERVICES,
            doc_id=str(idx),
            text=f"Name:{row['name']}\n\nDescription:\n{row['description']}",
            metadata={
                "service_type": row["service_type"],
                "duration": _to_float(row["duration"]),
                "price": _to_float(row["price"]),
                "department": row["department"],
                "booking_required": row["booking_required"],
                "min_notice_hours": _to_float(row["min_notice_hours"]),
            },
        )
        for idx, row in zip(
            normalized.index, normalized.to_dict("records"), strict=True,
        )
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
