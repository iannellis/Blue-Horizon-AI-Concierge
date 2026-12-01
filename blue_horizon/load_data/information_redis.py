"""Load FAQ, services, and amenities datasets into Redis vector indices.

Each record is turned into a LlamaIndex TextNode, embedded with OpenAI, and stored
in Redis via a vector store. The records come from the same validated, normalized
builders the pgvector loader uses (`blue_horizon.load_data.information_pgsql`), so
both stores hold identical text and metadata.

"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.redis import RedisVectorStore

from blue_horizon.agents.information.models import Source
from blue_horizon.agents.information.retrieval import build_information_index_schemas
from blue_horizon.config import load_app_config
from blue_horizon.load_data.information_pgsql import (
    InfoDoc,
    get_data_path,
    load_info_docs,
)

if TYPE_CHECKING:
    from redisvl.schema import IndexSchema


logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def to_text_node(doc: InfoDoc) -> TextNode:
    """Wrap one normalized record in a LlamaIndex TextNode.

    Args:
        doc: Record built by the shared information loader.

    Returns:
        TextNode: Node with the record's text, id, and metadata.

    """
    return TextNode(text=doc.text, id_=doc.doc_id, metadata=doc.metadata)


def build_index(
    schema: IndexSchema,
    nodes: list[TextNode],
    label: str,
    redis_url: str,
) -> VectorStoreIndex:
    """Create a Redis vector store index with the provided schema.

    Args:
        schema: Schema describing Redis fields and vectors.
        nodes: TextNodes to load into the index.
        label: Human-readable name for logging.
        redis_url: Redis connection string.

    Returns:
        VectorStoreIndex wrapping the newly built vector store.

    Raises:
        SystemExit: If Redis or index creation fails.

    """
    try:
        vector_store = RedisVectorStore(
            schema=schema,
            redis_url=redis_url,
            overwrite=True,
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex(nodes=nodes, storage_context=storage_context)
    except Exception:
        logger.exception("Could not build %s Redis index", label)
        sys.exit(1)


# ============================
# Main entry point
# ============================


def main() -> None:
    """Load FAQ, services, and amenities datasets into Redis vector indices.

    Initialises the OpenAI embedding model, builds the normalized records from
    the pickled datasets, converts them into LlamaIndex TextNodes, and writes
    each source to its own Redis vector store index.

    """
    load_dotenv()
    cfg = load_app_config()
    embeddings_cfg = cfg.info.embeddings

    Settings.embed_model = OpenAIEmbedding(
        model=embeddings_cfg.model,
        embed_batch_size=embeddings_cfg.batch_size,
        timeout=embeddings_cfg.timeout_s,
        max_retries=embeddings_cfg.max_retries,
    )

    docs = load_info_docs(get_data_path())
    index_schemas = build_information_index_schemas(
        vector_dims=cfg.info.retrieval.vector_dims,
    )
    for source in Source:
        build_index(
            index_schemas[source],
            [to_text_node(doc) for doc in docs if doc.source is source],
            source.value,
            cfg.redis_url,
        )


if __name__ == "__main__":
    main()
