"""Vector database backends and provider factory for Qdrant and Weaviate."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_weaviate import WeaviateVectorStore

from app.config import settings
from app.ingestion.vector_stores.base import (
    ARRAY_METADATA_KEYS,
    BM25Hit,
    BaseVectorStoreManager,
    SINGULAR_TO_PLURAL_FILTER_KEYS,
    combine_filter_params,
    logfire,
    logfire_span,
    sanitize_weaviate_properties,
    sanitize_weaviate_value,
    to_valid_uuid,
)
from app.ingestion.vector_stores.qdrant_store import (
    DEFAULT_QDRANT_PAYLOAD_INDEXES,
    QdrantVectorStoreManager,
    TopLevelQdrantVectorStore,
    build_qdrant_filter,
    create_qdrant_vector_store,
    ensure_qdrant_collection,
    ensure_qdrant_payload_indexes,
    wipe_qdrant_collection,
)
from app.ingestion.vector_stores.weaviate_store import (
    DEFAULT_WEAVIATE_PROPERTIES,
    DEFAULT_WEAVIATE_PROPERTY_NAMES,
    DEFAULT_WEAVIATE_TEXT_KEY,
    TopLevelWeaviateVectorStore,
    WeaviateVectorStoreManager,
    build_weaviate_filter,
    create_weaviate_vector_store,
    ensure_weaviate_collection,
    normalize_weaviate_collection_name,
    wipe_weaviate_collection,
)
from app.services.retreival.embeddings import (
    DEFAULT_DIMENSION,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
)

SUPPORTED_VECTOR_DB_PROVIDERS = ("qdrant", "weaviate")


def get_active_vector_db_provider(provider: Optional[str] = None) -> str:
    """Resolve and validate the configured vector database provider ('qdrant' or 'weaviate')."""
    if provider is not None and str(provider).strip():
        resolved = str(provider).strip().lower()
    elif hasattr(settings, "get_vector_db_provider"):
        resolved = settings.get_vector_db_provider()
    else:
        resolved = str(getattr(settings, "VECTOR_DB_PROVIDER", "qdrant") or "qdrant").strip().lower()

    if resolved not in SUPPORTED_VECTOR_DB_PROVIDERS:
        raise ValueError(
            f"Unsupported VECTOR_DB_PROVIDER '{resolved}'. "
            f"Expected one of: {', '.join(SUPPORTED_VECTOR_DB_PROVIDERS)}."
        )
    return resolved


def create_vector_store_manager(
    provider: Optional[str] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_store: Optional[Any] = None,
    collection_name: Optional[str] = None,
    embedding: Optional[Embeddings] = None,
    prefer_fallback: bool = False,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    dimension: int = DEFAULT_DIMENSION,
    client: Optional[Any] = None,
    ensure_collection_exists: bool = True,
    validate_embeddings: bool = True,
) -> BaseVectorStoreManager:
    """Instantiate or wrap a `BaseVectorStoreManager` based on `.env` `VECTOR_DB_PROVIDER`."""
    if vector_store_manager is not None:
        return vector_store_manager

    if vector_store is not None:
        if isinstance(vector_store, BaseVectorStoreManager):
            return vector_store
        if isinstance(vector_store, WeaviateVectorStore) or (
            provider is not None and str(provider).strip().lower() == "weaviate"
        ):
            return WeaviateVectorStoreManager(
                vector_store=vector_store,
                collection_name=collection_name,
                embedding=embedding,
                prefer_fallback=prefer_fallback,
                primary_model=primary_model,
                fallback_model=fallback_model,
                dimension=dimension,
                client=client,
                ensure_collection_exists=ensure_collection_exists,
                validate_embeddings=validate_embeddings,
            )
        if isinstance(vector_store, QdrantVectorStore) or provider is None or (
            str(provider).strip().lower() == "qdrant"
        ):
            return QdrantVectorStoreManager(
                vector_store=vector_store,
                collection_name=collection_name,
                embedding=embedding,
                prefer_fallback=prefer_fallback,
                primary_model=primary_model,
                fallback_model=fallback_model,
                dimension=dimension,
                client=client,
                ensure_collection_exists=ensure_collection_exists,
                validate_embeddings=validate_embeddings,
            )

    active_provider = get_active_vector_db_provider(provider)
    if active_provider == "weaviate":
        return WeaviateVectorStoreManager(
            collection_name=collection_name,
            embedding=embedding,
            prefer_fallback=prefer_fallback,
            primary_model=primary_model,
            fallback_model=fallback_model,
            dimension=dimension,
            client=client,
            ensure_collection_exists=ensure_collection_exists,
            validate_embeddings=validate_embeddings,
        )

    return QdrantVectorStoreManager(
        collection_name=collection_name,
        embedding=embedding,
        prefer_fallback=prefer_fallback,
        primary_model=primary_model,
        fallback_model=fallback_model,
        dimension=dimension,
        client=client,
        ensure_collection_exists=ensure_collection_exists,
        validate_embeddings=validate_embeddings,
    )


def create_vector_store(
    provider: Optional[str] = None,
    collection_name: Optional[str] = None,
    embedding: Optional[Embeddings] = None,
    prefer_fallback: bool = False,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    dimension: int = DEFAULT_DIMENSION,
    client: Optional[Any] = None,
    ensure_collection_exists: bool = True,
    validate_embeddings: bool = True,
) -> Any:
    """Create the configured LangChain VectorStore (`QdrantVectorStore` or `WeaviateVectorStore`)."""
    manager = create_vector_store_manager(
        provider=provider,
        collection_name=collection_name,
        embedding=embedding,
        prefer_fallback=prefer_fallback,
        primary_model=primary_model,
        fallback_model=fallback_model,
        dimension=dimension,
        client=client,
        ensure_collection_exists=ensure_collection_exists,
        validate_embeddings=validate_embeddings,
    )
    return manager.vector_store


__all__ = [
    "ARRAY_METADATA_KEYS",
    "BM25Hit",
    "BaseVectorStoreManager",
    "DEFAULT_QDRANT_PAYLOAD_INDEXES",
    "DEFAULT_WEAVIATE_PROPERTIES",
    "DEFAULT_WEAVIATE_PROPERTY_NAMES",
    "DEFAULT_WEAVIATE_TEXT_KEY",
    "QdrantVectorStoreManager",
    "SINGULAR_TO_PLURAL_FILTER_KEYS",
    "SUPPORTED_VECTOR_DB_PROVIDERS",
    "TopLevelQdrantVectorStore",
    "TopLevelWeaviateVectorStore",
    "WeaviateVectorStoreManager",
    "build_qdrant_filter",
    "build_weaviate_filter",
    "combine_filter_params",
    "create_qdrant_vector_store",
    "create_vector_store",
    "create_vector_store_manager",
    "create_weaviate_vector_store",
    "ensure_qdrant_collection",
    "ensure_qdrant_payload_indexes",
    "ensure_weaviate_collection",
    "get_active_vector_db_provider",
    "logfire",
    "logfire_span",
    "normalize_weaviate_collection_name",
    "sanitize_weaviate_properties",
    "sanitize_weaviate_value",
    "to_valid_uuid",
    "wipe_qdrant_collection",
    "wipe_weaviate_collection",
]
