"""Base vector store abstraction and shared metadata filtering utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
import datetime
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple
import uuid

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app import logfire, observe_block
from app.services.retreival.embeddings import (
    DEFAULT_DIMENSION,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    GeminiMultimodalEmbeddings,
)

# Shared Logfire span helper configured in app/__init__.py
logfire_span = observe_block


# ==============================================================================
# SHARED FILTER & HIT NORMALIZATION HELPERS
# ==============================================================================

SINGULAR_TO_PLURAL_FILTER_KEYS: Dict[str, str] = {
    "entity": "entities",
    "neurotype": "neurotypes",
    "cognitive_domain": "cognitive_domains",
}

ARRAY_METADATA_KEYS = frozenset({
    "neurotypes",
    "cognitive_domains",
    "entities",
    "page_numbers",
    "related_chunk_ids",
    "docling_self_refs",
    "docling_parent_refs",
    "docling_child_refs",
    "docling_labels",
})

# Unindexed raw/binary payload fields present in the canonical 46-field schema
# (stored on both Qdrant payloads and Weaviate properties with indexing disabled).
UNINDEXED_VECTOR_PAYLOAD_FIELDS = frozenset({
    "raw_text",
    "base64_uri",
})

# Canonical 46-field flat 3-layer vector payload / property contract shared 1-to-1
# across Qdrant (`DEFAULT_QDRANT_PAYLOAD_INDEXES` + `UNINDEXED_VECTOR_PAYLOAD_FIELDS`)
# and Weaviate (`DEFAULT_WEAVIATE_PROPERTIES`).
CANONICAL_VECTOR_PAYLOAD_FIELDS = frozenset({
    # Layer 1 — Primary embedded text, summaries & provenance header
    "page_content",
    "content_type",
    "summary",
    "table_summary",
    "image_summary",
    "prepended_metadata_header",
    # Layer 2 — Structured metadata (hard filtering & BM25 lexical search)
    "structured_metadata_text",
    "age_band",
    "neurotypes",
    "cognitive_domains",
    "support_focus",
    "audience",
    "doc_type",
    "category",
    "is_deprecated",
    # Layer 3 — Traceability, evidence & Docling chunk relationships
    "document_id",
    "chunk_id",
    "table_id",
    "image_id",
    "formula_id",
    "source_file",
    "source_folder",
    "page_numbers",
    "entities",
    "evidence_source",
    "section_path",
    "prev_chunk_id",
    "next_chunk_id",
    "parent_chunk_id",
    "related_chunk_ids",
    "docling_self_refs",
    "docling_parent_refs",
    "docling_child_refs",
    "docling_labels",
    "raw_text",
    # Multimodal artifact & ingestion provenance fields
    "caption",
    "num_rows",
    "num_cols",
    "description",
    "label",
    "saved_path",
    "base64_uri",
    "latex",
    "context",
    "model_used",
    "timestamp",
})


def combine_filter_params(
    metadata_filters: Optional[Dict[str, Any]] = None,
    category: Optional[str] = None,
    exclude_deprecated: bool = False,
    entity: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize Layer 2/3 filter parameters and singular/plural aliases into canonical keys."""
    combined: Dict[str, Any] = dict(metadata_filters or {})
    if exclude_deprecated and "is_deprecated" not in combined:
        combined["is_deprecated"] = False
    if category is not None and "category" not in combined:
        combined["category"] = category
    if entity is not None and "entities" not in combined and "entity" not in combined:
        combined["entities"] = entity

    normalized: Dict[str, Any] = {}
    for raw_key, val in combined.items():
        if val is None:
            continue
        key = SINGULAR_TO_PLURAL_FILTER_KEYS.get(str(raw_key), str(raw_key))
        normalized[key] = val
    return normalized


def sanitize_vector_value(val: Any) -> Any:
    """Convert Python values (datetimes, tuples, sets) into Qdrant/Weaviate-compatible values."""
    if isinstance(val, datetime.datetime):
        return val.isoformat()
    if isinstance(val, (tuple, set)):
        return list(val)
    return val


def sanitize_vector_payload(
    props: Dict[str, Any],
    *,
    drop_none: bool = True,
    allowed_keys: Optional[AbstractSet[str]] = None,
) -> Dict[str, Any]:
    """Normalize flat vector payloads consistently across Qdrant and Weaviate.

    Strips `None` values by default so Qdrant payloads and typed Weaviate properties
    stay 1-to-1 aligned without null noise, normalizes iterables/datetimes, and
    optionally restricts keys to `allowed_keys` (e.g. `CANONICAL_VECTOR_PAYLOAD_FIELDS`).
    """
    cleaned: Dict[str, Any] = {}
    for k, v in props.items():
        if allowed_keys is not None and k not in allowed_keys:
            continue
        if drop_none and v is None:
            continue
        cleaned[k] = sanitize_vector_value(v)
    return cleaned


def build_canonical_vector_payload(
    metadata: Optional[Dict[str, Any]],
    *,
    content_text: Optional[str] = None,
    content_key: str = "page_content",
    drop_none: bool = True,
    strict_schema: bool = False,
) -> Dict[str, Any]:
    """Construct a sanitized flat top-level vector payload shared by Qdrant and Weaviate."""
    allowed = CANONICAL_VECTOR_PAYLOAD_FIELDS if strict_schema else None
    payload = sanitize_vector_payload(
        dict(metadata or {}),
        drop_none=drop_none,
        allowed_keys=allowed,
    )
    if content_key:
        if content_text is not None:
            payload[content_key] = content_text
        elif content_key in payload and payload[content_key] is None and drop_none:
            payload.pop(content_key, None)
    return payload


def sanitize_weaviate_value(val: Any) -> Any:
    """Convert Python values (datetimes, tuples, sets) into Weaviate-compatible property values."""
    return sanitize_vector_value(val)


def sanitize_weaviate_properties(props: Dict[str, Any]) -> Dict[str, Any]:
    """Strip None values and normalize iterables/datetimes for typed Weaviate properties."""
    return sanitize_vector_payload(props, drop_none=True)


def to_valid_uuid(raw_id: Any) -> str:
    """Ensure an entry or object identifier is a canonical UUID string for vector DB upserts."""
    if raw_id is None:
        return str(uuid.uuid4())
    try:
        return str(uuid.UUID(str(raw_id)))
    except (ValueError, TypeError):
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(raw_id)))


class BM25Hit:
    """Lightweight scored result container shared across vector DB BM25 search adapters."""

    __slots__ = ("id", "score", "payload")

    def __init__(self, hit_id: Any, score: float, payload: Dict[str, Any]):
        self.id = hit_id
        self.score = score
        self.payload = payload


def resolve_embeddings_adapter(
    embedding: Optional[Embeddings] = None,
    prefer_fallback: bool = False,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    dimension: int = DEFAULT_DIMENSION,
    validate_embeddings: bool = True,
) -> Optional[Embeddings]:
    """Resolve or construct a `GeminiMultimodalEmbeddings` adapter respecting fallback preference."""
    if (
        isinstance(embedding, GeminiMultimodalEmbeddings)
        and embedding.prefer_fallback != prefer_fallback
    ):
        return GeminiMultimodalEmbeddings(
            model=embedding.model,
            fallback_model=embedding.fallback_model,
            dimension=embedding.dimension,
            prefer_fallback=prefer_fallback,
        )
    if embedding is not None:
        return embedding
    if validate_embeddings:
        return GeminiMultimodalEmbeddings(
            model=primary_model,
            fallback_model=fallback_model,
            dimension=dimension,
            prefer_fallback=prefer_fallback,
        )
    return None


# ==============================================================================
# ABSTRACT VECTOR STORE MANAGER CONTRACT
# ==============================================================================


class BaseVectorStoreManager(ABC):
    """Unified interface for vector database backends (Qdrant, Weaviate) in the 3-layer RAG pipeline."""

    provider_name: str = "base"

    @property
    @abstractmethod
    def collection_name(self) -> str:
        """Active collection/index name."""

    @property
    @abstractmethod
    def client(self) -> Any:
        """Underlying native vector database client."""

    @property
    @abstractmethod
    def vector_store(self) -> Any:
        """Underlying LangChain VectorStore instance."""

    @property
    def embeddings(self) -> Optional[Embeddings]:
        """Active LangChain Embeddings adapter bound to the vector store."""
        return getattr(self.vector_store, "embeddings", None)

    @abstractmethod
    def ensure_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: int = DEFAULT_DIMENSION,
        distance: Optional[Any] = None,
    ) -> str:
        """Ensure target collection exists with vector configuration and structured metadata indexes."""

    @abstractmethod
    def ensure_indexes(self, collection_name: Optional[str] = None) -> List[str]:
        """Ensure structured metadata / full-text indexes exist and return indexed field names."""

    @abstractmethod
    def get_points_count(self, collection_name: Optional[str] = None) -> int:
        """Return the number of indexed vector objects in the collection."""

    @abstractmethod
    def build_filter(
        self,
        metadata_filters: Optional[Dict[str, Any]] = None,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
    ) -> Any:
        """Construct a backend-native filter from Layer 2/3 metadata filter parameters."""

    @abstractmethod
    def add_documents(
        self,
        documents: Sequence[Document],
        ids: Optional[Sequence[str]] = None,
        batch_size: int = 64,
    ) -> List[str]:
        """Embed and upsert LangChain Documents with deterministic UUIDs."""

    @abstractmethod
    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Run dense semantic search with optional structured metadata hard filtering."""

    @abstractmethod
    def bm25_search(
        self,
        query: str,
        top_k: int = 5,
        field: str = "structured_metadata_text",
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
        bm25_k: Optional[float] = None,
        bm25_b: Optional[float] = None,
    ) -> List[Any]:
        """Run lexical BM25 search over structured metadata with optional hard filtering."""

    @abstractmethod
    def wipe_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: int = DEFAULT_DIMENSION,
        distance: Optional[Any] = None,
    ) -> bool:
        """Delete and recreate the target collection, wiping all vector points/objects."""

    def close(self) -> None:
        """Release underlying client resources if applicable."""
        return None
