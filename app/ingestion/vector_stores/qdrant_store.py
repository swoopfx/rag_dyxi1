"""Qdrant vector store manager and LangChain `TopLevelQdrantVectorStore` adapter."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from app.config import settings
from app.ingestion.vector_stores.base import (
    BM25Hit,
    BaseVectorStoreManager,
    build_canonical_vector_payload,
    combine_filter_params,
    logfire_span,
    resolve_embeddings_adapter,
)
from app.services.retreival.embeddings import (
    DEFAULT_DIMENSION,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
)


# ==============================================================================
# QDRANT PAYLOAD INDEX DEFINITIONS & LANGCHAIN VECTORSTORE
# ==============================================================================


def _build_text_index_params() -> qdrant_models.TextIndexParams:
    """Build TextIndexParams compatible with qdrant-client 1.15.x and >=1.16 BM25 scoring."""
    if hasattr(qdrant_models, "TextScoringParams") and hasattr(qdrant_models, "TextScoringType"):
        return qdrant_models.TextIndexParams(
            type=qdrant_models.TextIndexType.TEXT,
            scoring=qdrant_models.TextScoringParams(
                type=qdrant_models.TextScoringType.BM25
            ),
        )
    return qdrant_models.TextIndexParams(type=qdrant_models.TextIndexType.TEXT)


DEFAULT_QDRANT_PAYLOAD_INDEXES: Dict[str, Any] = {
    # Primary embedded content property (Layer 1 formatted text)
    "page_content": _build_text_index_params(),
    "content_type": qdrant_models.PayloadSchemaType.KEYWORD,
    # Layer 1 provenance & Layer 2 full-text indexes
    "summary": _build_text_index_params(),
    "table_summary": _build_text_index_params(),
    "image_summary": _build_text_index_params(),
    "structured_metadata_text": _build_text_index_params(),
    "prepended_metadata_header": _build_text_index_params(),
    # Layer 2 — Structured metadata (hard filtering)
    "age_band": qdrant_models.PayloadSchemaType.KEYWORD,
    "neurotypes": qdrant_models.PayloadSchemaType.KEYWORD,
    "cognitive_domains": qdrant_models.PayloadSchemaType.KEYWORD,
    "support_focus": qdrant_models.PayloadSchemaType.KEYWORD,
    "audience": qdrant_models.PayloadSchemaType.KEYWORD,
    "doc_type": qdrant_models.PayloadSchemaType.KEYWORD,
    "category": qdrant_models.PayloadSchemaType.KEYWORD,
    "is_deprecated": qdrant_models.PayloadSchemaType.BOOL,
    # Layer 3 — Traceability, evidence & Docling chunk relationships
    "document_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "chunk_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "table_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "image_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "formula_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "source_file": qdrant_models.PayloadSchemaType.KEYWORD,
    "source_folder": qdrant_models.PayloadSchemaType.KEYWORD,
    "page_numbers": qdrant_models.PayloadSchemaType.INTEGER,
    "entities": qdrant_models.PayloadSchemaType.KEYWORD,
    "evidence_source": qdrant_models.PayloadSchemaType.KEYWORD,
    "section_path": qdrant_models.PayloadSchemaType.KEYWORD,
    "prev_chunk_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "next_chunk_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "parent_chunk_id": qdrant_models.PayloadSchemaType.KEYWORD,
    "related_chunk_ids": qdrant_models.PayloadSchemaType.KEYWORD,
    "docling_self_refs": qdrant_models.PayloadSchemaType.KEYWORD,
    "docling_parent_refs": qdrant_models.PayloadSchemaType.KEYWORD,
    "docling_child_refs": qdrant_models.PayloadSchemaType.KEYWORD,
    "docling_labels": qdrant_models.PayloadSchemaType.KEYWORD,
    # Multimodal artifact & ingestion provenance fields (exact parity with Weaviate schema)
    "caption": _build_text_index_params(),
    "num_rows": qdrant_models.PayloadSchemaType.INTEGER,
    "num_cols": qdrant_models.PayloadSchemaType.INTEGER,
    "description": _build_text_index_params(),
    "label": qdrant_models.PayloadSchemaType.KEYWORD,
    "saved_path": qdrant_models.PayloadSchemaType.KEYWORD,
    "latex": _build_text_index_params(),
    "context": _build_text_index_params(),
    "model_used": qdrant_models.PayloadSchemaType.KEYWORD,
    "timestamp": qdrant_models.PayloadSchemaType.KEYWORD,
}


class TopLevelQdrantVectorStore(QdrantVectorStore):
    """LangChain QdrantVectorStore keeping metadata fields at the Qdrant payload top level.

    Preserves compatibility with existing Qdrant collections, top-level payload indexes,
    BM25 full-text indexes, and `build_qdrant_filter` field paths while maintaining
    1-to-1 payload parity with `TopLevelWeaviateVectorStore` (sanitizing `None` values,
    setting authoritative `content_payload_key`, and popping it from returned `metadata`).
    """

    @staticmethod
    def _build_payloads(
        texts: Sequence[str],
        metadatas: Optional[List[Dict[str, Any]]],
        content_payload_key: str,
        metadata_payload_key: str,
    ) -> List[Dict[str, Any]]:
        payloads: List[Dict[str, Any]] = []
        for i, text in enumerate(texts):
            if text is None:
                raise ValueError(
                    "At least one of the texts is None. Please remove it before "
                    "calling .from_texts or .add_texts."
                )
            raw_meta = metadatas[i] if (metadatas is not None and i < len(metadatas)) else None
            payload = build_canonical_vector_payload(
                raw_meta,
                content_text=text,
                content_key=content_payload_key,
                drop_none=True,
            )
            payloads.append(payload)
        return payloads

    @classmethod
    def _document_from_point(
        cls,
        scored_point: Any,
        collection_name: str,
        content_payload_key: str,
        metadata_payload_key: str,
    ) -> Document:
        raw_payload = dict(scored_point.payload or {})
        nested = raw_payload.get(metadata_payload_key)
        if isinstance(nested, dict):
            metadata = dict(nested)
            page_content = (
                raw_payload.get(content_payload_key)
                or metadata.get("raw_text")
                or metadata.get("summary")
                or ""
            )
        else:
            metadata = dict(raw_payload)
            content_val = metadata.pop(content_payload_key, None) if content_payload_key else None
            page_content = (
                content_val
                or metadata.get("raw_text")
                or metadata.get("summary")
                or ""
            )
        metadata["_id"] = scored_point.id
        metadata["_collection_name"] = collection_name
        return Document(page_content=page_content, metadata=metadata)


# ==============================================================================
# QDRANT CLIENT & COLLECTION HELPERS
# ==============================================================================


def _init_qdrant_client(
    endpoint: Optional[str] = None,
    api_key: Optional[str] = None,
    local_path: Optional[str] = None,
    timeout: Optional[float] = None,
) -> QdrantClient:
    """Initialize Qdrant client with cloud REST connection and local storage fallback."""
    resolved_endpoint = endpoint or settings.QDRANT_CLUSTER_ENDPOINT
    resolved_api_key = api_key or settings.QDRANT_API_KEY
    resolved_local_path = (
        local_path or getattr(settings, "QDRANT_LOCAL_PATH", "./qdrant_storage") or "./qdrant_storage"
    )
    resolved_timeout = timeout or getattr(settings, "QDRANT_TIMEOUT_SECONDS", 25.0)

    if resolved_endpoint:
        logger.info(f"Connecting to Qdrant cluster at {resolved_endpoint} (REST mode)...")
        try:
            client = QdrantClient(
                url=resolved_endpoint,
                api_key=resolved_api_key,
                prefer_grpc=False,
                timeout=resolved_timeout,
            )
            client.get_collections()
            logger.info("Successfully connected to Qdrant cluster.")
            return client
        except Exception as e:
            logger.warning(
                f"Could not connect to Qdrant cluster ({e}). "
                f"Falling back to local persistent Qdrant at '{resolved_local_path}'..."
            )
            return QdrantClient(path=resolved_local_path)

    logger.info(f"No QDRANT_CLUSTER_ENDPOINT set. Initializing local Qdrant at '{resolved_local_path}'")
    return QdrantClient(path=resolved_local_path)


def _resolve_distance(distance: Optional[qdrant_models.Distance] = None) -> qdrant_models.Distance:
    """Resolve Qdrant distance metric from explicit override or settings.QDRANT_DISTANCE_METRIC."""
    if distance is not None:
        return distance
    raw = str(getattr(settings, "QDRANT_DISTANCE_METRIC", "Cosine") or "Cosine").strip().upper()
    return getattr(qdrant_models.Distance, raw, qdrant_models.Distance.COSINE)


def _collection_exists(client: QdrantClient, collection_name: str) -> bool:
    """Check whether a Qdrant collection exists, supporting both live and mock clients."""
    if hasattr(client, "collection_exists"):
        return bool(client.collection_exists(collection_name))
    return collection_name in [c.name for c in client.get_collections().collections]


def _get_collection_points_count(client: QdrantClient, collection_name: str) -> int:
    """Safely inspect point count on a Qdrant collection, returning 0 if unavailable."""
    try:
        col_info = client.get_collection(collection_name=collection_name)
        return col_info.points_count or 0
    except Exception:
        return 0


def ensure_qdrant_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """Create Qdrant payload indexes for fast hard filtering on structured attributes."""
    if not hasattr(client, "create_payload_index"):
        return
    for field_name, schema_type in DEFAULT_QDRANT_PAYLOAD_INDEXES.items():
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )
        except Exception as idx_err:
            logger.debug(
                f"Skipping/ignoring payload index '{field_name}' on '{collection_name}': {idx_err}"
            )


def ensure_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int = DEFAULT_DIMENSION,
    distance: Optional[qdrant_models.Distance] = None,
) -> str:
    """Ensure the target Qdrant collection exists with required dimensionality and payload indexes."""
    resolved_distance = _resolve_distance(distance)
    with logfire_span("qdrant.ensure_collection", collection=collection_name, vector_size=vector_size):
        try:
            if not _collection_exists(client, collection_name):
                logger.info(
                    f"Creating Qdrant collection '{collection_name}' with dim={vector_size}, distance={resolved_distance}..."
                )
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=qdrant_models.VectorParams(
                        size=vector_size, distance=resolved_distance
                    ),
                )
            ensure_qdrant_payload_indexes(client, collection_name)
            return collection_name
        except Exception as e:
            logger.error(f"Failed to verify/create Qdrant collection '{collection_name}': {e}")
            raise


def build_qdrant_filter(
    metadata_filters: Optional[Dict[str, Any]] = None,
    category: Optional[str] = None,
    exclude_deprecated: bool = False,
    entity: Optional[str] = None,
) -> Optional[qdrant_models.Filter]:
    """Construct a Qdrant Filter from Layer 2 structured & Layer 3 traceability attributes.

    Supports multi-value array keys (`neurotypes`, `cognitive_domains`, `entities`) with both
    singular (`neurotype`, `cognitive_domain`, `entity`) and plural filter values, scalar keys
    (`age_band`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `content_type`,
    `document_id`, `source_file`, `evidence_source`), list values (`MatchAny`), and numeric range
    dicts (`{"gte": ..., "lte": ...}`).
    """
    normalized = combine_filter_params(
        metadata_filters=metadata_filters,
        category=category,
        exclude_deprecated=exclude_deprecated,
        entity=entity,
    )

    conditions: List[qdrant_models.FieldCondition] = []
    for key, val in normalized.items():
        if isinstance(val, dict):
            range_kwargs = {
                rk: rv for rk, rv in val.items() if rk in {"gt", "gte", "lt", "lte"} and rv is not None
            }
            if range_kwargs:
                conditions.append(
                    qdrant_models.FieldCondition(
                        key=key,
                        range=qdrant_models.Range(**range_kwargs),
                    )
                )
        elif isinstance(val, (list, tuple, set)):
            items = [v for v in val if v is not None]
            if items:
                conditions.append(
                    qdrant_models.FieldCondition(
                        key=key,
                        match=qdrant_models.MatchAny(any=items),
                    )
                )
        else:
            conditions.append(
                qdrant_models.FieldCondition(
                    key=key,
                    match=qdrant_models.MatchValue(value=val),
                )
            )

    return qdrant_models.Filter(must=conditions) if conditions else None


def _bm25_scroll_search(
    client: QdrantClient,
    collection_name: str,
    query: str,
    field: str,
    qdrant_filter: Optional[qdrant_models.Filter],
    top_k: int,
    bm25_k: Optional[float] = None,
    bm25_b: Optional[float] = None,
) -> List[BM25Hit]:
    """Fallback lexical BM25 search using MatchText scroll + Okapi BM25 scoring (qdrant-client 1.15.x)."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+", query)
    query_tokens = [t.lower() for t in raw_tokens]
    if not query_tokens:
        return []

    unique_q_tokens = list(dict.fromkeys(query_tokens))
    match_variants = list(dict.fromkeys([*raw_tokens, *query_tokens]))
    must_clauses = list(qdrant_filter.must) if qdrant_filter and qdrant_filter.must else []
    should_clauses = [
        qdrant_models.FieldCondition(key=field, match=qdrant_models.MatchText(text=tok))
        for tok in match_variants
    ]
    scroll_filter = qdrant_models.Filter(must=must_clauses or None, should=should_clauses)
    records, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=scroll_filter,
        limit=max(top_k * 20, 200),
        with_payload=True,
        with_vectors=False,
    )
    if not records:
        # Local in-memory Qdrant uses case-sensitive MatchText; fall back to hard filter + BM25 scoring
        records, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=qdrant_filter,
            limit=max(top_k * 50, 500),
            with_payload=True,
            with_vectors=False,
        )
    if not records:
        return []

    doc_tokens_list = [
        re.findall(r"[a-z0-9]+", str((rec.payload or {}).get(field) or "").lower())
        for rec in records
    ]
    num_docs = len(records)
    avg_dl = sum(len(toks) for toks in doc_tokens_list) / max(num_docs, 1)
    k1 = bm25_k if bm25_k is not None else 1.2
    b = bm25_b if bm25_b is not None else 0.75
    df_counts = {
        qt: sum(1 for toks in doc_tokens_list if qt in toks)
        for qt in unique_q_tokens
    }

    scored_hits: List[BM25Hit] = []
    for rec, doc_toks in zip(records, doc_tokens_list):
        if not doc_toks:
            continue
        tf_map = Counter(doc_toks)
        dl = len(doc_toks)
        score = 0.0
        for qt in query_tokens:
            tf = tf_map.get(qt, 0)
            if tf == 0:
                continue
            df = df_counts.get(qt, 0)
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1e-9)))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
        if score > 0.0:
            hit_payload = dict(rec.payload or {})
            hit_payload.pop("page_content", None)
            scored_hits.append(BM25Hit(rec.id, score, hit_payload))

    scored_hits.sort(key=lambda h: h.score, reverse=True)
    return scored_hits[:top_k]


# ==============================================================================
# QDRANT VECTOR STORE MANAGER CLASS
# ==============================================================================


class QdrantVectorStoreManager(BaseVectorStoreManager):
    """Encapsulates all Qdrant client, collection, indexing, search, BM25, and wipe operations."""

    provider_name: str = "qdrant"

    def __init__(
        self,
        vector_store: Optional[QdrantVectorStore] = None,
        collection_name: Optional[str] = None,
        embedding: Optional[Embeddings] = None,
        prefer_fallback: bool = False,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        dimension: int = DEFAULT_DIMENSION,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        local_path: Optional[str] = None,
        timeout: Optional[float] = None,
        client: Optional[QdrantClient] = None,
        ensure_collection_exists: bool = True,
        validate_embeddings: bool = True,
    ):
        self.dimension = dimension
        self.prefer_fallback = prefer_fallback
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._collection_ensured = False

        if vector_store is not None:
            target_col = collection_name or getattr(vector_store, "collection_name", None) or (
                getattr(settings, "QDRANT_COLLECTION", "dyxi_stag") or "dyxi_stag"
            )
            existing_emb = getattr(vector_store, "embeddings", None)
            active_embedding = resolve_embeddings_adapter(
                embedding=embedding if embedding is not None else existing_emb,
                prefer_fallback=prefer_fallback,
                primary_model=primary_model,
                fallback_model=fallback_model,
                dimension=dimension,
                validate_embeddings=validate_embeddings,
            )
            qd_client = getattr(vector_store, "client", None) or client
            if ensure_collection_exists and qd_client is not None:
                ensure_qdrant_collection(qd_client, target_col, vector_size=dimension)
                self._collection_ensured = True

            if (
                target_col == getattr(vector_store, "collection_name", None)
                and active_embedding is existing_emb
            ):
                self._vector_store = vector_store
            elif isinstance(vector_store, QdrantVectorStore):
                self._vector_store = TopLevelQdrantVectorStore(
                    client=vector_store.client,
                    collection_name=target_col,
                    embedding=active_embedding,
                    validate_embeddings=validate_embeddings,
                    validate_collection_config=False,
                )
            else:
                # Preserve caller-supplied mock/fake vector_store instances cleanly
                self._vector_store = vector_store
            self._client = getattr(self._vector_store, "client", qd_client)
            self._collection_name = target_col
            return

        target_col = (
            collection_name
            or getattr(settings, "QDRANT_COLLECTION", "dyxi_stag")
            or "dyxi_stag"
        )
        qd_client = client or _init_qdrant_client(
            endpoint=endpoint,
            api_key=api_key,
            local_path=local_path,
            timeout=timeout,
        )
        if ensure_collection_exists:
            ensure_qdrant_collection(qd_client, target_col, vector_size=dimension)
            self._collection_ensured = True

        active_embedding = resolve_embeddings_adapter(
            embedding=embedding,
            prefer_fallback=prefer_fallback,
            primary_model=primary_model,
            fallback_model=fallback_model,
            dimension=dimension,
            validate_embeddings=validate_embeddings,
        )
        self._client = qd_client
        self._collection_name = target_col
        self._vector_store = TopLevelQdrantVectorStore(
            client=qd_client,
            collection_name=target_col,
            embedding=active_embedding,
            validate_embeddings=validate_embeddings,
            validate_collection_config=False,
        )

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def client(self) -> QdrantClient:
        return self._client

    @property
    def vector_store(self) -> QdrantVectorStore:
        return self._vector_store

    def ensure_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        distance: Optional[qdrant_models.Distance] = None,
    ) -> str:
        col = collection_name or self._collection_name
        dim = vector_size or self.dimension
        if self._client is None:
            return col
        ensured = ensure_qdrant_collection(self._client, col, vector_size=dim, distance=distance)
        if col == self._collection_name:
            self._collection_ensured = True
        return ensured

    def ensure_indexes(self, collection_name: Optional[str] = None) -> List[str]:
        col = collection_name or self._collection_name
        ensure_qdrant_collection(self._client, col, vector_size=self.dimension)
        return list(DEFAULT_QDRANT_PAYLOAD_INDEXES.keys())

    def get_points_count(self, collection_name: Optional[str] = None) -> int:
        col = collection_name or self._collection_name
        return _get_collection_points_count(self._client, col)

    def build_filter(
        self,
        metadata_filters: Optional[Dict[str, Any]] = None,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
    ) -> Optional[qdrant_models.Filter]:
        return build_qdrant_filter(
            metadata_filters=metadata_filters,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
        )

    def add_documents(
        self,
        documents: Sequence[Document],
        ids: Optional[Sequence[str]] = None,
        batch_size: int = 64,
    ) -> List[str]:
        if not documents:
            return []
        if not self._collection_ensured and self._client is not None:
            self.ensure_collection()
        with logfire_span(
            "qdrant.add_documents",
            collection=self._collection_name,
            total_points=len(documents),
        ):
            return self._vector_store.add_documents(
                documents=list(documents),
                ids=list(ids) if ids is not None else None,
                batch_size=batch_size,
            )

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        qdrant_filter = self.build_filter(
            metadata_filters=metadata_filters,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
        )
        return self._vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=qdrant_filter,
        )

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
        qdrant_filter = self.build_filter(
            metadata_filters=metadata_filters,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
        )
        if hasattr(qdrant_models, "TextQuery"):
            if bm25_k is not None or bm25_b is not None:
                bm25_params = qdrant_models.Bm25Params(k=bm25_k, b=bm25_b)
                text_query = qdrant_models.TextQuery(
                    text=qdrant_models.TextQueryInput(
                        query=query,
                        scoring=qdrant_models.Bm25Scoring(bm25=bm25_params),
                    )
                )
            else:
                text_query = qdrant_models.TextQuery(text=query)

            return self._client.query_points(
                collection_name=self._collection_name,
                query=text_query,
                using=field,
                query_filter=qdrant_filter,
                limit=top_k,
                with_payload=True,
            ).points

        return _bm25_scroll_search(
            client=self._client,
            collection_name=self._collection_name,
            query=query,
            field=field,
            qdrant_filter=qdrant_filter,
            top_k=top_k,
            bm25_k=bm25_k,
            bm25_b=bm25_b,
        )

    def wipe_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        distance: Optional[qdrant_models.Distance] = None,
    ) -> bool:
        col = collection_name or self._collection_name
        dim = vector_size or self.dimension
        with logfire_span("qdrant.wipe_collection", collection=col):
            try:
                if _collection_exists(self._client, col):
                    logger.warning(
                        f"Deleting existing Qdrant collection '{col}' for clean re-install..."
                    )
                    self._client.delete_collection(collection_name=col)
                ensure_qdrant_collection(
                    self._client,
                    collection_name=col,
                    vector_size=dim,
                    distance=distance,
                )
                if col == self._collection_name:
                    self._collection_ensured = True
                points_count = _get_collection_points_count(self._client, col)
                logger.info(
                    f"Successfully wiped and re-created empty Qdrant collection '{col}' (points: {points_count})."
                )
                return True
            except Exception as e:
                logger.error(f"Failed to wipe/recreate Qdrant collection '{col}': {e}")
                raise


# ==============================================================================
# BACKWARDS-COMPATIBLE FUNCTION WRAPPERS
# ==============================================================================


def create_qdrant_vector_store(
    collection_name: Optional[str] = None,
    embedding: Optional[Embeddings] = None,
    prefer_fallback: bool = False,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    dimension: int = DEFAULT_DIMENSION,
    endpoint: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[QdrantClient] = None,
    ensure_collection_exists: bool = True,
    validate_embeddings: bool = True,
) -> TopLevelQdrantVectorStore:
    """Construct a LangChain `QdrantVectorStore` configured with top-level payload storage."""
    manager = QdrantVectorStoreManager(
        collection_name=collection_name,
        embedding=embedding,
        prefer_fallback=prefer_fallback,
        primary_model=primary_model,
        fallback_model=fallback_model,
        dimension=dimension,
        endpoint=endpoint,
        api_key=api_key,
        client=client,
        ensure_collection_exists=ensure_collection_exists,
        validate_embeddings=validate_embeddings,
    )
    return manager.vector_store  # type: ignore[return-value]


def wipe_qdrant_collection(
    vector_store: Optional[QdrantVectorStore] = None,
    collection_name: Optional[str] = None,
    vector_size: int = DEFAULT_DIMENSION,
    distance: Optional[qdrant_models.Distance] = None,
) -> bool:
    """Delete and recreate target collection in Qdrant, completely wiping all points."""
    manager = QdrantVectorStoreManager(
        vector_store=vector_store,
        collection_name=collection_name,
        dimension=vector_size,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )
    return manager.wipe_collection(
        collection_name=collection_name,
        vector_size=vector_size,
        distance=distance,
    )
