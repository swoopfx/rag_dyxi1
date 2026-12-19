"""Weaviate vector store manager and LangChain `TopLevelWeaviateVectorStore` adapter.

Implements the exact 3-layer RAG data model (Layer 1 semantic signals, Layer 2 hard
filtering & BM25 full-text metadata, Layer 3 traceability & Docling chunk breadcrumbs)
for Weaviate v4 (`weaviate-client >= 4.x`) and `langchain-weaviate`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union, overload
from urllib.parse import urlparse

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_weaviate import WeaviateVectorStore
import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances
from weaviate.classes.init import AdditionalConfig, Auth, Timeout
from weaviate.classes.query import Filter, MetadataQuery

from app.config import settings
from app.ingestion.vector_stores.base import (
    ARRAY_METADATA_KEYS,
    BM25Hit,
    BaseVectorStoreManager,
    build_canonical_vector_payload,
    combine_filter_params,
    logfire_span,
    resolve_embeddings_adapter,
    to_valid_uuid,
)
from app.services.retreival.embeddings import (
    DEFAULT_DIMENSION,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
)


# ==============================================================================
# WEAVIATE COLLECTION NAMING & 3-LAYER PROPERTY SCHEMA
# ==============================================================================

DEFAULT_WEAVIATE_TEXT_KEY = "page_content"


def normalize_weaviate_collection_name(name: Optional[str] = None) -> str:
    """Normalize a collection name into a valid Weaviate PascalCase identifier (`^[A-Z][_0-9A-Za-z]*$`)."""
    raw = (
        name
        or getattr(settings, "WEAVIATE_COLLECTION", "DyxiStag")
        or "DyxiStag"
    ).strip()
    sanitized = re.sub(r"[^0-9A-Za-z_]", "_", raw)
    if not sanitized:
        return "DyxiStag"
    if not sanitized[0].isalpha():
        sanitized = f"C_{sanitized}"
    return sanitized[0].upper() + sanitized[1:]


def _build_default_weaviate_properties(text_key: str = DEFAULT_WEAVIATE_TEXT_KEY) -> List[Property]:
    """Build Weaviate v4 Property schema matching the 3-layer RAG data contract."""
    return [
        # Primary embedded content property (Layer 1 formatted text)
        Property(
            name=text_key,
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=False,
            index_searchable=True,
        ),
        Property(
            name="content_type",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        # Layer 1 provenance & Layer 2 BM25 full-text searchable fields
        Property(
            name="summary",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="table_summary",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="image_summary",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="structured_metadata_text",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="prepended_metadata_header",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=True,
            index_searchable=True,
        ),
        # Layer 2 — Structured metadata (hard filtering)
        Property(
            name="age_band",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="neurotypes",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="cognitive_domains",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="support_focus",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="audience",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="doc_type",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="category",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="is_deprecated",
            data_type=DataType.BOOL,
            index_filterable=True,
            index_searchable=False,
        ),
        # Layer 3 — Traceability, evidence & Docling chunk relationships
        Property(
            name="document_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="chunk_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="table_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="image_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="formula_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="source_file",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="source_folder",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="page_numbers",
            data_type=DataType.INT_ARRAY,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="entities",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="evidence_source",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="section_path",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="prev_chunk_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="next_chunk_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="parent_chunk_id",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="related_chunk_ids",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="docling_self_refs",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="docling_parent_refs",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="docling_child_refs",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="docling_labels",
            data_type=DataType.TEXT_ARRAY,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="raw_text",
            data_type=DataType.TEXT,
            index_filterable=False,
            index_searchable=False,
        ),
        # Multimodal artifact & ingestion provenance fields
        Property(
            name="caption",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=True,
            index_searchable=True,
        ),
        Property(
            name="num_rows",
            data_type=DataType.INT,
            index_filterable=True,
            index_range_filters=True,
        ),
        Property(
            name="num_cols",
            data_type=DataType.INT,
            index_filterable=True,
            index_range_filters=True,
        ),
        Property(
            name="description",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=False,
            index_searchable=True,
        ),
        Property(
            name="label",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="saved_path",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="base64_uri",
            data_type=DataType.TEXT,
            index_filterable=False,
            index_searchable=False,
        ),
        Property(
            name="latex",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=False,
            index_searchable=True,
        ),
        Property(
            name="context",
            data_type=DataType.TEXT,
            tokenization=Tokenization.WORD,
            index_filterable=False,
            index_searchable=True,
        ),
        Property(
            name="model_used",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
        Property(
            name="timestamp",
            data_type=DataType.TEXT,
            tokenization=Tokenization.FIELD,
            index_filterable=True,
            index_searchable=False,
        ),
    ]


DEFAULT_WEAVIATE_PROPERTIES: List[Property] = _build_default_weaviate_properties()
DEFAULT_WEAVIATE_PROPERTY_NAMES: List[str] = [p.name for p in DEFAULT_WEAVIATE_PROPERTIES]


# ==============================================================================
# TOP-LEVEL WEAVIATE LANGCHAIN VECTORSTORE
# ==============================================================================


class TopLevelWeaviateVectorStore(WeaviateVectorStore):
    """LangChain `WeaviateVectorStore` keeping Layer 1/2/3 fields as flat top-level properties.

    Enhancements over stock `WeaviateVectorStore`:
    - Automatically strips `None` metadata fields so typed Weaviate properties stay clean.
    - Supports `filter=` (Qdrant convention) in addition to `filters=` (Weaviate convention).
    - Runs dense `near_vector` similarity search by default (or `hybrid` when `alpha` is given),
      matching Qdrant's pure semantic similarity semantics while preserving native `bm25`.
    - Exposes `.collection_name` and `.client` properties for drop-in parity with `QdrantVectorStore`.
    """

    @property
    def collection_name(self) -> str:
        return self._index_name

    @property
    def client(self) -> weaviate.WeaviateClient:
        return self._client

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        tenant: Optional[str] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Embed and upsert texts with flat sanitized Layer 1/2/3 properties."""
        text_list = list(texts)
        if not text_list:
            return []

        batch_size = kwargs.pop("batch_size", None)
        explicit_ids = kwargs.pop("uuids", None) or kwargs.pop("ids", None)

        if tenant and not self._does_tenant_exist(tenant):
            tenant_objs = [weaviate.classes.tenants.Tenant(name=tenant)]
            self._collection.tenants.create(tenants=tenant_objs)

        embeddings: Optional[List[List[float]]] = None
        if self._embedding:
            embeddings = self._embedding.embed_documents(text_list)

        ids: List[str] = []
        batch_ctx = (
            self._client.batch.fixed_size(batch_size=int(batch_size))
            if batch_size and hasattr(self._client.batch, "fixed_size")
            else self._client.batch.dynamic()
        )
        with batch_ctx as batch:
            for i, text in enumerate(text_list):
                if text is None:
                    raise ValueError(
                        "At least one of the texts is None. Please remove it before "
                        "calling .from_texts or .add_texts."
                    )
                raw_meta = metadatas[i] if (metadatas is not None and i < len(metadatas)) else None
                props = build_canonical_vector_payload(
                    raw_meta,
                    content_text=text,
                    content_key=self._text_key,
                    drop_none=True,
                )

                _id = to_valid_uuid(explicit_ids[i]) if explicit_ids is not None else to_valid_uuid(None)
                batch.add_object(
                    collection=self._index_name,
                    properties=props,
                    uuid=_id,
                    vector=embeddings[i] if embeddings is not None else None,
                    tenant=tenant,
                )
                ids.append(_id)

        failed_objs = getattr(self._client.batch, "failed_objects", None) or []
        for obj in failed_objs:
            logger.error(
                f"Failed to add Weaviate object {getattr(obj, 'original_uuid', '?')}: "
                f"{getattr(obj, 'message', obj)}"
            )

        return ids

    @overload
    def _perform_search(
        self,
        query: Optional[str],
        k: int,
        return_score: Literal[False] = False,
        tenant: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Document]: ...

    @overload
    def _perform_search(
        self,
        query: Optional[str],
        k: int,
        return_score: Literal[True],
        tenant: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]: ...

    def _perform_search(
        self,
        query: Optional[str],
        k: int,
        return_score: bool = False,
        tenant: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[List[Document], List[Tuple[Document, float]]]:
        """Run dense `near_vector` similarity search (or `hybrid` when `alpha` is supplied)."""
        if "filter" in kwargs and "filters" not in kwargs:
            kwargs["filters"] = kwargs.pop("filter")
        else:
            kwargs.pop("filter", None)

        vector = kwargs.pop("vector", None)
        if vector is None:
            if self._embedding is None:
                raise ValueError("_embedding cannot be None for similarity_search")
            if query is None:
                raise ValueError("Either query or vector must be provided.")
            vector = self._embedding.embed_query(query)

        return_uuids = kwargs.pop("return_uuids", False)
        alpha = kwargs.pop("alpha", None)

        with self._tenant_context(tenant) as collection:
            if alpha is not None:
                if "return_metadata" not in kwargs:
                    kwargs["return_metadata"] = MetadataQuery(score=True)
                result = collection.query.hybrid(
                    query=query,
                    vector=vector,
                    alpha=alpha,
                    limit=k,
                    **kwargs,
                )
            else:
                if "return_metadata" not in kwargs:
                    kwargs["return_metadata"] = MetadataQuery(distance=True, certainty=True)
                result = collection.query.near_vector(
                    near_vector=vector,
                    limit=k,
                    **kwargs,
                )

        docs_and_scores: List[Tuple[Document, float]] = []
        for obj in getattr(result, "objects", []):
            props = dict(obj.properties or {})
            page_content = (
                props.pop(self._text_key, None)
                or props.get("raw_text")
                or props.get("summary")
                or ""
            )
            meta_obj = getattr(obj, "metadata", None)
            extra_meta: Dict[str, Any] = {}
            if meta_obj is not None and hasattr(meta_obj, "__dict__"):
                extra_meta = {
                    mk: mv
                    for mk, mv in meta_obj.__dict__.items()
                    if mv is not None and mk not in {"score", "distance", "certainty"}
                }
            merged_props: Dict[str, Any] = {
                **props,
                **extra_meta,
                "_id": str(obj.uuid),
                "_collection_name": self._index_name,
            }
            if getattr(obj, "vector", None):
                vec_dict = obj.vector
                if isinstance(vec_dict, dict) and "default" in vec_dict:
                    merged_props["vector"] = vec_dict["default"]
                else:
                    merged_props["vector"] = vec_dict
            if return_uuids:
                merged_props["uuid"] = str(obj.uuid)

            score = 0.0
            if meta_obj is not None:
                if getattr(meta_obj, "score", None) is not None:
                    score = float(meta_obj.score)
                elif getattr(meta_obj, "certainty", None) is not None:
                    score = float(meta_obj.certainty)
                elif getattr(meta_obj, "distance", None) is not None:
                    score = float(1.0 - meta_obj.distance)

            docs_and_scores.append((Document(page_content=page_content, metadata=merged_props), score))

        if return_score:
            return docs_and_scores
        return [doc for doc, _ in docs_and_scores]


# ==============================================================================
# WEAVIATE CLIENT, SCHEMA & FILTER HELPERS
# ==============================================================================


def _init_weaviate_client(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    http_host: Optional[str] = None,
    http_port: Optional[int] = None,
    http_secure: Optional[bool] = None,
    grpc_host: Optional[str] = None,
    grpc_port: Optional[int] = None,
    grpc_secure: Optional[bool] = None,
    timeout: Optional[float] = None,
) -> weaviate.WeaviateClient:
    """Initialize a Weaviate v4 client for Cloud (WCS), custom endpoint, or local Docker."""
    resolved_url = (url if url is not None else getattr(settings, "WEAVIATE_URL", "")) or ""
    resolved_url = resolved_url.strip()
    resolved_api_key = (
        api_key if api_key is not None else getattr(settings, "WEAVIATE_API_KEY", "")
    ) or ""
    resolved_api_key = resolved_api_key.strip() or None
    auth = Auth.api_key(resolved_api_key) if resolved_api_key else None

    resolved_timeout = float(
        timeout
        if timeout is not None
        else getattr(settings, "WEAVIATE_TIMEOUT_SECONDS", 30.0) or 30.0
    )
    add_cfg = AdditionalConfig(
        timeout=Timeout(
            init=resolved_timeout,
            query=resolved_timeout,
            insert=max(resolved_timeout, 60.0),
        )
    )

    if resolved_url:
        parsed = urlparse(resolved_url if "://" in resolved_url else f"https://{resolved_url}")
        host_lower = (parsed.hostname or "").lower()
        if "weaviate.cloud" in host_lower or "weaviate.network" in host_lower or parsed.scheme == "https":
            logger.info(f"Connecting to Weaviate Cloud/HTTPS cluster at {resolved_url}...")
            return weaviate.connect_to_weaviate_cloud(
                cluster_url=resolved_url,
                auth_credentials=auth,
                additional_config=add_cfg,
            )

        resolved_http_host = parsed.hostname or "localhost"
        resolved_http_port = parsed.port or (443 if parsed.scheme == "https" else 8080)
        resolved_http_secure = parsed.scheme == "https"
        resolved_grpc_host = grpc_host or getattr(settings, "WEAVIATE_GRPC_HOST", None) or resolved_http_host
        resolved_grpc_port = int(grpc_port or getattr(settings, "WEAVIATE_GRPC_PORT", 50051))
        resolved_grpc_secure = (
            grpc_secure
            if grpc_secure is not None
            else bool(getattr(settings, "WEAVIATE_GRPC_SECURE", resolved_http_secure))
        )
        logger.info(
            f"Connecting to custom Weaviate endpoint {resolved_http_host}:{resolved_http_port}..."
        )
        return weaviate.connect_to_custom(
            http_host=resolved_http_host,
            http_port=resolved_http_port,
            http_secure=resolved_http_secure,
            grpc_host=resolved_grpc_host,
            grpc_port=resolved_grpc_port,
            grpc_secure=resolved_grpc_secure,
            auth_credentials=auth,
            additional_config=add_cfg,
        )

    resolved_http_host = http_host or getattr(settings, "WEAVIATE_HTTP_HOST", "localhost") or "localhost"
    resolved_http_port = int(http_port or getattr(settings, "WEAVIATE_HTTP_PORT", 8080))
    resolved_grpc_port = int(grpc_port or getattr(settings, "WEAVIATE_GRPC_PORT", 50051))
    resolved_http_secure = (
        http_secure
        if http_secure is not None
        else bool(getattr(settings, "WEAVIATE_HTTP_SECURE", False))
    )
    resolved_grpc_host = grpc_host or getattr(settings, "WEAVIATE_GRPC_HOST", resolved_http_host) or resolved_http_host
    resolved_grpc_secure = (
        grpc_secure
        if grpc_secure is not None
        else bool(getattr(settings, "WEAVIATE_GRPC_SECURE", False))
    )

    if resolved_http_secure or resolved_grpc_secure or resolved_grpc_host != resolved_http_host:
        logger.info(
            f"Connecting to Weaviate custom host {resolved_http_host}:{resolved_http_port}..."
        )
        return weaviate.connect_to_custom(
            http_host=resolved_http_host,
            http_port=resolved_http_port,
            http_secure=resolved_http_secure,
            grpc_host=resolved_grpc_host,
            grpc_port=resolved_grpc_port,
            grpc_secure=resolved_grpc_secure,
            auth_credentials=auth,
            additional_config=add_cfg,
        )

    logger.info(
        f"Connecting to local Weaviate at {resolved_http_host}:{resolved_http_port} (gRPC {resolved_grpc_port})..."
    )
    return weaviate.connect_to_local(
        host=resolved_http_host,
        port=resolved_http_port,
        grpc_port=resolved_grpc_port,
        auth_credentials=auth,
        additional_config=add_cfg,
    )


def _resolve_weaviate_distance(distance: Optional[Union[VectorDistances, str]] = None) -> VectorDistances:
    """Resolve Weaviate VectorDistances enum from override or settings.WEAVIATE_DISTANCE_METRIC."""
    if isinstance(distance, VectorDistances):
        return distance
    raw = str(
        distance
        or getattr(settings, "WEAVIATE_DISTANCE_METRIC", "cosine")
        or "cosine"
    ).strip().upper()
    aliases = {
        "COSINE": VectorDistances.COSINE,
        "DOT": VectorDistances.DOT,
        "DOT_PRODUCT": VectorDistances.DOT,
        "EUCLID": VectorDistances.L2_SQUARED,
        "EUCLIDEAN": VectorDistances.L2_SQUARED,
        "L2": VectorDistances.L2_SQUARED,
        "L2_SQUARED": VectorDistances.L2_SQUARED,
        "MANHATTAN": VectorDistances.MANHATTAN,
        "HAMMING": VectorDistances.HAMMING,
    }
    return aliases.get(raw, VectorDistances.COSINE)


def _weaviate_collection_exists(client: weaviate.WeaviateClient, collection_name: str) -> bool:
    """Check whether a Weaviate collection exists."""
    return bool(client.collections.exists(collection_name))


def _get_weaviate_points_count(client: weaviate.WeaviateClient, collection_name: str) -> int:
    """Safely return total object count for a Weaviate collection."""
    try:
        if not _weaviate_collection_exists(client, collection_name):
            return 0
        col = client.collections.get(collection_name)
        agg = col.aggregate.over_all(total_count=True)
        return int(getattr(agg, "total_count", 0) or 0)
    except Exception:
        return 0


def ensure_weaviate_collection(
    client: weaviate.WeaviateClient,
    collection_name: Optional[str] = None,
    vector_size: int = DEFAULT_DIMENSION,
    distance: Optional[Union[VectorDistances, str]] = None,
    text_key: str = DEFAULT_WEAVIATE_TEXT_KEY,
) -> str:
    """Ensure the target Weaviate collection exists with self-provided vectors and 3-layer properties."""
    target_col = normalize_weaviate_collection_name(collection_name)
    resolved_distance = _resolve_weaviate_distance(distance)
    properties = _build_default_weaviate_properties(text_key=text_key)

    with logfire_span(
        "weaviate.ensure_collection",
        collection=target_col,
        vector_size=vector_size,
    ):
        try:
            if not _weaviate_collection_exists(client, target_col):
                logger.info(
                    f"Creating Weaviate collection '{target_col}' (BYO vectors dim={vector_size}, "
                    f"distance={resolved_distance})..."
                )
                inverted_cfg = Configure.inverted_index(bm25_b=0.75, bm25_k1=1.2)
                try:
                    client.collections.create(
                        name=target_col,
                        vector_config=Configure.Vectors.self_provided(
                            vector_index_config=Configure.VectorIndex.hnsw(
                                distance_metric=resolved_distance,
                            )
                        ),
                        inverted_index_config=inverted_cfg,
                        properties=properties,
                    )
                except Exception as create_err:
                    err_str = str(create_err).lower()
                    if (
                        "hfresh" in err_str
                        and hasattr(Configure.VectorIndex, "hfresh")
                    ):
                        logger.info(
                            f"Cluster requires 'hfresh' vector index; creating '{target_col}' with HFresh..."
                        )
                        client.collections.create(
                            name=target_col,
                            vector_config=Configure.Vectors.self_provided(
                                vector_index_config=Configure.VectorIndex.hfresh(
                                    distance_metric=resolved_distance,
                                )
                            ),
                            inverted_index_config=inverted_cfg,
                            properties=properties,
                        )
                    else:
                        raise
            else:
                # Ensure any newly added 3-layer properties exist on pre-existing collections
                col = client.collections.get(target_col)
                try:
                    cfg = col.config.get(simple=False)
                    existing_props = {p.name for p in (getattr(cfg, "properties", None) or [])}
                    for prop in properties:
                        if prop.name not in existing_props:
                            try:
                                col.config.add_property(prop)
                            except Exception as add_err:
                                logger.debug(
                                    f"Skipping property '{prop.name}' on Weaviate '{target_col}': {add_err}"
                                )
                except Exception as cfg_err:
                    logger.debug(
                        f"Could not inspect properties on existing Weaviate collection '{target_col}': {cfg_err}"
                    )
            return target_col
        except Exception as e:
            logger.error(f"Failed to verify/create Weaviate collection '{target_col}': {e}")
            raise


def build_weaviate_filter(
    metadata_filters: Optional[Dict[str, Any]] = None,
    category: Optional[str] = None,
    exclude_deprecated: bool = False,
    entity: Optional[str] = None,
) -> Optional[Any]:
    """Construct a Weaviate v4 `Filter` from Layer 2 structured & Layer 3 traceability attributes.

    Supports multi-value array keys (`neurotypes`, `cognitive_domains`, `entities`) with both
    singular (`neurotype`, `cognitive_domain`, `entity`) and plural filter values, scalar keys
    (`age_band`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `content_type`,
    `document_id`, `source_file`, `evidence_source`), list values (`contains_any`), and numeric range
    dicts (`{"gte": ..., "lte": ...}`).
    """
    normalized = combine_filter_params(
        metadata_filters=metadata_filters,
        category=category,
        exclude_deprecated=exclude_deprecated,
        entity=entity,
    )

    conditions: List[Any] = []
    for key, val in normalized.items():
        prop_filter = Filter.by_property(key)
        if isinstance(val, dict):
            range_map = {
                "gt": prop_filter.greater_than,
                "gte": prop_filter.greater_or_equal,
                "lt": prop_filter.less_than,
                "lte": prop_filter.less_or_equal,
            }
            for rk, fn in range_map.items():
                rv = val.get(rk)
                if rv is not None:
                    conditions.append(fn(rv))
        elif isinstance(val, (list, tuple, set)):
            items = [v for v in val if v is not None]
            if items:
                conditions.append(prop_filter.contains_any(items))
        elif key in ARRAY_METADATA_KEYS:
            conditions.append(prop_filter.contains_any([val]))
        else:
            conditions.append(prop_filter.equal(val))

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return Filter.all_of(conditions)


# ==============================================================================
# WEAVIATE VECTOR STORE MANAGER CLASS
# ==============================================================================


class WeaviateVectorStoreManager(BaseVectorStoreManager):
    """Encapsulates all Weaviate client, schema, indexing, search, BM25, and wipe operations."""

    provider_name: str = "weaviate"

    def __init__(
        self,
        vector_store: Optional[WeaviateVectorStore] = None,
        collection_name: Optional[str] = None,
        embedding: Optional[Embeddings] = None,
        prefer_fallback: bool = False,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        dimension: int = DEFAULT_DIMENSION,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        http_host: Optional[str] = None,
        http_port: Optional[int] = None,
        http_secure: Optional[bool] = None,
        grpc_host: Optional[str] = None,
        grpc_port: Optional[int] = None,
        grpc_secure: Optional[bool] = None,
        timeout: Optional[float] = None,
        client: Optional[weaviate.WeaviateClient] = None,
        text_key: str = DEFAULT_WEAVIATE_TEXT_KEY,
        ensure_collection_exists: bool = True,
        validate_embeddings: bool = True,
    ):
        self.dimension = dimension
        self.prefer_fallback = prefer_fallback
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.text_key = text_key
        self._owns_client = False

        if vector_store is not None:
            raw_col = (
                collection_name
                or getattr(vector_store, "collection_name", None)
                or getattr(vector_store, "_index_name", None)
                or getattr(settings, "WEAVIATE_COLLECTION", "DyxiStag")
            )
            target_col = normalize_weaviate_collection_name(raw_col)
            existing_emb = getattr(vector_store, "embeddings", None)
            active_embedding = resolve_embeddings_adapter(
                embedding=embedding if embedding is not None else existing_emb,
                prefer_fallback=prefer_fallback,
                primary_model=primary_model,
                fallback_model=fallback_model,
                dimension=dimension,
                validate_embeddings=validate_embeddings,
            )
            wv_client = (
                getattr(vector_store, "client", None)
                or getattr(vector_store, "_client", None)
                or client
            )
            if ensure_collection_exists and wv_client is not None:
                ensure_weaviate_collection(
                    wv_client,
                    collection_name=target_col,
                    vector_size=dimension,
                    text_key=text_key,
                )
            existing_index = getattr(vector_store, "_index_name", None) or getattr(
                vector_store, "collection_name", None
            )
            if target_col == existing_index and active_embedding is existing_emb:
                self._vector_store: Optional[WeaviateVectorStore] = vector_store
            elif isinstance(vector_store, WeaviateVectorStore) and wv_client is not None:
                self._vector_store = TopLevelWeaviateVectorStore(
                    client=wv_client,
                    index_name=target_col,
                    text_key=text_key,
                    embedding=active_embedding,
                )
            else:
                self._vector_store = vector_store
            self._client = wv_client
            self._collection_name = target_col
            self._active_embedding = active_embedding
            return

        target_col = normalize_weaviate_collection_name(collection_name)
        if client is not None:
            wv_client = client
        else:
            wv_client = _init_weaviate_client(
                url=url,
                api_key=api_key,
                http_host=http_host,
                http_port=http_port,
                http_secure=http_secure,
                grpc_host=grpc_host,
                grpc_port=grpc_port,
                grpc_secure=grpc_secure,
                timeout=timeout,
            )
            self._owns_client = True

        active_embedding = resolve_embeddings_adapter(
            embedding=embedding,
            prefer_fallback=prefer_fallback,
            primary_model=primary_model,
            fallback_model=fallback_model,
            dimension=dimension,
            validate_embeddings=validate_embeddings,
        )

        self._client = wv_client
        self._collection_name = target_col
        self._active_embedding = active_embedding
        self._vector_store = None

        if ensure_collection_exists:
            ensure_weaviate_collection(
                wv_client,
                collection_name=target_col,
                vector_size=dimension,
                text_key=text_key,
            )
            self._vector_store = TopLevelWeaviateVectorStore(
                client=wv_client,
                index_name=target_col,
                text_key=text_key,
                embedding=active_embedding,
            )
        elif _weaviate_collection_exists(wv_client, target_col):
            self._vector_store = TopLevelWeaviateVectorStore(
                client=wv_client,
                index_name=target_col,
                text_key=text_key,
                embedding=active_embedding,
            )

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def client(self) -> weaviate.WeaviateClient:
        return self._client

    @property
    def embeddings(self) -> Optional[Embeddings]:
        if self._vector_store is not None:
            return getattr(self._vector_store, "embeddings", self._active_embedding)
        return self._active_embedding

    @property
    def vector_store(self) -> TopLevelWeaviateVectorStore:
        if self._vector_store is None:
            ensure_weaviate_collection(
                self._client,
                collection_name=self._collection_name,
                vector_size=self.dimension,
                text_key=self.text_key,
            )
            self._vector_store = TopLevelWeaviateVectorStore(
                client=self._client,
                index_name=self._collection_name,
                text_key=self.text_key,
                embedding=self._active_embedding,
            )
        return self._vector_store  # type: ignore[return-value]

    def ensure_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        distance: Optional[Union[VectorDistances, str]] = None,
    ) -> str:
        target = normalize_weaviate_collection_name(collection_name or self._collection_name)
        dim = vector_size or self.dimension
        col_name = ensure_weaviate_collection(
            self._client,
            collection_name=target,
            vector_size=dim,
            distance=distance,
            text_key=self.text_key,
        )
        if col_name == self._collection_name and self._vector_store is None:
            self._vector_store = TopLevelWeaviateVectorStore(
                client=self._client,
                index_name=col_name,
                text_key=self.text_key,
                embedding=self._active_embedding,
            )
        return col_name

    def ensure_indexes(self, collection_name: Optional[str] = None) -> List[str]:
        self.ensure_collection(collection_name=collection_name, vector_size=self.dimension)
        return list(DEFAULT_WEAVIATE_PROPERTY_NAMES)

    def get_points_count(self, collection_name: Optional[str] = None) -> int:
        target = normalize_weaviate_collection_name(collection_name or self._collection_name)
        return _get_weaviate_points_count(self._client, target)

    def build_filter(
        self,
        metadata_filters: Optional[Dict[str, Any]] = None,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
    ) -> Optional[Any]:
        return build_weaviate_filter(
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
        with logfire_span(
            "weaviate.add_documents",
            collection=self._collection_name,
            total_points=len(documents),
        ):
            return self.vector_store.add_documents(
                documents=list(documents),
                ids=[to_valid_uuid(i) for i in ids] if ids is not None else None,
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
        weaviate_filter = self.build_filter(
            metadata_filters=metadata_filters,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
        )
        return self.vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
            filters=weaviate_filter,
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
    ) -> List[BM25Hit]:
        if not _weaviate_collection_exists(self._client, self._collection_name):
            return []

        weaviate_filter = self.build_filter(
            metadata_filters=metadata_filters,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
        )
        collection = self._client.collections.get(self._collection_name)
        result = collection.query.bm25(
            query=query,
            query_properties=[field],
            filters=weaviate_filter,
            limit=top_k,
            return_metadata=MetadataQuery(score=True),
        )
        hits: List[BM25Hit] = []
        for obj in getattr(result, "objects", []):
            props = dict(obj.properties or {})
            props.pop(self.text_key, None)
            meta = getattr(obj, "metadata", None)
            score = float(getattr(meta, "score", 0.0) or 0.0) if meta is not None else 0.0
            hits.append(BM25Hit(hit_id=str(obj.uuid), score=score, payload=props))
        return hits

    def wipe_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        distance: Optional[Union[VectorDistances, str]] = None,
    ) -> bool:
        target = normalize_weaviate_collection_name(collection_name or self._collection_name)
        dim = vector_size or self.dimension
        with logfire_span("weaviate.wipe_collection", collection=target):
            try:
                if _weaviate_collection_exists(self._client, target):
                    logger.warning(
                        f"Deleting existing Weaviate collection '{target}' for clean re-install..."
                    )
                    self._client.collections.delete(target)
                ensure_weaviate_collection(
                    self._client,
                    collection_name=target,
                    vector_size=dim,
                    distance=distance,
                    text_key=self.text_key,
                )
                if target == self._collection_name:
                    self._vector_store = TopLevelWeaviateVectorStore(
                        client=self._client,
                        index_name=target,
                        text_key=self.text_key,
                        embedding=self._active_embedding,
                    )
                points_count = _get_weaviate_points_count(self._client, target)
                logger.info(
                    f"Successfully wiped and re-created empty Weaviate collection '{target}' (objects: {points_count})."
                )
                return True
            except Exception as e:
                logger.error(f"Failed to wipe/recreate Weaviate collection '{target}': {e}")
                raise

    def close(self) -> None:
        if self._owns_client and self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass


# ==============================================================================
# CONVENIENCE FUNCTION WRAPPERS
# ==============================================================================


def create_weaviate_vector_store(
    collection_name: Optional[str] = None,
    embedding: Optional[Embeddings] = None,
    prefer_fallback: bool = False,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    dimension: int = DEFAULT_DIMENSION,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[weaviate.WeaviateClient] = None,
    text_key: str = DEFAULT_WEAVIATE_TEXT_KEY,
    ensure_collection_exists: bool = True,
    validate_embeddings: bool = True,
) -> TopLevelWeaviateVectorStore:
    """Construct a LangChain `WeaviateVectorStore` configured with 3-layer flat properties."""
    manager = WeaviateVectorStoreManager(
        collection_name=collection_name,
        embedding=embedding,
        prefer_fallback=prefer_fallback,
        primary_model=primary_model,
        fallback_model=fallback_model,
        dimension=dimension,
        url=url,
        api_key=api_key,
        client=client,
        text_key=text_key,
        ensure_collection_exists=ensure_collection_exists,
        validate_embeddings=validate_embeddings,
    )
    return manager.vector_store


def wipe_weaviate_collection(
    vector_store: Optional[WeaviateVectorStore] = None,
    collection_name: Optional[str] = None,
    vector_size: int = DEFAULT_DIMENSION,
    distance: Optional[Union[VectorDistances, str]] = None,
    client: Optional[weaviate.WeaviateClient] = None,
) -> bool:
    """Delete and recreate target collection in Weaviate, completely wiping all objects."""
    manager = WeaviateVectorStoreManager(
        vector_store=vector_store,
        collection_name=collection_name,
        dimension=vector_size,
        client=client,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )
    try:
        return manager.wipe_collection(
            collection_name=collection_name,
            vector_size=vector_size,
            distance=distance,
        )
    finally:
        manager.close()
