"""Dual vector store manager targeting both Qdrant and Weaviate simultaneously."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.ingestion.vector_stores.base import (
    BaseVectorStoreManager,
    logfire_span,
    resolve_embeddings_adapter,
)
from app.ingestion.vector_stores.qdrant_store import QdrantVectorStoreManager
from app.ingestion.vector_stores.weaviate_store import WeaviateVectorStoreManager
from app.services.retreival.embeddings import (
    DEFAULT_DIMENSION,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
)


class _BatchCachedEmbeddings(Embeddings):
    """Caches `embed_documents` results within a single `add_documents` call across Qdrant & Weaviate."""

    def __init__(self, base: Embeddings):
        self._base = base
        self._doc_cache: Dict[str, List[float]] = {}

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        missing = [t for t in texts if t not in self._doc_cache]
        if missing:
            computed = self._base.embed_documents(missing)
            for txt, vec in zip(missing, computed):
                self._doc_cache[txt] = list(vec)
        return [self._doc_cache[t] for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._base.embed_query(text)


class DualVectorStoreManager(BaseVectorStoreManager):
    """Fan-out `BaseVectorStoreManager` targeting both Qdrant and Weaviate databases."""

    provider_name: str = "both"

    def __init__(
        self,
        qdrant_manager: Optional[QdrantVectorStoreManager] = None,
        weaviate_manager: Optional[WeaviateVectorStoreManager] = None,
        collection_name: Optional[str] = None,
        qdrant_collection_name: Optional[str] = None,
        weaviate_collection_name: Optional[str] = None,
        embedding: Optional[Embeddings] = None,
        prefer_fallback: bool = False,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        dimension: int = DEFAULT_DIMENSION,
        qdrant_client: Optional[Any] = None,
        weaviate_client: Optional[Any] = None,
        ensure_collection_exists: bool = True,
        validate_embeddings: bool = True,
    ):
        self.dimension = dimension
        self.prefer_fallback = prefer_fallback
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.init_errors: Dict[str, str] = {}
        self.last_write_counts: Dict[str, int] = {}

        shared_embedding = resolve_embeddings_adapter(
            embedding=embedding,
            prefer_fallback=prefer_fallback,
            primary_model=primary_model,
            fallback_model=fallback_model,
            dimension=dimension,
            validate_embeddings=validate_embeddings,
        )
        self._active_embedding = shared_embedding

        qd_col = qdrant_collection_name or collection_name
        wv_col = weaviate_collection_name or collection_name

        self.qdrant_manager: Optional[QdrantVectorStoreManager] = qdrant_manager
        if self.qdrant_manager is None:
            try:
                self.qdrant_manager = QdrantVectorStoreManager(
                    collection_name=qd_col,
                    embedding=shared_embedding,
                    prefer_fallback=prefer_fallback,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                    dimension=dimension,
                    client=qdrant_client,
                    ensure_collection_exists=ensure_collection_exists,
                    validate_embeddings=validate_embeddings,
                )
            except Exception as e:
                self.init_errors["qdrant"] = str(e)
                logger.error(f"Failed to initialize Qdrant backend in DualVectorStoreManager: {e}")

        self.weaviate_manager: Optional[WeaviateVectorStoreManager] = weaviate_manager
        if self.weaviate_manager is None:
            try:
                self.weaviate_manager = WeaviateVectorStoreManager(
                    collection_name=wv_col,
                    embedding=shared_embedding,
                    prefer_fallback=prefer_fallback,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                    dimension=dimension,
                    client=weaviate_client,
                    ensure_collection_exists=ensure_collection_exists,
                    validate_embeddings=validate_embeddings,
                )
            except Exception as e:
                self.init_errors["weaviate"] = str(e)
                logger.error(f"Failed to initialize Weaviate backend in DualVectorStoreManager: {e}")

        if self.qdrant_manager is None and self.weaviate_manager is None:
            raise RuntimeError(
                f"Both Qdrant and Weaviate backends failed to initialize: {self.init_errors}"
            )

    @property
    def active_managers(self) -> List[Tuple[str, BaseVectorStoreManager]]:
        """Ordered list of active `(provider_name, manager)` backends."""
        out: List[Tuple[str, BaseVectorStoreManager]] = []
        if self.qdrant_manager is not None:
            out.append(("qdrant", self.qdrant_manager))
        if self.weaviate_manager is not None:
            out.append(("weaviate", self.weaviate_manager))
        return out

    @property
    def collection_name(self) -> str:
        if self.qdrant_manager is not None:
            return self.qdrant_manager.collection_name
        assert self.weaviate_manager is not None
        return self.weaviate_manager.collection_name

    def get_collection_names(self) -> Dict[str, str]:
        return {name: mgr.collection_name for name, mgr in self.active_managers}

    @property
    def client(self) -> Dict[str, Any]:
        return {name: mgr.client for name, mgr in self.active_managers}

    @property
    def vector_store(self) -> Any:
        if self.qdrant_manager is not None:
            return self.qdrant_manager.vector_store
        assert self.weaviate_manager is not None
        return self.weaviate_manager.vector_store

    @property
    def embeddings(self) -> Optional[Embeddings]:
        return self._active_embedding

    def ensure_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: int = DEFAULT_DIMENSION,
        distance: Optional[Any] = None,
    ) -> str:
        names: List[str] = []
        for name, mgr in self.active_managers:
            try:
                names.append(
                    mgr.ensure_collection(
                        collection_name=collection_name,
                        vector_size=vector_size,
                        distance=distance,
                    )
                )
            except Exception as e:
                logger.error(f"DualVectorStoreManager.ensure_collection failed on {name}: {e}")
        return names[0] if names else ""

    def ensure_indexes(self, collection_name: Optional[str] = None) -> List[str]:
        indexed: List[str] = []
        seen = set()
        for name, mgr in self.active_managers:
            try:
                for field in mgr.ensure_indexes(collection_name=collection_name):
                    if field not in seen:
                        seen.add(field)
                        indexed.append(field)
            except Exception as e:
                logger.error(f"DualVectorStoreManager.ensure_indexes failed on {name}: {e}")
        return indexed

    def get_points_count(self, collection_name: Optional[str] = None) -> int:
        counts = self.get_points_counts(collection_name=collection_name)
        return max(counts.values()) if counts else 0

    def get_points_counts(self, collection_name: Optional[str] = None) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for name, mgr in self.active_managers:
            try:
                counts[name] = mgr.get_points_count(collection_name=collection_name)
            except Exception as e:
                logger.warning(f"Failed to read points count for {name}: {e}")
                counts[name] = 0
        return counts

    def build_filter(
        self,
        metadata_filters: Optional[Dict[str, Any]] = None,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            name: mgr.build_filter(
                metadata_filters=metadata_filters,
                category=category,
                exclude_deprecated=exclude_deprecated,
                entity=entity,
            )
            for name, mgr in self.active_managers
        }

    def _swap_embeddings_temporarily(self, cached: Optional[_BatchCachedEmbeddings]) -> List[Tuple[Any, str, Any]]:
        """Temporarily bind shared cached embeddings onto underlying LangChain vector stores."""
        if cached is None:
            return []
        restorations: List[Tuple[Any, str, Any]] = []
        for _, mgr in self.active_managers:
            vs = getattr(mgr, "_vector_store", None) or mgr.vector_store
            for attr in ("_embeddings", "_embedding", "embeddings"):
                if hasattr(vs, attr):
                    prev = getattr(vs, attr)
                    if prev is not None:
                        try:
                            setattr(vs, attr, cached)
                            restorations.append((vs, attr, prev))
                        except Exception:
                            pass
        return restorations

    def add_documents(
        self,
        documents: Sequence[Document],
        ids: Optional[Sequence[str]] = None,
        batch_size: int = 64,
    ) -> List[str]:
        if not documents:
            return []

        base_emb = self._active_embedding
        if base_emb is None:
            for _, mgr in self.active_managers:
                if mgr.embeddings is not None:
                    base_emb = mgr.embeddings
                    break
        cached_emb = _BatchCachedEmbeddings(base_emb) if base_emb is not None else None
        restorations = self._swap_embeddings_temporarily(cached_emb)

        self.last_write_counts = {}
        primary_ids: List[str] = []
        errors: Dict[str, str] = {}

        try:
            with logfire_span(
                "dual_vector_store.add_documents",
                backends=[name for name, _ in self.active_managers],
                total_points=len(documents),
            ):
                for name, mgr in self.active_managers:
                    try:
                        added = mgr.add_documents(
                            documents=list(documents),
                            ids=list(ids) if ids is not None else None,
                            batch_size=batch_size,
                        )
                        self.last_write_counts[name] = len(added)
                        if not primary_ids and added:
                            primary_ids = list(added)
                    except Exception as e:
                        errors[name] = str(e)
                        self.last_write_counts[name] = 0
                        logger.error(f"DualVectorStoreManager.add_documents failed on {name}: {e}")
        finally:
            for obj, attr, prev in restorations:
                try:
                    setattr(obj, attr, prev)
                except Exception:
                    pass

        if errors and len(errors) == len(self.active_managers):
            raise RuntimeError(f"All vector backends failed during add_documents: {errors}")

        return primary_ids

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        entity: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        for name, mgr in self.active_managers:
            try:
                hits = mgr.similarity_search(
                    query=query,
                    top_k=top_k,
                    category=category,
                    exclude_deprecated=exclude_deprecated,
                    entity=entity,
                    metadata_filters=metadata_filters,
                )
                if hits:
                    return hits
            except Exception as e:
                logger.warning(f"DualVectorStoreManager.similarity_search failed on {name}: {e}")
        return []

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
        for name, mgr in self.active_managers:
            try:
                hits = mgr.bm25_search(
                    query=query,
                    top_k=top_k,
                    field=field,
                    category=category,
                    exclude_deprecated=exclude_deprecated,
                    entity=entity,
                    metadata_filters=metadata_filters,
                    bm25_k=bm25_k,
                    bm25_b=bm25_b,
                )
                if hits:
                    return hits
            except Exception as e:
                logger.warning(f"DualVectorStoreManager.bm25_search failed on {name}: {e}")
        return []

    def wipe_collection(
        self,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        distance: Optional[Any] = None,
    ) -> bool:
        dim = vector_size or self.dimension
        all_ok = True
        for name, mgr in self.active_managers:
            try:
                ok = mgr.wipe_collection(
                    collection_name=collection_name,
                    vector_size=dim,
                    distance=distance,
                )
                all_ok = all_ok and bool(ok)
            except Exception as e:
                all_ok = False
                logger.error(f"DualVectorStoreManager.wipe_collection failed on {name}: {e}")
        return all_ok

    def close(self) -> None:
        for _, mgr in self.active_managers:
            try:
                mgr.close()
            except Exception:
                pass
