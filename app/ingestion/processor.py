"""CLI Entrypoint & Glue Processor for RAG Ingestion and Database Wiping.

Glue layer connecting:
- Document loading (`app.ingestion.loader.load`) & 3-layer chunking (`app.ingestion.chunking.chunker`)
- Active vector database manager (`app.ingestion.vector_stores`: Qdrant, Weaviate, or both per `.env` `VECTOR_DB_PROVIDER`)
- Relational SQL store (`app.ingestion.sql_store`: MySQL with SQLite fallback)
- Query-time retrieval & SQL hydration (`app.ingestion.retrieval`)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from app.config import settings
from app.ingestion.chunking.chunker import (
    DEFAULT_MAX_TOKENS,
    GeminiTokenEstimator,
    ProcessedChunk,
    _image_to_base64_uri,
    _merge_summaries_into_page_content,
    chunk_document,
    extract_source_folder,
)
from app.ingestion.loader.load import MultimodalDocument, load_file, scan_directory
from app.ingestion.metadata_optimizer import (
    ChunkMetadataTags,
    build_structured_metadata_text,
    enrich_multimodal_element_summary,
    extract_document_level_tags,
)
from app.ingestion.retrieval import (
    build_augmented_llm_context,
    retrieve_similar_chunks,
    search_structured_metadata_bm25,
)
from app.ingestion.sql_store import (
    Base,
    ChunkMetadataRecord,
    DocumentMetadataRecord,
    ExtractedFormulaRecord,
    ExtractedImageRecord,
    ExtractedTableRecord,
    MySQLMetadataManager,
    _compute_document_id,
    _utc_now,
)
from app.ingestion.vector_stores import (
    BM25Hit,
    BaseVectorStoreManager,
    DEFAULT_QDRANT_PAYLOAD_INDEXES,
    DEFAULT_WEAVIATE_PROPERTIES,
    DEFAULT_WEAVIATE_PROPERTY_NAMES,
    DualVectorStoreManager,
    QdrantVectorStoreManager,
    TopLevelQdrantVectorStore,
    TopLevelWeaviateVectorStore,
    WeaviateVectorStoreManager,
    build_canonical_vector_payload,
    build_qdrant_filter,
    build_weaviate_filter,
    create_qdrant_vector_store,
    create_vector_store,
    create_vector_store_manager,
    create_weaviate_vector_store,
    ensure_qdrant_collection,
    ensure_qdrant_payload_indexes,
    ensure_weaviate_collection,
    get_active_vector_db_provider,
    logfire,
    logfire_span,
    normalize_weaviate_collection_name,
    to_valid_uuid,
    wipe_qdrant_collection,
    wipe_weaviate_collection,
)
from app.services.retreival.embeddings import (
    DEFAULT_DIMENSION,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    GeminiMultimodalEmbeddings,
)

if not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

INGESTION_SERVICE_NAME = getattr(
    settings, "LOGFIRE_INGESTION_SERVICE_NAME", "rag-ingestion-service"
)


# ==============================================================================
# SUMMARY MODELS
# ==============================================================================


class FileIngestionSummary(BaseModel):
    """Ingestion metrics for a single file."""

    file_path: str
    file_name: str
    document_id: str
    chunks_count: int
    tables_count: int
    images_count: int
    formulas_count: int
    vectors_count: int
    model_used: str
    db_engine: str
    vector_db: Optional[str] = Field(default=None)
    time_taken_seconds: float
    total_tokens: int = 0
    avg_tokens_per_chunk: float = 0.0
    total_embedded_tokens: int = 0
    throughput_chunks_per_sec: float = 0.0
    throughput_tokens_per_sec: float = 0.0


class DirectoryIngestionSummary(BaseModel):
    """Aggregated ingestion metrics for a directory."""

    directory: str
    total_files_scanned: int
    successful_files: int
    failed_files: int
    total_chunks: int
    total_tables: int
    total_images: int
    total_formulas: int
    total_vectors: int
    model_used: str
    vector_db: Optional[str] = Field(default=None)
    duration_seconds: float
    total_tokens: int = 0
    avg_tokens_per_chunk: float = 0.0
    avg_tokens_per_file: float = 0.0
    total_embedded_tokens: int = 0
    throughput_chunks_per_sec: float = 0.0
    throughput_tokens_per_sec: float = 0.0
    file_summaries: List[FileIngestionSummary] = Field(default_factory=list)
    errors: Dict[str, str] = Field(default_factory=dict)


# ==============================================================================
# STORAGE WIPE GLUE (ACTIVE VECTOR DB + SQL)
# ==============================================================================


def _vector_wipe_details(
    manager: BaseVectorStoreManager,
    collection_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize wiped collection names and remaining counts for Qdrant, Weaviate, or both."""
    provider = manager.provider_name
    target_col = manager.collection_name
    remaining = manager.get_points_count(collection_name=collection_name)

    details: Dict[str, Any] = {
        "vector_db_provider": provider,
        "collection_wiped": target_col,
        "points_remaining": remaining,
    }
    if isinstance(manager, DualVectorStoreManager):
        col_names = manager.get_collection_names()
        counts = manager.get_points_counts(collection_name=collection_name)
        if "qdrant" in col_names:
            details["qdrant_collection_wiped"] = col_names["qdrant"]
            details["qdrant_points_remaining"] = counts.get("qdrant", 0)
        if "weaviate" in col_names:
            details["weaviate_collection_wiped"] = col_names["weaviate"]
            details["weaviate_objects_remaining"] = counts.get("weaviate", 0)
    elif provider == "qdrant":
        details["qdrant_collection_wiped"] = target_col
        details["qdrant_points_remaining"] = remaining
    else:
        details["weaviate_collection_wiped"] = target_col
        details["weaviate_objects_remaining"] = remaining
    return details


def wipe_all_storage(
    collection_name: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Wipe all data in the active vector DB (`qdrant`, `weaviate`, or `both`) and SQL store."""
    db_mgr = mysql_manager or MySQLMetadataManager()
    owns_manager = vector_store_manager is None and vector_store is None
    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )
    try:
        with logfire_span(
            "storage.wipe_all",
            collection=collection_name or manager.collection_name,
            vector_db=manager.provider_name,
        ):
            mysql_stats = db_mgr.wipe_all_data()
            manager.wipe_collection(collection_name=collection_name)
            result = {
                "status": "success",
                **_vector_wipe_details(manager, collection_name=collection_name),
                "mysql_deleted": mysql_stats,
            }
            logger.info(
                f"Wipe complete ({result['vector_db_provider']} / {result['collection_wiped']}): {mysql_stats}"
            )
            return result
    finally:
        if owns_manager:
            manager.close()


# ==============================================================================
# INGESTION PROCESSOR WORKFLOW (LANGCHAIN LCEL: LOAD -> CHUNK -> PREPARE -> STORE)
# ==============================================================================


class LangChainIngestionWorkflow:
    """LCEL ingestion glue: load -> chunk -> prepare 3-layer Documents -> store (SQL + active Vector DB)."""

    _MULTIMODAL_LABELS = {
        "table_summary": "table",
        "image_summary": "picture",
        "formula_summary": "formula",
    }

    def __init__(
        self,
        mysql_manager: Optional[MySQLMetadataManager] = None,
        vector_store: Optional[Any] = None,
        vector_store_manager: Optional[BaseVectorStoreManager] = None,
        vector_db_provider: Optional[str] = None,
        prefer_fallback: bool = False,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        dimension: int = DEFAULT_DIMENSION,
        collection_name: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        enable_metadata_prepending: bool = getattr(settings, "ENABLE_METADATA_PREPENDING", True),
        enable_llm_tagging: bool = getattr(settings, "ENABLE_LLM_CHUNK_TAGGING", True),
        tagging_model: Optional[str] = None,
        tagging_fallback_model: Optional[str] = None,
    ):
        self.mysql_manager = mysql_manager or MySQLMetadataManager()
        self.prefer_fallback = prefer_fallback or getattr(settings, "USE_FALLOUT_MODEL", False)
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.dimension = dimension
        self.max_tokens = max_tokens
        self.enable_metadata_prepending = enable_metadata_prepending
        self.enable_llm_tagging = enable_llm_tagging
        self.tagging_model = tagging_model or getattr(
            settings, "METADATA_EXTRACTION_MODEL", "gemini-3.1-flash-lite"
        )
        self.tagging_fallback_model = tagging_fallback_model or getattr(
            settings, "METADATA_EXTRACTION_FALLBACK_MODEL", "gemini-2.5-flash-lite"
        )

        self.embeddings_adapter = GeminiMultimodalEmbeddings(
            model=self.primary_model,
            fallback_model=self.fallback_model,
            dimension=self.dimension,
            prefer_fallback=self.prefer_fallback,
        )
        effective_embedding = (
            getattr(vector_store, "embeddings", None)
            or (vector_store_manager.embeddings if vector_store_manager is not None else None)
            or self.embeddings_adapter
        )
        self._owns_manager = vector_store_manager is None and vector_store is None
        self.vector_store_manager = create_vector_store_manager(
            provider=vector_db_provider,
            vector_store_manager=vector_store_manager,
            vector_store=vector_store,
            collection_name=collection_name,
            embedding=effective_embedding,
            prefer_fallback=self.prefer_fallback,
            primary_model=self.primary_model,
            fallback_model=self.fallback_model,
            dimension=self.dimension,
            ensure_collection_exists=True,
        )
        self.vector_db_provider = self.vector_store_manager.provider_name
        self.vector_store = self.vector_store_manager.vector_store
        self.collection_name = self.vector_store_manager.collection_name
        self.chain = (
            RunnableLambda(self._load_step)
            | RunnableLambda(self._chunk_step)
            | RunnableLambda(self._prepare_documents_step)
            | RunnableLambda(self._store_step)
        )

    def _load_step(self, file_path_input: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
        raw = file_path_input.get("file_path") if isinstance(file_path_input, dict) else file_path_input
        if not raw:
            raise ValueError("Input must provide a non-empty file_path.")
        resolved = Path(raw).resolve()
        return {"file_path": str(resolved), "document": load_file(resolved), "start_time": time.time()}

    def _chunk_step(self, state: Dict[str, Any]) -> Dict[str, Any]:
        doc: MultimodalDocument = state["document"]
        chunks = chunk_document(
            document=doc,
            max_tokens=self.max_tokens,
            merge_peers=True,
            enable_metadata_optimization=self.enable_metadata_prepending or self.enable_llm_tagging,
            enable_llm_tagging=self.enable_llm_tagging,
            enable_prepending=self.enable_metadata_prepending,
            tagging_model=self.tagging_model,
            tagging_fallback_model=self.tagging_fallback_model,
        )
        sample_text = "\n\n".join(c.text for c in chunks[:2] if c.text)[:1500] or (
            (doc.markdown_content or doc.plain_text or "")[:1500]
        )
        doc_tags = extract_document_level_tags(
            document_title=doc.file_name,
            document_metadata=doc.metadata,
            sample_text=sample_text,
            enable_llm=False,
        )
        total_tokens = sum(c.metadata.num_tokens or 0 for c in chunks)
        state["chunks"] = chunks
        state["document_tags"] = doc_tags
        state["total_tokens"] = total_tokens
        state["avg_tokens_per_chunk"] = round(total_tokens / len(chunks), 2) if chunks else 0.0
        return state

    def _prepare_documents_step(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Build canonical 46-field flat Documents & deterministic UUID5 IDs for chunks and artifacts."""
        doc: MultimodalDocument = state["document"]
        chunks: List[ProcessedChunk] = state["chunks"]
        doc_tags: Optional[ChunkMetadataTags] = state.get("document_tags")
        source_ref = doc.file_path or doc.file_name
        doc_id = _compute_document_id(source_ref)
        source_folder = extract_source_folder(source_ref)
        active_model = self.fallback_model if self.prefer_fallback else self.primary_model
        timestamp = _utc_now().isoformat()

        documents: List[Document] = []
        point_ids: List[str] = []

        def _append(entry_id: str, text_to_embed: str, payload: Dict[str, Any]) -> None:
            meta = build_canonical_vector_payload(
                {**payload, "model_used": active_model, "timestamp": timestamp},
                content_text=None,
                content_key="",
                drop_none=True,
                strict_schema=True,
            )
            documents.append(Document(page_content=text_to_embed, metadata=meta))
            point_ids.append(to_valid_uuid(entry_id))

        # 1. Text chunks
        page_to_chunks: Dict[int, List[str]] = {}
        page_to_section: Dict[int, str] = {}
        for chunk in chunks:
            if source_folder and not chunk.metadata.source_folder:
                chunk.metadata.source_folder = source_folder
                chunk.metadata.structured_metadata_text = None
                chunk.metadata.structured_metadata_text = chunk.metadata.to_structured_metadata_text()
            _append(
                chunk.chunk_id,
                chunk.embedding_text,
                chunk.to_vector_payload(
                    document_id=doc_id,
                    include_embedding_text=False,
                    drop_none=True,
                    strict_schema=True,
                ),
            )
            section = chunk.metadata.section_path or (
                " > ".join(chunk.metadata.headings) if chunk.metadata.headings else None
            )
            for pg in chunk.metadata.page_numbers or []:
                page_to_chunks.setdefault(int(pg), []).append(chunk.chunk_id)
                if section and int(pg) not in page_to_section:
                    page_to_section[int(pg)] = section

        def _append_multimodal(
            entry_id: str,
            content_type: str,
            raw_summary: str,
            page_no: Optional[int],
            caption: Optional[str],
            extra: Dict[str, Any],
        ) -> None:
            embedded_text, elem_tags, header = enrich_multimodal_element_summary(
                raw_summary=raw_summary,
                document_title=doc.file_name,
                page_no=page_no,
                caption=caption,
                document_tags=doc_tags,
                enable_llm=self.enable_llm_tagging,
                enable_prepending=self.enable_metadata_prepending,
                model=self.tagging_model,
                fallback_model=self.tagging_fallback_model,
            )
            norm = elem_tags.normalize()
            headings = [caption] if caption and str(caption).strip() else None
            related_cids = (
                list(dict.fromkeys(page_to_chunks.get(int(page_no), [])))[:12]
                if page_no is not None
                else []
            )
            section_path = (
                page_to_section.get(int(page_no)) if page_no is not None else None
            ) or (caption if caption and str(caption).strip() else None)
            label = self._MULTIMODAL_LABELS.get(content_type)
            payload = {
                "content_type": content_type,
                "document_id": doc_id,
                "source_file": source_ref,
                "source_folder": source_folder,
                "page_numbers": [page_no] if page_no else [],
                "summary": norm.summary or raw_summary,
                "prepended_metadata_header": header,
                "structured_metadata_text": build_structured_metadata_text(
                    norm, headings=headings, source_folder=source_folder
                ),
                **norm.to_layer2_dict(),
                "entities": list(norm.entities),
                "evidence_source": norm.evidence_source,
                "section_path": section_path,
                "related_chunk_ids": related_cids,
                "docling_labels": [label] if label else [],
                **extra,
            }
            embedded_text = _merge_summaries_into_page_content(
                embedded_text,
                image_summary=extra.get("image_summary"),
                table_summary=extra.get("table_summary"),
            )
            _append(entry_id, embedded_text, payload)

        # 2. Tables, images, formulas
        for tbl in doc.tables:
            table_id = f"{doc_id}#table_{tbl.index:03d}"
            table_summary = tbl.generate_summary()
            _append_multimodal(
                table_id,
                "table_summary",
                table_summary,
                tbl.page_no,
                tbl.caption,
                {
                    "table_id": table_id,
                    "table_summary": table_summary,
                    "raw_text": tbl.markdown or table_summary,
                    "caption": tbl.caption,
                    "num_rows": tbl.num_rows,
                    "num_cols": tbl.num_cols,
                },
            )

        for img in doc.images:
            image_id = f"{doc_id}#image_{img.index:03d}"
            image_summary = img.generate_summary(use_vision=True)
            img_b64 = getattr(img, "base64_uri", None) or _image_to_base64_uri(
                getattr(img, "image", None) or getattr(img, "saved_path", None)
            )
            _append_multimodal(
                image_id,
                "image_summary",
                image_summary,
                img.page_no,
                img.caption,
                {
                    "image_id": image_id,
                    "image_summary": image_summary,
                    "raw_text": getattr(img, "description", None) or image_summary,
                    "description": getattr(img, "description", None),
                    "caption": img.caption,
                    "label": img.label,
                    "saved_path": img.saved_path,
                    "base64_uri": img_b64,
                },
            )

        for f in doc.formulas:
            formula_id = f"{doc_id}#formula_{f.index:03d}"
            formula_summary = f.generate_summary()
            _append_multimodal(
                formula_id,
                "formula_summary",
                formula_summary,
                f.page_no,
                f.context,
                {
                    "formula_id": formula_id,
                    "raw_text": f.latex or formula_summary,
                    "latex": f.latex,
                    "context": f.context,
                },
            )

        estimator = GeminiTokenEstimator(max_tokens=self.max_tokens)
        state["documents_to_index"] = documents
        state["point_ids"] = point_ids
        state["model_used"] = active_model
        state["total_embedded_tokens"] = sum(estimator.count_tokens(d.page_content) for d in documents)
        return state

    def _store_step(self, state: Dict[str, Any]) -> FileIngestionSummary:
        """Persist intact records & chunks to SQL and upsert Documents to the active vector DB."""
        doc: MultimodalDocument = state["document"]
        chunks: List[ProcessedChunk] = state["chunks"]
        documents: List[Document] = state.get("documents_to_index", [])
        point_ids: List[str] = state.get("point_ids", [])
        model_used: str = state["model_used"]
        total_tokens: int = state.get("total_tokens", 0)
        avg_tokens: float = state.get(
            "avg_tokens_per_chunk", round(total_tokens / len(chunks), 2) if chunks else 0.0
        )

        sql_res = self.mysql_manager.store_document_nontextual_data(doc)
        if chunks:
            self.mysql_manager.store_document_chunks(sql_res["document_id"], chunks)

        vectors_count = 0
        if documents:
            if len(documents) != len(point_ids):
                raise ValueError(
                    f"Documents count ({len(documents)}) != point_ids count ({len(point_ids)})"
                )
            with logfire_span(
                f"{self.vector_db_provider}.add_documents",
                collection=self.collection_name,
                total_points=len(documents),
                model=model_used,
                vector_db=self.vector_db_provider,
            ):
                if self.vector_store is self.vector_store_manager.vector_store:
                    added = self.vector_store_manager.add_documents(
                        documents=documents, ids=point_ids, batch_size=64
                    )
                else:
                    added = self.vector_store.add_documents(
                        documents=documents, ids=point_ids, batch_size=64
                    )
                vectors_count = len(added)

        elapsed = time.time() - state["start_time"]
        return FileIngestionSummary(
            file_path=state["file_path"],
            file_name=doc.file_name,
            document_id=sql_res["document_id"],
            chunks_count=len(chunks),
            tables_count=len(doc.tables),
            images_count=len(doc.images),
            formulas_count=len(doc.formulas),
            vectors_count=vectors_count,
            model_used=model_used,
            db_engine=sql_res["db_engine"],
            vector_db=self.vector_db_provider,
            time_taken_seconds=round(elapsed, 2),
            total_tokens=total_tokens,
            avg_tokens_per_chunk=avg_tokens,
            total_embedded_tokens=state.get("total_embedded_tokens", 0),
            throughput_chunks_per_sec=round(len(chunks) / elapsed, 2) if elapsed > 0 else 0.0,
            throughput_tokens_per_sec=round(total_tokens / elapsed, 2) if elapsed > 0 else 0.0,
        )

    def invoke(self, file_path: Union[str, Path]) -> FileIngestionSummary:
        with logfire_span("workflow.invoke", file_path=str(file_path)) as span:
            summary = self.chain.invoke(str(file_path))
            span.set_attributes({
                "ingestion.chunks_count": summary.chunks_count,
                "ingestion.total_tokens": summary.total_tokens,
                "ingestion.vectors_count": summary.vectors_count,
                "ingestion.vector_db": self.vector_db_provider,
                "ingestion.model_used": summary.model_used,
                "ingestion.time_taken_seconds": summary.time_taken_seconds,
            })
            logger.info(
                f"Ingested '{summary.file_name}': {summary.chunks_count} chunks, "
                f"{summary.vectors_count} vectors ({self.vector_db_provider}), "
                f"{summary.tables_count}T/{summary.images_count}I/{summary.formulas_count}F "
                f"in {summary.time_taken_seconds}s."
            )
            return summary

    def batch(self, file_paths: Sequence[Union[str, Path]]) -> List[FileIngestionSummary]:
        with logfire_span("workflow.batch", total_files=len(file_paths)):
            return self.chain.batch([str(p) for p in file_paths])

    def close(self) -> None:
        if self._owns_manager:
            self.vector_store_manager.close()


# ==============================================================================
# TOP-LEVEL INGESTION ENTRY FUNCTIONS
# ==============================================================================


def ingest_file(
    file_path: Union[str, Path],
    prefer_fallback: bool = False,
    collection_name: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
    enable_metadata_prepending: bool = getattr(settings, "ENABLE_METADATA_PREPENDING", True),
    enable_llm_tagging: bool = getattr(settings, "ENABLE_LLM_CHUNK_TAGGING", True),
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
) -> FileIngestionSummary:
    """Ingest a single file into the active vector DB and SQL metadata store."""
    workflow = LangChainIngestionWorkflow(
        mysql_manager=mysql_manager,
        vector_store=vector_store,
        vector_store_manager=vector_store_manager,
        vector_db_provider=vector_db_provider,
        prefer_fallback=prefer_fallback,
        collection_name=collection_name,
        enable_metadata_prepending=enable_metadata_prepending,
        enable_llm_tagging=enable_llm_tagging,
        tagging_model=tagging_model,
        tagging_fallback_model=tagging_fallback_model,
    )
    try:
        return workflow.invoke(file_path)
    finally:
        workflow.close()


def _resolve_target_directory(directory_path: Union[str, Path], sub_dir: Optional[str]) -> Path:
    base_dir = Path(directory_path).resolve()
    if not sub_dir:
        return base_dir
    candidate = (base_dir / sub_dir).resolve()
    if candidate.exists():
        return candidate
    alt = Path(sub_dir).resolve()
    return alt if alt.exists() else candidate


def ingest_directory(
    directory_path: Union[str, Path] = "DATA",
    sub_dir: Optional[str] = None,
    max_files: Optional[int] = None,
    wipe: bool = False,
    recursive: bool = True,
    prefer_fallback: bool = False,
    collection_name: Optional[str] = None,
    ignore_errors: bool = True,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
    enable_metadata_prepending: bool = getattr(settings, "ENABLE_METADATA_PREPENDING", True),
    enable_llm_tagging: bool = getattr(settings, "ENABLE_LLM_CHUNK_TAGGING", True),
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
) -> DirectoryIngestionSummary:
    """Scan a directory (or sub-directory) and ingest supported files into the active vector DB & SQL."""
    target_dir = _resolve_target_directory(directory_path, sub_dir)
    start_time = time.time()
    active_model = DEFAULT_FALLBACK_MODEL if prefer_fallback else DEFAULT_PRIMARY_MODEL

    db_mgr = mysql_manager or MySQLMetadataManager()
    owns_manager = vector_store_manager is None and vector_store is None
    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        prefer_fallback=prefer_fallback,
        ensure_collection_exists=not wipe,
    )
    try:
        if wipe:
            wipe_all_storage(
                collection_name=collection_name,
                mysql_manager=db_mgr,
                vector_store_manager=manager,
            )

        with logfire_span(
            "ingest_directory",
            directory=str(target_dir),
            sub_dir=str(sub_dir) if sub_dir else None,
            max_files=max_files,
            wipe=wipe,
            vector_db=manager.provider_name,
            service_name=INGESTION_SERVICE_NAME,
        ) as span:
            files = scan_directory(target_dir, recursive=recursive) if target_dir.exists() else []
            if max_files is not None:
                files = [] if max_files <= 0 else files[:max_files]

            if not files:
                logger.warning(f"No supported files found in '{target_dir}'.")
                return DirectoryIngestionSummary(
                    directory=str(target_dir),
                    total_files_scanned=0,
                    successful_files=0,
                    failed_files=0,
                    total_chunks=0,
                    total_tables=0,
                    total_images=0,
                    total_formulas=0,
                    total_vectors=0,
                    model_used=active_model,
                    vector_db=manager.provider_name,
                    duration_seconds=0.0,
                )

            workflow = LangChainIngestionWorkflow(
                mysql_manager=db_mgr,
                vector_store_manager=manager,
                prefer_fallback=prefer_fallback,
                collection_name=collection_name,
                enable_metadata_prepending=enable_metadata_prepending,
                enable_llm_tagging=enable_llm_tagging,
                tagging_model=tagging_model,
                tagging_fallback_model=tagging_fallback_model,
            )

            summaries: List[FileIngestionSummary] = []
            errors: Dict[str, str] = {}
            for idx, file_p in enumerate(files, 1):
                logger.info(f"[{idx}/{len(files)}] Processing '{file_p.name}'...")
                try:
                    summaries.append(workflow.invoke(file_p))
                except Exception as exc:
                    logger.error(f"Failed to ingest '{file_p}': {exc}")
                    errors[str(file_p)] = str(exc)
                    if not ignore_errors:
                        raise

            duration = round(time.time() - start_time, 2)
            total_chunks = sum(s.chunks_count for s in summaries)
            total_tokens = sum(s.total_tokens for s in summaries)
            summary = DirectoryIngestionSummary(
                directory=str(target_dir),
                total_files_scanned=len(files),
                successful_files=len(summaries),
                failed_files=len(errors),
                total_chunks=total_chunks,
                total_tables=sum(s.tables_count for s in summaries),
                total_images=sum(s.images_count for s in summaries),
                total_formulas=sum(s.formulas_count for s in summaries),
                total_vectors=sum(s.vectors_count for s in summaries),
                model_used=active_model,
                vector_db=manager.provider_name,
                duration_seconds=duration,
                total_tokens=total_tokens,
                avg_tokens_per_chunk=round(total_tokens / total_chunks, 2) if total_chunks else 0.0,
                avg_tokens_per_file=round(total_tokens / len(summaries), 2) if summaries else 0.0,
                total_embedded_tokens=sum(s.total_embedded_tokens for s in summaries),
                throughput_chunks_per_sec=round(total_chunks / duration, 2) if duration > 0 else 0.0,
                throughput_tokens_per_sec=round(total_tokens / duration, 2) if duration > 0 else 0.0,
                file_summaries=summaries,
                errors=errors,
            )
            span.set_attributes({
                "ingestion.successful_files": summary.successful_files,
                "ingestion.failed_files": summary.failed_files,
                "ingestion.total_chunks": summary.total_chunks,
                "ingestion.total_vectors": summary.total_vectors,
                "ingestion.vector_db": manager.provider_name,
                "ingestion.duration_seconds": duration,
            })
            return summary
    finally:
        if owns_manager:
            manager.close()


# ==============================================================================
# COMMAND-LINE ENTRYPOINT (INGESTION & WIPE)
# ==============================================================================


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ingestion, wiping, index maintenance, and optional test queries."""
    parser = argparse.ArgumentParser(
        description="RAG Ingestion & Database Wipe CLI (Qdrant / Weaviate / Both + MySQL/SQLite)"
    )

    # Database targets
    parser.add_argument(
        "--vector-db", "--provider",
        type=str,
        default=None,
        choices=["qdrant", "weaviate", "weviate", "both"],
        help="Vector DB override ('qdrant', 'weaviate', or 'both'). Defaults to .env VECTOR_DB_PROVIDER.",
    )
    parser.add_argument(
        "--collection", "-c",
        type=str,
        default=None,
        help="Vector collection override (defaults to QDRANT_COLLECTION / WEAVIATE_COLLECTION in .env).",
    )
    parser.add_argument(
        "--database", "--db",
        type=str,
        default=None,
        help="MySQL database name override (defaults to MYSQL_DATABASE in .env).",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Explicit SQLAlchemy database URL override (e.g. sqlite:///custom.db).",
    )

    # Ingestion source & options
    parser.add_argument(
        "--data-dir", "-d",
        type=str,
        default=getattr(settings, "DATA_DIR", "DATA"),
        help="Directory to scan for ingestion (default: DATA).",
    )
    parser.add_argument(
        "--sub-dir", "--subdir", "-s",
        type=str,
        default=None,
        help="Subdirectory inside --data-dir to ingest (e.g. 'true_data').",
    )
    parser.add_argument("--file", "-f", type=str, default=None, help="Ingest a single file.")
    parser.add_argument("--max-files", "-m", type=int, default=None, help="Maximum files to ingest.")
    parser.add_argument("--non-recursive", action="store_true", help="Do not recurse into subfolders.")
    parser.add_argument("--fallout", action="store_true", help="Use fallback embedding model.")
    parser.add_argument("--no-tagging", action="store_true", help="Disable LLM chunk tagging.")
    parser.add_argument("--no-prepending", action="store_true", help="Disable semantic header prepending.")

    # Wipe & index maintenance
    parser.add_argument(
        "--wipe", "-w",
        action="store_true",
        help="Wipe active vector DB and SQL tables (wipes only if no source target is given; otherwise wipes before ingesting).",
    )
    parser.add_argument(
        "--wipe-only",
        action="store_true",
        help="Wipe active vector DB and SQL tables without ingesting.",
    )
    parser.add_argument(
        "--wipe-vector-only", "--wipe-qdrant-only", "--wipe-weaviate-only",
        dest="wipe_qdrant_only",
        action="store_true",
        help="Wipe ONLY the active vector DB collection(s) without touching SQL.",
    )
    parser.add_argument(
        "--wipe-mysql-only", "--wipe-sql-only",
        dest="wipe_mysql_only",
        action="store_true",
        help="Wipe ONLY the SQL tables without touching the vector DB.",
    )
    parser.add_argument(
        "--recreate-indexes",
        action="store_true",
        help="Verify/recreate vector DB indexes or properties without wiping vectors.",
    )

    # Optional test retrieval
    parser.add_argument("--query", "-q", type=str, default=None, help="Run a retrieval query.")
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=getattr(settings, "RETRIEVAL_TOP_K", 5),
        help="Top-K results for --query.",
    )
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--neurotype", action="append", default=None)
    parser.add_argument("--age-band", type=str, default=None)
    parser.add_argument("--cognitive-domain", action="append", default=None)
    parser.add_argument("--support-focus", type=str, default=None)
    parser.add_argument("--audience", type=str, default=None)
    parser.add_argument("--doc-type", type=str, default=None)
    parser.add_argument("--entity", type=str, default=None)
    parser.add_argument("--source-folder", type=str, default=None)
    parser.add_argument("--exclude-deprecated", action="store_true")
    return parser


def _parse_cli_metadata_filters(args: argparse.Namespace) -> Dict[str, Any]:
    def _expand(raw: Optional[Sequence[str]]) -> Optional[Any]:
        if not raw:
            return None
        items = [p.strip() for v in raw for p in v.split(",") if p.strip()]
        return None if not items else (items[0] if len(items) == 1 else items)

    filters: Dict[str, Any] = {}
    for key, val in (
        ("neurotypes", _expand(args.neurotype)),
        ("age_band", args.age_band),
        ("cognitive_domains", _expand(args.cognitive_domain)),
        ("support_focus", args.support_focus),
        ("audience", args.audience),
        ("doc_type", args.doc_type),
        ("source_folder", getattr(args, "source_folder", None)),
    ):
        if val:
            filters[key] = val
    return filters


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint for ingestion, database wiping, index verification, and retrieval testing."""
    arg_list = list(argv) if argv is not None else sys.argv[1:]
    args = build_cli_parser().parse_args(arg_list)

    explicit_ingest_target = (
        any(a in ("--data-dir", "-d") or a.startswith("--data-dir=") for a in arg_list)
        or bool(args.file)
        or bool(args.sub_dir)
        or args.max_files is not None
    )
    wipe_only = args.wipe_only or (args.wipe and not explicit_ingest_target)
    maintenance_only = (
        wipe_only or args.wipe_qdrant_only or args.wipe_mysql_only or args.recreate_indexes
    )
    should_ingest = (not args.wipe_only) and (
        explicit_ingest_target or (not maintenance_only and not args.query)
    )

    needs_sql = should_ingest or bool(args.query) or wipe_only or args.wipe_mysql_only or args.wipe
    needs_vector = (
        should_ingest
        or bool(args.query)
        or wipe_only
        or args.wipe_qdrant_only
        or args.recreate_indexes
        or args.wipe
    )
    needs_embeddings = should_ingest or bool(args.query)

    db_mgr: Optional[MySQLMetadataManager] = (
        MySQLMetadataManager(database_url=args.db_url, database_name=args.database)
        if needs_sql
        else None
    )
    manager: Optional[BaseVectorStoreManager] = (
        create_vector_store_manager(
            provider=args.vector_db,
            collection_name=args.collection,
            prefer_fallback=args.fallout,
            ensure_collection_exists=False,
            validate_embeddings=needs_embeddings,
        )
        if needs_vector
        else None
    )

    try:
        # 1. Index verification / recreation
        if args.recreate_indexes and manager is not None:
            indexed = manager.ensure_indexes(collection_name=args.collection)
            print(f"\n--- {manager.provider_name.upper()} INDEXES VERIFIED ---")
            print(json.dumps({
                "vector_db": manager.provider_name,
                "collection": manager.collection_name,
                "indexes_count": len(indexed),
                "indexes": indexed,
            }, indent=2))

        # 2. Vector-only wipe
        if args.wipe_qdrant_only and manager is not None:
            manager.wipe_collection(collection_name=args.collection)
            print(f"\n--- {manager.provider_name.upper()} VECTOR WIPE SUMMARY ---")
            print(json.dumps({
                "status": "success",
                **_vector_wipe_details(manager, collection_name=args.collection),
            }, indent=2))

        # 3. SQL-only wipe
        if args.wipe_mysql_only and db_mgr is not None:
            mysql_stats = db_mgr.wipe_all_data()
            print("\n--- SQL WIPE SUMMARY ---")
            print(json.dumps({"status": "success", "mysql_deleted": mysql_stats}, indent=2))

        # 4. Full wipe (Vector + SQL) without ingestion
        if wipe_only and manager is not None and db_mgr is not None:
            wipe_res = wipe_all_storage(
                collection_name=args.collection,
                mysql_manager=db_mgr,
                vector_store_manager=manager,
            )
            print("\n--- STORAGE WIPE SUMMARY ---")
            print(json.dumps(wipe_res, indent=2))

        # 5. Ingestion (single file or directory)
        if should_ingest and manager is not None and db_mgr is not None:
            if args.file:
                if args.wipe:
                    wipe_all_storage(
                        collection_name=args.collection,
                        mysql_manager=db_mgr,
                        vector_store_manager=manager,
                    )
                res = ingest_file(
                    file_path=args.file,
                    prefer_fallback=args.fallout,
                    collection_name=args.collection,
                    mysql_manager=db_mgr,
                    vector_store_manager=manager,
                    enable_metadata_prepending=not args.no_prepending,
                    enable_llm_tagging=not args.no_tagging,
                )
                print("\n--- FILE INGESTION SUMMARY ---")
                print(json.dumps(res.model_dump(), indent=2))
            else:
                summary = ingest_directory(
                    directory_path=args.data_dir,
                    sub_dir=args.sub_dir,
                    max_files=args.max_files,
                    wipe=args.wipe,
                    recursive=not args.non_recursive,
                    prefer_fallback=args.fallout,
                    collection_name=args.collection,
                    mysql_manager=db_mgr,
                    vector_store_manager=manager,
                    enable_metadata_prepending=not args.no_prepending,
                    enable_llm_tagging=not args.no_tagging,
                )
                print("\n--- DIRECTORY INGESTION SUMMARY ---")
                print(json.dumps(summary.model_dump(), indent=2))

        # 6. Optional retrieval check
        if args.query and manager is not None and db_mgr is not None:
            cli_filters = _parse_cli_metadata_filters(args)
            augmented = build_augmented_llm_context(
                query=args.query,
                top_k=args.top_k,
                prefer_fallback=args.fallout,
                collection_name=args.collection,
                vector_store_manager=manager,
                mysql_manager=db_mgr,
                category=args.category,
                exclude_deprecated=args.exclude_deprecated,
                entity=args.entity,
                metadata_filters=cli_filters or None,
            )
            print(f"\n--- RETRIEVAL ({manager.provider_name.upper()}) FOR: '{args.query}' ---")
            print(augmented["llm_context_string"])
    finally:
        if manager is not None:
            manager.close()


if __name__ == "__main__":
    main()
