"""Production End-to-End Ingestion Processor for Enterprise Agentic RAG.

Architecture & Scope:
- Summary-Indexed Multi-Vector Architecture:
  * Embedded summaries of structured tables, images, and LaTeX-formatted formulas are
    stored in the configured vector database (`Qdrant` or `Weaviate`, selected via
    `VECTOR_DB_PROVIDER` in `.env`) while keeping 3-layer metadata fields at the payload
    top level for hard filtering and BM25 lexical search.
  * Complete, intact, uncorrupted raw tables (full Markdown, raw JSON data rows, and HTML),
    images, and LaTeX formulas are persisted in MySQL (with SQLite resilience fallback),
    indexed by deterministic identifiers (`table_id`, `image_id`, `formula_id`, `chunk_id`).
- Query-Time Multi-Vector Retrieval & Lexical BM25 Fallback:
  * Dense semantic retrieval runs through `BaseVectorStoreManager.similarity_search`
    (`QdrantVectorStoreManager` or `WeaviateVectorStoreManager`) using
    `GeminiMultimodalEmbeddings` (with automatic Jina AI fallout).
  * Lexical metadata search runs via native Qdrant `TextQuery` / `MatchText` Okapi BM25
    or native Weaviate `bm25` query, then hydrates intact records from MySQL.
- Composable LangChain LCEL Workflow:
  * Chained runnables: load -> chunk -> prepare LangChain Documents -> store (MySQL + Vector DB).
- Logfire Distributed Observability:
  * Instrumenting every span with service name 'rag-ingestion-service'.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import uuid

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field

# SQLAlchemy imports for MySQL
import sqlalchemy
from sqlalchemy import BigInteger, Boolean, Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# LangChain LCEL & VectorStore imports
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

# Project internal imports
from app.config import settings
from app.ingestion.chunking.chunker import (
    DEFAULT_MAX_TOKENS,
    GeminiTokenEstimator,
    ProcessedChunk,
    chunk_document,
)
from app.ingestion.loader.load import (
    MultimodalDocument,
    load_file,
    scan_directory,
)
from app.ingestion.metadata_optimizer import (
    ChunkMetadataTags,
    build_structured_metadata_text,
    enrich_multimodal_element_summary,
    extract_document_level_tags,
)
from app.ingestion.vector_stores import (
    BM25Hit,
    BaseVectorStoreManager,
    DEFAULT_QDRANT_PAYLOAD_INDEXES,
    DEFAULT_WEAVIATE_PROPERTIES,
    DEFAULT_WEAVIATE_PROPERTY_NAMES,
    QdrantVectorStoreManager,
    TopLevelQdrantVectorStore,
    TopLevelWeaviateVectorStore,
    WeaviateVectorStoreManager,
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

# ==============================================================================
# LOGFIRE OBSERVABILITY CONFIGURATION (INGESTION SERVICE)
# ==============================================================================

# LangChain tracing suppression when API key is missing
if not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

INGESTION_SERVICE_NAME = getattr(
    settings, "LOGFIRE_INGESTION_SERVICE_NAME", "rag-ingestion-service"
)


def _utc_now() -> datetime.datetime:
    """Return timezone-aware UTC datetime for timestamps and SQLAlchemy defaults."""
    return datetime.datetime.now(datetime.timezone.utc)


def _compute_document_id(path_or_name: Union[str, Path]) -> str:
    """Derive a deterministic UUID5 document identifier from its resolved path."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(Path(path_or_name).resolve())))


def _compute_point_id(entry_id: str) -> str:
    """Derive a deterministic UUID5 vector point/object ID for idempotent upserts."""
    return to_valid_uuid(entry_id)


def _safe_json_load(raw: Optional[str], default: Any) -> Any:
    """Parse JSON safely, returning `default` when empty or malformed."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def _redact_db_url(db_url: str) -> str:
    """Mask database credentials before logging connection URLs."""
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", str(db_url))


_logfire_span = logfire_span


# ==============================================================================
# SQLALCHEMY RELATIONAL MODELS FOR INTACT DATA (MYSQL)
# ==============================================================================

Base = declarative_base()


class DocumentMetadataRecord(Base):
    """SQL table storing root document metadata and ingestion statistics."""

    __tablename__ = settings.TABLE_NAME_DOCUMENTS

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(128), unique=True, index=True, nullable=False)
    file_path = Column(String(1024), nullable=False)
    file_name = Column(String(255), nullable=False, index=True)
    file_extension = Column(String(32), nullable=False)
    file_size_bytes = Column(BigInteger, nullable=True)
    mime_type = Column(String(128), nullable=True)
    num_pages = Column(Integer, default=1)
    tables_count = Column(Integer, default=0)
    images_count = Column(Integer, default=0)
    formulas_count = Column(Integer, default=0)
    extra_metadata_json = Column(Text, nullable=True)
    created_at = Column(
        DateTime, default=_utc_now, nullable=False)


class ExtractedTableRecord(Base):
    """SQL lookup table storing complete, intact structured tables indexed by table_id.

    Stores the full, uncorrupted Markdown, HTML representation, raw rows JSON,
    and the summary that was embedded into the vector DB (Qdrant / Weaviate) for semantic search matching.
    """

    __tablename__ = settings.TABLE_NAME_TABLES

    id = Column(Integer, primary_key=True, autoincrement=True)
    table_id = Column(String(128), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    table_index = Column(Integer, nullable=False)
    page_no = Column(Integer, nullable=True)
    caption = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)  # Embedded in Vector DB (Qdrant / Weaviate)
    markdown = Column(Text, nullable=False)  # Full intact Markdown table
    html = Column(Text, nullable=True)  # Full intact HTML table
    # Full intact raw rows & headers JSON
    data_rows_json = Column(Text, nullable=True)
    num_rows = Column(Integer, default=0)
    num_cols = Column(Integer, default=0)
    bbox_json = Column(Text, nullable=True)
    created_at = Column(
        DateTime, default=_utc_now, nullable=False)


class ExtractedImageRecord(Base):
    """SQL lookup table storing non-textual visual data indexed by image_id."""

    __tablename__ = settings.TABLE_NAME_IMAGES

    id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(String(128), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    image_index = Column(Integer, nullable=False)
    page_no = Column(Integer, nullable=True)
    caption = Column(Text, nullable=True)
    # AI-generated visual description from Gemini Flash Vision
    description = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)  # Embedded in Vector DB (Qdrant / Weaviate)
    label = Column(String(64), default="picture", nullable=False)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    format = Column(String(32), default="PNG", nullable=False)
    saved_path = Column(String(1024), nullable=True)
    base64_uri = Column(Text, nullable=True)
    bbox_json = Column(Text, nullable=True)
    annotations_json = Column(Text, nullable=True)
    created_at = Column(
        DateTime, default=_utc_now, nullable=False)


class ExtractedFormulaRecord(Base):
    """SQL lookup table storing LaTeX-formatted formulas indexed by formula_id."""

    __tablename__ = settings.TABLE_NAME_FORMULAS

    id = Column(Integer, primary_key=True, autoincrement=True)
    formula_id = Column(String(128), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    formula_index = Column(Integer, nullable=False)
    page_no = Column(Integer, nullable=True)
    latex = Column(Text, nullable=False)  # Full raw LaTeX formula string
    context = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)  # Embedded in Vector DB (Qdrant / Weaviate)
    bbox_json = Column(Text, nullable=True)
    created_at = Column(
        DateTime, default=_utc_now, nullable=False)


class ChunkMetadataRecord(Base):
    """SQL lookup table storing 3-layer educational/neuroscience chunk data linked to Qdrant/Weaviate."""

    __tablename__ = settings.TABLE_NAME_CHUNKS

    id = Column(Integer, primary_key=True, autoincrement=True)
    # Relational linkage
    chunk_id = Column(String(255), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    qdrant_point_id = Column(String(64), index=True, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    # Layer 1 — Semantic embedding signals
    summary = Column(Text, nullable=True)
    contextualized_text = Column(Text, nullable=True)
    headings_json = Column(Text, nullable=True)
    domain_terminology_json = Column(Text, nullable=True)
    # Layer 2 — Structured metadata (hard filtering)
    prepended_metadata_header = Column(Text, nullable=True)
    # Layer 2 — Structured metadata (hard filtering & BM25 lexical search)
    age_band = Column(String(64), index=True, nullable=True)
    neurotypes_json = Column(Text, nullable=True)
    cognitive_domains_json = Column(Text, nullable=True)
    support_focus = Column(String(128), index=True, nullable=True)
    audience = Column(String(64), index=True, nullable=True)
    doc_type = Column(String(128), index=True, nullable=True)
    category = Column(String(128), index=True, nullable=True)
    is_deprecated = Column(Boolean, default=False, index=True, nullable=False)
    structured_metadata_text = Column(Text, nullable=True)
    # Layer 3 — Traceability, evidence & Docling chunk relationships
    source_file = Column(String(1024), nullable=True)
    page_numbers_json = Column(Text, nullable=True)
    entities_json = Column(Text, nullable=True)
    evidence_source = Column(String(255), index=True, nullable=True)
    section_path = Column(String(1024), nullable=True)
    prev_chunk_id = Column(String(255), index=True, nullable=True)
    next_chunk_id = Column(String(255), index=True, nullable=True)
    parent_chunk_id = Column(String(255), index=True, nullable=True)
    related_chunk_ids_json = Column(Text, nullable=True)
    docling_refs_json = Column(Text, nullable=True)
    raw_text = Column(Text, nullable=False)
    created_at = Column(
        DateTime, default=_utc_now, nullable=False)


# ==============================================================================
# MYSQL RELATIONAL METADATA MANAGER (NON-TEXTUAL & CHUNK LOOKUP)
# ==============================================================================


class MySQLMetadataManager:
    """Production manager for persisting complete, uncorrupted non-textual data in MySQL.

    Connects to MySQL using PyMySQL driver via settings.get_mysql_url().
    Includes automatic resilience fallback to SQLite if the MySQL server is unreachable,
    guaranteeing seamless continuous operation in development and CI environments.
    """

    def __init__(
        self,
        database_url: Optional[str] = None,
        database_name: Optional[str] = None,
    ):
        self.mysql_url = database_url or settings.get_mysql_url(
            database_name=database_name)
        self.sqlite_url = getattr(
            settings, "SQLITE_FALLBACK_URL", "sqlite:///rag_nontextual_metadata.db"
        )
        self.engine = None
        self.is_sqlite_fallback = False
        self._init_engine()
        self.SessionLocal = sessionmaker(
            bind=self.engine, autoflush=False, autocommit=False)

    def _init_engine(self) -> None:
        """Initialize engine, test connection, and create tables."""
        # 1. Attempt MySQL connection with SQLite fallback
        try:
            logger.info(
                f"Connecting to MySQL metadata store: {_redact_db_url(self.mysql_url)}")
            engine = create_engine(
                self.mysql_url,
                pool_pre_ping=True,
                pool_recycle=3600,
            )
            with engine.connect() as conn:
                conn.execute(sqlalchemy.text("SELECT 1"))
            self.engine = engine
            self.is_sqlite_fallback = False
            logger.info("Successfully connected to MySQL database.")
        except Exception as e:
            logger.warning(
                f"Could not connect to MySQL database ({e}). "
                f"Falling back to local SQLite metadata store: '{_redact_db_url(self.sqlite_url)}'"
            )
            self.engine = create_engine(self.sqlite_url)
            self.is_sqlite_fallback = True

        if logfire is not None:
            try:
                logfire.instrument_sqlalchemy(self.engine)
            except Exception:
                pass

        # 2. Ensure schema tables exist and migrate any missing columns on existing tables
        try:
            Base.metadata.create_all(self.engine)
            self._sync_schema_columns()
            logger.info(
                "Metadata schema tables verified/created successfully.")
        except Exception as schema_err:
            logger.error(
                f"Error creating/verifying metadata schema tables: {schema_err}")
            raise

    def _sync_schema_columns(self) -> None:
        """Migrate existing relational tables in-place when new schema columns are introduced.

        Prevents `(1054, Unknown column ...)` errors when an existing MySQL/SQLite database
        was initialized with an older table definition.
        """
        inspector = sqlalchemy.inspect(self.engine)
        dialect_name = self.engine.dialect.name
        quote = "`" if dialect_name == "mysql" else '"'

        chunk_table = ChunkMetadataRecord.__tablename__
        legacy_chunk_cols = (
            "branch",
            "year",
            "quarter",
            "department",
            "neurotype",
            "cognitive_domain",
            "attributes_json",
        )
        legacy_chunk_indexes = (
            "idx_chunk_branch_year",
            "idx_chunk_department",
            "ix_" + chunk_table + "_branch",
            "ix_" + chunk_table + "_year",
            "ix_" + chunk_table + "_quarter",
            "ix_" + chunk_table + "_department",
            "ix_" + chunk_table + "_neurotype",
            "ix_" + chunk_table + "_cognitive_domain",
        )

        for table_name, table_obj in Base.metadata.tables.items():
            if not inspector.has_table(table_name):
                continue

            existing_cols = {col["name"]
                for col in inspector.get_columns(table_name)}
            existing_indexes = {idx["name"] for idx in inspector.get_indexes(
                table_name) if idx.get("name")}

            # Drop legacy non-educational columns/indexes if upgrading an older rag_chunk_metadata table
            if table_name == chunk_table:
                for idx_name in legacy_chunk_indexes:
                    if idx_name in existing_indexes:
                        try:
                            with self.engine.begin() as conn:
                                if dialect_name == "mysql":
                                    conn.execute(sqlalchemy.text(
                                        f"ALTER TABLE {quote}{table_name}{quote} DROP INDEX {quote}{idx_name}{quote}"))
                                else:
                                    conn.execute(sqlalchemy.text(
                                        f"DROP INDEX IF EXISTS {quote}{idx_name}{quote}"))
                        except Exception as idx_err:
                            logger.debug(
                                f"Ignoring legacy index drop '{idx_name}': {idx_err}")

                for legacy_col in legacy_chunk_cols:
                    if legacy_col in existing_cols:
                        try:
                            with self.engine.begin() as conn:
                                conn.execute(sqlalchemy.text(
                                    f"ALTER TABLE {quote}{table_name}{quote} DROP COLUMN {quote}{legacy_col}{quote}"))
                            logger.info(
                                f"Migrated '{table_name}': dropped legacy column '{legacy_col}'.")
                        except Exception as drop_err:
                            logger.warning(
                                f"Could not drop legacy column '{legacy_col}' on '{table_name}': {drop_err}")

            # Add any missing model columns safely
            for col in table_obj.columns:
                if col.name in existing_cols:
                    continue
                col_type_sql = col.type.compile(dialect=self.engine.dialect)
                if isinstance(col.type, Boolean):
                    default_clause = " NOT NULL DEFAULT 0"
                elif col.nullable:
                    default_clause = " NULL"
                elif isinstance(col.type, Integer):
                    default_clause = " NOT NULL DEFAULT 0"
                elif isinstance(col.type, String):
                    default_clause = " NOT NULL DEFAULT ''"
                else:
                    default_clause = " NULL"

                alter_sql = (
                    f"ALTER TABLE {quote}{table_name}{quote} "
                    f"ADD COLUMN {quote}{col.name}{quote} {col_type_sql}{default_clause}"
                )
                with self.engine.begin() as conn:
                    conn.execute(sqlalchemy.text(alter_sql))
                logger.info(
                    f"Migrated '{table_name}': added missing column '{col.name}' ({col_type_sql}).")

            # Ensure indexes for newly added columns exist
            refreshed_indexes = {idx["name"] for idx in inspector.get_indexes(
                table_name) if idx.get("name")}
            for idx in table_obj.indexes:
                if idx.name and idx.name not in refreshed_indexes:
                    try:
                        idx.create(bind=self.engine)
                    except Exception as idx_err:
                        logger.debug(
                            f"Index '{idx.name}' creation skipped on '{table_name}': {idx_err}")

    @contextlib.contextmanager
    def get_session(self):
        """Context manager providing transactional session scope."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def store_document_nontextual_data(self, doc: MultimodalDocument) -> Dict[str, Any]:
        """Store document metadata, intact tables, images, and formulas in MySQL.

        Args:
            doc: MultimodalDocument instance returned by load_file.

        Returns:
            Dictionary summarizing stored record IDs and counts.
        """
        doc_path = doc.file_path or doc.file_name
        doc_id = _compute_document_id(doc_path)

        with _logfire_span(
            "mysql.store_nontextual",
            document_id=doc_id,
            file_name=doc.file_name,
            tables_count=len(doc.tables),
            images_count=len(doc.images),
            formulas_count=len(doc.formulas),
        ):
            with self.get_session() as session:
                # 1. Upsert / update root DocumentMetadataRecord
                existing_doc = (
                    session.query(DocumentMetadataRecord)
                    .filter(DocumentMetadataRecord.document_id == doc_id)
                    .first()
                )
                if existing_doc:
                    existing_doc.tables_count = len(doc.tables)
                    existing_doc.images_count = len(doc.images)
                    existing_doc.formulas_count = len(doc.formulas)
                    existing_doc.num_pages = doc.num_pages
                    existing_doc.extra_metadata_json = json.dumps(doc.metadata)
                    # Clear out previous records to avoid duplicate IDs on re-ingestion
                    session.query(ExtractedTableRecord).filter(
                        ExtractedTableRecord.document_id == doc_id
                    ).delete()
                    session.query(ExtractedImageRecord).filter(
                        ExtractedImageRecord.document_id == doc_id
                    ).delete()
                    session.query(ExtractedFormulaRecord).filter(
                        ExtractedFormulaRecord.document_id == doc_id
                    ).delete()
                else:
                    new_doc = DocumentMetadataRecord(
                        document_id=doc_id,
                        file_path=str(
                            doc.file_path) if doc.file_path else doc.file_name,
                        file_name=doc.file_name,
                        file_extension=doc.file_extension,
                        file_size_bytes=doc.file_size_bytes,
                        mime_type=doc.mime_type,
                        num_pages=doc.num_pages,
                        tables_count=len(doc.tables),
                        images_count=len(doc.images),
                        formulas_count=len(doc.formulas),
                        extra_metadata_json=json.dumps(doc.metadata),
                    )
                    session.add(new_doc)

                # 2. Store Complete, Intact Tables (indexed by table_id)
                for tbl in doc.tables:
                    table_id = f"{doc_id}#table_{tbl.index:03d}"
                    summary = tbl.generate_summary()
                    bbox_data = tbl.bbox.model_dump() if tbl.bbox else None
                    tbl_record = ExtractedTableRecord(
                        table_id=table_id,
                        document_id=doc_id,
                        table_index=tbl.index,
                        page_no=tbl.page_no,
                        caption=tbl.caption,
                        summary=summary,
                        markdown=tbl.markdown,  # Complete, intact Markdown table
                        html=tbl.html,
                        data_rows_json=json.dumps(
                            tbl.data_rows) if tbl.data_rows else None,
                        num_rows=tbl.num_rows,
                        num_cols=tbl.num_cols,
                        bbox_json=json.dumps(bbox_data) if bbox_data else None,
                    )
                    session.add(tbl_record)

                # 3. Store Images / Figures / Charts (indexed by image_id)
                for img in doc.images:
                    image_id = f"{doc_id}#image_{img.index:03d}"
                    summary = img.generate_summary(use_vision=True)
                    bbox_data = img.bbox.model_dump() if img.bbox else None
                    img_record = ExtractedImageRecord(
                        image_id=image_id,
                        document_id=doc_id,
                        image_index=img.index,
                        page_no=img.page_no,
                        caption=img.caption,
                        description=getattr(img, "description", None),
                        summary=summary,
                        label=img.label or "picture",
                        width=img.width,
                        height=img.height,
                        format=img.format,
                        saved_path=img.saved_path,
                        base64_uri=img.base64_uri,
                        bbox_json=json.dumps(bbox_data) if bbox_data else None,
                        annotations_json=json.dumps(
                            img.annotations) if img.annotations else None,
                    )
                    session.add(img_record)

                # 4. Store LaTeX-formatted Formulas (indexed by formula_id)
                for f in doc.formulas:
                    formula_id = f"{doc_id}#formula_{f.index:03d}"
                    summary = f.generate_summary()
                    bbox_data = f.bbox.model_dump() if f.bbox else None
                    f_record = ExtractedFormulaRecord(
                        formula_id=formula_id,
                        document_id=doc_id,
                        formula_index=f.index,
                        page_no=f.page_no,
                        latex=f.latex,  # Complete raw LaTeX formula
                        context=f.context,
                        summary=summary,
                        bbox_json=json.dumps(bbox_data) if bbox_data else None,
                    )
                    session.add(f_record)

            logger.info(
                f"MySQL stored non-textual content for '{doc.file_name}': "
                f"{len(doc.tables)} tables, {len(doc.images)} images, "
                f"{len(doc.formulas)} formulas (doc_id={doc_id[:8]}...)."
            )
            return {
                "document_id": doc_id,
                "tables_count": len(doc.tables),
                "images_count": len(doc.images),
                "formulas_count": len(doc.formulas),
                "db_engine": "sqlite" if self.is_sqlite_fallback else "mysql",
            }

    def get_table_by_id(self, table_id: str) -> Optional[Dict[str, Any]]:
        """Fetch the exact, uncorrupted, intact table from MySQL by table_id."""
        with self.get_session() as session:
            record = (
                session.query(ExtractedTableRecord)
                .filter(ExtractedTableRecord.table_id == table_id)
                .first()
            )
            if not record:
                return None
            return {
                "table_id": record.table_id,
                "document_id": record.document_id,
                "caption": record.caption,
                "summary": record.summary,
                "markdown": record.markdown,  # Complete intact Markdown table
                "html": record.html,
                "data_rows": _safe_json_load(record.data_rows_json, []),
                "num_rows": record.num_rows,
                "num_cols": record.num_cols,
                "page_no": record.page_no,
            }

    def get_formula_by_id(self, formula_id: str) -> Optional[Dict[str, Any]]:
        """Fetch the exact LaTeX formula from MySQL by formula_id."""
        with self.get_session() as session:
            record = (
                session.query(ExtractedFormulaRecord)
                .filter(ExtractedFormulaRecord.formula_id == formula_id)
                .first()
            )
            if not record:
                return None
            return {
                "formula_id": record.formula_id,
                "document_id": record.document_id,
                "latex": record.latex,  # Exact raw LaTeX string
                "context": record.context,
                "summary": record.summary,
                "page_no": record.page_no,
            }

    def get_image_by_id(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Fetch the image record from MySQL by image_id."""
        with self.get_session() as session:
            record = (
                session.query(ExtractedImageRecord)
                .filter(ExtractedImageRecord.image_id == image_id)
                .first()
            )
            if not record:
                return None
            return {
                "image_id": record.image_id,
                "document_id": record.document_id,
                "caption": record.caption,
                "description": record.description,
                "summary": record.summary,
                "label": record.label,
                "format": record.format,
                "saved_path": record.saved_path,
                "base64_uri": record.base64_uri,
                "page_no": record.page_no,
            }

    def store_document_chunks(
        self,
        document_id: str,
        chunks: Sequence[ProcessedChunk],
    ) -> int:
        """Persist chunk structured attributes and unpolluted text in MySQL linked to Qdrant points."""
        if not chunks:
            return 0

        with _logfire_span(
            "mysql.store_chunks",
            document_id=document_id,
            chunks_count=len(chunks),
        ):
            with self.get_session() as session:
                session.query(ChunkMetadataRecord).filter(
                    ChunkMetadataRecord.document_id == document_id
                ).delete()

                for chunk in chunks:
                    qdrant_point_id = _compute_point_id(chunk.chunk_id)
                    meta = chunk.metadata
                    record = ChunkMetadataRecord(
                        chunk_id=chunk.chunk_id[:255],
                        document_id=document_id,
                        qdrant_point_id=qdrant_point_id,
                        chunk_index=chunk.index,
                        # Layer 1 — Semantic embedding signals
                        summary=meta.summary,
                        contextualized_text=chunk.contextualized_text,
                        headings_json=json.dumps(
                            meta.headings) if meta.headings else "[]",
                        domain_terminology_json=(
                            json.dumps(meta.domain_terminology)
                            if meta.domain_terminology
                            else "[]"
                        ),
                        # Layer 2 — Structured metadata
                        prepended_metadata_header=meta.prepended_metadata_header,
                        # Layer 2 — Structured metadata & BM25 lexical text
                        age_band=meta.age_band,
                        neurotypes_json=json.dumps(
                            meta.neurotypes) if meta.neurotypes else "[]",
                        cognitive_domains_json=(
                            json.dumps(meta.cognitive_domains)
                            if meta.cognitive_domains
                            else "[]"
                        ),
                        support_focus=meta.support_focus,
                        audience=meta.audience,
                        doc_type=meta.doc_type,
                        category=meta.category,
                        is_deprecated=bool(meta.is_deprecated),
                        structured_metadata_text=meta.to_structured_metadata_text(),
                        # Layer 3 — Traceability, evidence & Docling chunk relationships
                        source_file=meta.source_file,
                        page_numbers_json=json.dumps(
                            meta.page_numbers) if meta.page_numbers else "[]",
                        entities_json=json.dumps(
                            meta.entities) if meta.entities else "[]",
                        evidence_source=meta.evidence_source,
                        section_path=meta.section_path or (
                            " > ".join(meta.headings) if meta.headings else None
                        ),
                        prev_chunk_id=meta.prev_chunk_id,
                        next_chunk_id=meta.next_chunk_id,
                        parent_chunk_id=meta.parent_chunk_id,
                        related_chunk_ids_json=(
                            json.dumps(meta.related_chunk_ids)
                            if meta.related_chunk_ids
                            else "[]"
                        ),
                        docling_refs_json=json.dumps({
                            "self_refs": list(meta.docling_self_refs),
                            "parent_refs": list(meta.docling_parent_refs),
                            "child_refs": list(meta.docling_child_refs),
                            "labels": list(meta.docling_labels),
                        }),
                        raw_text=chunk.text,
                    )
                    session.add(record)

            logger.info(
                f"MySQL stored {len(chunks)} chunk metadata record(s) for document_id={document_id[:8]}..."
            )
            return len(chunks)

    @staticmethod
    def _chunk_record_to_dict(record: ChunkMetadataRecord) -> Dict[str, Any]:
        """Serialize a ChunkMetadataRecord row into a 3-layer dictionary."""
        docling_refs = _safe_json_load(record.docling_refs_json, {})
        return {
            "chunk_id": record.chunk_id,
            "document_id": record.document_id,
            "qdrant_point_id": record.qdrant_point_id,
            "vector_point_id": record.qdrant_point_id,
            "chunk_index": record.chunk_index,
            # Layer 1
            "summary": record.summary,
            "contextualized_text": record.contextualized_text,
            "headings": _safe_json_load(record.headings_json, []),
            "domain_terminology": _safe_json_load(record.domain_terminology_json, []),
            "prepended_metadata_header": record.prepended_metadata_header,
            # Layer 2
            "age_band": record.age_band,
            "neurotypes": _safe_json_load(record.neurotypes_json, []),
            "cognitive_domains": _safe_json_load(record.cognitive_domains_json, []),
            "support_focus": record.support_focus,
            "audience": record.audience,
            "doc_type": record.doc_type,
            "category": record.category,
            "is_deprecated": bool(record.is_deprecated),
            "structured_metadata_text": record.structured_metadata_text,
            # Layer 3
            "source_file": record.source_file,
            "page_numbers": _safe_json_load(record.page_numbers_json, []),
            "entities": _safe_json_load(record.entities_json, []),
            "evidence_source": record.evidence_source,
            "section_path": record.section_path,
            "prev_chunk_id": record.prev_chunk_id,
            "next_chunk_id": record.next_chunk_id,
            "parent_chunk_id": record.parent_chunk_id,
            "related_chunk_ids": _safe_json_load(record.related_chunk_ids_json, []),
            "docling_self_refs": docling_refs.get("self_refs", []),
            "docling_parent_refs": docling_refs.get("parent_refs", []),
            "docling_child_refs": docling_refs.get("child_refs", []),
            "docling_labels": docling_refs.get("labels", []),
            "raw_text": record.raw_text,
        }

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Fetch complete 3-layer educational/neuroscience chunk data by chunk_id."""
        with self.get_session() as session:
            record = (
                session.query(ChunkMetadataRecord)
                .filter(ChunkMetadataRecord.chunk_id == chunk_id)
                .first()
            )
            return self._chunk_record_to_dict(record) if record else None

    def query_chunks_by_metadata(
        self,
        neurotype: Optional[str] = None,
        neurotypes: Optional[Sequence[str]] = None,
        age_band: Optional[str] = None,
        cognitive_domain: Optional[str] = None,
        cognitive_domains: Optional[Sequence[str]] = None,
        support_focus: Optional[str] = None,
        audience: Optional[str] = None,
        doc_type: Optional[str] = None,
        category: Optional[str] = None,
        exclude_deprecated: bool = False,
        document_id: Optional[str] = None,
        evidence_source: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Query MySQL chunk metadata records directly by Layer 2/Layer 3 attributes."""
        if limit <= 0:
            return []
        with self.get_session() as session:
            q = session.query(ChunkMetadataRecord)
            nt_filters = [v for v in (neurotypes or ([neurotype] if neurotype else [])) if v]
            for nt_val in nt_filters:
                q = q.filter(
                    ChunkMetadataRecord.neurotypes_json.contains(f'"{nt_val}"')
                )
            if age_band is not None:
                q = q.filter(ChunkMetadataRecord.age_band == age_band)
            cd_filters = [
                v for v in (cognitive_domains or ([cognitive_domain] if cognitive_domain else [])) if v
            ]
            for cd_val in cd_filters:
                q = q.filter(
                    ChunkMetadataRecord.cognitive_domains_json.contains(f'"{cd_val}"')
                )
            if support_focus is not None:
                q = q.filter(ChunkMetadataRecord.support_focus == support_focus)
            if audience is not None:
                q = q.filter(ChunkMetadataRecord.audience == audience)
            if doc_type is not None:
                q = q.filter(ChunkMetadataRecord.doc_type == doc_type)
            if category is not None:
                q = q.filter(ChunkMetadataRecord.category == category)
            if exclude_deprecated:
                q = q.filter(ChunkMetadataRecord.is_deprecated == False)  # noqa: E712
            if document_id is not None:
                q = q.filter(ChunkMetadataRecord.document_id == document_id)
            if evidence_source is not None:
                q = q.filter(ChunkMetadataRecord.evidence_source == evidence_source)
            rows = q.order_by(ChunkMetadataRecord.chunk_index.asc()).limit(limit).all()
            return [self._chunk_record_to_dict(r) for r in rows]

    def wipe_all_data(self) -> Dict[str, int]:
        """Wipe all extracted chunks, tables, formulas, images, and document metadata from MySQL/SQLite.

        Returns:
            Dictionary with deletion counts per table.
        """
        with _logfire_span("mysql.wipe_all_data"):
            with self.get_session() as session:
                num_chunks = session.query(ChunkMetadataRecord).delete()
                num_tables = session.query(ExtractedTableRecord).delete()
                num_formulas = session.query(ExtractedFormulaRecord).delete()
                num_images = session.query(ExtractedImageRecord).delete()
                num_docs = session.query(DocumentMetadataRecord).delete()
            logger.warning(
                f"Wiped all metadata from relational database: {num_docs} document(s), "
                f"{num_chunks} chunk(s), {num_tables} table(s), {num_formulas} formula(s), {num_images} image(s)."
            )
            return {
                "documents_deleted": num_docs,
                "chunks_deleted": num_chunks,
                "tables_deleted": num_tables,
                "formulas_deleted": num_formulas,
                "images_deleted": num_images,
            }


# ==============================================================================
# VECTOR STORE STORAGE WIPE HELPERS (QDRANT / WEAVIATE)
# ==============================================================================


def wipe_all_storage(
    collection_name: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Wipe all data across the configured vector database (Qdrant or Weaviate) and MySQL."""
    db_mgr = mysql_manager or MySQLMetadataManager()
    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )
    target_col = manager.collection_name
    provider = manager.provider_name

    logger.warning(
        f"Initiating full wipe across {provider} collection '{target_col}' and "
        "MySQL metadata store..."
    )
    with _logfire_span("storage.wipe_all", collection=target_col, vector_db=provider):
        mysql_stats = db_mgr.wipe_all_data()
        manager.wipe_collection(collection_name=target_col)
        remaining_points = manager.get_points_count(collection_name=target_col)

        logger.info(
            f"Full storage wipe completed successfully: {provider} collection '{target_col}' recreated "
            f"(points: {remaining_points}), MySQL purged ({mysql_stats})."
        )
        result: Dict[str, Any] = {
            "status": "success",
            "vector_db_provider": provider,
            "collection_wiped": target_col,
            "points_remaining": remaining_points,
            "mysql_deleted": mysql_stats,
        }
        if provider == "qdrant":
            result["qdrant_collection_wiped"] = target_col
            result["qdrant_points_remaining"] = remaining_points
        else:
            result["weaviate_collection_wiped"] = target_col
            result["weaviate_objects_remaining"] = remaining_points
        return result


# ==============================================================================
# PIPELINE DATA STRUCTURES & SUMMARY MODELS
# ==============================================================================


class FileIngestionSummary(BaseModel):
    """Summary metrics for a single ingested file."""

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
    vector_db: Optional[str] = Field(
        default=None, description="Active vector database provider ('qdrant' or 'weaviate')"
    )
    time_taken_seconds: float
    total_tokens: int = Field(
        default=0, description="Total tokens consumed across all text chunks")
    avg_tokens_per_chunk: float = Field(
        default=0.0, description="Average tokens per chunk")
    total_embedded_tokens: int = Field(
        default=0, description="Total tokens embedded across all vectors")
    throughput_chunks_per_sec: float = Field(
        default=0.0, description="Chunk generation throughput")
    throughput_tokens_per_sec: float = Field(
        default=0.0, description="Token processing throughput")


class DirectoryIngestionSummary(BaseModel):
    """Aggregated summary metrics for recursive directory ingestion."""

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
    vector_db: Optional[str] = Field(
        default=None, description="Active vector database provider ('qdrant' or 'weaviate')"
    )
    duration_seconds: float
    total_tokens: int = Field(
        default=0, description="Total tokens consumed across all files")
    avg_tokens_per_chunk: float = Field(
        default=0.0, description="Average tokens per chunk across all files")
    avg_tokens_per_file: float = Field(
        default=0.0, description="Average tokens per file")
    total_embedded_tokens: int = Field(
        default=0, description="Total tokens embedded across all vectors")
    throughput_chunks_per_sec: float = Field(
        default=0.0, description="Overall chunks processed per second")
    throughput_tokens_per_sec: float = Field(
        default=0.0, description="Overall tokens processed per second")
    file_summaries: List[FileIngestionSummary] = Field(default_factory=list)
    errors: Dict[str, str] = Field(default_factory=dict)


# ==============================================================================
# LANGCHAIN INGESTION WORKFLOW (SUMMARY-INDEXED RUNNABLES)
# ==============================================================================


class LangChainIngestionWorkflow:
    """Production LangChain LCEL workflow for Summary-Indexed document ingestion.

    Composes:
    1. `_load_step`: reads source file via `load.py` into `MultimodalDocument`.
    2. `_chunk_step`: chunks document via `chunker.py` into `ProcessedChunk` items.
    3. `_prepare_documents_step`: builds `langchain_core.documents.Document` objects and
       deterministic UUID5 point IDs for text chunks and multimodal summaries.
    4. `_store_step`: persists intact non-textual records and chunk metadata in MySQL,
       and embeds + upserts all Documents via the configured `BaseVectorStoreManager`
       (`QdrantVectorStoreManager` or `WeaviateVectorStoreManager` per `.env`).
    """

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
        enable_metadata_prepending: bool = getattr(
            settings, "ENABLE_METADATA_PREPENDING", True),
        enable_llm_tagging: bool = getattr(
            settings, "ENABLE_LLM_CHUNK_TAGGING", True),
        tagging_model: Optional[str] = None,
        tagging_fallback_model: Optional[str] = None,
    ):
        self.mysql_manager = mysql_manager or MySQLMetadataManager()
        self.prefer_fallback = prefer_fallback or getattr(
            settings, "USE_FALLOUT_MODEL", False)
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.dimension = dimension
        self.max_tokens = max_tokens
        self.enable_metadata_prepending = enable_metadata_prepending
        self.enable_llm_tagging = enable_llm_tagging
        self.tagging_model = tagging_model or getattr(
            settings, "METADATA_EXTRACTION_MODEL", "gemini-3.1-flash-lite")
        self.tagging_fallback_model = tagging_fallback_model or getattr(
            settings, "METADATA_EXTRACTION_FALLBACK_MODEL", "gemini-2.5-flash-lite")

        # Preserve caller-supplied vector_store embeddings (e.g. custom or test fakes);
        # otherwise bind our GeminiMultimodalEmbeddings adapter.
        self.embeddings_adapter = GeminiMultimodalEmbeddings(
            model=self.primary_model,
            fallback_model=self.fallback_model,
            dimension=self.dimension,
            prefer_fallback=self.prefer_fallback,
        )
        effective_embedding = (
            vector_store.embeddings
            if vector_store is not None and getattr(vector_store, "embeddings", None) is not None
            else (
                vector_store_manager.embeddings
                if vector_store_manager is not None and vector_store_manager.embeddings is not None
                else self.embeddings_adapter
            )
        )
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

        # Build LCEL runnable sequence
        self.chain = self._build_chain()

    def _load_step(self, file_path_input: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
        """Step 1: Load file using load.py into MultimodalDocument."""
        p = file_path_input.get("file_path") if isinstance(file_path_input, dict) else file_path_input
        if not p:
            raise ValueError("Input must provide a non-empty file_path.")

        path_obj = Path(p).resolve()
        logger.debug(
            f"[LangChain Workflow] Step 1: Loading '{path_obj.name}'...")
        doc = load_file(path_obj)
        return {
            "file_path": str(path_obj),
            "document": doc,
            "start_time": time.time(),
        }

    def _chunk_step(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Step 2: Structure-aware chunking and contextual educational/neuroscience metadata optimization."""
        doc: MultimodalDocument = state["document"]
        logger.debug(
            f"[LangChain Workflow] Step 2: Chunking '{doc.file_name}'...")
        enable_opt = self.enable_metadata_prepending or self.enable_llm_tagging
        chunks = chunk_document(
            document=doc,
            max_tokens=self.max_tokens,
            merge_peers=True,
            enable_metadata_optimization=enable_opt,
            enable_llm_tagging=self.enable_llm_tagging,
            enable_prepending=self.enable_metadata_prepending,
            tagging_model=self.tagging_model,
            tagging_fallback_model=self.tagging_fallback_model,
        )

        # Derive document-level contextual tags for multimodal element inheritance (tables, images, formulas)
        sample_parts = [c.text for c in chunks[:2] if c.text]
        sample_text = "\n\n".join(sample_parts)[:1500]
        if not sample_text:
            sample_text = (doc.markdown_content or doc.plain_text or "")[:1500]
        doc_tags = extract_document_level_tags(
            document_title=doc.file_name,
            document_metadata=doc.metadata,
            sample_text=sample_text,
            enable_llm=False,
        )

        total_tokens = sum(c.metadata.num_tokens or 0 for c in chunks)
        avg_tokens = round(total_tokens / len(chunks), 2) if chunks else 0.0
        state["chunks"] = chunks
        state["document_tags"] = doc_tags
        state["total_tokens"] = total_tokens
        state["avg_tokens_per_chunk"] = avg_tokens
        return state

    def _prepare_documents_step(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Step 3: Build LangChain Documents for text chunks and multimodal summaries."""
        doc: MultimodalDocument = state["document"]
        chunks: List[ProcessedChunk] = state["chunks"]
        doc_tags: Optional[ChunkMetadataTags] = state.get("document_tags")
        doc_path = doc.file_path or doc.file_name
        doc_id = _compute_document_id(doc_path)
        source_ref = doc.file_path or doc.file_name

        active_model = self.fallback_model if self.prefer_fallback else self.primary_model
        timestamp = _utc_now().isoformat()
        documents_to_index: List[Document] = []
        point_ids: List[str] = []

        def _append_document(entry_id: str, text_to_embed: str, payload: Dict[str, Any]) -> None:
            meta = dict(payload)
            meta["model_used"] = active_model
            meta["timestamp"] = timestamp
            documents_to_index.append(Document(page_content=text_to_embed, metadata=meta))
            point_ids.append(_compute_point_id(entry_id))

        # 1. Text Chunks: dense vector embeds Layer 1; payload stores deduplicated Layer 2 + Layer 3
        for chunk in chunks:
            chunk_payload = (
                chunk.to_weaviate_properties(
                    document_id=doc_id,
                    include_embedding_text=False,
                )
                if self.vector_db_provider == "weaviate"
                else chunk.to_vector_payload(document_id=doc_id)
            )
            _append_document(
                entry_id=chunk.chunk_id,
                text_to_embed=chunk.embedding_text,
                payload=chunk_payload,
            )

        page_to_chunk_ids: Dict[int, List[str]] = {}
        page_to_section: Dict[int, str] = {}
        for ch in chunks:
            sec = ch.metadata.section_path or (
                " > ".join(ch.metadata.headings) if ch.metadata.headings else None
            )
            for pg in (ch.metadata.page_numbers or []):
                page_to_chunk_ids.setdefault(int(pg), []).append(ch.chunk_id)
                if sec and int(pg) not in page_to_section:
                    page_to_section[int(pg)] = sec

        _multimodal_docling_label = {
            "table_summary": "table",
            "image_summary": "picture",
            "formula_summary": "formula",
        }

        def _append_multimodal_document(
            *,
            entry_id: str,
            content_type: str,
            raw_summary: str,
            page_no: Optional[int],
            caption: Optional[str],
            extra_fields: Dict[str, Any],
        ) -> None:
            text_to_embed, elem_tags, elem_header = enrich_multimodal_element_summary(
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
                list(dict.fromkeys(page_to_chunk_ids.get(int(page_no), [])))[:12]
                if page_no is not None
                else []
            )
            section_path = (
                page_to_section.get(int(page_no)) if page_no is not None else None
            ) or (caption if caption and str(caption).strip() else None)
            dl_label = _multimodal_docling_label.get(content_type)
            payload: Dict[str, Any] = {
                "content_type": content_type,
                "document_id": doc_id,
                "source_file": source_ref,
                "page_numbers": [page_no] if page_no else [],
                "summary": norm.summary or raw_summary,
                "prepended_metadata_header": elem_header,
                "structured_metadata_text": build_structured_metadata_text(
                    norm, headings=headings
                ),
                **norm.to_layer2_dict(),
                "entities": list(norm.entities),
                "evidence_source": norm.evidence_source,
                "section_path": section_path,
                "related_chunk_ids": related_cids,
                "docling_labels": [dl_label] if dl_label else [],
                **extra_fields,
            }
            _append_document(
                entry_id=entry_id,
                text_to_embed=text_to_embed,
                payload=payload,
            )

        # 2. Table Summaries for Vector Search
        for tbl in doc.tables:
            table_id = f"{doc_id}#table_{tbl.index:03d}"
            table_summary = tbl.generate_summary()
            _append_multimodal_document(
                entry_id=table_id,
                content_type="table_summary",
                raw_summary=table_summary,
                page_no=tbl.page_no,
                caption=tbl.caption,
                extra_fields={
                    "table_id": table_id,
                    "raw_text": tbl.markdown or table_summary,
                    "caption": tbl.caption,
                    "num_rows": tbl.num_rows,
                    "num_cols": tbl.num_cols,
                },
            )

        # 3. Image Summaries for Vector Search (Gemini Flash Vision)
        for img in doc.images:
            image_id = f"{doc_id}#image_{img.index:03d}"
            image_summary = img.generate_summary(use_vision=True)
            _append_multimodal_document(
                entry_id=image_id,
                content_type="image_summary",
                raw_summary=image_summary,
                page_no=img.page_no,
                caption=img.caption,
                extra_fields={
                    "image_id": image_id,
                    "raw_text": getattr(img, "description", None) or image_summary,
                    "description": getattr(img, "description", None),
                    "caption": img.caption,
                    "label": img.label,
                    "saved_path": img.saved_path,
                },
            )

        # 4. LaTeX-Formatted Formula Summaries for Vector Search
        for f in doc.formulas:
            formula_id = f"{doc_id}#formula_{f.index:03d}"
            formula_summary = f.generate_summary()
            _append_multimodal_document(
                entry_id=formula_id,
                content_type="formula_summary",
                raw_summary=formula_summary,
                page_no=f.page_no,
                caption=f.context,
                extra_fields={
                    "formula_id": formula_id,
                    "raw_text": f.latex or formula_summary,
                    "latex": f.latex,
                    "context": f.context,
                },
            )

        logger.debug(
            f"[LangChain Workflow] Step 3: Prepared {len(documents_to_index)} document(s) "
            f"({len(chunks)} chunks, {len(doc.tables)} table summaries, "
            f"{len(doc.images)} image summaries, {len(doc.formulas)} formula summaries) "
            f"(prefer_fallback={self.prefer_fallback})..."
        )

        estimator = GeminiTokenEstimator(max_tokens=self.max_tokens)
        total_embedded_tokens = sum(
            estimator.count_tokens(doc_item.page_content) for doc_item in documents_to_index
        )

        state["documents_to_index"] = documents_to_index
        state["point_ids"] = point_ids
        state["model_used"] = active_model
        state["total_embedded_tokens"] = total_embedded_tokens
        return state

    def _store_step(self, state: Dict[str, Any]) -> FileIngestionSummary:
        """Step 4: Persist intact data in MySQL and embed + upsert Documents via QdrantVectorStore."""
        doc: MultimodalDocument = state["document"]
        chunks: List[ProcessedChunk] = state["chunks"]
        documents: List[Document] = state.get("documents_to_index", [])
        point_ids: List[str] = state.get("point_ids", [])
        model_used: str = state["model_used"]
        start_time: float = state["start_time"]
        total_tokens: int = state.get("total_tokens", 0)
        avg_tokens: float = state.get(
            "avg_tokens_per_chunk",
            round(total_tokens / len(chunks), 2) if chunks else 0.0,
        )
        total_embedded_tokens: int = state.get("total_embedded_tokens", 0)

        logger.debug(f"[LangChain Workflow] Step 4: Storing '{doc.file_name}'...")

        # 1. Store complete, intact structured tables, images, and LaTeX formulas in MySQL
        mysql_result = self.mysql_manager.store_document_nontextual_data(doc)

        # 1b. Store chunk structured metadata and unpolluted text in MySQL (linked to Qdrant point IDs)
        if chunks:
            self.mysql_manager.store_document_chunks(mysql_result["document_id"], chunks)

        # 2. Embed and upsert Documents into the configured Vector DB (Qdrant or Weaviate)
        vectors_count = 0
        if documents:
            if len(documents) != len(point_ids):
                raise ValueError(
                    f"Documents count ({len(documents)}) does not match point_ids count ({len(point_ids)})"
                )
            with _logfire_span(
                f"{self.vector_db_provider}.add_documents",
                collection=self.collection_name,
                total_points=len(documents),
                model=model_used,
                vector_db=self.vector_db_provider,
            ):
                if self.vector_store is self.vector_store_manager.vector_store:
                    added_ids = self.vector_store_manager.add_documents(
                        documents=documents,
                        ids=point_ids,
                        batch_size=64,
                    )
                else:
                    added_ids = self.vector_store.add_documents(
                        documents=documents,
                        ids=point_ids,
                        batch_size=64,
                    )
                vectors_count = len(added_ids)
                logger.info(
                    f"Upserted {vectors_count} vectors into {self.vector_db_provider} collection '{self.collection_name}'."
                )

        elapsed = time.time() - start_time
        throughput_chunks = round(len(chunks) / elapsed, 2) if elapsed > 0 else 0.0
        throughput_tokens = round(total_tokens / elapsed, 2) if elapsed > 0 else 0.0

        return FileIngestionSummary(
            file_path=state["file_path"],
            file_name=doc.file_name,
            document_id=mysql_result["document_id"],
            chunks_count=len(chunks),
            tables_count=len(doc.tables),
            images_count=len(doc.images),
            formulas_count=len(doc.formulas),
            vectors_count=vectors_count,
            model_used=model_used,
            db_engine=mysql_result["db_engine"],
            vector_db=self.vector_db_provider,
            time_taken_seconds=round(elapsed, 2),
            total_tokens=total_tokens,
            avg_tokens_per_chunk=avg_tokens,
            total_embedded_tokens=total_embedded_tokens,
            throughput_chunks_per_sec=throughput_chunks,
            throughput_tokens_per_sec=throughput_tokens,
        )

    def _build_chain(self):
        """Construct composable LCEL chain using RunnableLambda."""
        return (
            RunnableLambda(self._load_step)
            | RunnableLambda(self._chunk_step)
            | RunnableLambda(self._prepare_documents_step)
            | RunnableLambda(self._store_step)
        )

    def invoke(self, file_path: Union[str, Path]) -> FileIngestionSummary:
        """Execute end-to-end ingestion on a single file through the LangChain pipeline."""
        with _logfire_span("workflow.invoke", file_path=str(file_path)) as span:
            summary=self.chain.invoke(str(file_path))
            span.set_attributes({
                "ingestion.chunks_count": summary.chunks_count,
                "ingestion.total_tokens": summary.total_tokens,
                "ingestion.avg_tokens_per_chunk": summary.avg_tokens_per_chunk,
                "ingestion.total_embedded_tokens": summary.total_embedded_tokens,
                "ingestion.tables_count": summary.tables_count,
                "ingestion.images_count": summary.images_count,
                "ingestion.formulas_count": summary.formulas_count,
                "ingestion.vectors_count": summary.vectors_count,
                "ingestion.model_used": summary.model_used,
                "ingestion.db_engine": summary.db_engine,
                "ingestion.vector_db": self.vector_db_provider,
                "ingestion.time_taken_seconds": summary.time_taken_seconds,
                "ingestion.throughput_chunks_per_sec": summary.throughput_chunks_per_sec,
                "ingestion.throughput_tokens_per_sec": summary.throughput_tokens_per_sec,
            })
            logger.info(
                f"[Logfire] Ingested '{summary.file_name}': {summary.chunks_count} chunks created, "
                f"{summary.total_tokens} tokens consumed (~{summary.avg_tokens_per_chunk:.1f} tok/chunk), "
                f"{summary.vectors_count} vectors indexed in {self.vector_db_provider} ({summary.model_used}), "
                f"{summary.tables_count} tables, {summary.images_count} images, {summary.formulas_count} formulas in MySQL "
                f"in {summary.time_taken_seconds}s ({summary.throughput_tokens_per_sec:.1f} tokens/s)."
            )
            return summary

    def batch(self, file_paths: Sequence[Union[str, Path]]) -> List[FileIngestionSummary]:
        """Execute batch ingestion across multiple files using the LangChain pipeline."""
        with _logfire_span("workflow.batch", total_files=len(file_paths)):
            return self.chain.batch([str(p) for p in file_paths])


# ==============================================================================
# MAIN INGESTION FUNCTIONS (BINDING THE ENTIRE PROJECT)
# ==============================================================================


def ingest_file(
    file_path: Union[str, Path],
    prefer_fallback: bool = False,
    collection_name: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
    enable_metadata_prepending: bool = getattr(
        settings, "ENABLE_METADATA_PREPENDING", True),
    enable_llm_tagging: bool = getattr(
        settings, "ENABLE_LLM_CHUNK_TAGGING", True),
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
) -> FileIngestionSummary:
    """Ingest a single document into the configured Vector DB (Qdrant/Weaviate) and MySQL."""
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
    return workflow.invoke(file_path)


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
    enable_metadata_prepending: bool = getattr(
        settings, "ENABLE_METADATA_PREPENDING", True),
    enable_llm_tagging: bool = getattr(
        settings, "ENABLE_LLM_CHUNK_TAGGING", True),
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
) -> DirectoryIngestionSummary:
    """Recursively read documents in directory (or specific sub-directory) and ingest into Vector DB & MySQL."""
    base_dir=Path(directory_path).resolve()
    if sub_dir:
        target_dir=(base_dir / sub_dir).resolve()
        if not target_dir.exists():
            alt_path=Path(sub_dir).resolve()
            if alt_path.exists():
                target_dir=alt_path
            else:
                logger.warning(
                    f"Subdirectory '{sub_dir}' not found at '{target_dir}'. Scanning target may be empty."
                )
    else:
        target_dir=base_dir

    start_time=time.time()
    active_model=DEFAULT_FALLBACK_MODEL if prefer_fallback else DEFAULT_PRIMARY_MODEL

    db_mgr = mysql_manager or MySQLMetadataManager()
    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        prefer_fallback=prefer_fallback,
        ensure_collection_exists=not wipe,
    )
    active_col = manager.collection_name
    active_provider = manager.provider_name

    # 1. Execute Wipe if requested
    if wipe:
        logger.warning(
            f"[WIPE TRIGGERED] Purging all points in {active_provider} collection '{active_col}' "
            "and all records in MySQL metadata tables..."
        )
        wipe_all_storage(
            collection_name=active_col,
            mysql_manager=db_mgr,
            vector_store_manager=manager,
        )

    logger.info(
        f"Starting directory ingestion on '{target_dir}' "
        f"(sub_dir='{sub_dir or 'None'}', max_files={max_files or 'All'}, wipe={wipe}, "
        f"recursive={recursive}, prefer_fallback={prefer_fallback}, model='{active_model}')..."
    )

    with _logfire_span(
        "ingest_directory",
        directory=str(target_dir),
        sub_dir=str(sub_dir) if sub_dir else None,
        max_files=max_files,
        wipe=wipe,
        recursive=recursive,
        prefer_fallback=prefer_fallback,
        service_name=INGESTION_SERVICE_NAME,
    ) as root_span:
        files=scan_directory(
            target_dir, recursive=recursive) if target_dir.exists() else []
        total_scanned=len(files)

        # Apply max_files limit if set
        if max_files is not None:
            if max_files <= 0:
                files = []
            elif len(files) > max_files:
                logger.info(
                    f"Limiting ingestion to {max_files} file(s) out of {total_scanned} discovered in '{target_dir}'."
                )
                files = files[:max_files]

        if not files:
            logger.warning(
                f"No supported document files found in directory: {target_dir}")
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
                vector_db=active_provider,
                duration_seconds=0.0,
            )

        workflow = LangChainIngestionWorkflow(
            mysql_manager=db_mgr,
            vector_store_manager=manager,
            prefer_fallback=prefer_fallback,
            collection_name=active_col,
            enable_metadata_prepending=enable_metadata_prepending,
            enable_llm_tagging=enable_llm_tagging,
            tagging_model=tagging_model,
            tagging_fallback_model=tagging_fallback_model,
        )

        summaries: List[FileIngestionSummary]=[]
        errors: Dict[str, str]={}
        total_chunks=0
        total_tables=0
        total_images=0
        total_formulas=0
        total_vectors=0

        for idx, file_p in enumerate(files, 1):
            logger.info(f"[{idx}/{len(files)}] Processing '{file_p.name}'...")
            try:
                summary=workflow.invoke(file_p)
                summaries.append(summary)
                total_chunks += summary.chunks_count
                total_tables += summary.tables_count
                total_images += summary.images_count
                total_formulas += summary.formulas_count
                total_vectors += summary.vectors_count
            except Exception as e:
                err_msg=str(e)
                logger.error(f"Failed to ingest '{file_p}': {err_msg}")
                errors[str(file_p)]=err_msg
                if not ignore_errors:
                    raise

        duration=round(time.time() - start_time, 2)
        total_tokens=sum(s.total_tokens for s in summaries)
        total_embedded_tokens=sum(s.total_embedded_tokens for s in summaries)
        avg_tokens_per_chunk=round(
            total_tokens / total_chunks, 2) if total_chunks > 0 else 0.0
        avg_tokens_per_file=round(
            total_tokens / len(summaries), 2) if summaries else 0.0
        throughput_chunks=round(total_chunks / duration,
                                2) if duration > 0 else 0.0
        throughput_tokens=round(total_tokens / duration,
                                2) if duration > 0 else 0.0

        root_span.set_attributes({
            "ingestion.total_files_scanned": total_scanned,
            "ingestion.successful_files": len(summaries),
            "ingestion.failed_files": len(errors),
            "ingestion.total_chunks": total_chunks,
            "ingestion.total_tokens_consumed": total_tokens,
            "ingestion.total_embedded_tokens": total_embedded_tokens,
            "ingestion.avg_tokens_per_chunk": avg_tokens_per_chunk,
            "ingestion.avg_tokens_per_file": avg_tokens_per_file,
            "ingestion.total_tables": total_tables,
            "ingestion.total_images": total_images,
            "ingestion.total_formulas": total_formulas,
            "ingestion.total_vectors": total_vectors,
            "ingestion.model_used": active_model,
            "ingestion.vector_db": active_provider,
            "ingestion.vector_collection": active_col,
            "ingestion.duration_seconds": duration,
            "ingestion.throughput_chunks_per_sec": throughput_chunks,
            "ingestion.throughput_tokens_per_sec": throughput_tokens,
        })

        logger.info(
            f"[Logfire Ingestion Evaluation Report]\n"
            f"====================================================================\n"
            f"  Target Directory:        {target_dir}\n"
            f"  Subdirectory Target:     {sub_dir or 'All'}\n"
            f"  Files Processed:         {len(summaries)} succeeded, {len(errors)} failed (scanned {total_scanned})\n"
            f"  Total Chunks Created:    {total_chunks}\n"
            f"  Total Tokens Consumed:   {total_tokens} (avg {avg_tokens_per_chunk:.1f} tok/chunk, {avg_tokens_per_file:.1f} tok/file)\n"
            f"  Total Embedded Tokens:   {total_embedded_tokens}\n"
            f"  Structured Data (MySQL): {total_tables} tables, {total_images} images, {total_formulas} formulas\n"
            f"  Vectors Indexed ({active_provider}): {total_vectors} vectors in collection '{active_col}' ({active_model})\n"
            f"  Total Duration:          {duration}s\n"
            f"  Throughput:              {throughput_chunks:.2f} chunks/s, {throughput_tokens:.1f} tokens/s\n"
            f"===================================================================="
        )

        return DirectoryIngestionSummary(
            directory=str(target_dir),
            total_files_scanned=len(files),
            successful_files=len(summaries),
            failed_files=len(errors),
            total_chunks=total_chunks,
            total_tables=total_tables,
            total_images=total_images,
            total_formulas=total_formulas,
            total_vectors=total_vectors,
            model_used=active_model,
            vector_db=active_provider,
            duration_seconds=duration,
            total_tokens=total_tokens,
            avg_tokens_per_chunk=avg_tokens_per_chunk,
            avg_tokens_per_file=avg_tokens_per_file,
            total_embedded_tokens=total_embedded_tokens,
            throughput_chunks_per_sec=throughput_chunks,
            throughput_tokens_per_sec=throughput_tokens,
            file_summaries=summaries,
            errors=errors,
        )


# ==============================================================================
# QUERY-TIME RETRIEVAL: SUMMARY MATCHING & EXACT MYSQL CONTENT FETCHING
# ==============================================================================


def retrieve_similar_chunks(
    query: str,
    top_k: int = 5,
    prefer_fallback: bool = False,
    collection_name: Optional[str] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    category: Optional[str] = None,
    exclude_deprecated: bool = False,
    entity: Optional[str] = None,
    metadata_filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve semantically relevant items via the active vector database and hydrate intact data from MySQL."""
    if top_k <= 0 or not query or not query.strip():
        return []

    active_fallback = prefer_fallback or getattr(
        settings, "USE_FALLOUT_MODEL", False)
    active_model = DEFAULT_FALLBACK_MODEL if active_fallback else DEFAULT_PRIMARY_MODEL

    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        prefer_fallback=active_fallback,
        ensure_collection_exists=False,
        validate_embeddings=True,
    )

    with _logfire_span(
        "retrieval.retrieve_similar_chunks",
        query=query,
        top_k=top_k,
        prefer_fallback=active_fallback,
        model=active_model,
        vector_db=manager.provider_name,
        category=category,
        exclude_deprecated=exclude_deprecated,
        entity=entity,
    ):
        scored_docs = manager.similarity_search(
            query=query,
            top_k=top_k,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
            metadata_filters=metadata_filters,
        )

        db_mgr = mysql_manager or MySQLMetadataManager()
        return _hydrate_vector_hits(scored_docs, db_mgr)


def _normalize_hit(hit: Any) -> tuple[Any, float, Dict[str, Any]]:
    """Extract `(hit_id, score, payload)` from either `(Document, score)` or a ScoredPoint."""
    if isinstance(hit, tuple) and len(hit) == 2 and isinstance(hit[0], Document):
        doc, score = hit
        payload = dict(doc.metadata or {})
        hit_id = payload.pop("_id", None) or payload.get("chunk_id")
        payload.pop("_collection_name", None)
        return hit_id, score, payload

    payload = dict(getattr(hit, "payload", None) or {})
    hit_id = getattr(hit, "id", None)
    score = getattr(hit, "score", 0.0)
    return hit_id, score, payload


def _hydrate_table_hit(
    result_item: Dict[str, Any],
    payload: Dict[str, Any],
    raw_text_val: str,
    db_mgr: MySQLMetadataManager,
) -> None:
    """Attach intact table fields from MySQL (or fallback summary) to `result_item`."""
    target_table_id = payload.get("table_id") or payload.get("chunk_id")
    table_record = db_mgr.get_table_by_id(target_table_id) if target_table_id else None

    result_item["table_id"] = target_table_id
    result_item["summary"] = payload.get("summary")
    result_item["caption"] = payload.get("caption")

    if table_record:
        result_item["intact_table_markdown"] = table_record["markdown"]
        result_item["intact_table_data_rows"] = table_record["data_rows"]
        result_item["intact_table_html"] = table_record["html"]
        result_item["num_rows"] = table_record["num_rows"]
        result_item["num_cols"] = table_record["num_cols"]
        caption_str = f" ({table_record['caption']})" if table_record.get("caption") else ""
        result_item["formatted_context_for_llm"] = (
            f"### [INTACT TABLE] {target_table_id}{caption_str}\n"
            f"{table_record['markdown']}\n"
        )
    else:
        result_item["formatted_context_for_llm"] = (
            f"### [TABLE SUMMARY] {target_table_id}\n{payload.get('summary') or raw_text_val}\n"
        )


def _hydrate_formula_hit(
    result_item: Dict[str, Any],
    payload: Dict[str, Any],
    raw_text_val: str,
    db_mgr: MySQLMetadataManager,
) -> None:
    """Attach intact LaTeX formula fields from MySQL (or fallback payload) to `result_item`."""
    target_formula_id = payload.get("formula_id") or payload.get("chunk_id")
    formula_record = db_mgr.get_formula_by_id(target_formula_id) if target_formula_id else None

    result_item["formula_id"] = target_formula_id
    result_item["summary"] = payload.get("summary")

    if formula_record:
        result_item["latex"] = formula_record["latex"]
        result_item["context"] = formula_record.get("context")
        ctx_str = f" (Context: {formula_record['context']})" if formula_record.get("context") else ""
        result_item["formatted_context_for_llm"] = (
            f"### [LATEX FORMULA] {target_formula_id}{ctx_str}\n"
            f"{formula_record['latex']}\n"
        )
    else:
        result_item["latex"] = payload.get("latex", "")
        result_item["formatted_context_for_llm"] = (
            f"### [LATEX FORMULA] {target_formula_id}\n{payload.get('latex') or raw_text_val}\n"
        )


def _hydrate_image_hit(
    result_item: Dict[str, Any],
    payload: Dict[str, Any],
    raw_text_val: str,
    db_mgr: MySQLMetadataManager,
) -> None:
    """Attach image metadata and visual description from MySQL to `result_item`."""
    target_image_id = payload.get("image_id") or payload.get("chunk_id")
    image_record = db_mgr.get_image_by_id(target_image_id) if target_image_id else None

    result_item["image_id"] = target_image_id
    result_item["summary"] = payload.get("summary")
    result_item["caption"] = payload.get("caption")

    if image_record:
        result_item["label"] = image_record["label"]
        result_item["saved_path"] = image_record["saved_path"]
        result_item["base64_uri"] = image_record["base64_uri"]
        result_item["description"] = image_record.get("description")
        vis_desc = image_record.get("description") or image_record.get("summary", "")
        result_item["formatted_context_for_llm"] = (
            f"### [IMAGE ELEMENT] {target_image_id} ({image_record['label']})\n"
            f"Caption: {image_record.get('caption', 'None')}\n"
            f"Visual Description: {vis_desc}\n"
            f"Summary: {image_record.get('summary', '')}\n"
        )
    else:
        vis_desc = payload.get("description") or payload.get("summary") or raw_text_val
        result_item["formatted_context_for_llm"] = (
            f"### [IMAGE SUMMARY] {target_image_id}\n"
            f"Visual Description: {vis_desc}\n"
        )


def _hydrate_text_chunk_hit(
    result_item: Dict[str, Any],
    hit_id: Any,
    payload: Dict[str, Any],
    raw_text_val: str,
    db_mgr: MySQLMetadataManager,
) -> None:
    """Hydrate Layer 1 fields and same-page related tables from MySQL for a text chunk hit."""
    chunk_id = payload.get("chunk_id", str(hit_id))
    chunk_record = None
    if any(
        key not in payload
        for key in ("contextualized_text", "summary", "domain_terminology", "prepended_metadata_header")
    ):
        try:
            chunk_record = db_mgr.get_chunk_by_id(chunk_id)
        except Exception:
            chunk_record = None

    summary_val = payload.get("summary") or (chunk_record.get("summary") if chunk_record else None)
    headings_val = payload.get("headings") or (chunk_record.get("headings", []) if chunk_record else [])
    domain_terminology_val = payload.get("domain_terminology") or (
        chunk_record.get("domain_terminology", []) if chunk_record else []
    )
    contextualized_text = (
        payload.get("contextualized_text")
        or (chunk_record.get("contextualized_text") if chunk_record else None)
        or raw_text_val
    )
    if not result_item.get("prepended_metadata_header") and chunk_record:
        result_item["prepended_metadata_header"] = chunk_record.get("prepended_metadata_header")

    result_item["chunk_id"] = chunk_id
    result_item["summary"] = summary_val
    result_item["contextualized_text"] = contextualized_text
    result_item["headings"] = headings_val
    result_item["domain_terminology"] = domain_terminology_val

    # Attach any related tables on the same page
    related_tables = []
    source_file = result_item.get("source_file")
    valid_pages = [int(p) for p in (result_item.get("page_numbers") or []) if p is not None]
    if source_file and valid_pages:
        doc_id = result_item.get("document_id") or _compute_document_id(source_file)
        with db_mgr.get_session() as session:
            tbl_records = (
                session.query(ExtractedTableRecord)
                .filter(
                    ExtractedTableRecord.document_id == doc_id,
                    ExtractedTableRecord.page_no.in_(valid_pages),
                )
                .all()
            )
            related_tables = [
                {
                    "table_id": t.table_id,
                    "caption": t.caption,
                    "markdown": t.markdown,
                }
                for t in tbl_records
            ]
    result_item["related_tables"] = related_tables

    metadata_tag_parts = []
    for label, key in (
        ("Neurotypes", "neurotypes"),
        ("Age Band", "age_band"),
        ("Cognitive Domains", "cognitive_domains"),
        ("Support Focus", "support_focus"),
        ("Audience", "audience"),
        ("Doc Type", "doc_type"),
        ("Category", "category"),
        ("Entities", "entities"),
        ("Evidence Source", "evidence_source"),
    ):
        val = result_item.get(key)
        if isinstance(val, (list, tuple)) and val:
            metadata_tag_parts.append(f"{label}: {', '.join(str(v) for v in val)}")
        elif val is not None and val != "":
            metadata_tag_parts.append(f"{label}: {val}")
    if result_item.get("is_deprecated") is not None:
        metadata_tag_parts.append(f"Deprecated: {result_item['is_deprecated']}")

    metadata_ref = f"[{' | '.join(metadata_tag_parts)}]\n" if metadata_tag_parts else ""
    summary_line = f"Summary: {summary_val}\n" if summary_val else ""
    result_item["formatted_context_for_llm"] = (
        f"### [PASSAGE] {chunk_id}\n"
        f"{metadata_ref}"
        f"{summary_line}"
        f"{contextualized_text}\n"
    )


def _hydrate_vector_hits(
    hits: Sequence[Any],
    db_mgr: MySQLMetadataManager,
) -> List[Dict[str, Any]]:
    """Augment vector DB `(Document, score)` tuples, ScoredPoints, or BM25Hits with intact MySQL records."""
    results: List[Dict[str, Any]] = []

    for hit in hits:
        hit_id, score, payload = _normalize_hit(hit)
        content_type = payload.get("content_type", "text")
        neurotypes_val = payload.get("neurotypes") or (
            [payload["neurotype"]] if payload.get("neurotype") else []
        )
        cognitive_domains_val = payload.get("cognitive_domains") or (
            [payload["cognitive_domain"]] if payload.get("cognitive_domain") else []
        )
        raw_text_val = payload.get("raw_text") or payload.get("text", "")

        result_item: Dict[str, Any] = {
            "hit_id": hit_id,
            "score": score,
            "content_type": content_type,
            "document_id": payload.get("document_id"),
            "source_file": payload.get("source_file", ""),
            "page_numbers": payload.get("page_numbers", []),
            "model_used": payload.get("model_used"),
            "summary": payload.get("summary"),
            "prepended_metadata_header": payload.get("prepended_metadata_header"),
            "structured_metadata_text": payload.get("structured_metadata_text"),
            # Layer 2 — Structured metadata
            "age_band": payload.get("age_band"),
            "neurotypes": neurotypes_val,
            "cognitive_domains": cognitive_domains_val,
            "support_focus": payload.get("support_focus"),
            "audience": payload.get("audience"),
            "doc_type": payload.get("doc_type"),
            "category": payload.get("category"),
            "is_deprecated": payload.get("is_deprecated", False),
            # Layer 3 — Traceability and evidence
            "entities": payload.get("entities", []),
            "evidence_source": payload.get("evidence_source"),
            "section_path": payload.get("section_path"),
            "prev_chunk_id": payload.get("prev_chunk_id"),
            "next_chunk_id": payload.get("next_chunk_id"),
            "parent_chunk_id": payload.get("parent_chunk_id"),
            "related_chunk_ids": payload.get("related_chunk_ids", []),
            "docling_self_refs": payload.get("docling_self_refs", []),
            "docling_parent_refs": payload.get("docling_parent_refs", []),
            "docling_labels": payload.get("docling_labels", []),
            "raw_text": raw_text_val,
        }

        if content_type == "table_summary" or payload.get("table_id"):
            _hydrate_table_hit(result_item, payload, raw_text_val, db_mgr)
        elif content_type == "formula_summary" or payload.get("formula_id"):
            _hydrate_formula_hit(result_item, payload, raw_text_val, db_mgr)
        elif content_type == "image_summary" or payload.get("image_id"):
            _hydrate_image_hit(result_item, payload, raw_text_val, db_mgr)
        else:
            _hydrate_text_chunk_hit(result_item, hit_id, payload, raw_text_val, db_mgr)

        results.append(result_item)

    return results


def search_structured_metadata_bm25(
    query: str,
    top_k: int = 5,
    field: str = "structured_metadata_text",
    collection_name: Optional[str] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    category: Optional[str] = None,
    exclude_deprecated: bool = False,
    entity: Optional[str] = None,
    metadata_filters: Optional[Dict[str, Any]] = None,
    bm25_k: Optional[float] = None,
    bm25_b: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run BM25 full-text ranking over `structured_metadata_text` (or `prepended_metadata_header`).

    Delegates to the configured vector database backend (`QdrantVectorStoreManager` or
    `WeaviateVectorStoreManager`) and hydrates intact records from MySQL.
    """
    if top_k <= 0 or not query or not query.strip():
        return []

    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        ensure_collection_exists=False,
        validate_embeddings=False,
    )

    with _logfire_span(
        "retrieval.search_structured_metadata_bm25",
        query=query,
        field=field,
        top_k=top_k,
        vector_db=manager.provider_name,
        category=category,
        exclude_deprecated=exclude_deprecated,
        entity=entity,
    ):
        matched_points = manager.bm25_search(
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

        db_mgr = mysql_manager or MySQLMetadataManager()
        return _hydrate_vector_hits(matched_points, db_mgr)


def build_augmented_llm_context(
    query: str,
    top_k: int = 5,
    prefer_fallback: bool = False,
    collection_name: Optional[str] = None,
    vector_store: Optional[Any] = None,
    vector_store_manager: Optional[BaseVectorStoreManager] = None,
    vector_db_provider: Optional[str] = None,
    mysql_manager: Optional[MySQLMetadataManager] = None,
    category: Optional[str] = None,
    exclude_deprecated: bool = False,
    entity: Optional[str] = None,
    metadata_filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Retrieve top semantic matches and construct an uncorrupted, ready-to-prompt LLM context block."""
    hits = retrieve_similar_chunks(
        query=query,
        top_k=top_k,
        prefer_fallback=prefer_fallback,
        collection_name=collection_name,
        vector_store=vector_store,
        vector_store_manager=vector_store_manager,
        vector_db_provider=vector_db_provider,
        mysql_manager=mysql_manager,
        category=category,
        exclude_deprecated=exclude_deprecated,
        entity=entity,
        metadata_filters=metadata_filters,
    )

    context_blocks: List[str]=[]
    matched_table_ids: List[str]=[]
    matched_formula_ids: List[str]=[]
    matched_image_ids: List[str]=[]

    for hit in hits:
        formatted_block=hit.get("formatted_context_for_llm")
        if formatted_block:
            context_blocks.append(formatted_block)

        if hit.get("table_id"):
            matched_table_ids.append(hit["table_id"])
        if hit.get("formula_id"):
            matched_formula_ids.append(hit["formula_id"])
        if hit.get("image_id"):
            matched_image_ids.append(hit["image_id"])

    llm_context_string="\n---\n".join(context_blocks)
    return {
        "llm_context_string": llm_context_string,
        "hits": hits,
        "matched_table_ids": matched_table_ids,
        "matched_formula_ids": matched_formula_ids,
        "matched_image_ids": matched_image_ids,
    }


# ==============================================================================
# CLI ENTRY POINT
# ==============================================================================


def build_cli_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ingestion, wiping, index maintenance, and retrieval testing."""
    parser=argparse.ArgumentParser(
        description="Neurodivergent Education & Developmental Neuroscience RAG Ingestion Engine (Summary-Indexed Qdrant/Weaviate + MySQL Lookup)"
    )
    parser.add_argument(
        "--vector-db",
        "--provider",
        type=str,
        default=None,
        choices=["qdrant", "weaviate"],
        help="Vector database provider override ('qdrant' or 'weaviate'). Defaults to .env VECTOR_DB_PROVIDER.",
    )
    parser.add_argument(
        "--data-dir",
        "-d",
        type=str,
        default=getattr(settings, "DATA_DIR", "DATA"),
        help="Directory containing documents to ingest recursively (default: DATA)",
    )
    parser.add_argument(
        "--file",
        "-f",
        type=str,
        default=None,
        help="Single file to ingest instead of directory",
    )
    parser.add_argument(
        "--collection",
        "-c",
        type=str,
        default=None,
        help="Target vector collection/index name override (defaults to QDRANT_COLLECTION or WEAVIATE_COLLECTION)",
    )
    parser.add_argument(
        "--database",
        "--db",
        type=str,
        default=None,
        help="Target MySQL database name override (default: settings.MYSQL_DATABASE / rag_metadata)",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Explicit SQLAlchemy database URL override (e.g. sqlite:///custom.db or mysql+pymysql://...)",
    )
    parser.add_argument(
        "--wipe",
        "-w",
        action="store_true",
        help="Wipe target vector collection and MySQL database (wipes only if no source target is specified, otherwise wipes before ingesting)",
    )
    parser.add_argument(
        "--wipe-only",
        action="store_true",
        help="Wipe target vector collection and MySQL database without performing ingestion",
    )
    parser.add_argument(
        "--wipe-qdrant-only",
        "--wipe-vector-only",
        "--wipe-weaviate-only",
        dest="wipe_qdrant_only",
        action="store_true",
        help="Wipe and recreate ONLY the target vector collection (--collection) without touching MySQL",
    )
    parser.add_argument(
        "--wipe-mysql-only",
        action="store_true",
        help="Wipe ONLY the target MySQL/SQLite relational tables (--database/--db-url) without touching the vector DB",
    )
    parser.add_argument(
        "--recreate-indexes",
        action="store_true",
        help="Ensure/rebuild payload indexes or schema properties on the target collection without deleting vectors",
    )
    parser.add_argument(
        "--sub-dir",
        "--subdir",
        "-s",
        type=str,
        default=None,
        help="Target a specific subdirectory inside the data directory (e.g. 'true_data', 'finetunes')",
    )
    parser.add_argument(
        "--max-files",
        "-m",
        type=int,
        default=None,
        help="Maximum number of files to process",
    )
    parser.add_argument(
        "--fallout",
        action="store_true",
        help="Use fallout/fallback model ('jina-embeddings-v4') instead of primary ('gemini-embedding-2')",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="Disable recursive scanning of child directories",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Run test retrieval query after ingestion or standalone",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=getattr(settings, "RETRIEVAL_TOP_K", 5),
        help="Number of top semantic matches to retrieve when --query is specified",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filter retrieval query by structured category tag",
    )
    parser.add_argument(
        "--neurotype",
        action="append",
        default=None,
        help="Filter retrieval query by one or more neurotypes (repeatable or comma-separated, e.g. --neurotype Autism,ADHD)",
    )
    parser.add_argument(
        "--age-band",
        type=str,
        default=None,
        help="Filter retrieval query by normalized age band (e.g. 2-6, 6-12)",
    )
    parser.add_argument(
        "--cognitive-domain",
        action="append",
        default=None,
        help="Filter retrieval query by one or more cognitive domains (repeatable or comma-separated, e.g. --cognitive-domain 'Working Memory','Inhibitory Control')",
    )
    parser.add_argument(
        "--support-focus",
        type=str,
        default=None,
        help="Filter retrieval query by support focus (e.g. Scaffolding, 'Process Art')",
    )
    parser.add_argument(
        "--audience",
        type=str,
        default=None,
        help="Filter retrieval query by intended audience (Caregiver, Educator, Clinician, Researcher)",
    )
    parser.add_argument(
        "--doc-type",
        type=str,
        default=None,
        help="Filter retrieval query by document type (e.g. 'Research Notes', 'Reflection Prompt')",
    )
    parser.add_argument(
        "--exclude-deprecated",
        action="store_true",
        help="Filter out deprecated chunks from retrieval results",
    )
    parser.add_argument(
        "--entity",
        type=str,
        default=None,
        help="Filter retrieval query by extracted entity tag",
    )
    parser.add_argument(
        "--no-tagging",
        action="store_true",
        help="Disable lightweight LLM tagging during ingestion",
    )
    parser.add_argument(
        "--no-prepending",
        action="store_true",
        help="Disable prepending metadata to chunk text before embedding",
    )
    return parser


def _parse_cli_metadata_filters(args: argparse.Namespace) -> Dict[str, Any]:
    """Build structured vector metadata filter dict from CLI arguments."""
    def _expand_multi(raw_vals: Optional[Sequence[str]]) -> Optional[Any]:
        if not raw_vals:
            return None
        items = [part.strip() for v in raw_vals for part in v.split(",") if part.strip()]
        if not items:
            return None
        return items[0] if len(items) == 1 else items

    cli_filters: Dict[str, Any] = {}
    nt_filter = _expand_multi(args.neurotype)
    if nt_filter:
        cli_filters["neurotypes"] = nt_filter
    if args.age_band:
        cli_filters["age_band"] = args.age_band
    cd_filter = _expand_multi(args.cognitive_domain)
    if cd_filter:
        cli_filters["cognitive_domains"] = cd_filter
    if args.support_focus:
        cli_filters["support_focus"] = args.support_focus
    if args.audience:
        cli_filters["audience"] = args.audience
    if args.doc_type:
        cli_filters["doc_type"] = args.doc_type
    return cli_filters


def main(argv: Optional[Sequence[str]]=None) -> None:
    """CLI entry point for running ingestion, storage wiping, index creation, and retrieval from terminal."""
    arg_list=list(argv) if argv is not None else sys.argv[1:]
    parser=build_cli_parser()
    args=parser.parse_args(arg_list)

    db_mgr = MySQLMetadataManager(
        database_url=args.db_url, database_name=args.database)
    manager = create_vector_store_manager(
        provider=args.vector_db,
        collection_name=args.collection,
        prefer_fallback=args.fallout,
        ensure_collection_exists=False,
    )
    target_collection = manager.collection_name
    active_provider = manager.provider_name

    try:
        # Determine if this invocation is a standalone maintenance or query operation
        explicit_data_dir = any(arg in arg_list for arg in ("--data-dir", "-d"))
        explicit_ingest_target = (
            explicit_data_dir
            or bool(args.file)
            or bool(args.sub_dir)
            or (args.max_files is not None)
        )
        wipe_only = args.wipe_only or (args.wipe and not explicit_ingest_target)
        query_only = bool(args.query) and not explicit_ingest_target and not (
            wipe_only or args.wipe_qdrant_only or args.wipe_mysql_only or args.recreate_indexes
        )

        if args.recreate_indexes:
            indexed_fields = manager.ensure_indexes(collection_name=target_collection)
            print(f"\n--- {active_provider.upper()} INDEXES / SCHEMA VERIFIED/RECREATED ---")
            print(json.dumps({
                "vector_db": active_provider,
                "collection": target_collection,
                "indexes": indexed_fields,
            }, indent=2))
            if not explicit_ingest_target and not args.query and not (wipe_only or args.wipe_qdrant_only or args.wipe_mysql_only):
                return

        if args.wipe_qdrant_only:
            manager.wipe_collection(collection_name=target_collection)
            print(f"\n--- {active_provider.upper()} COLLECTION WIPE SUMMARY ---")
            print(json.dumps({
                "status": "success",
                "vector_db": active_provider,
                "collection_wiped": target_collection,
            }, indent=2))
            if not explicit_ingest_target and not args.query and not args.wipe_mysql_only:
                return

        if args.wipe_mysql_only:
            mysql_stats = db_mgr.wipe_all_data()
            print("\n--- MYSQL RELATIONAL WIPE SUMMARY ---")
            print(json.dumps({"status": "success",
                  "mysql_deleted": mysql_stats}, indent=2))
            if not explicit_ingest_target and not args.query:
                return

        if wipe_only:
            wipe_result = wipe_all_storage(
                collection_name=target_collection,
                mysql_manager=db_mgr,
                vector_store_manager=manager,
            )
            print("\n--- STORAGE WIPE SUMMARY ---")
            print(json.dumps(wipe_result, indent=2))
            if not args.query:
                return
        elif args.file:
            if args.wipe:
                wipe_all_storage(
                    collection_name=target_collection,
                    mysql_manager=db_mgr,
                    vector_store_manager=manager,
                )
            res = ingest_file(
                file_path=args.file,
                prefer_fallback=args.fallout,
                collection_name=target_collection,
                mysql_manager=db_mgr,
                vector_store_manager=manager,
                enable_metadata_prepending=not args.no_prepending,
                enable_llm_tagging=not args.no_tagging,
            )
            print("\n--- FILE INGESTION SUMMARY ---")
            print(json.dumps(res.model_dump(), indent=2))
        elif not query_only:
            summary = ingest_directory(
                directory_path=args.data_dir,
                sub_dir=args.sub_dir,
                max_files=args.max_files,
                wipe=args.wipe,
                recursive=not args.non_recursive,
                prefer_fallback=args.fallout,
                collection_name=target_collection,
                mysql_manager=db_mgr,
                vector_store_manager=manager,
                enable_metadata_prepending=not args.no_prepending,
                enable_llm_tagging=not args.no_tagging,
            )
            print("\n--- DIRECTORY INGESTION SUMMARY ---")
            print(json.dumps(summary.model_dump(), indent=2))

        if args.query:
            cli_filters = _parse_cli_metadata_filters(args)

            print(f"\n--- TESTING RETRIEVAL ({active_provider.upper()}) FOR QUERY: '{args.query}' ---")
            augmented = build_augmented_llm_context(
                query=args.query,
                top_k=args.top_k,
                prefer_fallback=args.fallout,
                collection_name=target_collection,
                vector_store_manager=manager,
                mysql_manager=db_mgr,
                category=args.category,
                exclude_deprecated=args.exclude_deprecated,
                entity=args.entity,
                metadata_filters=cli_filters or None,
            )
            print("\n--- GENERATED LLM CONTEXT ---")
            print(augmented["llm_context_string"])
    finally:
        manager.close()


if __name__ == "__main__":
    main()
