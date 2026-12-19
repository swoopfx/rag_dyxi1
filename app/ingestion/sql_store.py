"""Relational SQL storage (MySQL with automatic SQLite fallback) for RAG metadata and intact artifacts.

Stores:
- `DocumentMetadataRecord` (`rag_document_metadata`): root document registry
- `ExtractedTableRecord` (`rag_extracted_tables`): intact Markdown/HTML/JSON tables
- `ExtractedImageRecord` (`rag_extracted_images`): figures, captions, Vision descriptions, base64 URIs
- `ExtractedFormulaRecord` (`rag_extracted_formulas`): exact LaTeX equations
- `ChunkMetadataRecord` (`rag_chunk_metadata`): 3-layer chunk metadata & raw text linked via UUID5 point IDs
"""

from __future__ import annotations

import contextlib
import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Union
import uuid

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

import sqlalchemy
from sqlalchemy import BigInteger, Boolean, Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app import instrument_sqlalchemy_engine
from app.config import settings
from app.ingestion.chunking.chunker import ProcessedChunk
from app.ingestion.loader.load import MultimodalDocument
from app.ingestion.vector_stores import logfire_span, to_valid_uuid

Base = declarative_base()


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _compute_document_id(path_or_name: Union[str, Path]) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(Path(path_or_name).resolve())))


def _safe_json_load(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def _redact_db_url(db_url: str) -> str:
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", str(db_url))


class DocumentMetadataRecord(Base):
    """Root document registry table (`rag_document_metadata`)."""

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
    created_at = Column(DateTime, default=_utc_now, nullable=False)


class ExtractedTableRecord(Base):
    """Intact structured tables indexed by `table_id` (`rag_extracted_tables`)."""

    __tablename__ = settings.TABLE_NAME_TABLES

    id = Column(Integer, primary_key=True, autoincrement=True)
    table_id = Column(String(128), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    table_index = Column(Integer, nullable=False)
    page_no = Column(Integer, nullable=True)
    caption = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)
    markdown = Column(Text, nullable=False)
    html = Column(Text, nullable=True)
    data_rows_json = Column(Text, nullable=True)
    num_rows = Column(Integer, default=0)
    num_cols = Column(Integer, default=0)
    bbox_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utc_now, nullable=False)


class ExtractedImageRecord(Base):
    """Extracted figures/diagrams indexed by `image_id` (`rag_extracted_images`)."""

    __tablename__ = settings.TABLE_NAME_IMAGES

    id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(String(128), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    image_index = Column(Integer, nullable=False)
    page_no = Column(Integer, nullable=True)
    caption = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)
    label = Column(String(64), default="picture", nullable=False)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    format = Column(String(32), default="PNG", nullable=False)
    saved_path = Column(String(1024), nullable=True)
    base64_uri = Column(Text, nullable=True)
    bbox_json = Column(Text, nullable=True)
    annotations_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utc_now, nullable=False)


class ExtractedFormulaRecord(Base):
    """Exact LaTeX formulas indexed by `formula_id` (`rag_extracted_formulas`)."""

    __tablename__ = settings.TABLE_NAME_FORMULAS

    id = Column(Integer, primary_key=True, autoincrement=True)
    formula_id = Column(String(128), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    formula_index = Column(Integer, nullable=False)
    page_no = Column(Integer, nullable=True)
    latex = Column(Text, nullable=False)
    context = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)
    bbox_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utc_now, nullable=False)


class ChunkMetadataRecord(Base):
    """3-layer chunk metadata & raw text linked to vector point UUIDs (`rag_chunk_metadata`)."""

    __tablename__ = settings.TABLE_NAME_CHUNKS

    id = Column(Integer, primary_key=True, autoincrement=True)
    chunk_id = Column(String(255), unique=True, index=True, nullable=False)
    document_id = Column(String(128), index=True, nullable=False)
    qdrant_point_id = Column(String(64), index=True, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    # Layer 1 — Semantic embedding signals
    summary = Column(Text, nullable=True)
    table_summary = Column(Text, nullable=True)
    image_summary = Column(Text, nullable=True)
    contextualized_text = Column(Text, nullable=True)
    headings_json = Column(Text, nullable=True)
    domain_terminology_json = Column(Text, nullable=True)
    prepended_metadata_header = Column(Text, nullable=True)
    # Layer 2 — Structured metadata
    age_band = Column(String(64), index=True, nullable=True)
    neurotypes_json = Column(Text, nullable=True)
    cognitive_domains_json = Column(Text, nullable=True)
    support_focus = Column(String(128), index=True, nullable=True)
    audience = Column(String(64), index=True, nullable=True)
    doc_type = Column(String(128), index=True, nullable=True)
    category = Column(String(128), index=True, nullable=True)
    is_deprecated = Column(Boolean, default=False, index=True, nullable=False)
    structured_metadata_text = Column(Text, nullable=True)
    # Layer 3 — Traceability, evidence & Docling relationships
    source_file = Column(String(1024), nullable=True)
    source_folder = Column(String(255), index=True, nullable=True)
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
    created_at = Column(DateTime, default=_utc_now, nullable=False)


class MySQLMetadataManager:
    """Relational store for intact multimodal artifacts and 3-layer chunk records (MySQL + SQLite fallback)."""

    _LEGACY_CHUNK_COLUMNS = (
        "branch",
        "year",
        "quarter",
        "department",
        "neurotype",
        "cognitive_domain",
        "attributes_json",
    )

    def __init__(
        self,
        database_url: Optional[str] = None,
        database_name: Optional[str] = None,
    ):
        self.mysql_url = database_url or settings.get_mysql_url(database_name=database_name)
        self.sqlite_url = getattr(
            settings, "SQLITE_FALLBACK_URL", "sqlite:///rag_nontextual_metadata.db"
        )
        self.engine = None
        self.is_sqlite_fallback = False
        self._init_engine()
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)

    def _init_engine(self) -> None:
        try:
            logger.info(f"Connecting to SQL metadata store: {_redact_db_url(self.mysql_url)}")
            engine = create_engine(self.mysql_url, pool_pre_ping=True, pool_recycle=3600)
            with engine.connect() as conn:
                conn.execute(sqlalchemy.text("SELECT 1"))
            self.engine = engine
            self.is_sqlite_fallback = False
        except Exception as exc:
            logger.warning(
                f"MySQL unreachable ({exc}). Falling back to SQLite: {_redact_db_url(self.sqlite_url)}"
            )
            self.engine = create_engine(self.sqlite_url)
            self.is_sqlite_fallback = True

        instrument_sqlalchemy_engine(self.engine)
        Base.metadata.create_all(self.engine)
        self._sync_schema_columns()

    def _sync_schema_columns(self) -> None:
        """Migrate pre-existing tables in-place: drop legacy columns, add missing ones, ensure indexes."""
        inspector = sqlalchemy.inspect(self.engine)
        dialect = self.engine.dialect.name
        q = "`" if dialect == "mysql" else '"'
        chunk_table = ChunkMetadataRecord.__tablename__
        legacy_indexes = {
            "idx_chunk_branch_year",
            "idx_chunk_department",
            *(f"ix_{chunk_table}_{c}" for c in self._LEGACY_CHUNK_COLUMNS),
        }

        for table_name, table_obj in Base.metadata.tables.items():
            if not inspector.has_table(table_name):
                continue

            existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
            existing_idxs = {i["name"] for i in inspector.get_indexes(table_name) if i.get("name")}

            if table_name == chunk_table:
                for idx_name in existing_idxs & legacy_indexes:
                    try:
                        stmt = (
                            f"ALTER TABLE {q}{table_name}{q} DROP INDEX {q}{idx_name}{q}"
                            if dialect == "mysql"
                            else f"DROP INDEX IF EXISTS {q}{idx_name}{q}"
                        )
                        with self.engine.begin() as conn:
                            conn.execute(sqlalchemy.text(stmt))
                    except Exception:
                        pass

                for col_name in self._LEGACY_CHUNK_COLUMNS:
                    if col_name in existing_cols:
                        try:
                            with self.engine.begin() as conn:
                                conn.execute(
                                    sqlalchemy.text(
                                        f"ALTER TABLE {q}{table_name}{q} DROP COLUMN {q}{col_name}{q}"
                                    )
                                )
                        except Exception as exc:
                            logger.warning(f"Could not drop legacy column '{col_name}': {exc}")

            for col in table_obj.columns:
                if col.name in existing_cols:
                    continue
                sql_type = col.type.compile(dialect=self.engine.dialect)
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
                with self.engine.begin() as conn:
                    conn.execute(
                        sqlalchemy.text(
                            f"ALTER TABLE {q}{table_name}{q} ADD COLUMN {q}{col.name}{q} {sql_type}{default_clause}"
                        )
                    )

            refreshed_idxs = {i["name"] for i in inspector.get_indexes(table_name) if i.get("name")}
            for idx in table_obj.indexes:
                if idx.name and idx.name not in refreshed_idxs:
                    try:
                        idx.create(bind=self.engine)
                    except Exception:
                        pass

    @contextlib.contextmanager
    def get_session(self):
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
        """Upsert document metadata and intact tables, images, and LaTeX formulas."""
        doc_id = _compute_document_id(doc.file_path or doc.file_name)
        with logfire_span(
            "mysql.store_nontextual",
            document_id=doc_id,
            file_name=doc.file_name,
            tables_count=len(doc.tables),
            images_count=len(doc.images),
            formulas_count=len(doc.formulas),
        ):
            with self.get_session() as session:
                existing = (
                    session.query(DocumentMetadataRecord)
                    .filter(DocumentMetadataRecord.document_id == doc_id)
                    .first()
                )
                if existing:
                    existing.tables_count = len(doc.tables)
                    existing.images_count = len(doc.images)
                    existing.formulas_count = len(doc.formulas)
                    existing.num_pages = doc.num_pages
                    existing.extra_metadata_json = json.dumps(doc.metadata)
                    for model in (ExtractedTableRecord, ExtractedImageRecord, ExtractedFormulaRecord):
                        session.query(model).filter(model.document_id == doc_id).delete()
                else:
                    session.add(
                        DocumentMetadataRecord(
                            document_id=doc_id,
                            file_path=str(doc.file_path or doc.file_name),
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
                    )

                for tbl in doc.tables:
                    session.add(
                        ExtractedTableRecord(
                            table_id=f"{doc_id}#table_{tbl.index:03d}",
                            document_id=doc_id,
                            table_index=tbl.index,
                            page_no=tbl.page_no,
                            caption=tbl.caption,
                            summary=tbl.generate_summary(),
                            markdown=tbl.markdown,
                            html=tbl.html,
                            data_rows_json=json.dumps(tbl.data_rows) if tbl.data_rows else None,
                            num_rows=tbl.num_rows,
                            num_cols=tbl.num_cols,
                            bbox_json=json.dumps(tbl.bbox.model_dump()) if tbl.bbox else None,
                        )
                    )

                for img in doc.images:
                    session.add(
                        ExtractedImageRecord(
                            image_id=f"{doc_id}#image_{img.index:03d}",
                            document_id=doc_id,
                            image_index=img.index,
                            page_no=img.page_no,
                            caption=img.caption,
                            description=getattr(img, "description", None),
                            summary=img.generate_summary(use_vision=True),
                            label=img.label or "picture",
                            width=img.width,
                            height=img.height,
                            format=img.format,
                            saved_path=img.saved_path,
                            base64_uri=img.base64_uri,
                            bbox_json=json.dumps(img.bbox.model_dump()) if img.bbox else None,
                            annotations_json=json.dumps(img.annotations) if img.annotations else None,
                        )
                    )

                for f in doc.formulas:
                    session.add(
                        ExtractedFormulaRecord(
                            formula_id=f"{doc_id}#formula_{f.index:03d}",
                            document_id=doc_id,
                            formula_index=f.index,
                            page_no=f.page_no,
                            latex=f.latex,
                            context=f.context,
                            summary=f.generate_summary(),
                            bbox_json=json.dumps(f.bbox.model_dump()) if f.bbox else None,
                        )
                    )

            return {
                "document_id": doc_id,
                "tables_count": len(doc.tables),
                "images_count": len(doc.images),
                "formulas_count": len(doc.formulas),
                "db_engine": "sqlite" if self.is_sqlite_fallback else "mysql",
            }

    def store_document_chunks(self, document_id: str, chunks: Sequence[ProcessedChunk]) -> int:
        """Persist 3-layer chunk records linked by `qdrant_point_id` (`UUID5(NAMESPACE_DNS, chunk_id)`)."""
        if not chunks:
            return 0
        with logfire_span("mysql.store_chunks", document_id=document_id, chunks_count=len(chunks)):
            with self.get_session() as session:
                session.query(ChunkMetadataRecord).filter(
                    ChunkMetadataRecord.document_id == document_id
                ).delete()
                for chunk in chunks:
                    meta = chunk.metadata
                    session.add(
                        ChunkMetadataRecord(
                            chunk_id=chunk.chunk_id[:255],
                            document_id=document_id,
                            qdrant_point_id=to_valid_uuid(chunk.chunk_id),
                            chunk_index=chunk.index,
                            summary=meta.summary,
                            table_summary=meta.table_summary,
                            image_summary=meta.image_summary,
                            contextualized_text=chunk.contextualized_text,
                            headings_json=json.dumps(meta.headings or []),
                            domain_terminology_json=json.dumps(meta.domain_terminology or []),
                            prepended_metadata_header=meta.prepended_metadata_header,
                            age_band=meta.age_band,
                            neurotypes_json=json.dumps(meta.neurotypes or []),
                            cognitive_domains_json=json.dumps(meta.cognitive_domains or []),
                            support_focus=meta.support_focus,
                            audience=meta.audience,
                            doc_type=meta.doc_type,
                            category=meta.category,
                            is_deprecated=bool(meta.is_deprecated),
                            structured_metadata_text=meta.to_structured_metadata_text(),
                            source_file=meta.source_file,
                            source_folder=meta.source_folder,
                            page_numbers_json=json.dumps(meta.page_numbers or []),
                            entities_json=json.dumps(meta.entities or []),
                            evidence_source=meta.evidence_source,
                            section_path=meta.section_path
                            or (" > ".join(meta.headings) if meta.headings else None),
                            prev_chunk_id=meta.prev_chunk_id,
                            next_chunk_id=meta.next_chunk_id,
                            parent_chunk_id=meta.parent_chunk_id,
                            related_chunk_ids_json=json.dumps(meta.related_chunk_ids or []),
                            docling_refs_json=json.dumps({
                                "self_refs": list(meta.docling_self_refs),
                                "parent_refs": list(meta.docling_parent_refs),
                                "child_refs": list(meta.docling_child_refs),
                                "labels": list(meta.docling_labels),
                            }),
                            raw_text=chunk.text,
                        )
                    )
        return len(chunks)

    def get_table_by_id(self, table_id: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            rec = (
                session.query(ExtractedTableRecord)
                .filter(ExtractedTableRecord.table_id == table_id)
                .first()
            )
            if not rec:
                return None
            return {
                "table_id": rec.table_id,
                "document_id": rec.document_id,
                "caption": rec.caption,
                "summary": rec.summary,
                "markdown": rec.markdown,
                "html": rec.html,
                "data_rows": _safe_json_load(rec.data_rows_json, []),
                "num_rows": rec.num_rows,
                "num_cols": rec.num_cols,
                "page_no": rec.page_no,
            }

    def get_formula_by_id(self, formula_id: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            rec = (
                session.query(ExtractedFormulaRecord)
                .filter(ExtractedFormulaRecord.formula_id == formula_id)
                .first()
            )
            if not rec:
                return None
            return {
                "formula_id": rec.formula_id,
                "document_id": rec.document_id,
                "latex": rec.latex,
                "context": rec.context,
                "summary": rec.summary,
                "page_no": rec.page_no,
            }

    def get_image_by_id(self, image_id: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            rec = (
                session.query(ExtractedImageRecord)
                .filter(ExtractedImageRecord.image_id == image_id)
                .first()
            )
            if not rec:
                return None
            return {
                "image_id": rec.image_id,
                "document_id": rec.document_id,
                "caption": rec.caption,
                "description": rec.description,
                "summary": rec.summary,
                "label": rec.label,
                "format": rec.format,
                "saved_path": rec.saved_path,
                "base64_uri": rec.base64_uri,
                "page_no": rec.page_no,
            }

    @staticmethod
    def _chunk_record_to_dict(rec: ChunkMetadataRecord) -> Dict[str, Any]:
        docling_refs = _safe_json_load(rec.docling_refs_json, {})
        return {
            "chunk_id": rec.chunk_id,
            "document_id": rec.document_id,
            "qdrant_point_id": rec.qdrant_point_id,
            "vector_point_id": rec.qdrant_point_id,
            "chunk_index": rec.chunk_index,
            "summary": rec.summary,
            "table_summary": rec.table_summary,
            "image_summary": rec.image_summary,
            "contextualized_text": rec.contextualized_text,
            "headings": _safe_json_load(rec.headings_json, []),
            "domain_terminology": _safe_json_load(rec.domain_terminology_json, []),
            "prepended_metadata_header": rec.prepended_metadata_header,
            "age_band": rec.age_band,
            "neurotypes": _safe_json_load(rec.neurotypes_json, []),
            "cognitive_domains": _safe_json_load(rec.cognitive_domains_json, []),
            "support_focus": rec.support_focus,
            "audience": rec.audience,
            "doc_type": rec.doc_type,
            "category": rec.category,
            "is_deprecated": bool(rec.is_deprecated),
            "structured_metadata_text": rec.structured_metadata_text,
            "source_file": rec.source_file,
            "source_folder": rec.source_folder,
            "page_numbers": _safe_json_load(rec.page_numbers_json, []),
            "entities": _safe_json_load(rec.entities_json, []),
            "evidence_source": rec.evidence_source,
            "section_path": rec.section_path,
            "prev_chunk_id": rec.prev_chunk_id,
            "next_chunk_id": rec.next_chunk_id,
            "parent_chunk_id": rec.parent_chunk_id,
            "related_chunk_ids": _safe_json_load(rec.related_chunk_ids_json, []),
            "docling_self_refs": docling_refs.get("self_refs", []),
            "docling_parent_refs": docling_refs.get("parent_refs", []),
            "docling_child_refs": docling_refs.get("child_refs", []),
            "docling_labels": docling_refs.get("labels", []),
            "raw_text": rec.raw_text,
        }

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            rec = (
                session.query(ChunkMetadataRecord)
                .filter(ChunkMetadataRecord.chunk_id == chunk_id)
                .first()
            )
            return self._chunk_record_to_dict(rec) if rec else None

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
        source_folder: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        with self.get_session() as session:
            q = session.query(ChunkMetadataRecord)
            for nt in (neurotypes or ([neurotype] if neurotype else [])):
                if nt:
                    q = q.filter(ChunkMetadataRecord.neurotypes_json.contains(f'"{nt}"'))
            for cd in (cognitive_domains or ([cognitive_domain] if cognitive_domain else [])):
                if cd:
                    q = q.filter(ChunkMetadataRecord.cognitive_domains_json.contains(f'"{cd}"'))

            for col, val in (
                (ChunkMetadataRecord.age_band, age_band),
                (ChunkMetadataRecord.support_focus, support_focus),
                (ChunkMetadataRecord.audience, audience),
                (ChunkMetadataRecord.doc_type, doc_type),
                (ChunkMetadataRecord.category, category),
                (ChunkMetadataRecord.document_id, document_id),
                (ChunkMetadataRecord.evidence_source, evidence_source),
                (ChunkMetadataRecord.source_folder, source_folder),
            ):
                if val is not None:
                    q = q.filter(col == val)
            if exclude_deprecated:
                q = q.filter(ChunkMetadataRecord.is_deprecated == False)  # noqa: E712

            rows = q.order_by(ChunkMetadataRecord.chunk_index.asc()).limit(limit).all()
            return [self._chunk_record_to_dict(r) for r in rows]

    def wipe_all_data(self) -> Dict[str, int]:
        """Delete all rows across the 5 relational metadata tables."""
        with logfire_span("mysql.wipe_all_data"):
            with self.get_session() as session:
                counts = {
                    "chunks_deleted": session.query(ChunkMetadataRecord).delete(),
                    "tables_deleted": session.query(ExtractedTableRecord).delete(),
                    "formulas_deleted": session.query(ExtractedFormulaRecord).delete(),
                    "images_deleted": session.query(ExtractedImageRecord).delete(),
                    "documents_deleted": session.query(DocumentMetadataRecord).delete(),
                }
            logger.warning(f"Wiped SQL metadata tables: {counts}")
            return counts
