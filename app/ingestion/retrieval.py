"""Query-time vector retrieval (dense & BM25) and relational SQL artifact hydration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from app.config import settings
from app.ingestion.sql_store import (
    ExtractedTableRecord,
    MySQLMetadataManager,
    _compute_document_id,
)
from app.ingestion.vector_stores import BaseVectorStoreManager, create_vector_store_manager


def _normalize_hit(hit: Any) -> Tuple[Any, float, Dict[str, Any]]:
    if isinstance(hit, tuple) and len(hit) == 2 and isinstance(hit[0], Document):
        doc, score = hit
        payload = dict(doc.metadata or {})
        hit_id = payload.pop("_id", None) or payload.get("chunk_id")
        payload.pop("_collection_name", None)
        return hit_id, score, payload
    return (
        getattr(hit, "id", None),
        getattr(hit, "score", 0.0),
        dict(getattr(hit, "payload", None) or {}),
    )


def _hydrate_vector_hits(
    hits: Sequence[Any],
    db_mgr: MySQLMetadataManager,
) -> List[Dict[str, Any]]:
    """Hydrate vector hits with intact SQL artifacts (tables, formulas, images, or chunk records)."""
    results: List[Dict[str, Any]] = []
    for hit in hits:
        hit_id, score, payload = _normalize_hit(hit)
        content_type = payload.get("content_type", "text")
        raw_text = payload.get("raw_text") or payload.get("text", "")
        neurotypes = payload.get("neurotypes") or (
            [payload["neurotype"]] if payload.get("neurotype") else []
        )
        cog_domains = payload.get("cognitive_domains") or (
            [payload["cognitive_domain"]] if payload.get("cognitive_domain") else []
        )
        item: Dict[str, Any] = {
            "hit_id": hit_id,
            "score": score,
            "content_type": content_type,
            "document_id": payload.get("document_id"),
            "source_file": payload.get("source_file", ""),
            "source_folder": payload.get("source_folder"),
            "page_numbers": payload.get("page_numbers", []),
            "model_used": payload.get("model_used"),
            "timestamp": payload.get("timestamp"),
            "summary": payload.get("summary"),
            "table_summary": payload.get("table_summary"),
            "image_summary": payload.get("image_summary"),
            "prepended_metadata_header": payload.get("prepended_metadata_header"),
            "structured_metadata_text": payload.get("structured_metadata_text"),
            "age_band": payload.get("age_band"),
            "neurotypes": neurotypes,
            "cognitive_domains": cog_domains,
            "support_focus": payload.get("support_focus"),
            "audience": payload.get("audience"),
            "doc_type": payload.get("doc_type"),
            "category": payload.get("category"),
            "is_deprecated": payload.get("is_deprecated", False),
            "entities": payload.get("entities", []),
            "evidence_source": payload.get("evidence_source"),
            "section_path": payload.get("section_path"),
            "prev_chunk_id": payload.get("prev_chunk_id"),
            "next_chunk_id": payload.get("next_chunk_id"),
            "parent_chunk_id": payload.get("parent_chunk_id"),
            "related_chunk_ids": payload.get("related_chunk_ids", []),
            "docling_self_refs": payload.get("docling_self_refs", []),
            "docling_parent_refs": payload.get("docling_parent_refs", []),
            "docling_child_refs": payload.get("docling_child_refs", []),
            "docling_labels": payload.get("docling_labels", []),
            "raw_text": raw_text,
        }

        if content_type == "table_summary" or payload.get("table_id"):
            tid = payload.get("table_id") or payload.get("chunk_id")
            rec = db_mgr.get_table_by_id(tid) if tid else None
            item["table_id"] = tid
            item["caption"] = payload.get("caption")
            if rec:
                item.update({
                    "intact_table_markdown": rec["markdown"],
                    "intact_table_data_rows": rec["data_rows"],
                    "intact_table_html": rec["html"],
                    "num_rows": rec["num_rows"],
                    "num_cols": rec["num_cols"],
                })
                cap = f" ({rec['caption']})" if rec.get("caption") else ""
                item["formatted_context_for_llm"] = f"### [INTACT TABLE] {tid}{cap}\n{rec['markdown']}\n"
            else:
                item["formatted_context_for_llm"] = (
                    f"### [TABLE SUMMARY] {tid}\n{payload.get('summary') or raw_text}\n"
                )
        elif content_type == "formula_summary" or payload.get("formula_id"):
            fid = payload.get("formula_id") or payload.get("chunk_id")
            rec = db_mgr.get_formula_by_id(fid) if fid else None
            item["formula_id"] = fid
            if rec:
                item["latex"] = rec["latex"]
                item["context"] = rec.get("context")
                ctx = f" (Context: {rec['context']})" if rec.get("context") else ""
                item["formatted_context_for_llm"] = f"### [LATEX FORMULA] {fid}{ctx}\n{rec['latex']}\n"
            else:
                item["latex"] = payload.get("latex", "")
                item["formatted_context_for_llm"] = (
                    f"### [LATEX FORMULA] {fid}\n{payload.get('latex') or raw_text}\n"
                )
        elif content_type == "image_summary" or payload.get("image_id"):
            iid = payload.get("image_id") or payload.get("chunk_id")
            rec = db_mgr.get_image_by_id(iid) if iid else None
            item["image_id"] = iid
            item["caption"] = payload.get("caption")
            if rec:
                item.update({
                    "label": rec["label"],
                    "saved_path": rec["saved_path"],
                    "base64_uri": rec["base64_uri"],
                    "description": rec.get("description"),
                })
                vis = rec.get("description") or rec.get("summary", "")
                item["formatted_context_for_llm"] = (
                    f"### [IMAGE ELEMENT] {iid} ({rec['label']})\n"
                    f"Caption: {rec.get('caption', 'None')}\n"
                    f"Visual Description: {vis}\n"
                    f"Summary: {rec.get('summary', '')}\n"
                )
            else:
                if payload.get("base64_uri"):
                    item["base64_uri"] = payload["base64_uri"]
                vis = payload.get("description") or payload.get("summary") or raw_text
                item["formatted_context_for_llm"] = (
                    f"### [IMAGE SUMMARY] {iid}\nVisual Description: {vis}\n"
                )
        else:
            cid = payload.get("chunk_id", str(hit_id))
            chunk_rec = None
            if any(
                k not in payload
                for k in ("contextualized_text", "summary", "domain_terminology", "prepended_metadata_header")
            ):
                try:
                    chunk_rec = db_mgr.get_chunk_by_id(cid)
                except Exception:
                    chunk_rec = None
            summary_val = payload.get("summary") or (chunk_rec.get("summary") if chunk_rec else None)
            ctx_text = (
                payload.get("contextualized_text")
                or (chunk_rec.get("contextualized_text") if chunk_rec else None)
                or raw_text
            )
            for k in ("prepended_metadata_header", "table_summary", "image_summary", "source_folder"):
                if not item.get(k) and chunk_rec:
                    item[k] = chunk_rec.get(k)
            item.update({
                "chunk_id": cid,
                "summary": summary_val,
                "contextualized_text": ctx_text,
                "headings": payload.get("headings") or (chunk_rec.get("headings", []) if chunk_rec else []),
                "domain_terminology": payload.get("domain_terminology")
                or (chunk_rec.get("domain_terminology", []) if chunk_rec else []),
                "related_tables": [],
            })
            valid_pages = [int(p) for p in (item.get("page_numbers") or []) if p is not None]
            if item.get("source_file") and valid_pages:
                doc_id = item.get("document_id") or _compute_document_id(item["source_file"])
                with db_mgr.get_session() as session:
                    tbls = (
                        session.query(ExtractedTableRecord)
                        .filter(
                            ExtractedTableRecord.document_id == doc_id,
                            ExtractedTableRecord.page_no.in_(valid_pages),
                        )
                        .all()
                    )
                    item["related_tables"] = [
                        {"table_id": t.table_id, "caption": t.caption, "markdown": t.markdown}
                        for t in tbls
                    ]

            tag_parts = []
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
                val = item.get(key)
                if isinstance(val, (list, tuple)) and val:
                    tag_parts.append(f"{label}: {', '.join(str(v) for v in val)}")
                elif val not in (None, ""):
                    tag_parts.append(f"{label}: {val}")
            if item.get("is_deprecated") is not None:
                tag_parts.append(f"Deprecated: {item['is_deprecated']}")
            meta_line = f"[{' | '.join(tag_parts)}]\n" if tag_parts else ""
            sum_line = f"Summary: {summary_val}\n" if summary_val else ""
            item["formatted_context_for_llm"] = f"### [PASSAGE] {cid}\n{meta_line}{sum_line}{ctx_text}\n"

        results.append(item)
    return results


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
    """Run dense semantic search on the active vector DB and hydrate intact SQL records."""
    if top_k <= 0 or not query or not query.strip():
        return []
    active_fallback = prefer_fallback or getattr(settings, "USE_FALLOUT_MODEL", False)
    owns_manager = vector_store_manager is None and vector_store is None
    manager = create_vector_store_manager(
        provider=vector_db_provider,
        vector_store_manager=vector_store_manager,
        vector_store=vector_store,
        collection_name=collection_name,
        prefer_fallback=active_fallback,
        ensure_collection_exists=False,
        validate_embeddings=True,
    )
    try:
        hits = manager.similarity_search(
            query=query,
            top_k=top_k,
            category=category,
            exclude_deprecated=exclude_deprecated,
            entity=entity,
            metadata_filters=metadata_filters,
        )
        return _hydrate_vector_hits(hits, mysql_manager or MySQLMetadataManager())
    finally:
        if owns_manager:
            manager.close()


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
    """Run native BM25 lexical search over structured metadata and hydrate SQL records."""
    if top_k <= 0 or not query or not query.strip():
        return []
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
        hits = manager.bm25_search(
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
        return _hydrate_vector_hits(hits, mysql_manager or MySQLMetadataManager())
    finally:
        if owns_manager:
            manager.close()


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
    """Retrieve semantic matches and assemble an LLM-ready hydrated context string."""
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
    return {
        "llm_context_string": "\n---\n".join(
            h["formatted_context_for_llm"] for h in hits if h.get("formatted_context_for_llm")
        ),
        "hits": hits,
        "matched_table_ids": [h["table_id"] for h in hits if h.get("table_id")],
        "matched_formula_ids": [h["formula_id"] for h in hits if h.get("formula_id")],
        "matched_image_ids": [h["image_id"] for h in hits if h.get("image_id")],
    }
