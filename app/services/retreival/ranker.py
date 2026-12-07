"""Semantic reranking service built on `langchain_cohere.CohereRerank`.

Provides `CohereReranker`, a direct subclass of `langchain_cohere.CohereRerank` configured
from `app.config.settings` with multimodal hit/Document text extraction, optional
Layer 1/2 metadata header prepending, `min_relevance_score` filtering, and sync/async
adapters for retrieval hit dicts (`rerank_hits` / `arerank_hits`).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from pydantic import Field, SecretStr

from app.config import settings

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DEFAULT_RERANK_MODEL = getattr(settings, "COHERE_RERANK_MODEL", "rerank-v4.0-pro")
DEFAULT_TOP_N = int(getattr(settings, "COHERE_RERANK_TOP_N", 5))
DEFAULT_MAX_TOKENS_PER_DOC = int(
    getattr(settings, "COHERE_RERANK_MAX_TOKENS_PER_DOC", 4096)
)

DEFAULT_HIT_TEXT_FIELDS: Tuple[str, ...] = (
    "formatted_context_for_llm",
    "intact_table_markdown",
    "contextualized_text",
    "raw_text",
    "text",
    "summary",
    "latex",
    "description",
    "page_content",
    "content",
)


def _default_cohere_api_key() -> Optional[SecretStr]:
    """Resolve `COHERE_API_KEY` from centralized settings or environment."""
    key = getattr(settings, "COHERE_API_KEY", None) or os.getenv("COHERE_API_KEY")
    return SecretStr(key) if key else None


# ==============================================================================
# MULTIMODAL DOCUMENT & HIT TEXT EXTRACTION
# ==============================================================================


def _format_metadata_prefix(meta: Dict[str, Any]) -> str:
    """Format concise Layer 1/2 metadata prefix when not already present in text."""
    header = meta.get("prepended_metadata_header")
    if isinstance(header, str) and header.strip():
        return header.strip()
    parts: List[str] = []
    for label, key in (
        ("Neurotypes", "neurotypes"),
        ("Age Band", "age_band"),
        ("Cognitive Domains", "cognitive_domains"),
        ("Support Focus", "support_focus"),
        ("Category", "category"),
        ("Evidence Source", "evidence_source"),
    ):
        val = meta.get(key)
        if isinstance(val, (list, tuple)) and val:
            parts.append(f"{label}: {', '.join(str(v) for v in val)}")
        elif val is not None and str(val).strip():
            parts.append(f"{label}: {str(val).strip()}")
    return f"[{' | '.join(parts)}]" if parts else ""


def _extract_document_text(
    item: Union[str, Document, Dict[str, Any]],
    text_fields: Sequence[str] = DEFAULT_HIT_TEXT_FIELDS,
    include_metadata_header: bool = True,
) -> str:
    """Convert a string, retrieval hit dict, or LangChain Document into rerankable text."""
    if isinstance(item, str):
        return item.strip() or " "

    if isinstance(item, dict):
        body = ""
        for field in text_fields:
            val = item.get(field)
            if isinstance(val, str) and val.strip():
                body = val.strip()
                break
        if include_metadata_header and body:
            prefix = _format_metadata_prefix(item)
            if prefix and prefix not in body:
                return f"{prefix}\n{body}"
        if body:
            return body
        serialized = _format_metadata_prefix(item)
        return serialized or str(item)

    if isinstance(item, Document) or hasattr(item, "page_content"):
        body = str(getattr(item, "page_content", "") or "").strip()
        meta = getattr(item, "metadata", None)
        if include_metadata_header and isinstance(meta, dict):
            prefix = _format_metadata_prefix(meta)
            if prefix and prefix not in body:
                body = f"{prefix}\n{body}" if body else prefix
        return body or " "

    return str(item).strip() or " "


# ==============================================================================
# LANGCHAIN COHERE RERANKER SUBCLASS
# ==============================================================================


class CohereReranker(CohereRerank):
    """`langchain_cohere.CohereRerank` subclass tailored for multimodal RAG retrieval."""

    model: Optional[str] = Field(
        default=DEFAULT_RERANK_MODEL,
        description="Cohere Rerank model name (e.g. 'rerank-v4.0-pro')",
    )
    top_n: Optional[int] = Field(
        default=DEFAULT_TOP_N,
        description="Maximum number of reranked documents/hits to return",
    )
    cohere_api_key: Optional[SecretStr] = Field(
        default_factory=_default_cohere_api_key,
        description="Cohere API key (defaults to settings.COHERE_API_KEY / COHERE_API_KEY)",
    )
    max_tokens_per_doc: Optional[int] = Field(
        default=DEFAULT_MAX_TOKENS_PER_DOC,
        description="Maximum tokens per document before Cohere auto-truncates",
    )
    min_relevance_score: Optional[float] = Field(
        default=None,
        description="Optional minimum relevance score cutoff applied after reranking",
    )
    include_metadata_header: bool = Field(
        default=True,
        description="Prepend concise Layer 1/2 metadata header to extracted text if not present",
    )
    text_fields: Tuple[str, ...] = Field(
        default=DEFAULT_HIT_TEXT_FIELDS,
        description="Ordered priority of dict keys inspected when extracting hit text",
    )

    def _document_to_str(
        self,
        document: Union[str, Document, dict],
        rank_fields: Optional[Sequence[str]] = None,
    ) -> str:
        """Extract normalized text (with optional metadata prefix) for Cohere Rerank."""
        fields = rank_fields if rank_fields else self.text_fields
        return _extract_document_text(
            document,
            text_fields=fields,
            include_metadata_header=self.include_metadata_header,
        )

    def rerank(
        self,
        documents: Sequence[Union[str, Document, dict]],
        query: str,
        *,
        rank_fields: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
        top_n: Optional[int] = -1,
        max_tokens_per_doc: Optional[int] = None,
        min_relevance_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank `documents` against `query` via `CohereRerank.rerank`."""
        if not query or not str(query).strip():
            raise ValueError("Query must be a non-empty string for reranking.")
        if not documents:
            return []

        eff_max_tokens = (
            max_tokens_per_doc if max_tokens_per_doc is not None else self.max_tokens_per_doc
        )
        results = super().rerank(
            documents=documents,
            query=query,
            rank_fields=rank_fields,
            model=model,
            top_n=top_n,
            max_tokens_per_doc=eff_max_tokens,
        )
        eff_min_score = (
            min_relevance_score
            if min_relevance_score is not None
            else self.min_relevance_score
        )
        if eff_min_score is not None:
            results = [r for r in results if r["relevance_score"] >= eff_min_score]
        return results

    def rerank_hits(
        self,
        hits: Sequence[Dict[str, Any]],
        query: str,
        *,
        top_n: Optional[int] = -1,
        min_relevance_score: Optional[float] = None,
        rank_fields: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
        max_tokens_per_doc: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank retrieval hit dicts and attach rerank metadata while preserving payloads."""
        ranked = self.rerank(
            documents=hits,
            query=query,
            rank_fields=rank_fields,
            model=model,
            top_n=top_n,
            max_tokens_per_doc=max_tokens_per_doc,
            min_relevance_score=min_relevance_score,
        )
        effective_model = model or self.model
        reranked_hits: List[Dict[str, Any]] = []
        for rank_pos, entry in enumerate(ranked, start=1):
            orig_idx = int(entry["index"])
            score = float(entry["relevance_score"])
            hit = dict(hits[orig_idx])
            if "score" in hit:
                hit.setdefault("retrieval_score", hit["score"])
            hit["score"] = score
            hit["rerank_score"] = score
            hit["rerank_rank"] = rank_pos
            hit["original_index"] = orig_idx
            hit["rerank_model_used"] = effective_model
            reranked_hits.append(hit)
        return reranked_hits

    async def arerank_hits(
        self,
        hits: Sequence[Dict[str, Any]],
        query: str,
        *,
        top_n: Optional[int] = -1,
        min_relevance_score: Optional[float] = None,
        rank_fields: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
        max_tokens_per_doc: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Asynchronously rerank retrieval hit dicts via worker thread offloading."""
        return await asyncio.to_thread(
            self.rerank_hits,
            hits,
            query,
            top_n=top_n,
            min_relevance_score=min_relevance_score,
            rank_fields=rank_fields,
            model=model,
            max_tokens_per_doc=max_tokens_per_doc,
        )


# ==============================================================================
# CONVENIENCE FUNCTIONS
# ==============================================================================


def get_reranker(**kwargs: Any) -> CohereReranker:
    """Instantiate a configured `CohereReranker` using centralized `settings` defaults."""
    return CohereReranker(**kwargs)


def rerank_retrieval_hits(
    hits: Sequence[Dict[str, Any]],
    query: str,
    *,
    top_n: Optional[int] = -1,
    min_relevance_score: Optional[float] = None,
    **reranker_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Stateless convenience wrapper to rerank retrieval hit dicts."""
    return CohereReranker(**reranker_kwargs).rerank_hits(
        hits=hits,
        query=query,
        top_n=top_n,
        min_relevance_score=min_relevance_score,
    )


async def arerank_retrieval_hits(
    hits: Sequence[Dict[str, Any]],
    query: str,
    *,
    top_n: Optional[int] = -1,
    min_relevance_score: Optional[float] = None,
    **reranker_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Async stateless convenience wrapper to rerank retrieval hit dicts."""
    return await CohereReranker(**reranker_kwargs).arerank_hits(
        hits=hits,
        query=query,
        top_n=top_n,
        min_relevance_score=min_relevance_score,
    )
