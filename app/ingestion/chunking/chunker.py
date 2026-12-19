"""Production-level structure-aware document chunker using Docling and HybridChunker.

Architecture & Scope:
- Scope: Exclusively focuses on high-throughput, structure-aware document chunking using Docling.
  Embedding generation is decoupled and managed by app.services.retreival.embeddings.
  Both modules are composed in the downstream ingestion processor (app.ingestion.processor).
- Gemini Embedding 2 Tokenization:
  Tailored for Google Gemini Embedding 2 ('gemini-embedding-2'). Uses a native, zero-dependency
  GeminiTokenEstimator implementing Docling's BaseTokenizer protocol. This eliminates the need
  for external HuggingFace or OpenAI tokenizer downloads, avoiding network latency and HF Hub warnings.
- Decoupled Parallel Page Batching:
  * Decouples parallel page conversion from structure-aware chunking.
  * Slices large multi-hundred-page PDFs into bounded page batches (e.g., 25-50 pages).
  * Concurrently processes page batches via ThreadedPdfPipelineOptions and convert_all().
  * Streams converted sub-documents directly into HybridChunker without calling
    memory-heavy DoclingDocument.concatenate().
- Pipeline Threading & Batching:
  * Uses ThreadedPdfPipelineOptions with tuned layout_batch_size, ocr_batch_size, and table_batch_size.
  * Configures document_timeout to capture partial results and guard against pipeline hangs on malformed files.
- Performance Optimizations:
  * Disables unnecessary image generation (generate_page_images=False, generate_picture_images=False,
    images_scale=1.0) to eliminate rasterization overhead.
  * Skips OCR on digital PDFs: automatically probes the text layer and only enables OCR when scanned
    content is detected.
- Structure-Aware Contextualization:
  * Employs Docling's HybridChunker with merge_peers=True to merge consecutive undersized nodes
    (e.g., short bullet points or list items) under the same parent heading.
  * Injects hierarchical section headers and captions into contextualized_text via chunker.contextualize(chunk)
    for downstream vector embedding without requiring expensive LLM summarization.
- Interoperability with load.py:
  * Directly processes MultimodalDocument containers returned by load.py, preserving document metadata,
    extracted tables, and images.
"""

from __future__ import annotations

import base64
import io
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None  # type: ignore
    genai_types = None  # type: ignore

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
import pypdf
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Docling imports
from docling.chunking import HybridChunker
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import ThreadedPdfPipelineOptions
from docling.datamodel.settings import settings as docling_settings
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.types.doc import DoclingDocument
from docling_core.types.io import DocumentStream

# Project imports
from app.config import settings
from app.ingestion.loader.load import ExtractedImage, ExtractedTable, MultimodalDocument
from app.ingestion.vector_stores.base import (
    build_canonical_vector_payload,
    logfire_span as _logfire_span,
    to_valid_uuid,
)


# ==============================================================================
# CONFIGURATION DEFAULTS
# ==============================================================================

# Sliced page batch size for large PDFs (range: 25-50 pages)
DEFAULT_PAGE_CHUNK_SIZE: int = 30
DEFAULT_DOC_BATCH_CONCURRENCY: int = 4  # Concurrency level for convert_all()
# Default max token budget per chunk (Gemini Embedding 2 supports up to 2048)
DEFAULT_MAX_TOKENS: int = 1200
# Layout model batch size (tune higher on GPU)
DEFAULT_LAYOUT_BATCH_SIZE: int = 4
DEFAULT_OCR_BATCH_SIZE: int = 4  # OCR model batch size (tune higher on GPU)
# Table recognition batch size (tune higher on GPU)
DEFAULT_TABLE_BATCH_SIZE: int = 4
# Timeout in seconds to prevent workers hanging on malformed files
DEFAULT_DOCUMENT_TIMEOUT: float = 120.0
# Minimum average characters/page to classify PDF as digital
MIN_DIGITAL_TEXT_CHARS: int = 40

# Supported standalone image and tabular document extensions
IMAGE_DOCUMENT_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp", ".gif"}
)
TABLE_DOCUMENT_EXTENSIONS = frozenset({".csv", ".tsv", ".xlsx", ".xls"})

# Low-level Google LLM defaults for fast, cost-efficient image & table explanation/summarization
DEFAULT_MULTIMODAL_LLM_MODEL: str = (
    getattr(settings, "METADATA_EXTRACTION_MODEL", None) or "gemini-3.1-flash-lite"
)
DEFAULT_MULTIMODAL_LLM_FALLBACK_MODEL: str = "gemini-3.5-flash-lite"


# ==============================================================================
# NATIVE GEMINI TOKEN ESTIMATOR (ZERO EXTERNAL TOKENIZER REQUIRED)
# ==============================================================================


class GeminiTokenEstimator(BaseTokenizer):
    """Zero-dependency token estimator tailored for Gemini Embedding 2.

    What:
        Implements Docling's BaseTokenizer protocol without downloading, loading,
        or depending on external HuggingFace or OpenAI tokenizer models. Estimates
        token counts using standard word and character heuristic boundaries (~4 chars/token).

    Why:
        Gemini Embedding 2 ('gemini-embedding-2') performs its own tokenization remotely
        within Google's infrastructure. Downloading external HuggingFace models
        (e.g., sentence-transformers/all-MiniLM) introduces unnecessary network latency,
        HuggingFace Hub rate-limiting warnings, and bloated runtime dependencies.
        This native estimator satisfies Docling's BaseTokenizer contract locally,
        enforcing token limits and chunk boundaries with zero network overhead.
    """

    max_tokens: int = Field(
        default=DEFAULT_MAX_TOKENS, description="Maximum token budget allocated per chunk"
    )

    def count_tokens(self, text: str) -> int:
        """Estimate token count for given text using word and character heuristics.

        What:
            Calculates token count based on the maximum of (word_count * 1.3) and
            (char_count // 4).

        Why:
            Gemini's SentencePiece/BPE tokenizer averages ~4 characters per token across
            English text, and ~1.3 tokens per whitespace-separated word for mixed
            alphanumeric and technical vocabulary. This heuristic bounds chunk size reliably
            without requiring heavy tokenizer models.
        """
        if not text:
            return 0
        words = len(text.split())
        chars = len(text)
        return max(1, max(int(words * 1.3), chars // 4))

    def get_max_tokens(self) -> int:
        """Return the maximum token budget."""
        return self.max_tokens

    def get_tokenizer(self) -> Any:
        """Return self as the underlying tokenizer object."""
        return self

    def __call__(self, text: str) -> int:
        """Allow Docling/semchunk splitters to invoke the estimator directly."""
        return self.count_tokens(text)


# ==============================================================================
# STRUCTURED CHUNK DATA MODELS
# ==============================================================================


class ChunkMetadata(BaseModel):
    """Detailed structural and provenance metadata for an individual chunk."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_file: Optional[str] = Field(
        default=None, description="Path or identifier of the source file")
    page_numbers: List[int] = Field(
        default_factory=list, description="Original 1-based page numbers spanning this chunk"
    )
    headings: List[str] = Field(
        default_factory=list, description="Hierarchical heading breadcrumbs leading to this chunk"
    )
    captions: List[str] = Field(
        default_factory=list, description="Captions associated with figures or tables in this chunk"
    )
    num_tokens: Optional[int] = Field(
        default=None, description="Estimated token count computed by the token estimator"
    )
    doc_items_count: int = Field(
        default=0, description="Number of distinct Docling document items merged into this chunk"
    )
    is_contextualized: bool = Field(
        default=True, description="Whether contextualized_text contains prepended hierarchical headers"
    )
    # ------------------------------------------------------------------
    # Layer 1 — Semantic embedding signals
    # ------------------------------------------------------------------
    domain_terminology: List[str] = Field(
        default_factory=list,
        description="Layer 1: High-signal educational & neuroscience domain terminology prepended prior to embedding",
    )
    summary: Optional[str] = Field(
        default=None, description="Layer 1: Concise chunk summary prepended prior to embedding"
    )
    prepended_metadata_header: Optional[str] = Field(
        default=None,
        description="Layer 1: Formatted [Semantic Context | Headings | Domain Terminology | Summary] header prepended prior to embedding",
    )
    # ------------------------------------------------------------------
    # Layer 2 — Structured metadata (hard filtering & BM25 indexing)
    # ------------------------------------------------------------------
    age_band: Optional[str] = Field(
        default=None, description="Layer 2: Target developmental age range (e.g. 2-4, 2-6, 4-8, 6-12)"
    )
    neurotypes: List[str] = Field(
        default_factory=list, description="Layer 2: Specific neurodevelopmental profiles/neurotypes (e.g. ['Autism', 'ADHD', 'Dyslexia'])"
    )
    cognitive_domains: List[str] = Field(
        default_factory=list, description="Layer 2: Specific cognitive or neurodevelopmental domains (e.g. ['Executive Function', 'Working Memory', 'Tactile Processing'])"
    )
    support_focus: Optional[str] = Field(
        default=None, description="Layer 2: Pedagogical or support strategy (e.g. Scaffolding, Process Art, Clinical Guardrails)"
    )
    audience: Optional[str] = Field(
        default=None, description="Layer 2: Intended reader (Caregiver, Educator, Clinician, Researcher)"
    )
    doc_type: Optional[str] = Field(
        default=None, description="Layer 2: Document classification (e.g. Research Notes, Reflection Prompt, Caregiver Guide)"
    )
    category: Optional[str] = Field(
        default=None, description="Layer 2: Primary educational or neuroscience category assigned by metadata tagger"
    )
    is_deprecated: bool = Field(
        default=False, description="Layer 2: Whether content describes outdated, superseded, or debunked guidance"
    )
    structured_metadata_text: Optional[str] = Field(
        default=None,
        description="BM25 lexical text over Layer 2 fields + entities, evidence_source, domain_terminology, and headings",
    )
    # ------------------------------------------------------------------
    # Layer 3 — Traceability, evidence & Docling chunk relationships
    # ------------------------------------------------------------------
    entities: List[str] = Field(
        default_factory=list, description="Layer 3: Extracted theorists, frameworks, neural systems, and clinical bodies"
    )
    evidence_source: Optional[str] = Field(
        default=None, description="Layer 3: Primary empirical citation, standard, or clinical source"
    )
    section_path: Optional[str] = Field(
        default=None,
        description="Layer 3: Joined hierarchical Docling section breadcrumb path (' > ')",
    )
    prev_chunk_id: Optional[str] = Field(
        default=None,
        description="Layer 3: Preceding sequential chunk_id within the same document",
    )
    next_chunk_id: Optional[str] = Field(
        default=None,
        description="Layer 3: Following sequential chunk_id within the same document",
    )
    parent_chunk_id: Optional[str] = Field(
        default=None,
        description="Layer 3: Parent chunk_id resolved via Docling parent/self_ref graph or heading hierarchy",
    )
    related_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Layer 3: Ordered related chunk_ids sharing Docling parent containers, section siblings, or adjacent links",
    )
    docling_self_refs: List[str] = Field(
        default_factory=list,
        description="Layer 3: Docling DocItem JSON pointer self_ref identifiers contained in this chunk",
    )
    docling_parent_refs: List[str] = Field(
        default_factory=list,
        description="Layer 3: Docling DocItem parent.cref references pointing to parent document nodes",
    )
    docling_child_refs: List[str] = Field(
        default_factory=list,
        description="Layer 3: Docling DocItem child cref references within the document tree",
    )
    docling_labels: List[str] = Field(
        default_factory=list,
        description="Layer 3: Semantic Docling item labels merged into this chunk (e.g. paragraph, list_item, table)",
    )
    content_type: str = Field(
        default="text",
        description="Semantic chunk content type ('text', 'image_summary', 'table_summary')",
    )
    table_summary: Optional[str] = Field(
        default=None,
        description="Generated LLM summary of a table present in or associated with this chunk",
    )
    image_summary: Optional[str] = Field(
        default=None,
        description="Generated LLM summary of an image present in or associated with this chunk",
    )
    source_folder: Optional[str] = Field(
        default=None,
        description="Immediate parent folder name from which the document was extracted (e.g. 'game')",
    )
    base64_uri: Optional[str] = Field(
        default=None,
        description="Base64 Data URI of an extracted Docling image (e.g. data:image/png;base64,...)",
    )
    extra: Dict[str, Any] = Field(
        default_factory=dict, description="Additional custom metadata from loader or caller"
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_singular_fields(cls, data: Any) -> Any:
        """Accept both plural lists (`neurotypes`, `cognitive_domains`) and singular aliases (`neurotype`, `cognitive_domain`)."""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "neurotype" in out:
            single = out.pop("neurotype")
            if single and not out.get("neurotypes"):
                out["neurotypes"] = [single] if isinstance(single, str) else list(single)
        if "cognitive_domain" in out:
            single_cd = out.pop("cognitive_domain")
            if single_cd and not out.get("cognitive_domains"):
                out["cognitive_domains"] = [single_cd] if isinstance(single_cd, str) else list(single_cd)
        if not out.get("source_folder") and out.get("source_file"):
            inferred_folder = extract_source_folder(out.get("source_file"))
            if inferred_folder:
                out["source_folder"] = inferred_folder
        return out

    @property
    def neurotype(self) -> Optional[str]:
        """Primary (first) neurotype for singular convenience access."""
        return self.neurotypes[0] if self.neurotypes else None

    @property
    def cognitive_domain(self) -> Optional[str]:
        """Primary (first) cognitive domain for singular convenience access."""
        return self.cognitive_domains[0] if self.cognitive_domains else None

    def to_layer1_dict(self, contextualized_text: str = "") -> Dict[str, Any]:
        """Layer 1 — Semantic embedding fields used exclusively for vector similarity."""
        return {
            "summary": self.summary,
            "contextualized_text": contextualized_text,
            "headings": list(self.headings),
            "domain_terminology": list(self.domain_terminology),
        }

    def to_layer2_dict(self) -> Dict[str, Any]:
        """Layer 2 — Structured metadata fields used for hard filtering in Qdrant, Weaviate & MySQL."""
        return {
            "age_band": self.age_band,
            "neurotypes": list(self.neurotypes),
            "cognitive_domains": list(self.cognitive_domains),
            "support_focus": self.support_focus,
            "audience": self.audience,
            "doc_type": self.doc_type,
            "category": self.category or "General",
            "is_deprecated": bool(self.is_deprecated),
        }

    def to_layer3_dict(
        self,
        document_id: str,
        chunk_id: str,
        raw_text: str,
    ) -> Dict[str, Any]:
        """Layer 3 — Traceability, evidence, and Docling chunk relationship breadcrumbs."""
        section_path = self.section_path or (" > ".join(self.headings) if self.headings else None)
        return {
            "document_id": document_id,
            "chunk_id": chunk_id,
            "source_file": self.source_file,
            "page_numbers": list(self.page_numbers),
            "entities": list(self.entities),
            "evidence_source": self.evidence_source,
            "raw_text": raw_text,
            "section_path": section_path,
            "prev_chunk_id": self.prev_chunk_id,
            "next_chunk_id": self.next_chunk_id,
            "parent_chunk_id": self.parent_chunk_id,
            "related_chunk_ids": list(self.related_chunk_ids),
            "docling_self_refs": list(self.docling_self_refs),
            "docling_parent_refs": list(self.docling_parent_refs),
            "docling_child_refs": list(self.docling_child_refs),
            "docling_labels": list(self.docling_labels),
        }

    def to_structured_metadata_text(self) -> str:
        """Return canonical BM25 lexical text over Layer 2 + entities, evidence_source, domain_terminology, and headings."""
        if self.structured_metadata_text and self.structured_metadata_text.strip():
            return self.structured_metadata_text
        from app.ingestion.metadata_optimizer import build_structured_metadata_text

        return build_structured_metadata_text(
            headings=self.headings,
            neurotypes=self.neurotypes,
            cognitive_domains=self.cognitive_domains,
            age_band=self.age_band,
            support_focus=self.support_focus,
            audience=self.audience,
            doc_type=self.doc_type,
            category=self.category,
            entities=self.entities,
            evidence_source=self.evidence_source,
            domain_terminology=self.domain_terminology,
            source_folder=self.source_folder,
        )


class ProcessedChunk(BaseModel):
    """Production-grade document chunk generated by Docling HybridChunker.

    What:
        Contains both the raw extracted text and the hierarchically contextualized text,
        along with structural breadcrumbs (headings, captions), page provenance, and token counts.

    Why:
        Preserves raw text for concise LLM context display while providing enriched
        contextualized_text (via chunker.contextualize()) for high-recall vector embeddings
        in app.services.retreival.embeddings.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunk_id: str = Field(...,
                          description="Unique deterministic identifier for the chunk")
    index: int = Field(...,
                       description="Sequential order index of chunk within document")
    text: str = Field(...,
                      description="Raw text of the chunk without prepended context")
    contextualized_text: str = Field(
        ...,
        description="Hierarchically enriched text with section headers and captions prepended by HybridChunker",
    )
    prepended_text: Optional[str] = Field(
        default=None,
        description="Chunk text with prepended metadata context (titles, headers, category, summary) for embedding optimization",
    )
    page_content: Optional[str] = Field(
        default=None,
        description="Content stored under the page_content key; for images and tables holds the LLM explanation, interpretation, and summary",
    )
    metadata: ChunkMetadata = Field(...,
                                    description="Structural metadata and provenance")

    def model_post_init(self, __context: Any) -> None:
        """Ensure page_content includes delimited image_summary/table_summary if present on the chunk."""
        img_sum = (self.metadata.image_summary or "").strip()
        tbl_sum = (self.metadata.table_summary or "").strip()
        if img_sum or tbl_sum:
            base = (
                self.page_content
                if (self.page_content and self.page_content.strip())
                else (
                    self.prepended_text
                    if (self.prepended_text and self.prepended_text.strip())
                    else (self.contextualized_text if self.contextualized_text.strip() else self.text)
                )
            )
            self.page_content = _merge_summaries_into_page_content(
                base,
                image_summary=img_sum or None,
                table_summary=tbl_sum or None,
            )

    @property
    def resolved_page_content(self) -> str:
        """Return page_content ensuring image_summary and table_summary are included with delimiters if absent."""
        base = (
            self.page_content
            if (self.page_content and self.page_content.strip())
            else self.embedding_text
        )
        return _merge_summaries_into_page_content(
            base,
            image_summary=self.metadata.image_summary,
            table_summary=self.metadata.table_summary,
        )

    @property
    def embedding_text(self) -> str:
        """Text optimized for vector embeddings in app.services.retreival.embeddings.

        What:
            Returns prepended_text (containing prepended titles, headers, category, and summary)
            if available, otherwise falls back to page_content, contextualized_text, or raw text,
            ensuring any image_summary/table_summary on the chunk are included with delimiters.

        Why:
            Injecting prepended metadata context optimizes embedding density, allowing
            the embedding model to capture structural provenance, document title, and
            topical category directly in the dense vector.
        """
        if self.prepended_text and self.prepended_text.strip():
            base = self.prepended_text
        elif self.page_content and self.page_content.strip():
            base = self.page_content
        else:
            base = self.contextualized_text if self.contextualized_text.strip() else self.text
        return _merge_summaries_into_page_content(
            base,
            image_summary=self.metadata.image_summary,
            table_summary=self.metadata.table_summary,
        )

    @property
    def page_numbers(self) -> List[int]:
        """Convenience accessor for page numbers."""
        return self.metadata.page_numbers

    @property
    def headings(self) -> List[str]:
        """Convenience accessor for heading breadcrumbs."""
        return self.metadata.headings

    def to_layered_dict(self, document_id: str) -> Dict[str, Any]:
        """Return the chunk explicitly partitioned into its three canonical data layers."""
        return {
            "layer_1_semantic": self.metadata.to_layer1_dict(
                contextualized_text=self.contextualized_text
            ),
            "layer_2_structured": self.metadata.to_layer2_dict(),
            "layer_3_traceability": self.metadata.to_layer3_dict(
                document_id=document_id,
                chunk_id=self.chunk_id,
                raw_text=self.text,
            ),
        }

    def to_langchain_document(self) -> Any:
        """Convert chunk to a standard LangChain Document object with non-duplicated 3-layer metadata."""
        from langchain_core.documents import Document

        metadata: Dict[str, Any] = {
            # Layer 1 provenance fields
            **self.metadata.to_layer1_dict(contextualized_text=self.contextualized_text),
            "prepended_metadata_header": self.metadata.prepended_metadata_header,
            # Layer 2 structured filter & BM25 lexical fields
            **self.metadata.to_layer2_dict(),
            "structured_metadata_text": self.metadata.to_structured_metadata_text(),
            # Layer 3 traceability, evidence & Docling chunk relationship breadcrumbs
            **{
                k: v
                for k, v in self.metadata.to_layer3_dict(
                    document_id="",
                    chunk_id=self.chunk_id,
                    raw_text=self.text,
                ).items()
                if k != "document_id"
            },
            # Chunking telemetry
            "content_type": self.metadata.content_type or "text",
            "index": self.index,
            "num_tokens": self.metadata.num_tokens,
            "doc_items_count": self.metadata.doc_items_count,
            "is_contextualized": self.metadata.is_contextualized,
        }
        if self.metadata.source_folder:
            metadata["source_folder"] = self.metadata.source_folder
        if self.metadata.base64_uri:
            metadata["base64_uri"] = self.metadata.base64_uri
        if self.metadata.table_summary and self.metadata.table_summary.strip():
            metadata["table_summary"] = self.metadata.table_summary.strip()
        if self.metadata.image_summary and self.metadata.image_summary.strip():
            metadata["image_summary"] = self.metadata.image_summary.strip()
        if self.metadata.extra:
            metadata.update(self.metadata.extra)

        return Document(
            page_content=self.embedding_text,
            metadata=metadata,
        )

    def to_vector_payload(
        self,
        document_id: str,
        extra_payload: Optional[Dict[str, Any]] = None,
        *,
        include_embedding_text: Optional[bool] = None,
        text_key: str = "page_content",
        drop_none: bool = True,
        strict_schema: bool = True,
    ) -> Dict[str, Any]:
        """Build canonical 46-field flat 3-layer vector payload shared 1-to-1 by Qdrant and Weaviate.

        Layer 1 (`summary`, `contextualized_text`, `headings`, `domain_terminology`) is
        embedded into the dense vector via `self.embedding_text` and persisted in MySQL, while
        `prepended_metadata_header` preserves the exact header string and `structured_metadata_text`
        supports native Qdrant/Weaviate BM25 full-text ranking over structured metadata.
        """
        content_type = self.metadata.content_type or "text"
        has_tbl_sum = bool(self.metadata.table_summary and self.metadata.table_summary.strip())
        has_img_sum = bool(self.metadata.image_summary and self.metadata.image_summary.strip())

        raw_payload: Dict[str, Any] = {
            "content_type": content_type,
            "summary": self.metadata.summary,
            "table_summary": self.metadata.table_summary.strip() if has_tbl_sum else None,
            "image_summary": self.metadata.image_summary.strip() if has_img_sum else None,
            "prepended_metadata_header": self.metadata.prepended_metadata_header,
            "structured_metadata_text": self.metadata.to_structured_metadata_text(),
            # Layer 2 — Structured metadata (hard filtering)
            **self.metadata.to_layer2_dict(),
            # Layer 3 — Traceability and evidence (verification)
            **self.metadata.to_layer3_dict(
                document_id=document_id,
                chunk_id=self.chunk_id,
                raw_text=self.text,
            ),
            "source_folder": self.metadata.source_folder,
            "base64_uri": self.metadata.base64_uri,
        }
        if extra_payload:
            raw_payload.update(extra_payload)

        content_text: Optional[str] = None
        active_content_key = ""
        if include_embedding_text is True and text_key:
            content_text = self.embedding_text
            active_content_key = text_key
        elif include_embedding_text is False and text_key:
            raw_payload.pop(text_key, None)
        elif (
            include_embedding_text is None
            and text_key
            and (content_type in ("image_summary", "table_summary") or has_tbl_sum or has_img_sum)
        ):
            resolved_pc = self.resolved_page_content
            if resolved_pc:
                content_text = resolved_pc
                active_content_key = text_key

        return build_canonical_vector_payload(
            raw_payload,
            content_text=content_text,
            content_key=active_content_key,
            drop_none=drop_none,
            strict_schema=strict_schema,
        )

    def to_qdrant_payload(
        self,
        document_id: str,
        extra_payload: Optional[Dict[str, Any]] = None,
        *,
        include_embedding_text: Optional[bool] = None,
        text_key: str = "page_content",
        drop_none: bool = True,
    ) -> Dict[str, Any]:
        """Build canonical sanitized Qdrant vector payload matching the 46-field flat 3-layer schema."""
        return self.to_vector_payload(
            document_id=document_id,
            extra_payload=extra_payload,
            include_embedding_text=include_embedding_text,
            text_key=text_key,
            drop_none=drop_none,
            strict_schema=True,
        )

    def to_weaviate_properties(
        self,
        document_id: str,
        text_key: str = "page_content",
        include_embedding_text: bool = True,
        extra_properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build sanitized, flat Weaviate v4 property dictionary matching the 46-field 3-layer schema.

        Strips `None` values so typed Weaviate properties remain clean, normalizes iterables/datetimes,
        and places `self.embedding_text` under `text_key` when `include_embedding_text=True`.
        """
        return self.to_vector_payload(
            document_id=document_id,
            extra_payload=extra_properties,
            include_embedding_text=include_embedding_text,
            text_key=text_key,
            drop_none=True,
            strict_schema=True,
        )

    def to_weaviate_payload(
        self,
        document_id: str,
        text_key: str = "page_content",
        include_embedding_text: bool = True,
        extra_properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Alias for `to_weaviate_properties` for symmetric vector payload API naming."""
        return self.to_weaviate_properties(
            document_id=document_id,
            text_key=text_key,
            include_embedding_text=include_embedding_text,
            extra_properties=extra_properties,
        )

    def to_weaviate_object(
        self,
        document_id: str,
        text_key: str = "page_content",
        extra_properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a complete Weaviate batch object dict (`uuid`, `properties`, `text_to_embed`)."""
        return {
            "uuid": to_valid_uuid(self.chunk_id),
            "properties": self.to_weaviate_properties(
                document_id=document_id,
                text_key=text_key,
                include_embedding_text=True,
                extra_properties=extra_properties,
            ),
            "text_to_embed": self.embedding_text,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to a JSON-serializable dictionary with populated `page_content`."""
        data = self.model_dump()
        data["page_content"] = self.resolved_page_content
        return data


# ==============================================================================
# PIPELINE CONFIGURATION & UTILITIES
# ==============================================================================


def is_digital_pdf(
    source: Union[str, Path, io.BytesIO],
    sample_pages: int = 5,
    min_chars_per_page: int = MIN_DIGITAL_TEXT_CHARS,
) -> bool:
    """Detect whether a PDF has an existing digital text layer or consists of scanned images.

    What:
        Inspects up to sample_pages of the PDF using pypdf. If the average extracted text
        length per page exceeds min_chars_per_page, the document is classified as a digital PDF.

    Why:
        Optical Character Recognition (OCR) is the primary CPU and GPU bottleneck during
        document parsing. Digital PDFs already contain clean vector text streams; running OCR
        on digital PDFs degrades throughput by 5x-10x with zero accuracy benefit. Skipping OCR
        when digital text is detected yields massive performance gains.
    """
    try:
        reader = pypdf.PdfReader(source)
        total_pages = len(reader.pages)
        if total_pages == 0:
            return False

        pages_to_check = min(total_pages, max(1, sample_pages))
        total_chars = 0
        for i in range(pages_to_check):
            page_text = reader.pages[i].extract_text() or ""
            total_chars += len(page_text.strip())

        avg_chars = total_chars / pages_to_check
        is_digital = avg_chars >= min_chars_per_page
        logger.debug(
            f"PDF digital text probe: {avg_chars:.1f} avg chars/page across {pages_to_check} pages -> "
            f"{'Digital (Skip OCR)' if is_digital else 'Scanned (Enable OCR)'}"
        )
        return is_digital
    except Exception as e:
        logger.warning(
            f"Could not probe PDF digital text layer: {e}. Defaulting to digital.")
        return True


def build_threaded_pdf_options(
    do_ocr: Optional[bool] = None,
    layout_batch_size: int = DEFAULT_LAYOUT_BATCH_SIZE,
    ocr_batch_size: int = DEFAULT_OCR_BATCH_SIZE,
    table_batch_size: int = DEFAULT_TABLE_BATCH_SIZE,
    document_timeout: float = DEFAULT_DOCUMENT_TIMEOUT,
    do_table_structure: bool = True,
    generate_page_images: bool = False,
    generate_picture_images: bool = False,
    images_scale: float = 1.0,
) -> ThreadedPdfPipelineOptions:
    """Build high-throughput ThreadedPdfPipelineOptions for production PDF conversion.

    What:
        Initializes Docling's ThreadedPdfPipelineOptions with tuned batch processing parameters,
        disables unnecessary image rendering, configures execution timeout, and conditionally
        disables OCR for digital documents.

    Why:
        1. Threaded Pipeline Batching: ThreadedPdfPipelineOptions parallelizes stage execution
           (layout, OCR, table structure) across thread pools. Tuning batch sizes (e.g. 4-8)
           maximizes CPU and GPU hardware utilization.
        2. Disabled Image Overhead: Setting generate_page_images=False and generate_picture_images=False
           eliminates raster image rendering overhead, saving substantial RAM and cutting conversion time in half.
        3. Hang Protection: Setting document_timeout captures partial results if a complex or
           corrupted document encounters an infinite loop or deep recursion in parser models.
    """
    opts = ThreadedPdfPipelineOptions()

    # Batch sizes for pipeline execution stages
    opts.layout_batch_size = max(1, layout_batch_size)
    opts.ocr_batch_size = max(1, ocr_batch_size)
    opts.table_batch_size = max(1, table_batch_size)

    # Edge-case timeout to prevent workers hanging on malformed files
    opts.document_timeout = max(5.0, document_timeout)

    # Disable expensive image generation unless multimodal captioning is explicitly required
    opts.generate_page_images = generate_page_images
    opts.generate_picture_images = generate_picture_images
    opts.images_scale = images_scale

    # Structural feature flags
    opts.do_table_structure = do_table_structure
    opts.do_ocr = bool(do_ocr) if do_ocr is not None else False

    return opts


def build_hybrid_chunker(
    max_tokens: int = DEFAULT_MAX_TOKENS,
    merge_peers: bool = True,
    custom_tokenizer: Optional[BaseTokenizer] = None,
) -> HybridChunker:
    """Initialize Docling HybridChunker with Gemini token estimator and peer merging.

    What:
        Instantiates HybridChunker using GeminiTokenEstimator (or an optional custom BaseTokenizer)
        with merge_peers=True.

    Why:
        1. merge_peers=True: Merges consecutive undersized nodes (e.g. short list items, bullet points)
           that share the same parent heading into a single unified chunk, preventing vector DB bloat
           and reducing total embedding API calls.
        2. Native Token Bound: Uses GeminiTokenEstimator so no external HuggingFace models are required.
    """
    tok = custom_tokenizer or GeminiTokenEstimator(max_tokens=max_tokens)
    return HybridChunker(
        tokenizer=tok,
        merge_peers=merge_peers,
    )


# ==============================================================================
# PDF PARALLEL PAGE SLICING UTILITIES
# ==============================================================================


def slice_pdf_to_page_batches(
    file_path: Union[str, Path],
    page_chunk_size: int = DEFAULT_PAGE_CHUNK_SIZE,
) -> List[tuple[int, int, DocumentStream]]:
    """Slice a large PDF into in-memory DocumentStream batches of page_chunk_size.

    What:
        Reads the target PDF with pypdf. If total pages exceed page_chunk_size, segments
        the document into slices of page_chunk_size pages (e.g., 25-50 pages). Each slice is
        written to an in-memory BytesIO buffer and wrapped in a DocumentStream.

    Why:
        Docling's DocumentConverter processes documents sequentially when given a single file path.
        Slicing a massive PDF into parallel sub-documents allows convert_all() to dispatch
        independent page batches across multiple worker threads concurrently, drastically
        reducing ingestion time for 100+ page technical manuals and reports.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {path}")

    reader = pypdf.PdfReader(str(path))
    total_pages = len(reader.pages)
    stem = path.stem

    # If small enough, return as a single DocumentStream without slicing overhead
    if total_pages <= page_chunk_size:
        stream = DocumentStream(name=path.name, stream=open(path, "rb"))
        return [(1, total_pages, stream)]

    batches: List[tuple[int, int, DocumentStream]] = []
    chunk_size = max(1, page_chunk_size)

    for start_idx in range(0, total_pages, chunk_size):
        end_idx = min(start_idx + chunk_size, total_pages)
        writer = pypdf.PdfWriter()
        for p in range(start_idx, end_idx):
            writer.add_page(reader.pages[p])

        buf = io.BytesIO()
        writer.write(buf)
        buf.seek(0)

        # 1-based page numbers for human-readable logging and metadata
        start_page = start_idx + 1
        end_page = end_idx
        batch_name = f"{stem}#pages_{start_page}_{end_page}.pdf"
        stream = DocumentStream(name=batch_name, stream=buf)
        batches.append((start_page, end_page, stream))

    logger.info(
        f"Sliced '{path.name}' ({total_pages} pages) into {len(batches)} parallel batches "
        f"of up to {page_chunk_size} pages each."
    )
    return batches


# ==============================================================================
# CORE CHUNKING ENGINES
# ==============================================================================

_DOCLING_ROOT_REFS = frozenset({"#/body", "#/furniture"})


def _extract_cref(ref_obj: Any) -> Optional[str]:
    """Extract a canonical Docling JSON pointer string from a RefItem or raw string."""
    if ref_obj is None:
        return None
    cref = getattr(ref_obj, "cref", None)
    text = str(cref if cref is not None else ref_obj).strip()
    return text or None


def _extract_docling_item_relationships(doc_items: Optional[Sequence[Any]]) -> Dict[str, List[str]]:
    """Extract Docling DocItem self, parent, child refs and semantic labels cleanly."""
    self_refs: List[str] = []
    parent_refs: List[str] = []
    child_refs: List[str] = []
    labels: List[str] = []

    if not doc_items:
        return {
            "self_refs": self_refs,
            "parent_refs": parent_refs,
            "child_refs": child_refs,
            "labels": labels,
        }

    for item in doc_items:
        s_ref = _extract_cref(getattr(item, "self_ref", None))
        if s_ref and s_ref not in self_refs:
            self_refs.append(s_ref)

        p_ref = _extract_cref(getattr(item, "parent", None))
        if p_ref and p_ref not in parent_refs:
            parent_refs.append(p_ref)

        for child in (getattr(item, "children", None) or []):
            c_ref = _extract_cref(child)
            if c_ref and c_ref not in child_refs:
                child_refs.append(c_ref)

        raw_label = getattr(item, "label", None)
        if raw_label is not None:
            label_val = getattr(raw_label, "value", raw_label)
            label_str = str(label_val).strip()
            if label_str and label_str not in labels:
                labels.append(label_str)

    return {
        "self_refs": self_refs,
        "parent_refs": parent_refs,
        "child_refs": child_refs,
        "labels": labels,
    }


def _link_chunk_relationships(
    chunks: Sequence[ProcessedChunk],
    preserve_existing_parent: bool = False,
    max_related: int = 12,
) -> None:
    """Populate sequential, hierarchical parent/child, and sibling Docling breadcrumbs on chunks."""
    if not chunks:
        return

    self_ref_to_chunk: Dict[str, str] = {}
    parent_ref_to_chunks: Dict[str, List[str]] = {}
    section_to_chunks: Dict[tuple[str, ...], List[str]] = {}

    for chunk in chunks:
        meta = chunk.metadata
        if meta.headings and not meta.section_path:
            meta.section_path = " > ".join(meta.headings)

        for s_ref in meta.docling_self_refs:
            if s_ref not in self_ref_to_chunk:
                self_ref_to_chunk[s_ref] = chunk.chunk_id

        for p_ref in meta.docling_parent_refs:
            if p_ref not in _DOCLING_ROOT_REFS:
                parent_ref_to_chunks.setdefault(p_ref, []).append(chunk.chunk_id)

        if meta.headings:
            section_to_chunks.setdefault(tuple(meta.headings), []).append(chunk.chunk_id)

    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        meta = chunk.metadata
        meta.prev_chunk_id = chunks[idx - 1].chunk_id if idx > 0 else None
        meta.next_chunk_id = chunks[idx + 1].chunk_id if idx + 1 < total else None

        # Resolve parent_chunk_id from Docling parent_ref -> self_ref, or nearest parent heading section
        resolved_parent: Optional[str] = meta.parent_chunk_id if preserve_existing_parent else None
        if not resolved_parent:
            for p_ref in meta.docling_parent_refs:
                if p_ref in _DOCLING_ROOT_REFS:
                    continue
                target_cid = self_ref_to_chunk.get(p_ref)
                if target_cid and target_cid != chunk.chunk_id:
                    resolved_parent = target_cid
                    break

        if not resolved_parent and len(meta.headings) > 1:
            for depth in range(len(meta.headings) - 1, 0, -1):
                prefix = tuple(meta.headings[:depth])
                for prev_idx in range(idx - 1, -1, -1):
                    if tuple(chunks[prev_idx].metadata.headings) == prefix:
                        resolved_parent = chunks[prev_idx].chunk_id
                        break
                if resolved_parent:
                    break

        meta.parent_chunk_id = resolved_parent

        # Collect ordered unique related chunk IDs: parent, adjacent neighbors, shared Docling parent, section siblings
        related: List[str] = []
        seen = {chunk.chunk_id}

        def _add_related(cid: Optional[str]) -> None:
            if cid and cid not in seen and len(related) < max_related:
                seen.add(cid)
                related.append(cid)

        _add_related(meta.parent_chunk_id)
        _add_related(meta.prev_chunk_id)
        _add_related(meta.next_chunk_id)

        for p_ref in meta.docling_parent_refs:
            if p_ref in _DOCLING_ROOT_REFS:
                continue
            for sib_cid in parent_ref_to_chunks.get(p_ref, []):
                _add_related(sib_cid)

        if meta.headings:
            for sib_cid in section_to_chunks.get(tuple(meta.headings), []):
                _add_related(sib_cid)

        meta.related_chunk_ids = related


# ==============================================================================
# LOW-LEVEL GOOGLE LLM IMAGE & TABLE EXTRACTION / SUMMARIZATION
# ==============================================================================


def extract_source_folder(source_file: Optional[Union[str, Path]]) -> Optional[str]:
    """Extract the immediate parent folder name from a source file path or URL (e.g. 'DATA/game/a.pdf' -> 'game')."""
    if source_file is None:
        return None
    raw = str(source_file).strip()
    if not raw or raw in ("document", "BytesIO"):
        return None
    if raw.startswith(("http://", "https://")):
        from urllib.parse import urlparse

        parsed = urlparse(raw)
        parts = [seg for seg in parsed.path.split("/") if seg]
        if len(parts) >= 2:
            return parts[-2]
        return None
    normalized = raw.replace("\\", "/")
    if "/" not in normalized:
        return None
    parent_name = Path(raw).parent.name.strip()
    if not parent_name or parent_name in (".", "..", "/", "\\"):
        return None
    return parent_name


def _merge_summaries_into_page_content(
    base_content: Optional[str],
    image_summary: Optional[str] = None,
    table_summary: Optional[str] = None,
    delimiter: str = "\n\n---\n",
) -> str:
    """Append image_summary and/or table_summary to content with a clear delimiter if not already present."""
    content = (base_content or "").strip()
    img_sum = (image_summary or "").strip()
    tbl_sum = (table_summary or "").strip()

    if img_sum and img_sum not in content:
        block = f"[Image Summary]\n{img_sum}"
        content = f"{content}{delimiter}{block}" if content else block

    if tbl_sum and tbl_sum not in content:
        block = f"[Table Summary]\n{tbl_sum}"
        content = f"{content}{delimiter}{block}" if content else block

    return content


def _image_to_base64_uri(image_source: Any) -> Optional[str]:
    """Convert a PIL Image, bytes, file path, data URI, or ExtractedImage to a base64 Data URI string."""
    if image_source is None:
        return None
    if isinstance(image_source, str) and image_source.startswith("data:") and ";base64," in image_source:
        return image_source
    if hasattr(image_source, "base64_uri") and getattr(image_source, "base64_uri", None):
        return str(getattr(image_source, "base64_uri"))
    img_bytes, mime = _image_to_bytes_and_mime(image_source)
    if not img_bytes:
        return None
    encoded = base64.b64encode(img_bytes).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def _image_to_bytes_and_mime(image_source: Any) -> Tuple[Optional[bytes], str]:
    """Normalize a PIL Image, bytes, data URI, file path, or ExtractedImage to (bytes, mime_type)."""
    if image_source is None:
        return None, "image/png"

    # Duck-typed ExtractedImage support
    if hasattr(image_source, "image") or hasattr(image_source, "base64_uri") or hasattr(image_source, "saved_path"):
        pil_obj = getattr(image_source, "image", None)
        if pil_obj is not None:
            return _image_to_bytes_and_mime(pil_obj)
        b64_uri = getattr(image_source, "base64_uri", None)
        if b64_uri:
            return _image_to_bytes_and_mime(b64_uri)
        saved_path = getattr(image_source, "saved_path", None)
        if saved_path:
            return _image_to_bytes_and_mime(saved_path)
        return None, "image/png"

    if Image is not None and isinstance(image_source, Image.Image):
        buf = io.BytesIO()
        fmt = (image_source.format or "PNG").upper()
        save_img = image_source
        if fmt == "JPEG" and save_img.mode in ("RGBA", "P"):
            save_img = save_img.convert("RGB")
        save_img.save(buf, format=fmt)
        mime = "image/jpeg" if fmt in ("JPG", "JPEG") else f"image/{fmt.lower()}"
        return buf.getvalue(), mime

    if isinstance(image_source, (bytes, bytearray)):
        return bytes(image_source), "image/png"

    if isinstance(image_source, str) and image_source.startswith("data:") and ";base64," in image_source:
        header, b64_payload = image_source.split(";base64,", 1)
        mime = header[5:] or "image/png"
        try:
            return base64.b64decode(b64_payload), mime
        except Exception:
            return None, mime

    if isinstance(image_source, (str, Path)):
        p = Path(image_source)
        if p.exists() and p.is_file():
            guessed, _ = mimetypes.guess_type(str(p))
            return p.read_bytes(), guessed or "image/png"

    return None, "image/png"


def _invoke_low_level_google_llm(
    prompt: str,
    image_bytes: Optional[bytes] = None,
    image_mime_type: str = "image/png",
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Invoke a fast, low-cost Google Gemini model for image/table explanation, interpretation & summary."""
    key = api_key or getattr(settings, "GEMINI_API_KEY", None) or os.getenv("GEMINI_API_KEY")
    if not key or genai is None:
        logger.debug("Gemini client or API key unavailable for multimodal chunk summarization.")
        return ""

    primary = model or getattr(settings, "METADATA_EXTRACTION_MODEL", None) or DEFAULT_MULTIMODAL_LLM_MODEL
    fallback = fallback_model or DEFAULT_MULTIMODAL_LLM_FALLBACK_MODEL
    attempt_models = list(dict.fromkeys(m for m in (primary, fallback) if m))

    client = genai.Client(api_key=key)

    with _logfire_span(
        "chunker.low_level_google_llm",
        model=primary,
        has_image=bool(image_bytes),
    ):
        for attempt_model in attempt_models:
            try:
                if hasattr(client, "interactions") and hasattr(client.interactions, "create"):
                    if image_bytes:
                        b64_data = base64.b64encode(image_bytes).decode("utf-8")
                        interaction_input: Any = [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image",
                                "data": b64_data,
                                "mime_type": image_mime_type,
                            },
                        ]
                    else:
                        interaction_input = prompt

                    interaction = client.interactions.create(
                        model=attempt_model,
                        input=interaction_input,
                    )
                    out_text = getattr(interaction, "output_text", None)
                    if out_text and str(out_text).strip():
                        return str(out_text).strip()

                if hasattr(client, "models") and hasattr(client.models, "generate_content"):
                    if image_bytes and genai_types is not None:
                        part = genai_types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=image_mime_type,
                        )
                        contents: Any = [part, prompt]
                    else:
                        contents = prompt

                    response = client.models.generate_content(
                        model=attempt_model,
                        contents=contents,
                    )
                    res_text = getattr(response, "text", None)
                    if res_text and str(res_text).strip():
                        return str(res_text).strip()
            except Exception as e:
                logger.warning(
                    f"Low-level Google LLM multimodal summarization attempt with '{attempt_model}' failed: {e}"
                )
                continue

    return ""


def _format_rows_as_markdown(data_rows: Sequence[Sequence[Any]], max_rows: int = 40) -> str:
    """Render raw 2D table rows as a compact Markdown table."""
    if not data_rows:
        return ""
    limited = list(data_rows[:max_rows])
    header = [str(cell).strip() for cell in limited[0]]
    if not header:
        return ""
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in limited[1:]:
        padded = [str(row[i]).strip() if i < len(row) else "" for i in range(len(header))]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def summarize_image_with_low_level_llm(
    image: Any,
    caption: Optional[str] = None,
    context: Optional[str] = None,
    label: Optional[str] = None,
    annotations: Optional[Sequence[str]] = None,
    description: Optional[str] = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Extract visual content and run it through a low-level Google LLM for explanation, interpretation, and summary."""
    img_bytes, mime_type = _image_to_bytes_and_mime(image)

    ctx_lines: List[str] = []
    if label:
        ctx_lines.append(f"Element Type: {label}")
    if caption and str(caption).strip():
        ctx_lines.append(f"Caption: {str(caption).strip()}")
    if context and str(context).strip():
        ctx_lines.append(f"Surrounding Context: {str(context).strip()}")
    if annotations:
        ctx_lines.append(f"Annotations: {', '.join(str(a) for a in annotations if str(a).strip())}")
    if description and str(description).strip():
        ctx_lines.append(f"Existing Visual Notes: {str(description).strip()}")
    ctx_block = "\n".join(ctx_lines)

    prompt = (
        "Analyze the provided image for document retrieval indexing.\n"
        "Provide a clear, structured response covering:\n"
        "1. Explanation: What the image depicts (diagram, chart, table, flowchart, photo, etc.), "
        "visible labels, axes, text, and key entities.\n"
        "2. Interpretation: Key relationships, patterns, trends, or meaning conveyed by the visual.\n"
        "3. Summary: A concise, self-contained summary capturing the core takeaways for search retrieval."
    )
    if ctx_block:
        prompt = f"{prompt}\n\nAdditional Context:\n{ctx_block}"

    if img_bytes:
        llm_summary = _invoke_low_level_google_llm(
            prompt=prompt,
            image_bytes=img_bytes,
            image_mime_type=mime_type,
            model=model,
            fallback_model=fallback_model,
            api_key=api_key,
        )
        if llm_summary:
            return llm_summary

    # Deterministic fallback when image bytes or Gemini API are unavailable
    parts = [f"Image ({label or 'picture'}):"]
    if caption and str(caption).strip():
        parts.append(f"Caption: {str(caption).strip()}.")
    if description and str(description).strip():
        parts.append(f"Description: {str(description).strip()}")
    if context and str(context).strip():
        parts.append(f"Context: {str(context).strip()}")
    if annotations:
        clean_annots = [str(a).strip() for a in annotations if str(a).strip()]
        if clean_annots:
            parts.append(f"Annotations: {', '.join(clean_annots)}.")
    if len(parts) == 1:
        parts.append("Visual figure extracted from document.")
    return " ".join(parts).strip()


def summarize_table_with_low_level_llm(
    table_markdown: str = "",
    table_html: Optional[str] = None,
    data_rows: Optional[Sequence[Sequence[Any]]] = None,
    caption: Optional[str] = None,
    context: Optional[str] = None,
    table_image: Any = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Run an extracted table through a low-level Google LLM for explanation, interpretation, and summary."""
    table_repr = (table_markdown or "").strip()
    if not table_repr and data_rows:
        table_repr = _format_rows_as_markdown(data_rows)
    if not table_repr and table_html:
        table_repr = str(table_html).strip()

    img_bytes, mime_type = _image_to_bytes_and_mime(table_image)

    ctx_lines: List[str] = []
    if caption and str(caption).strip():
        ctx_lines.append(f"Table Caption: {str(caption).strip()}")
    if context and str(context).strip():
        ctx_lines.append(f"Surrounding Context: {str(context).strip()}")
    ctx_block = "\n".join(ctx_lines)

    prompt = (
        "Analyze the extracted table for document retrieval indexing.\n"
        "Provide a clear, structured response covering:\n"
        "1. Explanation: What the table represents, its columns/headers, units, and structure.\n"
        "2. Interpretation: Notable patterns, comparisons, trends, extremes, or key insights across rows and columns.\n"
        "3. Summary: A concise, self-contained summary of the table's core facts for search retrieval."
    )
    if ctx_block:
        prompt = f"{prompt}\n\n{ctx_block}"
    if table_repr:
        prompt = f"{prompt}\n\nTable Content:\n{table_repr[:12000]}"

    if table_repr or img_bytes:
        llm_summary = _invoke_low_level_google_llm(
            prompt=prompt,
            image_bytes=img_bytes,
            image_mime_type=mime_type,
            model=model,
            fallback_model=fallback_model,
            api_key=api_key,
        )
        if llm_summary:
            return llm_summary

    # Deterministic fallback when Gemini API is unavailable
    parts: List[str] = []
    if caption and str(caption).strip():
        parts.append(f"Table ({str(caption).strip()}):")
    else:
        parts.append("Extracted table:")
    if data_rows and len(data_rows) > 0:
        cols = [str(c).strip() for c in data_rows[0] if str(c).strip()]
        if cols:
            parts.append(f"Columns: {', '.join(cols)}.")
        parts.append(f"Rows: {max(0, len(data_rows) - 1)}.")
        sample_rows = [
            " | ".join(str(cell).strip() for cell in r if str(cell).strip())
            for r in list(data_rows)[1:4]
        ]
        sample_rows = [s for s in sample_rows if s]
        if sample_rows:
            parts.append(f"Sample entries: {'; '.join(sample_rows)}.")
    elif table_repr:
        compact = " ".join(table_repr.splitlines())[:500]
        parts.append(compact)
    if context and str(context).strip():
        parts.append(f"Context: {str(context).strip()}")
    return " ".join(parts).strip()


def _build_multimodal_chunk(
    *,
    file_id: str,
    chunk_index: int,
    summary: str,
    content_type: str,
    raw_text: Optional[str] = None,
    source_file: Optional[str] = None,
    page_numbers: Optional[Sequence[int]] = None,
    headings: Optional[Sequence[str]] = None,
    captions: Optional[Sequence[str]] = None,
    docling_self_refs: Optional[Sequence[str]] = None,
    docling_parent_refs: Optional[Sequence[str]] = None,
    docling_child_refs: Optional[Sequence[str]] = None,
    docling_labels: Optional[Sequence[str]] = None,
    base64_uri: Optional[str] = None,
    table_summary: Optional[str] = None,
    image_summary: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> ProcessedChunk:
    """Construct a ProcessedChunk storing an image/table LLM summary in `page_content`."""
    clean_headings = [str(h).strip() for h in (headings or []) if str(h).strip()]
    clean_captions = [str(c).strip() for c in (captions or []) if str(c).strip()]
    contextualized = (
        f"{' > '.join(clean_headings)}\n{summary}" if clean_headings else summary
    )
    if not clean_headings and clean_captions:
        contextualized = f"{clean_captions[0]}\n{summary}"

    resolved_table_sum = table_summary or (summary if content_type == "table_summary" else None)
    resolved_image_sum = image_summary or (summary if content_type == "image_summary" else None)
    resolved_pc = _merge_summaries_into_page_content(
        summary,
        image_summary=resolved_image_sum,
        table_summary=resolved_table_sum,
    )

    num_tokens = GeminiTokenEstimator(max_tokens=max_tokens).count_tokens(contextualized)
    meta = ChunkMetadata(
        source_file=source_file or file_id,
        page_numbers=sorted({int(p) for p in (page_numbers or []) if p is not None}),
        headings=clean_headings,
        captions=clean_captions,
        num_tokens=num_tokens,
        doc_items_count=1,
        is_contextualized=bool(contextualized != (raw_text or summary)),
        summary=summary,
        section_path=" > ".join(clean_headings) if clean_headings else None,
        docling_self_refs=list(docling_self_refs or []),
        docling_parent_refs=list(docling_parent_refs or []),
        docling_child_refs=list(docling_child_refs or []),
        docling_labels=list(docling_labels or []),
        content_type=content_type,
        table_summary=resolved_table_sum,
        image_summary=resolved_image_sum,
        base64_uri=base64_uri,
        extra=dict(extra_metadata or {}),
    )
    return ProcessedChunk(
        chunk_id=f"{file_id}#chunk_{chunk_index:05d}",
        index=chunk_index,
        text=raw_text if (raw_text and raw_text.strip()) else summary,
        contextualized_text=contextualized,
        page_content=resolved_pc,
        metadata=meta,
    )


def chunk_docling_document(
    dl_doc: DoclingDocument,
    chunker: Optional[HybridChunker] = None,
    page_offset: int = 0,
    source_file: Optional[str] = None,
    chunk_index_offset: int = 0,
    extra_metadata: Optional[Dict[str, Any]] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    merge_peers: bool = True,
    summarize_multimodal: bool = True,
    multimodal_model: Optional[str] = None,
    multimodal_fallback_model: Optional[str] = None,
    multimodal_api_key: Optional[str] = None,
) -> List[ProcessedChunk]:
    """Execute structure-aware chunking on a DoclingDocument using HybridChunker.

    What:
        Applies HybridChunker to the document, extracts raw text and contextualized text
        (via chunker.contextualize(chunk)), extracts page provenance and heading breadcrumbs,
        summarizes extracted tables and images through a low-level Google LLM into `page_content`,
        and constructs ProcessedChunk objects.

    Why:
        Decouples the chunking operation from file conversion, allowing already converted
        sub-documents or MultimodalDocument objects to be chunked independently without
        re-parsing the source files.
    """
    if chunker is None:
        chunker = build_hybrid_chunker(
            max_tokens=max_tokens, merge_peers=merge_peers)

    doc_name = getattr(dl_doc, "name", "document") or "document"
    file_id = Path(source_file).name if source_file else doc_name

    # Index Docling tables & pictures by self_ref for multimodal extraction
    table_by_ref: Dict[str, Any] = {}
    for tbl_item in (getattr(dl_doc, "tables", None) or []):
        t_ref = _extract_cref(getattr(tbl_item, "self_ref", None))
        if t_ref:
            table_by_ref[t_ref] = tbl_item

    picture_by_ref: Dict[str, Any] = {}
    for pic_item in (getattr(dl_doc, "pictures", None) or []):
        p_ref = _extract_cref(getattr(pic_item, "self_ref", None))
        if p_ref:
            picture_by_ref[p_ref] = pic_item

    seen_picture_refs: set[str] = set()
    chunks: List[ProcessedChunk] = []
    idx = chunk_index_offset

    with _logfire_span("hybrid_chunker.chunk", doc_name=doc_name, page_offset=page_offset) as span:
        for raw_chunk in chunker.chunk(dl_doc):
            # 1. Raw and Contextualized Text
            # contextualize() automatically prepends hierarchical headers and captions
            raw_text = raw_chunk.text or ""
            try:
                contextualized_text = chunker.contextualize(
                    raw_chunk) or raw_text
            except Exception as e:
                logger.debug(
                    f"contextualize() failed on chunk {idx}: {e}. Using raw text.")
                contextualized_text = raw_text

            # 2. Extract Headings Breadcrumbs
            headings: List[str] = []
            if hasattr(raw_chunk, "meta") and getattr(raw_chunk.meta, "headings", None):
                headings = [str(h)
                            for h in raw_chunk.meta.headings if str(h).strip()]

            # 3. Extract Captions
            captions: List[str] = []
            if hasattr(raw_chunk, "meta") and getattr(raw_chunk.meta, "captions", None):
                captions = [str(c)
                            for c in raw_chunk.meta.captions if str(c).strip()]

            # 4. Extract Page Numbers and Docling Document Item Graph References
            # Adjust by page_offset if this document is a sliced sub-document batch
            page_set = set()
            doc_items_count = 0
            doc_items = getattr(raw_chunk.meta, "doc_items", None) if hasattr(raw_chunk, "meta") else None
            if doc_items:
                doc_items_count = len(doc_items)
                for item in doc_items:
                    prov_list = getattr(item, "prov", None) or []
                    for p in prov_list:
                        p_no = getattr(p, "page_no", None)
                        if p_no is not None:
                            page_set.add(int(p_no) + page_offset)

            item_rels = _extract_docling_item_relationships(doc_items)
            sorted_pages = sorted(list(page_set))

            # 4b. Detect if chunk represents an extracted table or picture & run through low-level Google LLM
            is_table_chunk = (
                "table" in item_rels["labels"]
                or any(ref in table_by_ref for ref in item_rels["self_refs"])
            )
            is_picture_chunk = (
                "picture" in item_rels["labels"]
                or any(ref in picture_by_ref for ref in item_rels["self_refs"])
            )
            for ref in item_rels["self_refs"]:
                if ref in picture_by_ref:
                    seen_picture_refs.add(ref)

            chunk_content_type = "text"
            chunk_summary: Optional[str] = None
            chunk_page_content: Optional[str] = None
            chunk_table_summary: Optional[str] = None
            chunk_image_summary: Optional[str] = None
            chunk_base64_uri: Optional[str] = None
            has_non_mm_items = any(
                lbl not in ("table", "picture") for lbl in item_rels["labels"]
            )

            if is_picture_chunk:
                matched_pics = [
                    picture_by_ref[ref] for ref in item_rels["self_refs"] if ref in picture_by_ref
                ]
                pic_img: Any = None
                pic_caption: Optional[str] = captions[0] if captions else None
                for p_obj in matched_pics:
                    if pic_img is None:
                        try:
                            pic_img = p_obj.get_image(dl_doc)
                        except Exception:
                            pic_img = getattr(p_obj, "image", None)
                    if not pic_caption:
                        try:
                            pic_caption = p_obj.caption_text(dl_doc) or None
                        except Exception:
                            pass
                if (
                    pic_img is None
                    and source_file
                    and Path(source_file).suffix.lower() in IMAGE_DOCUMENT_EXTENSIONS
                    and Path(source_file).exists()
                ):
                    pic_img = source_file
                chunk_base64_uri = _image_to_base64_uri(pic_img)

                if summarize_multimodal:
                    chunk_image_summary = summarize_image_with_low_level_llm(
                        image=pic_img,
                        caption=pic_caption,
                        context=" > ".join(headings) if headings else None,
                        description=raw_text or None,
                        model=multimodal_model,
                        fallback_model=multimodal_fallback_model,
                        api_key=multimodal_api_key,
                    )

            if summarize_multimodal and is_table_chunk:
                matched_tables = [
                    table_by_ref[ref] for ref in item_rels["self_refs"] if ref in table_by_ref
                ]
                tbl_md_parts: List[str] = []
                tbl_html: Optional[str] = None
                tbl_caption: Optional[str] = captions[0] if captions else None
                tbl_img: Any = None
                for t_obj in matched_tables:
                    try:
                        md_val = t_obj.export_to_markdown(dl_doc)
                        if md_val and md_val.strip():
                            tbl_md_parts.append(md_val.strip())
                    except Exception:
                        pass
                    if tbl_html is None:
                        try:
                            tbl_html = t_obj.export_to_html(dl_doc)
                        except Exception:
                            pass
                    if not tbl_caption:
                        try:
                            tbl_caption = t_obj.caption_text(dl_doc) or None
                        except Exception:
                            pass
                    if tbl_img is None:
                        try:
                            tbl_img = t_obj.get_image(dl_doc)
                        except Exception:
                            pass

                effective_table_md = "\n\n".join(tbl_md_parts) if tbl_md_parts else raw_text
                chunk_table_summary = summarize_table_with_low_level_llm(
                    table_markdown=effective_table_md,
                    table_html=tbl_html,
                    caption=tbl_caption,
                    context=" > ".join(headings) if headings else None,
                    table_image=tbl_img,
                    model=multimodal_model,
                    fallback_model=multimodal_fallback_model,
                    api_key=multimodal_api_key,
                )
                if effective_table_md and not has_non_mm_items:
                    raw_text = effective_table_md

            if chunk_image_summary or chunk_table_summary:
                if chunk_table_summary and not chunk_image_summary and not has_non_mm_items:
                    chunk_content_type = "table_summary"
                    chunk_summary = chunk_table_summary
                    base_pc = chunk_table_summary
                elif chunk_image_summary and not chunk_table_summary and not has_non_mm_items:
                    chunk_content_type = "image_summary"
                    chunk_summary = chunk_image_summary
                    base_pc = chunk_image_summary
                    if not raw_text.strip():
                        raw_text = chunk_image_summary
                else:
                    # Mixed chunk (e.g. text + table/image, or both image and table)
                    if chunk_table_summary and not chunk_image_summary:
                        chunk_content_type = "table_summary"
                    elif chunk_image_summary and not chunk_table_summary:
                        chunk_content_type = "image_summary"
                    else:
                        chunk_content_type = "table_summary" if is_table_chunk else "image_summary"
                    base_pc = contextualized_text if has_non_mm_items else ""
                    chunk_summary = _merge_summaries_into_page_content(
                        None,
                        image_summary=chunk_image_summary,
                        table_summary=chunk_table_summary,
                    )
                    if not raw_text.strip():
                        raw_text = chunk_summary

                chunk_page_content = _merge_summaries_into_page_content(
                    base_pc,
                    image_summary=chunk_image_summary,
                    table_summary=chunk_table_summary,
                )
                contextualized_text = (
                    f"{' > '.join(headings)}\n{chunk_page_content}"
                    if headings and not has_non_mm_items
                    else chunk_page_content
                )

            # 5. Token Count Estimation via GeminiTokenEstimator
            num_tokens = None
            if hasattr(chunker, "tokenizer") and hasattr(chunker.tokenizer, "count_tokens"):
                try:
                    num_tokens = chunker.tokenizer.count_tokens(
                        contextualized_text)
                except Exception:
                    pass

            # 6. Build Structured Metadata with Docling relationship breadcrumbs
            meta = ChunkMetadata(
                source_file=source_file or doc_name,
                page_numbers=sorted_pages,
                headings=headings,
                captions=captions,
                num_tokens=num_tokens,
                doc_items_count=doc_items_count,
                is_contextualized=bool(contextualized_text != raw_text),
                summary=chunk_summary,
                section_path=" > ".join(headings) if headings else None,
                docling_self_refs=item_rels["self_refs"],
                docling_parent_refs=item_rels["parent_refs"],
                docling_child_refs=item_rels["child_refs"],
                docling_labels=item_rels["labels"],
                content_type=chunk_content_type,
                table_summary=chunk_table_summary,
                image_summary=chunk_image_summary,
                base64_uri=chunk_base64_uri,
                extra=extra_metadata or {},
            )

            chunk_id = f"{file_id}#chunk_{idx:05d}"
            chunks.append(
                ProcessedChunk(
                    chunk_id=chunk_id,
                    index=idx,
                    text=raw_text,
                    contextualized_text=contextualized_text,
                    page_content=chunk_page_content,
                    metadata=meta,
                )
            )
            idx += 1

        # 7. Extract Docling PictureItems skipped by HybridChunker (which omits picture-only nodes)
        if summarize_multimodal:
            is_img_source = bool(
                source_file
                and Path(source_file).suffix.lower() in IMAGE_DOCUMENT_EXTENSIONS
                and Path(source_file).exists()
            )
            for pic_item in (getattr(dl_doc, "pictures", None) or []):
                pic_ref = _extract_cref(getattr(pic_item, "self_ref", None))
                if pic_ref and pic_ref in seen_picture_refs:
                    continue

                pic_img: Any = None
                try:
                    pic_img = pic_item.get_image(dl_doc)
                except Exception:
                    pic_img = getattr(pic_item, "image", None)
                if pic_img is None and is_img_source:
                    pic_img = source_file

                pic_caption: Optional[str] = None
                try:
                    pic_caption = pic_item.caption_text(dl_doc) or None
                except Exception:
                    pass

                pic_pages: List[int] = []
                for p in (getattr(pic_item, "prov", None) or []):
                    p_no = getattr(p, "page_no", None)
                    if p_no is not None:
                        pic_pages.append(int(p_no) + page_offset)

                pic_annots: List[str] = []
                try:
                    raw_annots = pic_item.get_annotations()
                    if raw_annots:
                        pic_annots = [str(a) for a in raw_annots]
                except Exception:
                    pass

                pic_rels = _extract_docling_item_relationships([pic_item])
                pic_b64_uri = _image_to_base64_uri(pic_img)
                pic_summary = summarize_image_with_low_level_llm(
                    image=pic_img,
                    caption=pic_caption,
                    label=pic_rels["labels"][0] if pic_rels["labels"] else "picture",
                    annotations=pic_annots,
                    model=multimodal_model,
                    fallback_model=multimodal_fallback_model,
                    api_key=multimodal_api_key,
                )
                chunks.append(
                    _build_multimodal_chunk(
                        file_id=file_id,
                        chunk_index=idx,
                        summary=pic_summary,
                        content_type="image_summary",
                        raw_text=pic_summary,
                        source_file=source_file or doc_name,
                        page_numbers=pic_pages or [1 + page_offset],
                        captions=[pic_caption] if pic_caption else [],
                        docling_self_refs=pic_rels["self_refs"],
                        docling_parent_refs=pic_rels["parent_refs"],
                        docling_child_refs=pic_rels["child_refs"],
                        docling_labels=pic_rels["labels"] or ["picture"],
                        base64_uri=pic_b64_uri,
                        extra_metadata=extra_metadata,
                        max_tokens=max_tokens,
                    )
                )
                idx += 1

            # Fallback if a standalone image DoclingDocument yielded zero chunks
            if not chunks and is_img_source:
                img_b64_uri = _image_to_base64_uri(source_file)
                img_summary = summarize_image_with_low_level_llm(
                    image=source_file,
                    caption=file_id,
                    label="source_image",
                    model=multimodal_model,
                    fallback_model=multimodal_fallback_model,
                    api_key=multimodal_api_key,
                )
                chunks.append(
                    _build_multimodal_chunk(
                        file_id=file_id,
                        chunk_index=idx,
                        summary=img_summary,
                        content_type="image_summary",
                        raw_text=img_summary,
                        source_file=source_file or doc_name,
                        page_numbers=[1 + page_offset],
                        captions=[file_id],
                        docling_labels=["picture"],
                        base64_uri=img_b64_uri,
                        extra_metadata=extra_metadata,
                        max_tokens=max_tokens,
                    )
                )

        _link_chunk_relationships(chunks)

        total_tokens = sum(c.metadata.num_tokens or 0 for c in chunks)
        avg_tokens = round(total_tokens / len(chunks), 2) if chunks else 0.0
        span.set_attributes({
            "chunks.count": len(chunks),
            "chunks.total_tokens": total_tokens,
            "chunks.avg_tokens": avg_tokens,
        })

    return chunks


# ==============================================================================
# STREAMING DECOUPLED PARALLEL CONVERTER & CHUNKER
# ==============================================================================


def stream_convert_and_chunk(
    source: Union[str, Path, io.BytesIO, DocumentStream],
    page_chunk_size: int = DEFAULT_PAGE_CHUNK_SIZE,
    doc_batch_concurrency: int = DEFAULT_DOC_BATCH_CONCURRENCY,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    merge_peers: bool = True,
    do_ocr: Optional[bool] = None,
    layout_batch_size: int = DEFAULT_LAYOUT_BATCH_SIZE,
    ocr_batch_size: int = DEFAULT_OCR_BATCH_SIZE,
    table_batch_size: int = DEFAULT_TABLE_BATCH_SIZE,
    document_timeout: float = DEFAULT_DOCUMENT_TIMEOUT,
    converter: Optional[DocumentConverter] = None,
    chunker: Optional[HybridChunker] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    summarize_multimodal: bool = True,
    multimodal_model: Optional[str] = None,
    multimodal_fallback_model: Optional[str] = None,
    multimodal_api_key: Optional[str] = None,
    generate_picture_images: Optional[bool] = None,
) -> Iterator[ProcessedChunk]:
    """Streamingly convert and structure-chunk a document using parallel page batches.

    What:
        1. Slices large PDFs into parallel page batches (e.g., 25-50 pages).
        2. Configures DocumentConverter with ThreadedPdfPipelineOptions and sets
           doc_batch_concurrency to parallelize conversion across workers.
        3. Calls convert_all() to stream conversion results back as each batch finishes.
        4. Immediately streams each converted sub-document into HybridChunker without
           calling DoclingDocument.concatenate().
        5. Yields ProcessedChunk instances in real-time as chunks are generated.

    Why:
        1. Memory Efficiency: Calling DoclingDocument.concatenate() on multi-hundred-page
           documents incurs massive memory allocations and object graph traversals. Streaming
           each sub-document straight into HybridChunker maintains a flat memory profile.
        2. Progressive Stream: Downstream ingestion steps can begin vectorizing or processing
           the first page batch immediately without waiting for page 500 to finish.
        3. Fault Isolation: If a corrupt element in batch 4 triggers a timeout or partial failure,
           earlier batches (1-3) have already been safely chunked and emitted.
    """
    with _logfire_span(
        "chunker.stream_convert_and_chunk",
        source=str(source) if not isinstance(
            source, io.BytesIO) else "BytesIO",
        page_chunk_size=page_chunk_size,
        doc_batch_concurrency=doc_batch_concurrency,
        max_tokens=max_tokens,
    ):
        # 1. Resolve source path and type
        source_path: Optional[Path] = None
        is_pdf = False
        is_image_source = False
        source_name = "document"

        if isinstance(source, (str, Path)):
            p = Path(source).resolve()
            if p.exists() and p.is_file():
                source_path = p
                source_name = p.name
                ext = p.suffix.lower()
                is_pdf = ext == ".pdf"
                is_image_source = ext in IMAGE_DOCUMENT_EXTENSIONS
        elif isinstance(source, DocumentStream):
            source_name = source.name
            ext = Path(source.name).suffix.lower()
            is_pdf = ext == ".pdf"
            is_image_source = ext in IMAGE_DOCUMENT_EXTENSIONS

        # 1b. Direct fast-path for standalone image documents: extract image and summarize via low-level Google LLM
        if is_image_source and summarize_multimodal and converter is None:
            raw_image_source: Any = source_path
            if raw_image_source is None and isinstance(source, DocumentStream):
                raw_bytes = source.stream.read()
                if hasattr(source.stream, "seek"):
                    source.stream.seek(0)
                raw_image_source = raw_bytes
            img_b64_uri = _image_to_base64_uri(raw_image_source)
            img_summary = summarize_image_with_low_level_llm(
                image=raw_image_source,
                caption=source_name,
                label="source_image",
                model=multimodal_model,
                fallback_model=multimodal_fallback_model,
                api_key=multimodal_api_key,
            )
            yield _build_multimodal_chunk(
                file_id=source_name,
                chunk_index=0,
                summary=img_summary,
                content_type="image_summary",
                raw_text=img_summary,
                source_file=str(source_path) if source_path else source_name,
                page_numbers=[1],
                captions=[source_name],
                docling_labels=["picture"],
                base64_uri=img_b64_uri,
                extra_metadata=extra_metadata,
                max_tokens=max_tokens,
            )
            return

        # 2. Determine OCR necessity (skip OCR on digital PDFs)
        active_do_ocr = do_ocr
        if active_do_ocr is None and is_pdf and source_path is not None:
            active_do_ocr = not is_digital_pdf(source_path)

        # 3. Initialize Threaded Converter if not supplied
        if converter is None:
            enable_pic_imgs = (
                bool(generate_picture_images)
                if generate_picture_images is not None
                else bool(summarize_multimodal)
            )
            pipeline_opts = build_threaded_pdf_options(
                do_ocr=active_do_ocr,
                layout_batch_size=layout_batch_size,
                ocr_batch_size=ocr_batch_size,
                table_batch_size=table_batch_size,
                document_timeout=document_timeout,
                generate_page_images=False,
                generate_picture_images=enable_pic_imgs,
                images_scale=1.0,
            )
            format_options = {
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
            }
            converter = DocumentConverter(format_options=format_options)

        # 4. Initialize HybridChunker with GeminiTokenEstimator if not supplied
        if chunker is None:
            chunker = build_hybrid_chunker(
                max_tokens=max_tokens,
                merge_peers=merge_peers,
            )

        # 5. Configure Docling's concurrent batch settings for convert_all()
        docling_settings.perf.doc_batch_concurrency = max(
            1, doc_batch_concurrency)
        docling_settings.perf.doc_batch_size = max(
            docling_settings.perf.doc_batch_concurrency, 2)

        # 6. Prepare sliced DocumentStreams for large PDFs or single source
        page_offsets: Dict[str, int] = {}
        input_sources: List[Union[Path, DocumentStream]] = []

        if is_pdf and source_path is not None:
            try:
                sliced_batches = slice_pdf_to_page_batches(
                    source_path, page_chunk_size=page_chunk_size
                )
                for start_p, end_p, stream in sliced_batches:
                    input_sources.append(stream)
                    # Provenance page_no in a sliced sub-doc is 1-based from slice start;
                    # offset maps it back to original document page number: (start_p - 1)
                    page_offsets[stream.name] = start_p - 1
            except Exception as e:
                logger.warning(
                    f"Failed to slice PDF '{source_path}': {e}. Processing as single document."
                )
                input_sources = [source_path]
                page_offsets[source_path.name] = 0
        else:
            if isinstance(source, (str, Path)):
                input_sources = [Path(source)]
                page_offsets[Path(source).name] = 0
            elif isinstance(source, DocumentStream):
                input_sources = [source]
                page_offsets[source.name] = 0

        # 7. Execute parallel conversion and stream results into HybridChunker
        chunk_idx = 0
        logger.info(
            f"Converting and chunking {len(input_sources)} stream batch(es) "
            f"with concurrency={doc_batch_concurrency}..."
        )

        for conv_res in converter.convert_all(input_sources, raises_on_error=False):
            if conv_res.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
                logger.warning(
                    f"Conversion error on '{conv_res.input.file.name}' with status: {conv_res.status}. "
                    f"Errors: {[err.error_message for err in conv_res.errors]}"
                )
                continue

            sub_doc: DoclingDocument = conv_res.document
            doc_key = conv_res.input.file.name
            offset = page_offsets.get(doc_key, 0)

            # Stream each converted sub-document straight into HybridChunker
            batch_chunks = chunk_docling_document(
                dl_doc=sub_doc,
                chunker=chunker,
                page_offset=offset,
                source_file=str(source_path) if source_path else source_name,
                chunk_index_offset=chunk_idx,
                extra_metadata=extra_metadata,
                summarize_multimodal=summarize_multimodal,
                multimodal_model=multimodal_model,
                multimodal_fallback_model=multimodal_fallback_model,
                multimodal_api_key=multimodal_api_key,
            )

            for chunk in batch_chunks:
                yield chunk
                chunk_idx += 1


# ==============================================================================
# MAIN CHUNKING ENTRY POINTS
# ==============================================================================


def enrich_chunks_with_contextual_metadata(
    chunks: Sequence[ProcessedChunk],
    document_title: Optional[str] = None,
    document_metadata: Optional[Dict[str, Any]] = None,
    enable_llm_tagging: bool = False,
    enable_prepending: bool = True,
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
) -> List[ProcessedChunk]:
    """Extract high-signal educational/neuroscience metadata and prepend headers before embedding."""
    if not chunks:
        return []
    from app.ingestion.metadata_optimizer import (
        batch_extract_and_prepend_chunks,
        format_prepended_chunk_text,
    )

    # Preserve pre-generated LLM summaries for image/table chunks so heuristic tagging does not overwrite them
    preserved_multimodal_summaries: Dict[str, str] = {}
    for ch in chunks:
        if (
            ch.metadata.content_type in ("image_summary", "table_summary")
            and ch.metadata.summary
            and ch.metadata.summary.strip()
        ):
            preserved_multimodal_summaries[ch.chunk_id] = ch.metadata.summary.strip()

    enriched = list(
        batch_extract_and_prepend_chunks(
            chunks=chunks,
            document_title=document_title,
            document_metadata=document_metadata,
            enable_llm=enable_llm_tagging,
            enable_prepending=enable_prepending,
            model=tagging_model,
            fallback_model=tagging_fallback_model,
        )
    )

    for ch in enriched:
        if ch.chunk_id in preserved_multimodal_summaries:
            mm_summary = preserved_multimodal_summaries[ch.chunk_id]
            ch.metadata.summary = mm_summary
            ch.page_content = _merge_summaries_into_page_content(
                mm_summary,
                image_summary=ch.metadata.image_summary,
                table_summary=ch.metadata.table_summary,
            )
            if enable_prepending:
                ch.prepended_text = format_prepended_chunk_text(
                    chunk_text=ch.page_content,
                    headings=ch.metadata.headings or ch.metadata.captions or None,
                    domain_terminology=ch.metadata.domain_terminology,
                    summary=None,  # mm_summary already contains the full explanation & summary
                )
                if "\n\n" in ch.prepended_text:
                    ch.metadata.prepended_metadata_header = ch.prepended_text.split("\n\n", 1)[0]
                else:
                    ch.metadata.prepended_metadata_header = None
        elif ch.metadata.image_summary or ch.metadata.table_summary:
            if enable_prepending and ch.prepended_text:
                ch.prepended_text = _merge_summaries_into_page_content(
                    ch.prepended_text,
                    image_summary=ch.metadata.image_summary,
                    table_summary=ch.metadata.table_summary,
                )
            base_pc = ch.page_content or ch.prepended_text or ch.contextualized_text or ch.text
            ch.page_content = _merge_summaries_into_page_content(
                base_pc,
                image_summary=ch.metadata.image_summary,
                table_summary=ch.metadata.table_summary,
            )

    return enriched


def chunk_text(
    text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    source_file: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    enable_metadata_optimization: bool = True,
    enable_llm_tagging: bool = False,
    enable_prepending: bool = True,
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
) -> List[ProcessedChunk]:
    """Chunk raw text or markdown into ProcessedChunk objects using paragraph boundaries and token estimation.

    Args:
        text: Raw text or markdown string to chunk.
        max_tokens: Maximum token budget per chunk.
        source_file: Identifier or filename of the source file.
        extra_metadata: Additional metadata dictionary to attach to chunks.
        enable_metadata_optimization: Extract structured filter metadata and prepend context (default: True).
        enable_llm_tagging: Use lightweight LLM for tag extraction instead of fast heuristics (default: False).
        enable_prepending: Prepend contextual metadata header to `prepended_text` before embedding (default: True).
        tagging_model: Optional lightweight LLM model override.
        tagging_fallback_model: Optional fallback LLM model override.

    Returns:
        List of ProcessedChunk objects with estimated token counts, structured metadata, and prepended embedding text.
    """
    if not text or not text.strip():
        return []

    estimator = GeminiTokenEstimator(max_tokens=max_tokens)
    paragraphs = text.split("\n\n")
    chunks: List[ProcessedChunk] = []

    current_paragraphs: List[str] = []
    current_tokens = 0
    idx = 0
    file_id = Path(source_file).name if source_file else "document"

    def _make_text_chunk(chunk_idx: int, body: str, num_tokens: int, doc_items_count: int) -> ProcessedChunk:
        return ProcessedChunk(
            chunk_id=f"{file_id}#chunk_{chunk_idx:05d}",
            index=chunk_idx,
            text=body,
            contextualized_text=body,
            metadata=ChunkMetadata(
                source_file=source_file or file_id,
                page_numbers=[1],
                headings=[],
                captions=[],
                num_tokens=num_tokens,
                doc_items_count=doc_items_count,
                is_contextualized=False,
                extra=extra_metadata or {},
            ),
        )

    for para in paragraphs:
        p_str = para.strip()
        if not p_str:
            continue
        p_tokens = estimator.count_tokens(p_str)

        # Handle individual paragraph that exceeds max_tokens on its own
        if p_tokens > max_tokens:
            if current_paragraphs:
                chunks.append(
                    _make_text_chunk(
                        idx,
                        "\n\n".join(current_paragraphs),
                        current_tokens,
                        len(current_paragraphs),
                    )
                )
                idx += 1
                current_paragraphs = []
                current_tokens = 0

            # Sub-split long paragraph by words
            words = p_str.split()
            sub_words: List[str] = []
            for w in words:
                sub_words.append(w)
                if estimator.count_tokens(" ".join(sub_words)) >= max_tokens:
                    sub_str = " ".join(sub_words)
                    chunks.append(
                        _make_text_chunk(idx, sub_str, estimator.count_tokens(sub_str), 1)
                    )
                    idx += 1
                    sub_words = []
            if sub_words:
                sub_str = " ".join(sub_words)
                current_paragraphs.append(sub_str)
                current_tokens += estimator.count_tokens(sub_str)
            continue

        if current_tokens + p_tokens > max_tokens and current_paragraphs:
            chunks.append(
                _make_text_chunk(
                    idx,
                    "\n\n".join(current_paragraphs),
                    current_tokens,
                    len(current_paragraphs),
                )
            )
            idx += 1
            current_paragraphs = [p_str]
            current_tokens = p_tokens
        else:
            current_paragraphs.append(p_str)
            current_tokens += p_tokens

    if current_paragraphs:
        chunks.append(
            _make_text_chunk(
                idx,
                "\n\n".join(current_paragraphs),
                current_tokens,
                len(current_paragraphs),
            )
        )

    if chunks:
        _link_chunk_relationships(chunks)

    if enable_metadata_optimization and chunks:
        chunks = enrich_chunks_with_contextual_metadata(
            chunks=chunks,
            document_title=file_id,
            document_metadata=extra_metadata,
            enable_llm_tagging=enable_llm_tagging,
            enable_prepending=enable_prepending,
            tagging_model=tagging_model,
            tagging_fallback_model=tagging_fallback_model,
        )

    total_tokens = sum(c.metadata.num_tokens or 0 for c in chunks)
    avg_tokens = round(total_tokens / len(chunks), 2) if chunks else 0.0
    logger.debug(
        f"[Logfire] Text chunking completed for '{file_id}': {len(chunks)} chunks, {total_tokens} tokens."
    )
    return chunks


def _summarize_multimodal_document_elements(
    doc: MultimodalDocument,
    start_index: int = 0,
    extra_metadata: Optional[Dict[str, Any]] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    include_images: bool = True,
    include_tables: bool = True,
    multimodal_model: Optional[str] = None,
    multimodal_fallback_model: Optional[str] = None,
    multimodal_api_key: Optional[str] = None,
) -> List[ProcessedChunk]:
    """Extract images and/or tables from a MultimodalDocument and summarize via low-level Google LLM."""
    mm_chunks: List[ProcessedChunk] = []
    idx = start_index
    file_id = doc.file_name or "document"
    source_file = doc.file_path or doc.file_name
    ext = (doc.file_extension or "").lower()

    if include_images:
        if doc.images:
            for img in doc.images:
                img_source: Any = img.image or img.base64_uri or img.saved_path
                if img_source is None and ext in IMAGE_DOCUMENT_EXTENSIONS and doc.file_path and Path(doc.file_path).exists():
                    img_source = doc.file_path
                img_b64_uri = getattr(img, "base64_uri", None) or _image_to_base64_uri(img_source)
                img_summary = summarize_image_with_low_level_llm(
                    image=img_source,
                    caption=img.caption,
                    label=img.label,
                    annotations=img.annotations,
                    description=img.description,
                    model=multimodal_model,
                    fallback_model=multimodal_fallback_model,
                    api_key=multimodal_api_key,
                )
                mm_chunks.append(
                    _build_multimodal_chunk(
                        file_id=file_id,
                        chunk_index=idx,
                        summary=img_summary,
                        content_type="image_summary",
                        raw_text=img_summary,
                        source_file=source_file,
                        page_numbers=[img.page_no] if img.page_no else [1],
                        captions=[img.caption] if img.caption else [],
                        docling_labels=[img.label or "picture"],
                        base64_uri=img_b64_uri,
                        extra_metadata=extra_metadata,
                        max_tokens=max_tokens,
                    )
                )
                idx += 1
        elif ext in IMAGE_DOCUMENT_EXTENSIONS and doc.file_path and Path(doc.file_path).exists():
            img_b64_uri = _image_to_base64_uri(doc.file_path)
            img_summary = summarize_image_with_low_level_llm(
                image=doc.file_path,
                caption=file_id,
                label="source_image",
                model=multimodal_model,
                fallback_model=multimodal_fallback_model,
                api_key=multimodal_api_key,
            )
            mm_chunks.append(
                _build_multimodal_chunk(
                    file_id=file_id,
                    chunk_index=idx,
                    summary=img_summary,
                    content_type="image_summary",
                    raw_text=img_summary,
                    source_file=source_file,
                    page_numbers=[1],
                    captions=[file_id],
                    docling_labels=["picture"],
                    base64_uri=img_b64_uri,
                    extra_metadata=extra_metadata,
                    max_tokens=max_tokens,
                )
            )
            idx += 1

    if include_tables:
        if doc.tables:
            for tbl in doc.tables:
                tbl_summary = summarize_table_with_low_level_llm(
                    table_markdown=tbl.markdown,
                    table_html=tbl.html,
                    data_rows=tbl.data_rows,
                    caption=tbl.caption,
                    table_image=tbl.table_image,
                    model=multimodal_model,
                    fallback_model=multimodal_fallback_model,
                    api_key=multimodal_api_key,
                )
                mm_chunks.append(
                    _build_multimodal_chunk(
                        file_id=file_id,
                        chunk_index=idx,
                        summary=tbl_summary,
                        content_type="table_summary",
                        raw_text=tbl.markdown or tbl_summary,
                        source_file=source_file,
                        page_numbers=[tbl.page_no] if tbl.page_no else [1],
                        captions=[tbl.caption] if tbl.caption else [],
                        docling_labels=["table"],
                        extra_metadata=extra_metadata,
                        max_tokens=max_tokens,
                    )
                )
                idx += 1
        elif ext in TABLE_DOCUMENT_EXTENSIONS and (doc.markdown_content or doc.plain_text):
            raw_tbl = doc.markdown_content or doc.plain_text
            tbl_summary = summarize_table_with_low_level_llm(
                table_markdown=raw_tbl,
                caption=file_id,
                model=multimodal_model,
                fallback_model=multimodal_fallback_model,
                api_key=multimodal_api_key,
            )
            mm_chunks.append(
                _build_multimodal_chunk(
                    file_id=file_id,
                    chunk_index=idx,
                    summary=tbl_summary,
                    content_type="table_summary",
                    raw_text=raw_tbl,
                    source_file=source_file,
                    page_numbers=[1],
                    captions=[file_id],
                    docling_labels=["table"],
                    extra_metadata=extra_metadata,
                    max_tokens=max_tokens,
                )
            )
            idx += 1

    return mm_chunks


def chunk_document(
    document: Union[MultimodalDocument, DoclingDocument, str, Path, io.BytesIO, DocumentStream],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    merge_peers: bool = True,
    page_chunk_size: int = DEFAULT_PAGE_CHUNK_SIZE,
    doc_batch_concurrency: int = DEFAULT_DOC_BATCH_CONCURRENCY,
    do_ocr: Optional[bool] = None,
    layout_batch_size: int = DEFAULT_LAYOUT_BATCH_SIZE,
    ocr_batch_size: int = DEFAULT_OCR_BATCH_SIZE,
    table_batch_size: int = DEFAULT_TABLE_BATCH_SIZE,
    document_timeout: float = DEFAULT_DOCUMENT_TIMEOUT,
    custom_tokenizer: Optional[BaseTokenizer] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    enable_metadata_optimization: bool = True,
    enable_llm_tagging: bool = False,
    enable_prepending: bool = True,
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
    summarize_multimodal: bool = True,
    multimodal_model: Optional[str] = None,
    multimodal_fallback_model: Optional[str] = None,
    multimodal_api_key: Optional[str] = None,
) -> List[ProcessedChunk]:
    """Execute production-level structure-aware document chunking using Docling HybridChunker.

    What:
        Unified entry point for chunking. Accepts:
        1. MultimodalDocument instances from load.py (extracts raw_document and preserves loader metadata).
        2. Raw DoclingDocument instances.
        3. File paths (str / Path), URLs, or DocumentStreams (runs decoupled parallel conversion and chunking).

    Why:
        Provides a single, intuitive interface that integrates seamlessly with existing
        loaders (load.py) while also supporting direct end-to-end parallel conversion
        and chunking for high-scale ingestion pipelines.

    Args:
        document: MultimodalDocument from load.py, raw DoclingDocument, file path, or stream.
        max_tokens: Max tokens per chunk (default: 1200, tailored for Gemini Embedding 2).
        merge_peers: Whether to merge consecutive undersized items under the same heading (default: True).
        page_chunk_size: Number of pages per sliced PDF batch for large files (default: 30).
        doc_batch_concurrency: Number of concurrent worker threads for convert_all (default: 4).
        do_ocr: Force OCR on/off (None = auto-detect digital vs scanned PDF).
        layout_batch_size: Layout model batch size (default: 4).
        ocr_batch_size: OCR model batch size (default: 4).
        table_batch_size: Table recognition model batch size (default: 4).
        document_timeout: Pipeline conversion timeout in seconds (default: 120.0).
        custom_tokenizer: Optional custom BaseTokenizer (defaults to GeminiTokenEstimator).
        extra_metadata: Additional custom metadata dictionary attached to all chunks.

    Returns:
        List[ProcessedChunk]: Ordered list of structured, contextualized chunks.
    """
    with _logfire_span("chunk_document", max_tokens=max_tokens, merge_peers=merge_peers) as span:
        doc_name = "document"
        doc_level_meta: Dict[str, Any] = dict(extra_metadata or {})
        chunks: List[ProcessedChunk] = []

        # 1. Handle MultimodalDocument returned by load.py
        if isinstance(document, MultimodalDocument):
            doc_name = document.file_name
            logger.info(
                f"Chunking MultimodalDocument '{document.file_name}' using HybridChunker...")
            chunker = build_hybrid_chunker(
                max_tokens=max_tokens,
                merge_peers=merge_peers,
                custom_tokenizer=custom_tokenizer,
            )

            # Combine loader metadata with caller's extra metadata
            combined_meta = dict(document.metadata)
            if extra_metadata:
                combined_meta.update(extra_metadata)
            doc_level_meta = combined_meta

            ext = (document.file_extension or "").lower()
            is_image_doc = ext in IMAGE_DOCUMENT_EXTENSIONS
            is_table_doc = ext in TABLE_DOCUMENT_EXTENSIONS

            if document.raw_document is not None:
                chunks = chunk_docling_document(
                    dl_doc=document.raw_document,
                    chunker=chunker,
                    page_offset=0,
                    source_file=document.file_path or document.file_name,
                    extra_metadata=combined_meta,
                    max_tokens=max_tokens,
                    merge_peers=merge_peers,
                    summarize_multimodal=summarize_multimodal,
                    multimodal_model=multimodal_model,
                    multimodal_fallback_model=multimodal_fallback_model,
                    multimodal_api_key=multimodal_api_key,
                )
                # Ensure standalone image MultimodalDocuments with no PictureItem in raw_document still emit an image_summary chunk
                has_image_chunk = any(c.metadata.content_type == "image_summary" for c in chunks)
                if summarize_multimodal and not has_image_chunk and (is_image_doc or not chunks):
                    chunks.extend(
                        _summarize_multimodal_document_elements(
                            doc=document,
                            start_index=len(chunks),
                            extra_metadata=combined_meta,
                            max_tokens=max_tokens,
                            include_images=True,
                            include_tables=not chunks,
                            multimodal_model=multimodal_model,
                            multimodal_fallback_model=multimodal_fallback_model,
                            multimodal_api_key=multimodal_api_key,
                        )
                    )
            elif document.markdown_content or document.plain_text:
                if summarize_multimodal and (is_image_doc or is_table_doc):
                    chunks = _summarize_multimodal_document_elements(
                        doc=document,
                        start_index=0,
                        extra_metadata=combined_meta,
                        max_tokens=max_tokens,
                        include_images=is_image_doc,
                        include_tables=is_table_doc,
                        multimodal_model=multimodal_model,
                        multimodal_fallback_model=multimodal_fallback_model,
                        multimodal_api_key=multimodal_api_key,
                    )
                else:
                    # Direct text chunking for plain text/unstructured documents
                    text_to_chunk = document.markdown_content or document.plain_text
                    chunks = chunk_text(
                        text=text_to_chunk,
                        max_tokens=max_tokens,
                        source_file=document.file_path or document.file_name,
                        extra_metadata=combined_meta,
                        enable_metadata_optimization=False,
                    )
            else:
                if summarize_multimodal and (document.images or document.tables or is_image_doc):
                    chunks = _summarize_multimodal_document_elements(
                        doc=document,
                        start_index=0,
                        extra_metadata=combined_meta,
                        max_tokens=max_tokens,
                        include_images=True,
                        include_tables=True,
                        multimodal_model=multimodal_model,
                        multimodal_fallback_model=multimodal_fallback_model,
                        multimodal_api_key=multimodal_api_key,
                    )
                elif document.file_path and Path(document.file_path).exists():
                    # If raw_document was not retained, re-stream via file_path
                    chunks = list(
                        stream_convert_and_chunk(
                            source=document.file_path,
                            page_chunk_size=page_chunk_size,
                            doc_batch_concurrency=doc_batch_concurrency,
                            max_tokens=max_tokens,
                            merge_peers=merge_peers,
                            do_ocr=do_ocr,
                            layout_batch_size=layout_batch_size,
                            ocr_batch_size=ocr_batch_size,
                            table_batch_size=table_batch_size,
                            document_timeout=document_timeout,
                            chunker=chunker,
                            extra_metadata=combined_meta,
                            summarize_multimodal=summarize_multimodal,
                            multimodal_model=multimodal_model,
                            multimodal_fallback_model=multimodal_fallback_model,
                            multimodal_api_key=multimodal_api_key,
                        )
                    )
                else:
                    raise ValueError(
                        "MultimodalDocument has no raw_document, text content, or accessible file_path to chunk."
                    )

        # 2. Handle raw DoclingDocument instance directly
        elif isinstance(document, DoclingDocument):
            doc_name = getattr(document, "name", "document") or "document"
            chunker = build_hybrid_chunker(
                max_tokens=max_tokens,
                merge_peers=merge_peers,
                custom_tokenizer=custom_tokenizer,
            )
            chunks = chunk_docling_document(
                dl_doc=document,
                chunker=chunker,
                page_offset=0,
                source_file=getattr(document, "name", "document"),
                extra_metadata=extra_metadata,
                max_tokens=max_tokens,
                merge_peers=merge_peers,
                summarize_multimodal=summarize_multimodal,
                multimodal_model=multimodal_model,
                multimodal_fallback_model=multimodal_fallback_model,
                multimodal_api_key=multimodal_api_key,
            )

        # 3. File path, URL, DocumentStream, or BytesIO -> decoupled streaming pipeline
        else:
            doc_name = str(document)
            chunker = build_hybrid_chunker(
                max_tokens=max_tokens,
                merge_peers=merge_peers,
                custom_tokenizer=custom_tokenizer,
            )
            chunks = list(
                stream_convert_and_chunk(
                    source=document,
                    page_chunk_size=page_chunk_size,
                    doc_batch_concurrency=doc_batch_concurrency,
                    max_tokens=max_tokens,
                    merge_peers=merge_peers,
                    do_ocr=do_ocr,
                    layout_batch_size=layout_batch_size,
                    ocr_batch_size=ocr_batch_size,
                    table_batch_size=table_batch_size,
                    document_timeout=document_timeout,
                    chunker=chunker,
                    extra_metadata=extra_metadata,
                    summarize_multimodal=summarize_multimodal,
                    multimodal_model=multimodal_model,
                    multimodal_fallback_model=multimodal_fallback_model,
                    multimodal_api_key=multimodal_api_key,
                )
            )

        if chunks:
            _link_chunk_relationships(chunks, preserve_existing_parent=True)

        total_tokens = sum(c.metadata.num_tokens or 0 for c in chunks)
        token_list = [c.metadata.num_tokens or 0 for c in chunks]
        avg_tokens = round(total_tokens / len(chunks), 2) if chunks else 0.0
        min_tokens = min(token_list) if token_list else 0
        max_tokens_val = max(token_list) if token_list else 0

        span.set_attributes({
            "chunks.count": len(chunks),
            "chunks.total_tokens": total_tokens,
            "chunks.avg_tokens": avg_tokens,
            "chunks.min_tokens": min_tokens,
            "chunks.max_tokens": max_tokens_val,
        })
        logger.info(
            f"[Logfire] Document chunking completed for '{doc_name}': {len(chunks)} chunks created, "
            f"{total_tokens} total tokens (avg {avg_tokens:.1f}, min {min_tokens}, max {max_tokens_val})."
        )

        if enable_metadata_optimization and chunks:
            chunks = enrich_chunks_with_contextual_metadata(
                chunks=chunks,
                document_title=doc_name,
                document_metadata=doc_level_meta,
                enable_llm_tagging=enable_llm_tagging,
                enable_prepending=enable_prepending,
                tagging_model=tagging_model,
                tagging_fallback_model=tagging_fallback_model,
            )

        return chunks


def stream_chunks(
    document: Union[MultimodalDocument, DoclingDocument, str, Path, io.BytesIO, DocumentStream],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    merge_peers: bool = True,
    page_chunk_size: int = DEFAULT_PAGE_CHUNK_SIZE,
    doc_batch_concurrency: int = DEFAULT_DOC_BATCH_CONCURRENCY,
    do_ocr: Optional[bool] = None,
    layout_batch_size: int = DEFAULT_LAYOUT_BATCH_SIZE,
    ocr_batch_size: int = DEFAULT_OCR_BATCH_SIZE,
    table_batch_size: int = DEFAULT_TABLE_BATCH_SIZE,
    document_timeout: float = DEFAULT_DOCUMENT_TIMEOUT,
    custom_tokenizer: Optional[BaseTokenizer] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    enable_metadata_optimization: bool = True,
    enable_llm_tagging: bool = False,
    enable_prepending: bool = True,
    tagging_model: Optional[str] = None,
    tagging_fallback_model: Optional[str] = None,
    summarize_multimodal: bool = True,
    multimodal_model: Optional[str] = None,
    multimodal_fallback_model: Optional[str] = None,
    multimodal_api_key: Optional[str] = None,
) -> Iterator[ProcessedChunk]:
    """Streamingly yield ProcessedChunk instances in real-time as page batches convert."""
    if isinstance(document, (MultimodalDocument, DoclingDocument)):
        for chunk in chunk_document(
            document=document,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
            custom_tokenizer=custom_tokenizer,
            extra_metadata=extra_metadata,
            enable_metadata_optimization=enable_metadata_optimization,
            enable_llm_tagging=enable_llm_tagging,
            enable_prepending=enable_prepending,
            tagging_model=tagging_model,
            tagging_fallback_model=tagging_fallback_model,
            summarize_multimodal=summarize_multimodal,
            multimodal_model=multimodal_model,
            multimodal_fallback_model=multimodal_fallback_model,
            multimodal_api_key=multimodal_api_key,
        ):
            yield chunk
    else:
        doc_title = document.name if isinstance(document, DocumentStream) else Path(str(document)).name
        for chunk in stream_convert_and_chunk(
            source=document,
            page_chunk_size=page_chunk_size,
            doc_batch_concurrency=doc_batch_concurrency,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
            do_ocr=do_ocr,
            layout_batch_size=layout_batch_size,
            ocr_batch_size=ocr_batch_size,
            table_batch_size=table_batch_size,
            document_timeout=document_timeout,
            extra_metadata=extra_metadata,
            summarize_multimodal=summarize_multimodal,
            multimodal_model=multimodal_model,
            multimodal_fallback_model=multimodal_fallback_model,
            multimodal_api_key=multimodal_api_key,
        ):
            if enable_metadata_optimization:
                chunk = enrich_chunks_with_contextual_metadata(
                    chunks=[chunk],
                    document_title=doc_title,
                    document_metadata=extra_metadata,
                    enable_llm_tagging=enable_llm_tagging,
                    enable_prepending=enable_prepending,
                    tagging_model=tagging_model,
                    tagging_fallback_model=tagging_fallback_model,
                )[0]
            yield chunk


def chunk_multimodal_documents(
    documents: Sequence[MultimodalDocument],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    merge_peers: bool = True,
    **kwargs: Any,
) -> List[ProcessedChunk]:
    """Batch chunk multiple MultimodalDocument instances into a single unified list of chunks.

    Args:
        documents: Sequence of MultimodalDocument instances (from load_directory or load_file).
        max_tokens: Maximum token budget allocated per chunk.
        merge_peers: Whether to merge consecutive undersized items sharing the same parent heading.
        **kwargs: Additional parameters passed to chunk_document.

    Returns:
        Flattened list of all ProcessedChunk objects across all input documents.
    """
    all_chunks: List[ProcessedChunk] = []
    for doc in documents:
        doc_chunks = chunk_document(
            document=doc,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
            **kwargs,
        )
        all_chunks.extend(doc_chunks)
    return all_chunks

