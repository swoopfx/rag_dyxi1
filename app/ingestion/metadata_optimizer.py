"""Metadata Optimization & Lightweight LLM Tagging Service for Neurodivergent Education & Neuroscience RAG.

Three-Layer Ingestion Architecture:
- Layer 1 — Semantic Embedding (used for vector similarity):
  * `headings`, `domain_terminology`, `summary`, and `contextualized_text` are formatted
    into `embedding_text` prior to vectorization.
- Layer 2 — Structured Metadata (used for hard filtering in Qdrant & MySQL):
  * `age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`,
    `doc_type`, `category`, `is_deprecated`.
- Layer 3 — Traceability and Evidence (used for verification):
  * `document_id`, `chunk_id`, `source_file`, `page_numbers`, `entities`,
    `evidence_source`, `raw_text`.
"""

from __future__ import annotations

import contextlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field, model_validator

# Google GenAI imports
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore

from app.config import settings

# Logfire Observability Setup
try:
    import logfire

    _logfire_token = getattr(settings, "LOGFIRE_TOKEN", None) or os.getenv("LOGFIRE_TOKEN")
    logfire.configure(
        send_to_logfire="if-token-present",
        token=_logfire_token,
        service_name="rag-metadata-optimizer",
    )
except Exception:
    logfire = None


class _NoopSpan:
    """No-op span placeholder for when Logfire is unavailable."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: Dict[str, Any]) -> None:
        pass

    def record_exception(self, exception: BaseException) -> None:
        pass


_NOOP_SPAN = _NoopSpan()


@contextlib.contextmanager
def _logfire_span(name: str, **kwargs: Any):
    """Context manager for Logfire distributed tracing and span telemetry."""
    if logfire is not None:
        try:
            cm = logfire.span(name, **kwargs)
        except Exception:
            cm = None

        if cm is not None:
            with cm as span:
                yield span
            return

    yield _NOOP_SPAN


# ==============================================================================
# PYDANTIC STRUCTURED METADATA SCHEMAS (3-LAYER SEPARATION)
# ==============================================================================


class _LLMChunkMetadataExtraction(BaseModel):
    """Internal Gemini-compatible structured output schema aligned to the 3-layer ingestion model."""

    # Layer 1 enrichment fields
    domain_terminology: List[str] = Field(
        default_factory=list,
        description=(
            "Relevant educational and developmental neuroscience domain terms for semantic matching "
            "(e.g. ['zone of proximal development', 'prefrontal cortex', 'tactile desensitization', 'process art'])"
        ),
    )
    summary: Optional[str] = Field(
        default=None,
        description=(
            "A well-detailed, comprehensive 2-4 sentence LLM summary explaining all key "
            "developmental neuroscience concepts, pedagogical mechanisms, practical strategies, "
            "clinical/non-diagnostic guardrails, target age/neurotype context, and empirical findings in the chunk"
        ),
    )

    # Layer 2 structured filter fields
    age_band: Optional[str] = Field(
        default=None,
        description="Target developmental age band normalized as '2-4', '2-6', '4-8', '6-12', '12-18', or 'Early Childhood'",
    )
    neurotypes: List[str] = Field(
        default_factory=list,
        description=(
            "Specific neurodevelopmental profiles or neurotypes referenced "
            "(e.g. ['Autism', 'ADHD', 'Dyslexia', 'Dyscalculia', 'Dysgraphia', 'Dyspraxia', "
            "'Sensory Processing', 'Auditory Processing', 'Speech & Language', 'Tourette Syndrome', 'Neurodivergent'])"
        ),
    )
    cognitive_domains: List[str] = Field(
        default_factory=list,
        description=(
            "All specific cognitive and neurodevelopmental domains addressed "
            "(e.g. ['Executive Function', 'Working Memory', 'Inhibitory Control', 'Cognitive Flexibility', "
            "'Tactile Processing', 'Emotional Regulation', 'Co-Regulation', 'Fine Motor Control', 'Self-Directed Autonomy'])"
        ),
    )
    support_focus: Optional[str] = Field(
        default=None,
        description="Pedagogical or support approach (e.g. 'Scaffolding', 'Process Art', 'Sensory Accommodation', 'Visual Supports', 'Caregiver Reflection', 'Developmental Screening', 'Clinical Guardrails')",
    )
    audience: Optional[str] = Field(
        default=None,
        description="Primary intended reader ('Caregiver', 'Educator', 'Clinician', or 'Researcher')",
    )
    doc_type: Optional[str] = Field(
        default=None,
        description="Document classification (e.g. 'Research Notes', 'Reflection Prompt', 'Caregiver Guide', 'Activity Framework', 'Clinical Guideline', 'Peer-Reviewed Study')",
    )
    category: str = Field(
        default="General",
        description="Primary educational or neuroscience domain (e.g. 'Developmental Neuroscience', 'Sensory Regulation', 'Executive Function', 'Pedagogy & Scaffolding', 'Developmental Milestones', 'Clinical Guardrails', 'Communication & Literacy', 'Emotional Regulation', 'General')",
    )
    is_deprecated: bool = Field(
        default=False,
        description="True if the content describes outdated, superseded, debunked, or contraindicated developmental claims or practices",
    )

    # Layer 3 traceability & evidence fields
    entities: List[str] = Field(
        default_factory=list,
        description="Key theorists, neural structures, clinical bodies, or cited authors (e.g. 'Vygotsky', 'Piaget', 'CDC', 'NAEYC')",
    )
    evidence_source: Optional[str] = Field(
        default=None,
        description="Primary cited authority, study, or institutional evidence source (e.g. 'CDC', 'NAEYC', 'OpenStax', 'Santillo et al. (2025)', 'WestEd')",
    )


class ChunkMetadataTags(BaseModel):
    """Canonical extracted tags partitioned cleanly across Layer 1, Layer 2, and Layer 3."""

    # Layer 1 — Semantic embedding enrichment
    domain_terminology: List[str] = Field(
        default_factory=list,
        description="Relevant educational & neuroscience domain terminology prepended into Layer 1 embedding text",
    )
    summary: Optional[str] = Field(
        default=None,
        description="Concise 1-sentence factual summary prepended into Layer 1 embedding text",
    )

    # Layer 2 — Structured metadata (filtering)
    age_band: Optional[str] = Field(
        default=None,
        description="Normalized developmental age range (e.g. '2-4', '2-6', '6-12')",
    )
    neurotypes: List[str] = Field(
        default_factory=list,
        description="Specific neurodevelopmental profiles/neurotypes for hard filtering",
    )
    cognitive_domains: List[str] = Field(
        default_factory=list,
        description="Specific cognitive/neurodevelopmental domains addressed for hard filtering",
    )
    support_focus: Optional[str] = Field(
        default=None,
        description="Support or pedagogical strategy (e.g. 'Scaffolding', 'Process Art', 'Clinical Guardrails')",
    )
    audience: Optional[str] = Field(
        default=None,
        description="Intended reader ('Caregiver', 'Educator', 'Clinician', 'Researcher')",
    )
    doc_type: Optional[str] = Field(
        default=None,
        description="Document classification (e.g. 'Research Notes', 'Reflection Prompt', 'Caregiver Guide')",
    )
    category: str = Field(
        default="General",
        description="Primary educational or neuroscience category",
    )
    is_deprecated: bool = Field(
        default=False,
        description="True if chunk describes outdated, superseded, debunked, or deprecated guidance",
    )

    # Layer 3 — Traceability and evidence
    entities: List[str] = Field(
        default_factory=list,
        description="Key named theorists, organizations, and frameworks for verification",
    )
    evidence_source: Optional[str] = Field(
        default=None,
        description="Primary cited evidence source, guideline, or study reference",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_aliases(cls, data: Any) -> Any:
        """Accept singular aliases (`neurotype`, `cognitive_domain`) when constructing tags."""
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
        return out

    @property
    def neurotype(self) -> Optional[str]:
        """Primary (first) neurotype for singular convenience access."""
        return self.neurotypes[0] if self.neurotypes else None

    @property
    def cognitive_domain(self) -> Optional[str]:
        """Primary (first) cognitive domain for singular convenience access."""
        return self.cognitive_domains[0] if self.cognitive_domains else None

    def normalize(self) -> "ChunkMetadataTags":
        """Return a normalized copy with deduplicated lists and canonical age bands."""
        norm_age_band: Optional[str] = None
        if self.age_band:
            ab_str = str(self.age_band).strip()
            range_match = re.search(r"(\d{1,2})\s*(?:[-–—]|to)\s*(\d{1,2})", ab_str, re.IGNORECASE)
            if range_match:
                norm_age_band = f"{int(range_match.group(1))}-{int(range_match.group(2))}"
            else:
                norm_age_band = _clean_optional_str(ab_str)

        return ChunkMetadataTags(
            domain_terminology=_dedup_clean_list(self.domain_terminology, limit=12),
            summary=_clean_optional_str(self.summary),
            age_band=norm_age_band,
            neurotypes=_dedup_clean_list(self.neurotypes, limit=8),
            cognitive_domains=_dedup_clean_list(self.cognitive_domains, limit=10),
            support_focus=_clean_optional_str(self.support_focus),
            audience=_clean_optional_str(self.audience),
            doc_type=_clean_optional_str(self.doc_type),
            category=_clean_optional_str(self.category) or "General",
            is_deprecated=bool(self.is_deprecated),
            entities=_dedup_clean_list(self.entities, limit=12),
            evidence_source=_clean_optional_str(self.evidence_source),
        )

    def to_layer2_dict(self) -> Dict[str, Any]:
        """Export Layer 2 structured metadata fields used exclusively for filtering."""
        norm = self.normalize()
        return {
            "age_band": norm.age_band,
            "neurotypes": norm.neurotypes,
            "cognitive_domains": norm.cognitive_domains,
            "support_focus": norm.support_focus,
            "audience": norm.audience,
            "doc_type": norm.doc_type,
            "category": norm.category,
            "is_deprecated": norm.is_deprecated,
        }

    def to_bm25_metadata_text(self, headings: Optional[Sequence[str]] = None) -> str:
        """Build normalized BM25-searchable text over Layer 2 + terminology, entities, evidence, and headings."""
        return build_structured_metadata_text(self, headings=headings)


# ==============================================================================
# NORMALIZATION & MERGE HELPERS
# ==============================================================================


def _clean_optional_str(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned or cleaned.lower() in {"none", "null", "n/a", "unknown"}:
        return None
    return cleaned


def _dedup_clean_list(items: Sequence[Any], limit: Optional[int] = None) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items or []:
        cleaned = _clean_optional_str(str(item) if item is not None else None)
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            out.append(cleaned)
            if limit is not None and len(out) >= limit:
                break
    return out


def _from_llm_extraction(extracted: _LLMChunkMetadataExtraction) -> ChunkMetadataTags:
    return ChunkMetadataTags(
        domain_terminology=extracted.domain_terminology,
        summary=extracted.summary,
        age_band=extracted.age_band,
        neurotypes=extracted.neurotypes,
        cognitive_domains=extracted.cognitive_domains,
        support_focus=extracted.support_focus,
        audience=extracted.audience,
        doc_type=extracted.doc_type,
        category=extracted.category,
        is_deprecated=extracted.is_deprecated,
        entities=extracted.entities,
        evidence_source=extracted.evidence_source,
    ).normalize()


def merge_metadata_tags(
    base: Optional[ChunkMetadataTags],
    specific: Optional[ChunkMetadataTags],
) -> ChunkMetadataTags:
    """Merge document-level (`base`) tags with chunk/element-level (`specific`) tags."""
    if base is None and specific is None:
        return ChunkMetadataTags()
    if base is None:
        return specific.normalize()  # type: ignore[union-attr]
    if specific is None:
        return base.normalize()

    b = base.normalize()
    s = specific.normalize()

    category = s.category if (s.category and s.category != "General") else (b.category or "General")

    return ChunkMetadataTags(
        domain_terminology=_dedup_clean_list([*s.domain_terminology, *b.domain_terminology], limit=12),
        summary=s.summary or b.summary,
        age_band=s.age_band or b.age_band,
        neurotypes=_dedup_clean_list([*s.neurotypes, *b.neurotypes], limit=8),
        cognitive_domains=_dedup_clean_list([*s.cognitive_domains, *b.cognitive_domains], limit=10),
        support_focus=s.support_focus or b.support_focus,
        audience=s.audience or b.audience,
        doc_type=s.doc_type or b.doc_type,
        category=category,
        is_deprecated=s.is_deprecated,
        entities=_dedup_clean_list([*s.entities, *b.entities], limit=12),
        evidence_source=s.evidence_source or b.evidence_source,
    ).normalize()


def tags_from_dict(metadata_dict: Optional[Dict[str, Any]]) -> ChunkMetadataTags:
    """Build a normalized ChunkMetadataTags from an arbitrary metadata dictionary."""
    if not metadata_dict:
        return ChunkMetadataTags()

    def _to_list(raw_val: Any) -> List[str]:
        if not raw_val:
            return []
        if isinstance(raw_val, str):
            return [x.strip() for x in raw_val.split(",") if x.strip()]
        return [str(x).strip() for x in raw_val if x is not None and str(x).strip()]

    return ChunkMetadataTags(
        domain_terminology=_to_list(metadata_dict.get("domain_terminology")),
        summary=metadata_dict.get("summary"),
        age_band=metadata_dict.get("age_band"),
        neurotypes=_to_list(metadata_dict.get("neurotypes") or metadata_dict.get("neurotype")),
        cognitive_domains=_to_list(metadata_dict.get("cognitive_domains") or metadata_dict.get("cognitive_domain")),
        support_focus=metadata_dict.get("support_focus"),
        audience=metadata_dict.get("audience"),
        doc_type=metadata_dict.get("doc_type"),
        category=metadata_dict.get("category") or "General",
        is_deprecated=bool(metadata_dict.get("is_deprecated", False)),
        entities=_to_list(metadata_dict.get("entities")),
        evidence_source=metadata_dict.get("evidence_source"),
    ).normalize()


# ==============================================================================
# LAYER 1 SEMANTIC EMBEDDING FORMATTER
# ==============================================================================


def format_prepended_chunk_text(
    chunk_text: str,
    headings: Optional[Sequence[str]] = None,
    domain_terminology: Optional[Sequence[str]] = None,
    summary: Optional[str] = None,
) -> str:
    """Construct Layer 1 semantic embedding text from headings, domain terminology, summary, and contextualized text.

    Strictly limits embedded text to Layer 1 semantic signals (no Layer 2 filter duplication
    and no Layer 3 file/identifier duplication).
    """
    header_parts: List[str] = []

    if headings:
        clean_headings = [str(h).strip() for h in headings if h and str(h).strip()]
        if clean_headings:
            header_parts.append(f"Headings: {' > '.join(clean_headings)}")

    clean_terms = _dedup_clean_list(domain_terminology or [], limit=12)
    if clean_terms:
        header_parts.append(f"Domain Terminology: {', '.join(clean_terms)}")

    if summary and str(summary).strip():
        header_parts.append(f"Summary: {str(summary).strip()}")

    if not header_parts:
        return chunk_text

    semantic_header = "[Semantic Context | " + " | ".join(header_parts) + "]"
    return f"{semantic_header}\n\n{chunk_text}"


def build_structured_metadata_text(
    tags: Optional[ChunkMetadataTags] = None,
    headings: Optional[Sequence[str]] = None,
    *,
    neurotypes: Optional[Sequence[str]] = None,
    cognitive_domains: Optional[Sequence[str]] = None,
    age_band: Optional[str] = None,
    support_focus: Optional[str] = None,
    audience: Optional[str] = None,
    doc_type: Optional[str] = None,
    category: Optional[str] = None,
    entities: Optional[Sequence[str]] = None,
    evidence_source: Optional[str] = None,
    domain_terminology: Optional[Sequence[str]] = None,
) -> str:
    """Build a canonical, deduplicated lexical text string from structured metadata for BM25 indexing.

    Concatenates Layer 2 structured fields (`neurotypes`, `cognitive_domains`, `age_band`,
    `support_focus`, `audience`, `doc_type`, `category`) plus `entities`, `evidence_source`,
    `domain_terminology`, and `headings` without synthetic label boilerplate so BM25 term
    frequency and document length normalization remain accurate.
    """
    norm = tags.normalize() if tags is not None else None

    raw_items: List[Any] = []
    raw_items.extend(neurotypes if neurotypes is not None else (norm.neurotypes if norm else []))
    raw_items.extend(
        cognitive_domains
        if cognitive_domains is not None
        else (norm.cognitive_domains if norm else [])
    )
    ab_val = age_band if age_band is not None else (norm.age_band if norm else None)
    if ab_val:
        raw_items.append(ab_val)
    sf_val = support_focus if support_focus is not None else (norm.support_focus if norm else None)
    if sf_val:
        raw_items.append(sf_val)
    aud_val = audience if audience is not None else (norm.audience if norm else None)
    if aud_val:
        raw_items.append(aud_val)
    dt_val = doc_type if doc_type is not None else (norm.doc_type if norm else None)
    if dt_val:
        raw_items.append(dt_val)
    cat_val = category if category is not None else (norm.category if norm else None)
    if cat_val and cat_val.lower() != "general":
        raw_items.append(cat_val)
    raw_items.extend(entities if entities is not None else (norm.entities if norm else []))
    ev_val = evidence_source if evidence_source is not None else (norm.evidence_source if norm else None)
    if ev_val:
        raw_items.append(ev_val)
    raw_items.extend(
        domain_terminology
        if domain_terminology is not None
        else (norm.domain_terminology if norm else [])
    )
    raw_items.extend(headings or [])

    deduped = _dedup_clean_list(raw_items)
    if not deduped and cat_val:
        deduped = [cat_val]
    return " | ".join(deduped)


# ==============================================================================
# DETERMINISTIC HEURISTIC EXTRACTOR (ZERO-LATENCY FALLBACK)
# ==============================================================================

_NEUROTYPE_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(autis(?:m|tic)|asd|autism spectrum|asperger)\b", "Autism"),
    (r"\b(adhd|add\b|attention[\s\-]deficit|hyperactiv\w*|inattentive)\b", "ADHD"),
    (r"\b(dyslexi[ac]|phonological[\s\-]processing)\b", "Dyslexia"),
    (r"\b(dyscalculi[ac])\b", "Dyscalculia"),
    (r"\b(dysgraphi[ac])\b", "Dysgraphia"),
    (r"\b(dyspraxi[ac]|developmental coordination)\b", "Dyspraxia"),
    (r"\b(sensory[\s\-]processing|spd|hypersensitiv\w*|hyposensitiv\w*|sensory[\s\-]defensive\w*|sensory[\s\-]seeking)\b", "Sensory Processing"),
    (r"\b(auditory[\s\-]processing|apd)\b", "Auditory Processing"),
    (r"\b(speech delay|apraxia|nonspeaking|non[\s\-]speaking|minimally speaking)\b", "Speech & Language"),
    (r"\b(tourette|tic disorder)\b", "Tourette Syndrome"),
    (r"\b(twice[\s\-]exceptional|2e\b)\b", "Twice-Exceptional (2e)"),
    (r"\b(neurodivergen[tc]\w*|neurodivers\w*)\b", "Neurodivergent"),
]

_COGNITIVE_DOMAIN_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(working memory|short[\s\-]term memory|verbal memory|visuospatial memory)\b", "Working Memory"),
    (r"\b(inhibitory control|impulse control|self[\s\-]control|response inhibition)\b", "Inhibitory Control"),
    (r"\b(cognitive flexibility|set[\s\-]shifting|task[\s\-]switching|mental flexibility)\b", "Cognitive Flexibility"),
    (r"\b(task initiation|planning|sequencing|organization)\b", "Task Initiation & Planning"),
    (r"\b(executive function|executive control|prefrontal)\b", "Executive Function"),
    (r"\b(sustained attention|selective attention|focused attention|distractib\w*)\b", "Sustained Attention"),
    (r"\b(joint attention|shared attention)\b", "Joint Attention"),
    (r"\b(tactile|touch sensitivity|texture)\b", "Tactile Processing"),
    (r"\b(auditory|sound sensitivity|acoustic)\b", "Auditory Processing"),
    (r"\b(visual[\s\-]spatial|visuospatial|visual perception)\b", "Visual-Spatial Processing"),
    (r"\b(propriocept\w*|body awareness|heavy work)\b", "Proprioceptive Processing"),
    (r"\b(vestibular|balance|movement seeking)\b", "Vestibular Processing"),
    (r"\b(sensory[\s\-]processing|sensory regulation|overstimulat\w*|sensory)\b", "Sensory Processing"),
    (r"\b(co[\s\-]regulation|caregiver regulation)\b", "Co-Regulation"),
    (r"\b(emotional regulation|self[\s\-]regulation|meltdown|dysregulat\w*|emotion|mood)\b", "Emotional Regulation"),
    (r"\b(fine motor|crayon|pincer|grip|handwriting|finger)\b", "Fine Motor Control"),
    (r"\b(hand[\s\-]eye coordination|visuomotor)\b", "Visuomotor Integration"),
    (r"\b(gross motor|postural|coordination)\b", "Gross Motor Coordination"),
    (r"\b(symbolic|preoperational|representation|mental representation)\b", "Symbolic Representation"),
    (r"\b(pretend play|process art|drawing|storytelling|open[\s\-]ended play)\b", "Pretend & Process Play"),
    (r"\b(phonological|phonics|decoding|phonemic)\b", "Phonological Awareness"),
    (r"\b(expressive language|speech production|aac|vocabulary)\b", "Expressive Language"),
    (r"\b(receptive language|comprehension|listening)\b", "Receptive Language"),
    (r"\b(pragmatic|social communication|social cue)\b", "Pragmatic Social Communication"),
    (r"\b(autonomy|agency|self[\s\-]directed|choice[\s\-]driven)\b", "Self-Directed Autonomy"),
]

_SUPPORT_FOCUS_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(process art|open[\s\-]ended|choice[\s\-]driven)\b", "Process Art"),
    (r"\b(scaffold\w*|zone of proximal development|zpd|contingent support)\b", "Scaffolding"),
    (r"\b(sensory[\s\-]friendly|sensory accommodation|quiet space|fidget)\b", "Sensory Accommodation"),
    (r"\b(visual support|visual schedule|picture exchange|aac)\b", "Visual Supports"),
    (r"\b(reflection prompt|caregiver reflection|adult[\s\-]only)\b", "Caregiver Reflection"),
    (r"\b(developmental screening|cdc milestone|validated screening)\b", "Developmental Screening"),
    (r"\b(not a diagnosis|do not infer|restraint|guardrail|projective)\b", "Clinical Guardrails"),
]

_AUDIENCE_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(caregivers?|parents?|famil(?:y|ies)|guardians?)\b", "Caregiver"),
    (r"\b(educators?|teachers?|classroom|preschool|pedagog\w*)\b", "Educator"),
    (r"\b(clinicians?|pediatric\w*|therapists?|psychologists?|occupational)\b", "Clinician"),
    (r"\b(researchers?|stud(?:y|ies)|systematic review|psychometric)\b", "Researcher"),
]

_DOC_TYPE_PATTERNS: List[Tuple[str, str]] = [
    (r"\bresearch[\s_\-]+notes\b", "Research Notes"),
    (r"\breflection[\s_\-]+prompt\b", "Reflection Prompt"),
    (r"\bcaregiver[\s_\-]+guide\b", "Caregiver Guide"),
    (r"\bactivity[\s_\-]+framework\b", "Activity Framework"),
    (r"\bclinical[\s_\-]+guideline\b", "Clinical Guideline"),
    (r"\bsystematic[\s_\-]+review\b", "Peer-Reviewed Study"),
    (r"\bframework\b", "Activity Framework"),
    (r"\bguide\b", "Caregiver Guide"),
    (r"\bnotes\b", "Research Notes"),
]

_DOMAIN_TERMINOLOGY_PATTERNS: List[Tuple[str, str]] = [
    (r"\bzone of proximal development\b|\bzpd\b", "zone of proximal development"),
    (r"\bscaffold\w*\b", "responsive scaffolding"),
    (r"\bprocess art\b", "open-ended process art"),
    (r"\bpreoperational\b", "preoperational stage"),
    (r"\bsymbolic[\s\-]function\b|\bsymbolic\b", "symbolic representation"),
    (r"\bprefrontal cortex\b", "prefrontal cortex"),
    (r"\bworking memory\b", "working memory"),
    (r"\binhibitory control\b", "inhibitory control"),
    (r"\bcognitive flexibility\b", "cognitive flexibility"),
    (r"\bexecutive function\b", "executive function"),
    (r"\bsensory[\s\-]processing\b|\btactile\b|\bhypersensitiv\w*\b", "sensory processing"),
    (r"\bco[\s\-]regulation\b|\bemotional regulation\b", "emotional regulation"),
    (r"\bdevelopmental screening\b|\bcdc milestones?\b", "developmental screening"),
    (r"\bprojective\b", "projective interpretation boundary"),
    (r"\bnon[\s\-]diagnostic\b|\bnot a diagnosis\b", "non-diagnostic reflection"),
    (r"\bphonological awareness\b|\bdecoding\b", "phonological awareness"),
    (r"\bfine motor\b|\bgrip\b", "fine motor control"),
    (r"\bmetacognit\w*\b|\breflection\b", "caregiver reflection"),
]

_EVIDENCE_SOURCE_PATTERNS: List[Tuple[str, str]] = [
    (r"\bsantillo et al\.?\b", "Santillo et al. (2025)"),
    (r"\bcrawford et al\.?\b", "Crawford et al. (2012)"),
    (r"\bburkitt\s*(?:&|and)\s*sheppard\b", "Burkitt & Sheppard (2014)"),
    (r"\bcdc\b", "CDC Act Early"),
    (r"\bnaeyc\b", "NAEYC"),
    (r"\bopenstax\b", "OpenStax Psychology 2e"),
    (r"\bbaylor\b", "Baylor Lifespan Human Development"),
    (r"\bwested\b|\bnysed\b", "NYSED / WestEd"),
]


def _fallback_heuristic_tags(
    chunk_text: str,
    document_title: Optional[str] = None,
    headings: Optional[Sequence[str]] = None,
) -> ChunkMetadataTags:
    """Deterministic, zero-latency heuristic extraction partitioned across Layer 1, 2, and 3."""
    text_lower = (chunk_text or "").lower()
    title_str = document_title or ""
    title_clean = re.sub(r"[_/\\\-]+", " ", title_str)
    headings_str = " ".join(headings or [])
    combined_raw = f"{title_clean}\n{headings_str}\n{chunk_text or ''}"
    combined_ctx = combined_raw.lower()

    # Layer 2 — is_deprecated
    deprecation_pattern = (
        r"\b(deprecated|deprecate|obsolete|superseded|discontinued|outdated|debunked)\b"
    )
    is_deprecated = bool(re.search(deprecation_pattern, text_lower))

    # Layer 2 — neurotypes (multi-value)
    neurotypes: List[str] = []
    for pat, label in _NEUROTYPE_PATTERNS:
        if re.search(pat, combined_ctx) and label not in neurotypes:
            neurotypes.append(label)

    # Layer 2 — age_band
    age_band: Optional[str] = None
    age_patterns = [
        r"\b(?:ages?|aged)\s*(\d{1,2})\s*(?:[-–—]|to)\s*(\d{1,2})\b",
        r"\bage[\s_\-]*band\s*[:\-]?\s*(\d{1,2})\s*(?:[-–—]|to)\s*(\d{1,2})\b",
        r"\b(\d{1,2})[\s\-]year[\s\-]old\b",
    ]
    for source_txt in (chunk_text or "", headings_str, title_clean):
        if age_band:
            break
        for i, pat in enumerate(age_patterns):
            m = re.search(pat, source_txt, re.IGNORECASE)
            if m:
                age_band = f"{int(m.group(1))}-{int(m.group(2))}" if i < 2 else m.group(1)
                break

    # Layer 2 — cognitive_domains (multi-value)
    cognitive_domains: List[str] = []
    for pat, label in _COGNITIVE_DOMAIN_PATTERNS:
        if re.search(pat, combined_ctx) and label not in cognitive_domains:
            cognitive_domains.append(label)

    # Layer 2 — support_focus
    support_focus: Optional[str] = None
    for pat, label in _SUPPORT_FOCUS_PATTERNS:
        if re.search(pat, combined_ctx):
            support_focus = label
            break

    # Layer 2 — audience
    audience: Optional[str] = None
    for pat, label in _AUDIENCE_PATTERNS:
        if re.search(pat, f"{title_clean.lower()} {headings_str.lower()} {text_lower}"):
            audience = label
            break

    # Layer 2 — doc_type
    doc_type: Optional[str] = None
    for pat, dtype_name in _DOC_TYPE_PATTERNS:
        if re.search(pat, f"{title_clean.lower()} {headings_str.lower()}"):
            doc_type = dtype_name
            break
    if doc_type is None:
        for pat, dtype_name in _DOC_TYPE_PATTERNS:
            if re.search(pat, text_lower):
                doc_type = dtype_name
                break

    # Layer 2 — category
    category = "General"
    if any(k in combined_ctx for k in ["prefrontal", "dopamine", "neural", "synap", "neuroscience", "brain", "cortex", "neurobiology"]):
        category = "Developmental Neuroscience"
    elif any(k in combined_ctx for k in ["sensory", "tactile", "auditory", "propriocept", "overstimulat", "hypersensitiv"]):
        category = "Sensory Regulation"
    elif any(k in combined_ctx for k in ["executive function", "working memory", "inhibitory", "cognitive flexibility", "attention"]):
        category = "Executive Function"
    elif any(k in combined_ctx for k in ["vygotsky", "zpd", "scaffolding", "piaget", "process art", "pedagog", "autonomy", "play"]):
        category = "Pedagogy & Scaffolding"
    elif any(k in combined_ctx for k in ["milestone", "cdc", "screening", "fine motor", "preoperational"]):
        category = "Developmental Milestones"
    elif any(k in combined_ctx for k in ["not a child evaluation", "do not infer", "projective", "guardrail", "diagnosis", "restraint"]):
        category = "Clinical Guardrails"
    elif any(k in combined_ctx for k in ["dyslexia", "phonics", "literacy", "aac", "speech", "communication"]):
        category = "Communication & Literacy"
    elif any(k in combined_ctx for k in ["co-regulation", "emotional regulation", "meltdown", "dysregulation"]):
        category = "Emotional Regulation"
    elif headings:
        category = str(headings[-1])[:35]

    # Layer 1 — relevant domain terminology
    domain_terminology: List[str] = []
    for pat, term in _DOMAIN_TERMINOLOGY_PATTERNS:
        if re.search(pat, combined_ctx) and term not in domain_terminology:
            domain_terminology.append(term)

    # Layer 1 — detailed multi-sentence fallback summary
    summary = _build_detailed_fallback_summary(chunk_text, headings=headings)

    # Layer 3 — entities
    candidate_entities = re.findall(r"\b[A-Z][a-zA-Z0-9_\-\.]{2,}\b", chunk_text or "")
    seen = set()
    entities: List[str] = []
    common_stops = {
        "The", "This", "That", "When", "What", "Where", "Which", "These",
        "Those", "There", "Here", "Note", "With", "From", "For", "And", "But",
        "Its", "Such", "Use", "Keep", "Treat", "Ask", "Outdated", "Deprecated",
    }
    for ent in candidate_entities:
        if ent not in seen and ent not in common_stops and len(ent) > 2:
            seen.add(ent)
            entities.append(ent)
            if len(entities) >= 8:
                break

    # Layer 3 — evidence_source
    evidence_source: Optional[str] = None
    for pat, src_name in _EVIDENCE_SOURCE_PATTERNS:
        if re.search(pat, combined_ctx):
            evidence_source = src_name
            break

    return ChunkMetadataTags(
        domain_terminology=domain_terminology,
        summary=summary,
        age_band=age_band,
        neurotypes=neurotypes,
        cognitive_domains=cognitive_domains,
        support_focus=support_focus,
        audience=audience,
        doc_type=doc_type,
        category=category,
        is_deprecated=is_deprecated,
        entities=entities,
        evidence_source=evidence_source,
    ).normalize()


def _build_detailed_fallback_summary(
    chunk_text: str,
    headings: Optional[Sequence[str]] = None,
    max_sentences: int = 4,
    max_chars: int = 650,
) -> Optional[str]:
    """Assemble a detailed multi-sentence fallback summary from chunk prose without truncating after sentence 1."""
    clean_text = re.sub(r"\s+", " ", (chunk_text or "")).strip()
    if not clean_text:
        return None

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
    selected: List[str] = []
    total_len = 0
    for sent in sentences[:max_sentences]:
        projected = total_len + len(sent) + (1 if selected else 0)
        if projected > max_chars and selected:
            break
        selected.append(sent)
        total_len = projected

    summary_body = " ".join(selected) if selected else clean_text[:max_chars]
    if len(summary_body) > max_chars:
        summary_body = summary_body[: max_chars - 3].rstrip() + "..."

    if headings:
        clean_headings = [str(h).strip() for h in headings if h and str(h).strip()]
        if clean_headings:
            topic_prefix = f"[{' > '.join(clean_headings)}] "
            if topic_prefix.lower() not in summary_body.lower() and len(topic_prefix) + len(summary_body) <= max_chars + 80:
                summary_body = f"{topic_prefix}{summary_body}"
    return summary_body


def extract_chunk_tags_with_llm(
    chunk_text: str,
    document_title: Optional[str] = None,
    headings: Optional[Sequence[str]] = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ChunkMetadataTags:
    """Run a lightweight LLM over a chunk during ingestion to populate Layer 1, 2, and 3 metadata."""
    key = api_key or getattr(settings, "GEMINI_API_KEY", None) or os.getenv("GEMINI_API_KEY")
    if not key or genai is None:
        logger.debug("Gemini client or API key not available for metadata tagging. Using heuristic fallback.")
        return _fallback_heuristic_tags(chunk_text, document_title, headings)

    target_model = model or getattr(settings, "METADATA_EXTRACTION_MODEL", "gemini-3.1-flash-lite")
    fallback = fallback_model or getattr(settings, "METADATA_EXTRACTION_FALLBACK_MODEL", "gemini-2.5-flash-lite")

    ctx_info = ""
    if document_title:
        ctx_info += f"Document Title: {document_title}\n"
    if headings:
        ctx_info += f"Section Breadcrumbs: {' > '.join(headings)}\n"

    prompt = (
        "You are a high-speed metadata extraction engine for an educational and developmental neuroscience RAG supporting neurodivergent children.\n"
        "Extract clean, non-duplicative metadata separated into three layers:\n"
        "[Layer 1 — Semantic Embedding Signals]\n"
        "1. domain_terminology: Up to 8 relevant educational/neuroscience domain terms (e.g. ['zone of proximal development', 'working memory', 'process art']).\n"
        "2. summary: A well-detailed, comprehensive 2-4 sentence summary capturing ALL key developmental neuroscience concepts, mechanisms, practical pedagogical/support strategies, safety/non-diagnostic guardrails, target age/neurotype context, and empirical citations present in the chunk text.\n"
        "[Layer 2 — Structured Filter Metadata]\n"
        "3. age_band: Normalized age range if mentioned (e.g. '2-4', '2-6', '4-8', '6-12'), else null.\n"
        "4. neurotypes: List of ALL specific neurodevelopmental profiles addressed (e.g. ['Autism', 'ADHD', 'Dyslexia', 'Sensory Processing']).\n"
        "5. cognitive_domains: List of ALL specific cognitive/neurodevelopmental domains addressed (e.g. ['Working Memory', 'Inhibitory Control', 'Tactile Processing', 'Emotional Regulation']).\n"
        "6. support_focus: Pedagogical or support approach (e.g. 'Scaffolding', 'Process Art', 'Sensory Accommodation', 'Visual Supports', 'Caregiver Reflection', 'Developmental Screening', 'Clinical Guardrails'), else null.\n"
        "7. audience: Primary reader ('Caregiver', 'Educator', 'Clinician', or 'Researcher'), else null.\n"
        "8. doc_type: Document classification (e.g. 'Research Notes', 'Reflection Prompt', 'Caregiver Guide', 'Activity Framework', 'Clinical Guideline', 'Peer-Reviewed Study'), else null.\n"
        "9. category: Primary topical category.\n"
        "10. is_deprecated: True if content describes outdated, superseded, debunked, or contraindicated developmental guidance.\n"
        "[Layer 3 — Traceability & Evidence]\n"
        "11. entities: Up to 8 key theorists, neural structures, clinical bodies, or cited authors.\n"
        "12. evidence_source: Primary cited authority, guideline, or study reference (e.g. 'CDC', 'NAEYC', 'Santillo et al. (2025)'), else null.\n\n"
        f"{ctx_info}Chunk Text:\n\"\"\"\n{chunk_text}\n\"\"\""
    )

    client = genai.Client(api_key=key)

    with _logfire_span("metadata_optimizer.extract_tags", model=target_model):
        for attempt_model in [target_model, fallback]:
            try:
                if hasattr(client, "interactions") and hasattr(client.interactions, "create"):
                    interaction = client.interactions.create(
                        model=attempt_model,
                        input=prompt,
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": _LLMChunkMetadataExtraction.model_json_schema(),
                        },
                    )
                    if interaction and interaction.output_text:
                        parsed = _LLMChunkMetadataExtraction.model_validate_json(interaction.output_text)
                        tags = _from_llm_extraction(parsed)
                        if not tags.summary:
                            tags.summary = _build_detailed_fallback_summary(chunk_text, headings=headings)
                        return tags

                if hasattr(client, "models") and hasattr(client.models, "generate_content"):
                    config = types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_LLMChunkMetadataExtraction,
                        temperature=0.1,
                    ) if types else None
                    res = client.models.generate_content(
                        model=attempt_model,
                        contents=prompt,
                        config=config,
                    )
                    if res and res.text:
                        parsed = _LLMChunkMetadataExtraction.model_validate_json(res.text)
                        tags = _from_llm_extraction(parsed)
                        if not tags.summary:
                            tags.summary = _build_detailed_fallback_summary(chunk_text, headings=headings)
                        return tags

            except Exception as e:
                logger.warning(
                    f"Lightweight LLM metadata tagging attempt with '{attempt_model}' failed ({e}). Trying fallback..."
                )
                continue

    logger.debug("All LLM attempts failed or were unavailable; utilizing heuristic tag extraction.")
    return _fallback_heuristic_tags(chunk_text, document_title, headings)


def extract_document_level_tags(
    document_title: Optional[str] = None,
    document_metadata: Optional[Dict[str, Any]] = None,
    sample_text: Optional[str] = None,
    enable_llm: bool = False,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
) -> ChunkMetadataTags:
    """Extract document-wide contextual metadata for inheritance across chunks and multimodal elements."""
    explicit_tags = tags_from_dict(document_metadata)
    probe_text = (sample_text or "").strip()[:1500]
    if not probe_text and document_title:
        probe_text = str(document_title)

    if enable_llm and probe_text:
        inferred_tags = extract_chunk_tags_with_llm(
            chunk_text=probe_text,
            document_title=document_title,
            model=model,
            fallback_model=fallback_model,
        )
    else:
        inferred_tags = _fallback_heuristic_tags(
            chunk_text=probe_text,
            document_title=document_title,
        )

    return merge_metadata_tags(base=inferred_tags, specific=explicit_tags)


def batch_extract_and_prepend_chunks(
    chunks: Sequence[Any],
    document_title: Optional[str] = None,
    concurrency: Optional[int] = None,
    enable_llm: bool = True,
    enable_prepending: bool = True,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    document_metadata: Optional[Dict[str, Any]] = None,
    document_tags: Optional[ChunkMetadataTags] = None,
) -> Sequence[Any]:
    """Extract 3-layer metadata across chunks and build Layer 1 embedding text."""
    if not chunks:
        return chunks

    workers = concurrency or getattr(settings, "METADATA_EXTRACTION_CONCURRENCY", 8)

    if document_tags is None:
        first_chunk = chunks[0]
        first_title = document_title or getattr(first_chunk.metadata, "source_file", None)
        sample_parts = [getattr(c, "text", "") for c in chunks[:2] if getattr(c, "text", "")]
        sample_text = "\n\n".join(sample_parts)[:1500]
        doc_extra = document_metadata if document_metadata is not None else getattr(first_chunk.metadata, "extra", None)
        document_tags = extract_document_level_tags(
            document_title=first_title,
            document_metadata=doc_extra,
            sample_text=sample_text,
            enable_llm=False,
        )

    with _logfire_span(
        "metadata_optimizer.batch_extract",
        total_chunks=len(chunks),
        document_title=document_title,
        enable_llm=enable_llm,
        enable_prepending=enable_prepending,
    ):
        def _process_single_chunk(chunk: Any) -> Any:
            try:
                headings = getattr(chunk.metadata, "headings", [])
                raw_text = getattr(chunk, "text", "")
                title = document_title or getattr(chunk.metadata, "source_file", None)
                chunk_extra = getattr(chunk.metadata, "extra", None)
                explicit_chunk_tags = tags_from_dict(chunk_extra) if chunk_extra else None

                if enable_llm:
                    chunk_tags = extract_chunk_tags_with_llm(
                        chunk_text=raw_text,
                        document_title=title,
                        headings=headings,
                        model=model,
                        fallback_model=fallback_model,
                    )
                else:
                    chunk_tags = _fallback_heuristic_tags(
                        chunk_text=raw_text,
                        document_title=title,
                        headings=headings,
                    )

                merged = merge_metadata_tags(base=document_tags, specific=chunk_tags)
                if explicit_chunk_tags is not None:
                    merged = merge_metadata_tags(base=merged, specific=explicit_chunk_tags)

                # Attach Layer 1 enrichment fields
                chunk.metadata.domain_terminology = merged.domain_terminology
                chunk.metadata.summary = merged.summary

                # Attach Layer 2 structured filter fields
                chunk.metadata.age_band = merged.age_band
                chunk.metadata.neurotypes = merged.neurotypes
                chunk.metadata.cognitive_domains = merged.cognitive_domains
                chunk.metadata.support_focus = merged.support_focus
                chunk.metadata.audience = merged.audience
                chunk.metadata.doc_type = merged.doc_type
                chunk.metadata.category = merged.category
                chunk.metadata.is_deprecated = merged.is_deprecated

                # Attach Layer 3 traceability & evidence fields
                chunk.metadata.entities = merged.entities
                chunk.metadata.evidence_source = merged.evidence_source

                # Build BM25 lexical representation of structured metadata + terminology/entities/headings
                chunk.metadata.structured_metadata_text = build_structured_metadata_text(
                    merged, headings=headings
                )

                # Build Layer 1 semantic embedding text (headings + domain terminology + summary + contextualized_text)
                if enable_prepending:
                    chunk.prepended_text = format_prepended_chunk_text(
                        chunk_text=getattr(chunk, "contextualized_text", raw_text),
                        headings=headings,
                        domain_terminology=merged.domain_terminology,
                        summary=merged.summary,
                    )
                    if "\n\n" in chunk.prepended_text:
                        chunk.metadata.prepended_metadata_header = chunk.prepended_text.split(
                            "\n\n", 1
                        )[0]
                    else:
                        chunk.metadata.prepended_metadata_header = None
                else:
                    chunk.prepended_text = None
                    chunk.metadata.prepended_metadata_header = None

            except Exception as ex:
                logger.warning(f"Error processing metadata optimization on chunk {getattr(chunk, 'chunk_id', '?')}: {ex}")

            return chunk

        if len(chunks) == 1 or workers <= 1:
            for c in chunks:
                _process_single_chunk(c)
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as executor:
                futures = [executor.submit(_process_single_chunk, c) for c in chunks]
                for future in as_completed(futures):
                    future.result()

        logger.info(
            f"Completed 3-layer metadata extraction & Layer 1 semantic prepending for {len(chunks)} chunk(s) "
            f"(Document: '{document_title or 'Unknown'}')."
        )
        return chunks


def enrich_multimodal_element_summary(
    raw_summary: str,
    document_title: Optional[str] = None,
    page_no: Optional[int] = None,
    caption: Optional[str] = None,
    document_tags: Optional[ChunkMetadataTags] = None,
    enable_llm: bool = False,
    enable_prepending: bool = True,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
) -> Tuple[str, ChunkMetadataTags, Optional[str]]:
    """Extract 3-layer metadata, build Layer 1 embedding text, and return header line for multimodal summaries."""
    headings = [caption] if caption and str(caption).strip() else None
    if enable_llm:
        element_tags = extract_chunk_tags_with_llm(
            chunk_text=raw_summary,
            document_title=document_title,
            headings=headings,
            model=model,
            fallback_model=fallback_model,
        )
    else:
        element_tags = _fallback_heuristic_tags(
            chunk_text=raw_summary,
            document_title=document_title,
            headings=headings,
        )

    merged = merge_metadata_tags(base=document_tags, specific=element_tags)
    if raw_summary and raw_summary.strip():
        merged.summary = element_tags.summary or merged.summary

    if not enable_prepending:
        return raw_summary, merged, None

    section_crumbs: List[str] = []
    if page_no is not None:
        section_crumbs.append(f"Page {page_no}")
    if caption and str(caption).strip():
        section_crumbs.append(str(caption).strip())

    layer1_text = format_prepended_chunk_text(
        chunk_text=raw_summary,
        headings=section_crumbs or None,
        domain_terminology=merged.domain_terminology,
        summary=None,  # raw_summary already summarizes the multimodal element
    )
    header_line = layer1_text.split("\n\n", 1)[0] if "\n\n" in layer1_text else None
    return layer1_text, merged, header_line
