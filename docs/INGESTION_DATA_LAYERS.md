# Ingestion Data Layers Reference Specification

This document defines the three-layer ingestion data model for the **Neurodivergent Child Education & Developmental Neuroscience RAG** platform. Every ingested text chunk and multimodal element partitions its data cleanly into **Layer 1 (Semantic embedding)**, **Layer 2 (Structured metadata)**, and **Layer 3 (Traceability and evidence)** with **zero duplicated fields**.

---

## Architecture Principles

1. **Zero Field Duplication**: A piece of information lives in its designated layer and storage representation rather than being duplicated across overlapping alias keys (such as singular vs. plural variants or `text` vs. `raw_text`).
2. **Router-Aligned Semantic Separation**: Dense embeddings encode **Layer 1** (`summary`, `contextualized_text`, `headings`, `domain_terminology`) without embedding filter tags or file identifiers, so when an LLM query router strips structured constraints into **Layer 2** filters, vector similarity stays pure.
3. **Hard-Filterable Structured Payload**: Qdrant stores `content_type` + **Layer 2** + **Layer 3** directly on each point payload and indexes filterable fields for low-latency `FieldCondition` filtering.
4. **Full Relational Persistence**: MySQL (`rag_chunk_metadata`) persists **Layer 1**, **Layer 2**, and **Layer 3** alongside `qdrant_point_id` (`uuid5(NAMESPACE_DNS, chunk_id)`) so retrieval can always hydrate `summary`, `contextualized_text`, `headings`, and `domain_terminology` or intact multimodal artifacts by ID.

---

## Layer Summary & Storage Mapping

| Layer | Purpose | Fields | Embedded in Vector | Qdrant Payload | MySQL (`rag_chunk_metadata`) |
|---|---|---|---|---|---|
| **Layer 1 — Semantic embedding** | Vector similarity & conceptual recall | `summary`, `contextualized_text`, `headings`, `domain_terminology` | Yes (`format_prepended_chunk_text`) | No (omitted to avoid duplication) | Yes (`summary`, `contextualized_text`, `headings_json`, `domain_terminology_json`) |
| **Layer 2 — Structured metadata** | Hard filtering (Qdrant `FieldCondition` & SQL `WHERE`) | `age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated` | No | Yes (top-level indexed fields) | Yes (`age_band`, `neurotypes_json`, `cognitive_domains_json`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`) |
| **Layer 3 — Traceability and evidence** | Citation, verification & artifact lookup | `document_id`, `chunk_id` *(or `table_id` / `image_id` / `formula_id`)*, `source_file`, `page_numbers`, `entities`, `evidence_source`, `raw_text` | No | Yes (`entities`, `evidence_source`, `source_file`, `page_numbers` indexed; `raw_text` unindexed payload) | Yes (`document_id`, `chunk_id`, `qdrant_point_id`, `source_file`, `page_numbers_json`, `entities_json`, `evidence_source`, `raw_text`) |

> **Point Metadata Discriminator**: Qdrant payloads also include `content_type` (`"text"`, `"table_summary"`, `"image_summary"`, or `"formula_summary"`) so mixed text and multimodal hits within a unified collection dispatch cleanly.

---

## Field Definitions

### Layer 1 — Semantic Embedding (Vector Similarity)

Layer 1 fields are formatted into `chunk.embedding_text` via `format_prepended_chunk_text()` in `app/ingestion/metadata_optimizer.py`:

```text
[Semantic Context | Headings: Open-ended process art | Domain Terminology: Zone of Proximal Development, sensory modulation, tactile defensiveness | Summary: Explains sensory-friendly process art invitations for young neurodivergent learners.]

<contextualized_text>
```

| Field | Python Type | MySQL Column | Description & Semantics |
|---|---|---|---|
| `summary` | `Optional[str]` | `summary` (`TEXT`) | Concise 1–2 sentence factual summary capturing the educational or neuroscience claim in the chunk without subjective framing. |
| `contextualized_text` | `str` | `contextualized_text` (`LONGTEXT`) | Hierarchical chunk text enriched by Docling `HybridChunker` (`chunker.contextualize()`), preserving document/section hierarchy around `raw_text`. |
| `headings` | `List[str]` | `headings_json` (`TEXT` JSON array) | Ordered section heading breadcrumbs from the source document (e.g., `["Section 2: Play Pedagogy", "Process Art"]`). |
| `domain_terminology` | `List[str]` | `domain_terminology_json` (`TEXT` JSON array) | High-signal educational & developmental neuroscience terminology extracted for conceptual recall (e.g., `["Executive Function", "Working Memory", "Sensory Modulation", "Zone of Proximal Development"]`). |

---

### Layer 2 — Structured Metadata (Hard Filtering)

Layer 2 fields are normalized by `ChunkMetadataTags.normalize()`, stored flat at top level in Qdrant payloads (returned by `ChunkMetadata.to_layer2_dict()`), and indexed for exact / array match queries.

| Field | Python Type | Qdrant Index | MySQL Column | Allowed / Example Values |
|---|---|---|---|---|
| `age_band` | `Optional[str]` | `KEYWORD` | `age_band` (`VARCHAR(64)`) | Normalized developmental age span string, e.g. `"0-3"`, `"2-4"`, `"2-6"`, `"3-5"`, `"4-8"`, `"6-12"`, `"12-18"`. |
| `neurotypes` | `List[str]` | `KEYWORD` (array) | `neurotypes_json` (`TEXT`) | Multi-value neurodevelopmental profile tags matching any item via `MatchAny`, e.g. `["Autism", "ADHD", "Dyslexia", "Dyspraxia", "Dyscalculia", "Sensory Processing", "Neurodivergent"]`. |
| `cognitive_domains` | `List[str]` | `KEYWORD` (array) | `cognitive_domains_json` (`TEXT`) | Multi-value granular developmental & neuroscience domains, e.g. `["Working Memory", "Inhibitory Control", "Cognitive Flexibility", "Tactile Processing", "Proprioceptive Regulation", "Emotional Regulation", "Joint Attention", "Fine Motor Control"]`. |
| `support_focus` | `Optional[str]` | `KEYWORD` | `support_focus` (`VARCHAR(128)`) | Primary pedagogical, sensory, or clinical strategy, e.g. `"Scaffolding"`, `"Process Art"`, `"Sensory Accommodation"`, `"Clinical Guardrails"`, `"Developmental Milestones"`, `"Executive Supports"`. |
| `audience` | `Optional[str]` | `KEYWORD` | `audience` (`VARCHAR(64)`) | Intended reader persona, e.g. `"Caregiver"`, `"Educator"`, `"Clinician"`, `"Researcher"`, `"Child"`. |
| `doc_type` | `Optional[str]` | `KEYWORD` | `doc_type` (`VARCHAR(128)`) | Source genre, e.g. `"Research Notes"`, `"Reflection Prompt"`, `"Caregiver Guide"`, `"Peer-Reviewed Paper"`, `"Curriculum Guide"`, `"Clinical Framework"`. |
| `category` | `str` | `KEYWORD` | `category` (`VARCHAR(128)`) | Broad curriculum/science pillar (defaults to `"General"`), e.g. `"Pedagogy & Scaffolding"`, `"Clinical Guardrails"`, `"Sensory Integration"`, `"Cognitive Development"`, `"Developmental Milestones"`. |
| `is_deprecated` | `bool` | `BOOL` | `is_deprecated` (`TINYINT(1)`) | `True` when content summarizes outdated, superseded, or debunked practices (e.g., `"Refrigerator Mother Theory"`), enabling `exclude_deprecated=True` filtering. |

> **Filter Alias Support at Query Time**: `build_qdrant_filter()` and `MySQLMetadataManager.query_chunks_by_metadata()` accept singular convenience keys (`neurotype`, `cognitive_domain`, `entity`) and automatically translate them to the canonical plural Layer 2/3 keys (`neurotypes`, `cognitive_domains`, `entities`) so downstream `LLMQuery` routers remain flexible without duplicating storage fields.

---

### Layer 3 — Traceability and Evidence (Verification)

Layer 3 provides immutable provenance, external authority attribution, and exact verbatim text so downstream synthesis and human reviewers can verify every claim.

| Field | Python Type | Qdrant Index | MySQL Column | Description & Linkage |
|---|---|---|---|---|
| `document_id` | `str` | `KEYWORD` | `document_id` (`VARCHAR(128)`) | Deterministic UUIDv5 (`uuid5(NAMESPACE_URL, resolved_file_path)`) linking the point to `rag_documents` and multimodal tables. |
| `chunk_id` | `str` | `KEYWORD` | `chunk_id` (`VARCHAR(255)` `UNIQUE`) | Deterministic identifier (`"{file_name}#chunk_{index:05d}"`). For multimodal hits, `table_id`, `image_id`, or `formula_id` serves as the corresponding artifact key (`uuid5(NAMESPACE_DNS, entry_id)` yields Qdrant point UUID). |
| `source_file` | `Optional[str]` | `KEYWORD` | `source_file` (`VARCHAR(1024)`) | Canonical filename or file path on disk where the chunk originated. |
| `page_numbers` | `List[int]` | `INTEGER` | `page_numbers_json` (`TEXT`) | Sorted list of 1-based page numbers covered by the chunk (`[]` for unpaged Markdown/plain text). |
| `entities` | `List[str]` | `KEYWORD` | `entities_json` (`TEXT`) | Named researchers, theorists, frameworks, brain regions, or clinical organizations mentioned (e.g. `["Piaget", "Vygotsky", "NAEYC", "CDC", "Santillo et al. 2025", "Prefrontal Cortex"]`). |
| `evidence_source` | `Optional[str]` | `KEYWORD` | `evidence_source` (`VARCHAR(255)`) | Authoritative empirical body, citation, or safety standard grounding the passage (e.g. `"NAEYC"`, `"CDC"`, `"AAP"`, `"WHO"`, `"Piaget"`, `"Vygotsky"`, `"Santillo et al. 2025"`). |
| `raw_text` | `str` | *Unindexed payload* | `raw_text` (`LONGTEXT`) | Exact unpolluted extracted text (or table markdown / image description / formula LaTeX for multimodal elements) used for verbatim verification. |

---

## Collapsed Duplicate Fields (Migration Changelog)

To keep payloads compact and eliminate synchronization bugs, the following legacy/duplicated fields were **collapsed or removed** from `ChunkMetadata`, Qdrant payloads, and `rag_chunk_metadata`:

| Removed / Collapsed Field | Resolution |
|---|---|
| `text` | Collapsed into Layer 3 `raw_text` (no longer duplicated on Qdrant payload). |
| `neurotype` (column & payload key) | Collapsed into Layer 2 `neurotypes` (Qdrant list) and `neurotypes_json` (MySQL). Singular inputs normalize into `neurotypes[0]`. |
| `cognitive_domain` (column & payload key) | Collapsed into Layer 2 `cognitive_domains` (Qdrant list) and `cognitive_domains_json` (MySQL). Singular inputs normalize into `cognitive_domains[0]`. |
| `structured_metadata` | Removed from Qdrant payload & LangChain document metadata; Layer 2 fields sit cleanly at top level. |
| `prepended_metadata_header` | Removed from `ChunkMetadata`, Qdrant payload, and MySQL; Layer 1 text is dynamically constructed from `headings`, `domain_terminology`, `summary`, and `contextualized_text`. |
| `attributes` / `attributes_json` | Replaced by typed Layer 1 `domain_terminology` and Layer 3 `evidence_source`. |
| `qdrant_point_id` / `mysql_table` / `mysql_chunk_ref` *(in Qdrant payload)* | Removed from Qdrant payload because `point.id` already stores `uuid5(NAMESPACE_DNS, entry_id)` and `chunk_id` directly resolves to `rag_chunk_metadata`. `qdrant_point_id` remains indexed in MySQL `rag_chunk_metadata` for SQL-to-Qdrant joins. |

> **In-Place MySQL Schema Evolution**: `MySQLMetadataManager._sync_schema_columns()` automatically drops deprecated indexes/columns (`neurotype`, `cognitive_domain`, `prepended_metadata_header`, `attributes_json`, and earlier corporate columns) and adds `domain_terminology_json` and `evidence_source` on startup.

---

## Inspecting Layered Data in Python

```python
from app.ingestion.chunking.chunker import chunk_text

chunks = chunk_text(
    "NAEYC describes open-ended process art as supporting tactile exploration and emotional regulation for ages 2-6.",
    source_file="RESEARCH_NOTES.md",
)

chunk = chunks[0]
document_id = "doc-uuid-example"

# 1. Inspect explicit 3-layer separation
layered = chunk.to_layered_dict(document_id=document_id)
print(layered["layer_1_semantic"])      # summary, contextualized_text, headings, domain_terminology
print(layered["layer_2_structured"])    # age_band, neurotypes, cognitive_domains, support_focus, audience, doc_type, category, is_deprecated
print(layered["layer_3_traceability"])  # document_id, chunk_id, source_file, page_numbers, entities, evidence_source, raw_text

# 2. Text actually passed to the embedding model (Layer 1 only)
print(chunk.embedding_text)

# 3. Payload stored in Qdrant (content_type + Layer 2 + Layer 3, zero duplicates)
print(chunk.to_qdrant_payload(document_id=document_id))
```
