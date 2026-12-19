# Ingestion Data Layers Reference Specification

This document defines the three-layer ingestion data model for the **Neurodivergent Child Education & Developmental Neuroscience RAG** platform. Every ingested text chunk and multimodal element partitions its data cleanly into **Layer 1 (Semantic embedding)**, **Layer 2 (Structured metadata)**, and **Layer 3 (Traceability and evidence)** with **zero duplicated fields**.

---

## Architecture Principles

1. **Zero Field Duplication**: A piece of information lives in its designated layer and storage representation rather than being duplicated across overlapping alias keys (such as singular vs. plural variants or `text` vs. `raw_text`).
2. **Router-Aligned Semantic Separation**: Dense embeddings encode **Layer 1** (`summary`, `contextualized_text`, `headings`, `domain_terminology`) without embedding filter tags or file identifiers, so when an LLM query router strips structured constraints into **Layer 2** filters, vector similarity stays pure.
3. **Hard-Filterable Structured Payload / Properties**: Both Qdrant (`QdrantVectorStoreManager`) and Weaviate (`WeaviateVectorStoreManager`) store `content_type` + **Layer 2** + **Layer 3** flat on each vector record and index filterable fields for low-latency hard filtering (`FieldCondition` in Qdrant; `Filter.by_property` in Weaviate).
4. **Full Relational Persistence**: MySQL (`rag_chunk_metadata`) persists **Layer 1**, **Layer 2**, and **Layer 3** alongside `qdrant_point_id` (`uuid5(NAMESPACE_DNS, chunk_id)`) so retrieval can always hydrate `summary`, `contextualized_text`, `headings`, and `domain_terminology` or intact multimodal artifacts by ID regardless of whether `VECTOR_DB_PROVIDER` is `"qdrant"` or `"weaviate"`.

---

## Layer Summary & Storage Mapping

| Layer | Purpose | Fields | Embedded in Vector | Qdrant Payload / Weaviate Properties | MySQL (`rag_chunk_metadata`) |
|---|---|---|---|---|---|
| **Layer 1 — Semantic embedding** | Vector similarity & conceptual recall | `page_content`, `summary`, `table_summary`, `image_summary`, `contextualized_text`, `headings`, `domain_terminology`, `prepended_metadata_header` | Yes (`format_prepended_chunk_text`) | `page_content`, `summary`, `table_summary`, `image_summary`, and `prepended_metadata_header` (all BM25 `TEXT` / `Tokenization.WORD` indexed; `headings`/`domain_terminology`/`contextualized_text` omitted from payload) | Yes (`summary`, `table_summary`, `image_summary`, `contextualized_text`, `headings_json`, `domain_terminology_json`, `prepended_metadata_header`) |
| **Layer 2 — Structured metadata** | Hard filtering & BM25 lexical search | `age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `structured_metadata_text` | No | Yes (Qdrant `KEYWORD`/`BOOL` + BM25 `TEXT`; Weaviate `Tokenization.FIELD` + `Tokenization.WORD` BM25 on `structured_metadata_text`) | Yes (`age_band`, `neurotypes_json`, `cognitive_domains_json`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `structured_metadata_text` with `FULLTEXT`) |
| **Layer 3 — Traceability and evidence** | Citation, verification, artifact lookup & Docling chunk relationships | `document_id`, `chunk_id` *(or `table_id` / `image_id` / `formula_id`)*, `source_file`, `source_folder`, `page_numbers`, `entities`, `evidence_source`, `section_path`, `prev_chunk_id`, `next_chunk_id`, `parent_chunk_id`, `related_chunk_ids`, `docling_self_refs`, `docling_parent_refs`, `docling_child_refs`, `docling_labels`, `raw_text` | No | Yes (all 44 indexed fields match 1-to-1 across Qdrant `DEFAULT_QDRANT_PAYLOAD_INDEXES` and Weaviate `DEFAULT_WEAVIATE_PROPERTIES`; `raw_text` and `base64_uri` are unindexed payload/property fields; `None` values are stripped identically on both backends) | Yes (`document_id`, `chunk_id`, `qdrant_point_id`, `source_file`, `source_folder`, `page_numbers_json`, `entities_json`, `evidence_source`, `section_path`, `prev_chunk_id`, `next_chunk_id`, `parent_chunk_id`, `related_chunk_ids_json`, `docling_refs_json`, `raw_text`) |

> **Canonical 46-Field Vector Schema (`CANONICAL_VECTOR_PAYLOAD_FIELDS`)**: Both Qdrant (`TopLevelQdrantVectorStore`) and Weaviate (`TopLevelWeaviateVectorStore`) share the exact same 46 flat fields: 44 indexed fields (`page_content`, `content_type`, `summary`, `table_summary`, `image_summary`, `prepended_metadata_header`, `structured_metadata_text`, Layer 2 filters, Layer 3 traceability including `source_folder` & `docling_child_refs`, multimodal fields `caption`/`num_rows`/`num_cols`/`description`/`label`/`saved_path`/`latex`/`context`, and provenance `model_used`/`timestamp`) plus 2 unindexed fields (`raw_text`, `base64_uri`). Both stores strip `None` values on write and pop `page_content` out of returned `Document.metadata` on read.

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
| `summary` | `Optional[str]` | `summary` (`TEXT`) | Well-detailed 2–4 sentence LLM summary (with multi-sentence heuristic fallback) covering core developmental neuroscience/pedagogical concepts, mechanisms, strategies, target age/neurotype context, safety guardrails, and citations. Stored in MySQL, embedded in Layer 1, and stored on Qdrant payloads (`TEXT` BM25 indexed). |
| `contextualized_text` | `str` | `contextualized_text` (`LONGTEXT`) | Hierarchical chunk text enriched by Docling `HybridChunker` (`chunker.contextualize()`), preserving document/section hierarchy around `raw_text`. |
| `headings` | `List[str]` | `headings_json` (`TEXT` JSON array) | Ordered section heading breadcrumbs from the source document (e.g., `["Section 2: Play Pedagogy", "Process Art"]`). |
| `domain_terminology` | `List[str]` | `domain_terminology_json` (`TEXT` JSON array) | High-signal educational & developmental neuroscience terminology extracted for conceptual recall (e.g., `["Executive Function", "Working Memory", "Sensory Modulation", "Zone of Proximal Development"]`). |
| `prepended_metadata_header` | `Optional[str]` | `prepended_metadata_header` (`TEXT`) | Exact `[Semantic Context \| Headings \| Domain Terminology \| Summary]` header prepended to `embedding_text`, persisted in MySQL, and BM25 `TEXT`-indexed on Qdrant payloads (chunks & multimodal elements) for provenance and lexical inspection. |

---

### Layer 2 — Structured Metadata (Hard Filtering & BM25 Indexing)

Layer 2 fields are normalized by `ChunkMetadataTags.normalize()`, stored flat at top level in Qdrant payloads (returned by `ChunkMetadata.to_layer2_dict()`), and indexed for exact / array match queries AND native Qdrant BM25 full-text ranking.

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
| `structured_metadata_text` | `str` | `TEXT` (`scoring=bm25`) | `structured_metadata_text` (`TEXT` + `FULLTEXT`) | Canonical, deduplicated BM25 lexical string built by `build_structured_metadata_text()` from `neurotypes`, `cognitive_domains`, `age_band`, `support_focus`, `audience`, `doc_type`, `category`, `entities`, `evidence_source`, `domain_terminology`, and `headings` (without noisy label boilerplate). |

> **Filter Alias Support at Query Time**: `build_qdrant_filter()`, `build_weaviate_filter()`, and `MySQLMetadataManager.query_chunks_by_metadata()` accept singular convenience keys (`neurotype`, `cognitive_domain`, `entity`) and automatically translate them to the canonical plural Layer 2/3 keys (`neurotypes`, `cognitive_domains`, `entities`) so downstream `LLMQuery` routers remain flexible without duplicating storage fields.

---

### Layer 3 — Traceability and Evidence (Verification)

Layer 3 provides immutable provenance, external authority attribution, and exact verbatim text so downstream synthesis and human reviewers can verify every claim.

| Field | Python Type | Qdrant Index | MySQL Column | Description & Linkage |
|---|---|---|---|---|
| `document_id` | `str` | `KEYWORD` | `document_id` (`VARCHAR(128)`) | Deterministic UUIDv5 (`uuid5(NAMESPACE_URL, resolved_file_path)`) linking the point to `rag_documents` and multimodal tables. |
| `chunk_id` | `str` | `KEYWORD` | `chunk_id` (`VARCHAR(255)` `UNIQUE`) | Deterministic identifier (`"{file_name}#chunk_{index:05d}"`). For multimodal hits, `table_id`, `image_id`, or `formula_id` serves as the corresponding artifact key (`uuid5(NAMESPACE_DNS, entry_id)` yields Qdrant point UUID). |
| `source_file` | `Optional[str]` | `KEYWORD` | `source_file` (`VARCHAR(1024)`) | Canonical filename or file path on disk where the chunk originated. |
| `source_folder` | `Optional[str]` | `KEYWORD` | `source_folder` (`VARCHAR(255)`) | Immediate parent folder name extracted from `source_file` (e.g. `"true_data"`). |
| `page_numbers` | `List[int]` | `INTEGER` | `page_numbers_json` (`TEXT`) | Sorted list of 1-based page numbers covered by the chunk (`[]` for unpaged Markdown/plain text). |
| `entities` | `List[str]` | `KEYWORD` | `entities_json` (`TEXT`) | Named researchers, theorists, frameworks, brain regions, or clinical organizations mentioned (e.g. `["Piaget", "Vygotsky", "NAEYC", "CDC", "Santillo et al. 2025", "Prefrontal Cortex"]`). |
| `evidence_source` | `Optional[str]` | `KEYWORD` | `evidence_source` (`VARCHAR(255)`) | Authoritative empirical body, citation, or safety standard grounding the passage (e.g. `"NAEYC"`, `"CDC"`, `"AAP"`, `"WHO"`, `"Piaget"`, `"Vygotsky"`, `"Santillo et al. 2025"`). |
| `section_path` | `Optional[str]` | `KEYWORD` | `section_path` (`VARCHAR(1024)`) | Joined Docling heading breadcrumb path (e.g. `"Chapter 1: Executive Function > 1.1 Transition Strategies"`). |
| `prev_chunk_id` / `next_chunk_id` | `Optional[str]` | `KEYWORD` | `prev_chunk_id`, `next_chunk_id` (`VARCHAR(255)`) | Sequential preceding and following `chunk_id` links within the same document. |
| `parent_chunk_id` | `Optional[str]` | `KEYWORD` | `parent_chunk_id` (`VARCHAR(255)`) | Parent `chunk_id` resolved via Docling `parent.cref -> self_ref` graph pointers or heading hierarchy prefix. |
| `related_chunk_ids` | `List[str]` | `KEYWORD` | `related_chunk_ids_json` (`TEXT`) | Ordered related `chunk_id` breadcrumbs (parent, adjacent neighbors, shared Docling parent containers, section siblings; also links multimodal artifacts to page chunks). |
| `docling_self_refs` | `List[str]` | `KEYWORD` | `docling_refs_json` (`TEXT`) | Docling `DocItem` JSON pointers contained in the chunk (e.g. `["#/texts/1", "#/texts/2"]`). |
| `docling_parent_refs` / `docling_child_refs` | `List[str]` | `KEYWORD` | `docling_refs_json` (`TEXT`) | Docling `DocItem` `parent.cref` and `children[].cref` graph pointers (e.g. `["#/groups/0"]`, `["#/texts/0"]`). |
| `docling_labels` | `List[str]` | `KEYWORD` | `docling_refs_json` (`TEXT`) | Semantic Docling element labels (`["paragraph"]`, `["list_item"]`, `["table"]`, `["picture"]`, `["formula"]`). |
| `raw_text` | `str` | *Unindexed payload* | `raw_text` (`LONGTEXT`) | Exact unpolluted extracted text (or table markdown / image description / formula LaTeX for multimodal elements) used for verbatim verification. |

---

## Collapsed Duplicate Fields (Migration Changelog)

To keep payloads compact and eliminate synchronization bugs, the following legacy/duplicated fields were **collapsed or removed** from `ChunkMetadata`, Qdrant payloads, and `rag_chunk_metadata`:

| Removed / Collapsed Field | Resolution |
|---|---|
| `text` | Collapsed into Layer 3 `raw_text` (no longer duplicated on Qdrant payload). |
| `neurotype` (column & payload key) | Collapsed into Layer 2 `neurotypes` (Qdrant list) and `neurotypes_json` (MySQL). Singular inputs normalize into `neurotypes[0]`. |
| `cognitive_domain` (column & payload key) | Collapsed into Layer 2 `cognitive_domains` (Qdrant list) and `cognitive_domains_json` (MySQL). Singular inputs normalize into `cognitive_domains[0]`. |
| `structured_metadata` | Removed from Qdrant payload & LangChain document metadata; Layer 2 fields sit cleanly at top level alongside BM25-indexed `structured_metadata_text`. |
| `prepended_metadata_header` | Restored across `ChunkMetadata`, Qdrant payloads (chunks & multimodal elements with BM25 `TEXT` index), and MySQL `rag_chunk_metadata` holding the exact Layer 1 `[Semantic Context | Headings | Domain Terminology | Summary]` header. |
| `attributes` / `attributes_json` | Replaced by typed Layer 1 `domain_terminology` and Layer 3 `evidence_source`. |
| `qdrant_point_id` / `mysql_table` / `mysql_chunk_ref` *(in Qdrant payload)* | Removed from Qdrant payload because `point.id` already stores `uuid5(NAMESPACE_DNS, entry_id)` and `chunk_id` directly resolves to `rag_chunk_metadata`. `qdrant_point_id` remains indexed in MySQL `rag_chunk_metadata` for SQL-to-Qdrant joins. |

> **In-Place MySQL Schema Evolution**: `MySQLMetadataManager._sync_schema_columns()` automatically drops deprecated indexes/columns (`neurotype`, `cognitive_domain`, `attributes_json`, and earlier corporate columns) and adds `domain_terminology_json`, `prepended_metadata_header`, `structured_metadata_text`, and `evidence_source` on startup.

---

## BM25 Structured Metadata Search Support

Because `QdrantVectorStoreManager` (`ensure_qdrant_payload_indexes`) and `WeaviateVectorStoreManager` (`ensure_weaviate_collection`) both index `structured_metadata_text` and `prepended_metadata_header` as full-text BM25 fields — while leaving the 1024-dim dense vector configuration untouched — you can query structured metadata using BM25 ranking on either backend via `search_structured_metadata_bm25()` (using native Qdrant `TextQuery` / `MatchText` scroll Okapi BM25, or native Weaviate `collection.query.bm25`):

```python
from app.ingestion.processor import search_structured_metadata_bm25

hits = search_structured_metadata_bm25(
    query="Autism Tactile Processing NAEYC 2-6",
    top_k=5,
    exclude_deprecated=True,
    metadata_filters={"audience": "Caregiver"},
)
for hit in hits:
    print(hit["score"], hit["prepended_metadata_header"], hit["structured_metadata_text"])
```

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
print(layered["layer_3_traceability"])  # document_id, chunk_id, source_file, page_numbers, entities, evidence_source, section_path, prev/next/parent/related chunk IDs, docling refs, raw_text

# 2. Text actually passed to the embedding model (Layer 1 only)
print(chunk.embedding_text)

# 3. Backend-agnostic flat 3-layer payload (Qdrant), sanitized Weaviate properties/object, & page_content dict
print(chunk.page_content)
print(chunk.to_dict()["page_content"])
print(chunk.to_vector_payload(document_id=document_id))
print(chunk.to_weaviate_properties(document_id=document_id))
print(chunk.to_weaviate_object(document_id=document_id))
print(chunk.to_qdrant_payload(document_id=document_id))
```
