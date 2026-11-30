# Neurodivergent Education & Developmental Neuroscience Multimodal RAG Engine

A production-grade Retrieval-Augmented Generation (RAG) ingestion and retrieval foundation tailored for **neurodivergent child education, caregiver/educator guidance, and developmental neuroscience**, combining **contextualized dense vector search in Qdrant** (`dyxi_stag`) with **structured hard-filtering payloads and relational persistence in MySQL** (`rag_metadata`, with automatic SQLite fallback).

---

## Core Architectural Principles

1. **Three-Layer Separated Ingestion Data + BM25 Metadata Indexing ([INGESTION_DATA_LAYERS.md](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md))**:
   - **Layer 1 — Semantic embedding** (`summary`, `contextualized_text`, `headings`, `domain_terminology`, `prepended_metadata_header`): Formats `[Semantic Context | Headings | Domain Terminology | Summary]` into `chunk.embedding_text` before dense vectorization while persisting `prepended_metadata_header` on payloads and in MySQL.
   - **Layer 2 — Structured metadata** (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `structured_metadata_text`): Indexed in Qdrant (`KEYWORD`/`BOOL` filters plus BM25 `TextIndex` on `structured_metadata_text`) and MySQL (`FULLTEXT`) for both hard `FieldCondition` filtering (`build_qdrant_filter`) and BM25 lexical retrieval (`search_structured_metadata_bm25`).
   - **Layer 3 — Traceability and evidence** (`document_id`, `chunk_id`, `source_file`, `page_numbers`, `entities`, `evidence_source`, `raw_text`): Stored without duplicate alias fields for provenance, empirical citation checking, and exact text verification.
2. **Summary-Indexed Multi-Vector Retrieval ([processor.py](file:///c:/llm/RAG/app/ingestion/processor.py))**:
   - Multimodal table, image (Gemini Flash Vision), and LaTeX formula summaries inherit document-level context and share deterministic IDs (`document_id`, `chunk_id`, `table_id`, `image_id`, `formula_id`, plus `qdrant_point_id = uuid5(DNS, entry_id)` in MySQL) with `rag_chunk_metadata`, `rag_extracted_tables`, `rag_extracted_images`, and `rag_extracted_formulas`.
3. **Automatic In-Place Schema Migration**:
   - `MySQLMetadataManager._sync_schema_columns()` verifies columns/indexes and automatically migrates legacy or duplicated columns on startup so existing MySQL databases stay aligned with `ChunkMetadataRecord`.

---

## Documentation

- [Ingestion Data Layers Specification](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md) — Canonical field definitions for Layer 1 (Semantic), Layer 2 (Structured), Layer 3 (Traceability), storage mapping, and collapsed duplicate fields.
- [Architecture, Schema & Script Reference](file:///c:/llm/RAG/docs/ARCHITECTURE_AND_TRACEABILITY.md) — Complete system design, ERD, deterministic key contracts, Qdrant payload indexes, all runnable ingestion/wiping/database/index targeting scripts, and programmatic APIs.
- [Traceability & Query Retrieval Contract](file:///c:/llm/RAG/docs/TRACEABILITY_AND_QUERY_RETRIEVAL.md) — Dual-store MySQL $\leftrightarrow$ Qdrant contract, future `LLMQuery` router integration (`metadata_filters` + `semantic_query`), and targeted wipe/collection/database recipes.

---

## Quick Start Runnable Scripts (Windows PowerShell & Bash)

> [!TIP]
> Activate the local virtual environment from the project root (`.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux/macOS) before running `python` commands.

```powershell
# 0. Initialize / verify MySQL database & all 5 tables (including rag_chunk_metadata)
.\scripts\setup_database.ps1                                       # Windows PowerShell
# ./scripts/setup_database.sh                                      # Linux / macOS / Git Bash

# 1. Clean wipe and ingest a targeted subfolder into a specific Qdrant collection & MySQL database
python -m app.ingestion.processor `
  --wipe --sub-dir true_data --collection dyxi_stag --database rag_metadata

# 2. Ingest a single file without wiping existing data
python -m app.ingestion.processor `
  --file DATA\true_data\RESEARCH_NOTES.md --collection dyxi_stag

# 3. Wipe ONLY Qdrant collection or ONLY MySQL tables
python -m app.ingestion.processor --wipe-qdrant-only --collection dyxi_stag
python -m app.ingestion.processor --wipe-mysql-only --database rag_metadata

# 4. Rebuild/verify Qdrant payload indexes without deleting vectors
python -m app.ingestion.processor --recreate-indexes --collection dyxi_stag

# 5. Standalone filtered retrieval test (simulating future LLMQuery router output; multi-value filters supported)
python -m app.ingestion.processor `
  --query "sensory-friendly process art activities" `
  --neurotype Autism,ADHD --cognitive-domain "Tactile Processing" --age-band 2-6 --exclude-deprecated

# 6. Run automated test suite
python -m pytest -v
```
