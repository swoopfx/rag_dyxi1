# Neurodivergent Education & Developmental Neuroscience Multimodal RAG Engine

A production-grade Retrieval-Augmented Generation (RAG) ingestion and retrieval foundation tailored for **neurodivergent child education, caregiver/educator guidance, and developmental neuroscience**, combining **contextualized dense vector search in Qdrant (`dyxi_stag`) or Weaviate (`DyxiStag`)** — controlled by `VECTOR_DB_PROVIDER` in `.env` — with **structured hard-filtering payloads/properties and relational persistence in MySQL** (`rag_metadata`, with automatic SQLite fallback).

---

## Core Architectural Principles

1. **Dual Vector Database Architecture (`VECTOR_DB_PROVIDER` in `.env`)**:
   - Dedicated vector store manager classes under `app/ingestion/vector_stores/` implement a unified `BaseVectorStoreManager` contract:
     - `QdrantVectorStoreManager` & `TopLevelQdrantVectorStore` ([qdrant_store.py](file:///c:/llm/RAG/app/ingestion/vector_stores/qdrant_store.py))
     - `WeaviateVectorStoreManager` & `TopLevelWeaviateVectorStore` ([weaviate_store.py](file:///c:/llm/RAG/app/ingestion/vector_stores/weaviate_store.py))
   - Setting `VECTOR_DB_PROVIDER=qdrant` or `VECTOR_DB_PROVIDER=weaviate` in `.env` determines which database [processor.py](file:///c:/llm/RAG/app/ingestion/processor.py) uses (with optional `--vector-db` CLI override).
2. **Three-Layer Separated Ingestion Data + BM25 Metadata Indexing ([INGESTION_DATA_LAYERS.md](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md))**:
   - **Layer 1 — Semantic embedding** (`summary`, `contextualized_text`, `headings`, `domain_terminology`, `prepended_metadata_header`): Formats `[Semantic Context | Headings | Domain Terminology | Summary]` into `chunk.embedding_text` before dense vectorization while persisting `prepended_metadata_header` on vector payloads/properties and in MySQL.
   - **Layer 2 — Structured metadata** (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `structured_metadata_text`): Indexed in Qdrant (`KEYWORD`/`BOOL` + BM25 `TextIndex`), Weaviate (`TEXT`/`TEXT_ARRAY`/`BOOL` with `Tokenization.FIELD`/`Tokenization.WORD` BM25), and MySQL (`FULLTEXT`) for both hard filtering (`build_qdrant_filter` / `build_weaviate_filter`) and BM25 lexical retrieval (`search_structured_metadata_bm25`).
   - **Layer 3 — Traceability and evidence** (`document_id`, `chunk_id`, `source_file`, `page_numbers`, `entities`, `evidence_source`, `section_path`, `prev_chunk_id`, `next_chunk_id`, `parent_chunk_id`, `related_chunk_ids`, `docling_*`, `raw_text`): Built cleanly via `ProcessedChunk.to_vector_payload()`, `to_qdrant_payload()`, and `to_weaviate_properties()` ([chunker.py](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py)) with zero duplicated alias fields.
3. **Summary-Indexed Multi-Vector Retrieval ([processor.py](file:///c:/llm/RAG/app/ingestion/processor.py))**:
   - Multimodal table, image (Gemini Flash Vision), and LaTeX formula summaries inherit document-level context and share deterministic IDs (`document_id`, `chunk_id`, `table_id`, `image_id`, `formula_id`, plus UUID5 `qdrant_point_id` in MySQL) with `rag_chunk_metadata`, `rag_extracted_tables`, `rag_extracted_images`, and `rag_extracted_formulas`.
4. **Automatic In-Place Schema Migration**:
   - `MySQLMetadataManager._sync_schema_columns()` verifies columns/indexes and automatically migrates legacy or duplicated columns on startup so existing MySQL databases stay aligned with `ChunkMetadataRecord`.

---

## Documentation

- [Ingestion Data Layers Specification](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md) — Canonical field definitions for Layer 1 (Semantic), Layer 2 (Structured), Layer 3 (Traceability), Qdrant/Weaviate/MySQL storage mapping, and collapsed duplicate fields.
- [Architecture, Schema & Script Reference](file:///c:/llm/RAG/docs/ARCHITECTURE_AND_TRACEABILITY.md) — Complete system design, ERD, deterministic key contracts, Qdrant payload indexes & Weaviate properties, all runnable ingestion/wiping/database/index targeting scripts, and programmatic APIs.
- [Traceability & Query Retrieval Contract](file:///c:/llm/RAG/docs/TRACEABILITY_AND_QUERY_RETRIEVAL.md) — Dual-store MySQL $\leftrightarrow$ Qdrant/Weaviate contract, future `LLMQuery` router integration (`metadata_filters` + `semantic_query`), and targeted wipe/collection/database recipes.
- [Vector Collection Initialization Guide](file:///c:/llm/RAG/docs/VECTOR_COLLECTION_INITIALIZATION.md) — CLI flags, `.env` defaults, interactive setup, JSON output, and Python API reference for `scripts/init_vector_collection.py` (Qdrant, Weaviate, or both).

---

## Quick Start Runnable Scripts (Windows PowerShell & Bash)

> [!TIP]
> Activate the local virtual environment from the project root (`.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux/macOS) before running `python` commands.

```powershell
# 0. Initialize / verify MySQL database & all 5 tables (including rag_chunk_metadata)
.\scripts\setup_database.ps1                                       # Windows PowerShell
# ./scripts/setup_database.sh                                      # Linux / macOS / Git Bash

# 1. Clean wipe and ingest using active VECTOR_DB_PROVIDER in .env (qdrant or weaviate)
python -m app.ingestion.processor `
  --wipe --sub-dir true_data --database rag_metadata

# 1b. Explicitly target Weaviate or Qdrant via CLI override
python -m app.ingestion.processor `
  --vector-db weaviate --wipe --sub-dir true_data --collection DyxiStag --database rag_metadata

# 2. Ingest a single file without wiping existing data
python -m app.ingestion.processor `
  --file DATA\true_data\RESEARCH_NOTES.md

# 3. Wipe ONLY vector DB collection or ONLY MySQL tables
python -m app.ingestion.processor --wipe-vector-only
python -m app.ingestion.processor --wipe-mysql-only --database rag_metadata

# 4. Rebuild/verify vector payload indexes or Weaviate schema properties without deleting vectors
python -m app.ingestion.processor --recreate-indexes

# 5. Standalone filtered retrieval test (simulating future LLMQuery router output; multi-value filters supported)
python -m app.ingestion.processor `
  --query "sensory-friendly process art activities" `
  --neurotype Autism,ADHD --cognitive-domain "Tactile Processing" --age-band 2-6 --exclude-deprecated

# 6. Run automated test suite
python -m pytest -v
```
