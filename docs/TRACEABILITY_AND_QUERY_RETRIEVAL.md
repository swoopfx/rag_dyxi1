# Traceability & Queryable Relationship Guide: MySQL $\leftrightarrow$ Vector DB (Qdrant / Weaviate)

This guide documents the **three-layer data separation**, **bidirectional traceability contract**, and **collection/index/database targeting workflows** between MySQL (`rag_metadata`) and the configured vector database — **Qdrant** (`dyxi_stag`) or **Weaviate** (`DyxiStag`), selected via `VECTOR_DB_PROVIDER` in `.env` — for the neurodivergent education & developmental neuroscience RAG system. See [INGESTION_DATA_LAYERS.md](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md) for the complete field specification.

---

## 1. Dual-Store Contract: Layer 1 Vectors vs. Layer 2/3 Payloads & Properties

1. **Layer 1 — Before Embedding (Dense Vector Similarity)**:
  - [chunker.py](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py) and [metadata_optimizer.py](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py) extract Layer 1 (`summary`, `contextualized_text`, `headings`, `domain_terminology`), Layer 2 (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`), and Layer 3 (`entities`, `evidence_source`) signals and inherit document-level context across chunks and multimodal elements.
  - For image and table documents/elements, [chunker.py](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py) runs extracted visuals and tables through a low-level Google LLM (`gemini-3.1-flash-lite` primary, `gemini-3.5-flash-lite` fallback) for **Explanation**, **Interpretation**, and **Summary**, storing the summary in `page_content` (`content_type="image_summary"` / `"table_summary"`).
  - [format_prepended_chunk_text](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py) injects **only Layer 1 semantic signals** (`headings`, `domain_terminology`, `summary`) directly into `chunk.embedding_text` and multimodal summaries before vectorization while preserving multimodal LLM summaries on `page_content`.
2. **Layer 2 & Layer 3 — In Vector DB (`QdrantVectorStoreManager` / `WeaviateVectorStoreManager`)**:
  - **Exact 46-Field Flat Schema Parity (`CANONICAL_VECTOR_PAYLOAD_FIELDS`)**: Both **Qdrant** (`TopLevelQdrantVectorStore`, `DEFAULT_QDRANT_PAYLOAD_INDEXES` with 44 indexed fields + 2 unindexed fields `raw_text`, `base64_uri`) and **Weaviate** (`TopLevelWeaviateVectorStore`, `DEFAULT_WEAVIATE_PROPERTIES` with all 46 typed properties) store the exact same flat top-level fields — including `page_content`, `content_type`, `summary`, `table_summary`, `image_summary`, `prepended_metadata_header`, Layer 2 (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `structured_metadata_text`), Layer 3 (`document_id`, `chunk_id` or artifact ID, `source_file`, `source_folder`, `page_numbers`, `entities`, `evidence_source`, `section_path`, `prev_chunk_id`, `next_chunk_id`, `parent_chunk_id`, `related_chunk_ids`, `docling_self_refs`, `docling_parent_refs`, `docling_child_refs`, `docling_labels`, `raw_text`), multimodal fields (`caption`, `num_rows`, `num_cols`, `description`, `label`, `saved_path`, `base64_uri`, `latex`, `context`), and provenance (`model_used`, `timestamp`). Both backends sanitize `None` values on write and pop `page_content` out of returned `Document.metadata` on read.
3. **All Three Layers — In MySQL (Relational Record & Intact Artifact Store)**:
  - `rag_chunk_metadata` persists Layer 1 (`summary`, `contextualized_text`, `headings_json`, `domain_terminology_json`), Layer 2 (`age_band`, `neurotypes_json`, `cognitive_domains_json`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`), Layer 3 (`document_id`, `chunk_id`, `source_file`, `page_numbers_json`, `entities_json`, `evidence_source`, `raw_text`), and `qdrant_point_id` (UUID5 point/object ID for both Qdrant and Weaviate).
  - `rag_extracted_tables`, `rag_extracted_images`, and `rag_extracted_formulas` store intact Markdown/JSON tables, Gemini Vision image descriptions, and raw LaTeX equations.

```mermaid
sequenceDiagram
    autonumber
    actor User as Caregiver / Educator
    participant Router as Future LLMQuery Router
    participant Ret as retrieve_similar_chunks()
    participant Mgr as BaseVectorStoreManager<br/>(Qdrant or Weaviate per .env)
    participant My as MySQL (--database)

    User->>Router: "What sensory-friendly process art helps a 4-year-old autistic child?"
    Router-->>Ret: semantic_query="sensory-friendly process art", metadata_filters={neurotype:"Autism", age_band:"2-6"}
    Ret->>Mgr: manager.similarity_search(query, top_k, metadata_filters)
    Note over Mgr: Qdrant: TopLevelQdrantVectorStore + build_qdrant_filter()<br/>Weaviate: TopLevelWeaviateVectorStore (near_vector) + build_weaviate_filter()
    Mgr-->>Ret: Matched (Document, score) hits with chunk_id / table_id / image_id / formula_id
    Ret->>My: _hydrate_vector_hits() fetches intact tables, formulas, images, or chunk records by ID
    My-->>Ret: Pristine Markdown / LaTeX / visual descriptions
    Ret-->>User: Grounded context block with metadata references
```

---

## 2. Shared Foreign Key & Identifier Contracts

Table names are configurable via `.env` (`TABLE_NAME_DOCUMENTS`, `TABLE_NAME_CHUNKS`, `TABLE_NAME_TABLES`, `TABLE_NAME_IMAGES`, `TABLE_NAME_FORMULAS`):

| Entity Type | Shared Key | Deterministic Formula | MySQL Table & Unique Column | Qdrant Payload / Weaviate Property |
|---|---|---|---|---|
| **Document** | `document_id` | `uuid5(NAMESPACE_URL, resolved_file_path)` | `rag_document_metadata.document_id` | `document_id` (`KEYWORD` / `TEXT` `FIELD`) |
| **Text Chunk** | `chunk_id` | `{file_name}#chunk_{index:05d}` | `rag_chunk_metadata.chunk_id` | `chunk_id` (`KEYWORD` / `TEXT` `FIELD`) |
| **Table** | `table_id` | `{document_id}#table_{index:03d}` | `rag_extracted_tables.table_id` | `table_id` (`KEYWORD` / `TEXT` `FIELD`) |
| **LaTeX Formula** | `formula_id` | `{document_id}#formula_{index:03d}` | `rag_extracted_formulas.formula_id` | `formula_id` (`KEYWORD` / `TEXT` `FIELD`) |
| **Image** | `image_id` | `{document_id}#image_{index:03d}` | `rag_extracted_images.image_id` | `image_id` (`KEYWORD` / `TEXT` `FIELD`) |
| **Vector Point / Object** | `qdrant_point_id` / `uuid` | `uuid5(NAMESPACE_DNS, entry_id)` | `rag_chunk_metadata.qdrant_point_id` | Qdrant Point `id` / Weaviate Object `uuid` |

---

## 3. Targeting Collections, Indexes, Databases & Wipe Scopes

### 3.1 Database Initialization

```powershell
# PowerShell (Windows) — default DB from .env or custom -Database
.\scripts\setup_database.ps1
.\scripts\setup_database.ps1 -Database rag_neuro_staging

# Bash (Linux/macOS/Git Bash)
./scripts/setup_database.sh
./scripts/setup_database.sh -d rag_neuro_staging -u root -p
```

### 3.2 Targeted Ingestion & Wiping

```powershell
# Wipe active vector DB (per VECTOR_DB_PROVIDER in .env) + MySQL and ingest DATA/true_data
python -m app.ingestion.processor --wipe --sub-dir true_data --database rag_metadata

# Explicitly target Weaviate collection + eval database
python -m app.ingestion.processor --vector-db weaviate --wipe --sub-dir true_data --max-files 2 --collection NeuroEval --database rag_neuro_eval

# Explicitly target Qdrant collection + eval database
python -m app.ingestion.processor --vector-db qdrant --wipe --sub-dir true_data --max-files 2 --collection neuro_eval --database rag_neuro_eval

# Wipe ONLY the active vector collection (keeps MySQL intact)
python -m app.ingestion.processor --wipe-vector-only --collection neuro_eval
python -m app.ingestion.processor --vector-db weaviate --wipe-weaviate-only --collection NeuroEval

# Wipe ONLY MySQL database tables (keeps Qdrant/Weaviate intact)
python -m app.ingestion.processor --wipe-mysql-only --database rag_neuro_eval

# Wipe BOTH vector collection and MySQL tables without ingesting
python -m app.ingestion.processor --wipe-only --collection neuro_eval --database rag_neuro_eval

# Verify/create Qdrant payload indexes or Weaviate properties without wiping vectors
python -m app.ingestion.processor --recreate-indexes
```

### 3.3 Python API for Future `LLMQuery` & Auditing

```python
from app.ingestion.processor import (
    MySQLMetadataManager,
    create_vector_store_manager,
    retrieve_similar_chunks,
)

db_mgr = MySQLMetadataManager(database_name="rag_metadata")
# Automatically selects QdrantVectorStoreManager or WeaviateVectorStoreManager from .env VECTOR_DB_PROVIDER
manager = create_vector_store_manager()

# Hard-filtered vector retrieval + MySQL hydration (works identically on Qdrant and Weaviate)
hits = retrieve_similar_chunks(
    query="sensory-friendly process art activities",
    top_k=5,
    vector_store_manager=manager,
    mysql_manager=db_mgr,
    exclude_deprecated=True,
    metadata_filters={
        "neurotypes": ["Autism", "Sensory Processing"],
        "cognitive_domain": "Tactile Processing",
        "age_band": "2-6",
    },
)

# Direct relational lookup / auditing across multi-value neurotypes & cognitive domains
chunks = db_mgr.query_chunks_by_metadata(neurotype="Autism", cognitive_domain="Tactile Processing", age_band="2-6", exclude_deprecated=True)
exact_chunk = db_mgr.get_chunk_by_id(chunks[0]["chunk_id"]) if chunks else None
```

&nbsp;