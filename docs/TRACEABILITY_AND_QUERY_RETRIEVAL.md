# Traceability & Queryable Relationship Guide: MySQL $\leftrightarrow$ Qdrant (`dyxi_stag`)

This guide documents the **three-layer data separation**, **bidirectional traceability contract**, and **collection/index/database targeting workflows** between MySQL (`rag_metadata`) and Qdrant (`dyxi_stag`) for the neurodivergent education & developmental neuroscience RAG system. See [INGESTION_DATA_LAYERS.md](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md) for the complete field specification.

---

## 1. Dual-Store Contract: Layer 1 Vectors vs. Layer 2/3 Payloads

1. **Layer 1 — Before Embedding (Dense Vector Similarity)**:
  - `[chunker.py](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py)` and `[metadata_optimizer.py](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py)` extract Layer 1 (`summary`, `contextualized_text`, `headings`, `domain_terminology`), Layer 2 (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`), and Layer 3 (`entities`, `evidence_source`) signals and inherit document-level context across chunks and multimodal elements.
  - `[format_prepended_chunk_text](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py)` injects **only Layer 1 semantic signals** (`headings`, `domain_terminology`, `summary`) directly into `chunk.embedding_text` and multimodal summaries before vectorization.
2. **Layer 2 & Layer 3 — In Qdrant Payload (via `TopLevelQdrantVectorStore`)**:
  - `TopLevelQdrantVectorStore` (`langchain_qdrant.QdrantVectorStore`) stores `content_type`, `summary`, `prepended_metadata_header`, Layer 2 (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`, `structured_metadata_text`), and Layer 3 (`document_id`, `chunk_id` or artifact ID, `source_file`, `page_numbers`, `entities`, `evidence_source`, `section_path`, `prev_chunk_id`, `next_chunk_id`, `parent_chunk_id`, `related_chunk_ids`, `docling_*`, `raw_text`) flat at the payload top level with `KEYWORD`, `INTEGER`, `BOOL`, and `TEXT` payload indexes and **zero duplicated alias fields**.
3. **All Three Layers — In MySQL (Relational Record & Intact Artifact Store)**:
  - `rag_chunk_metadata` persists Layer 1 (`summary`, `contextualized_text`, `headings_json`, `domain_terminology_json`), Layer 2 (`age_band`, `neurotypes_json`, `cognitive_domains_json`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`), Layer 3 (`document_id`, `chunk_id`, `source_file`, `page_numbers_json`, `entities_json`, `evidence_source`, `raw_text`), and `qdrant_point_id`.
  - `rag_extracted_tables`, `rag_extracted_images`, and `rag_extracted_formulas` store intact Markdown/JSON tables, Gemini Vision image descriptions, and raw LaTeX equations.

```mermaid
sequenceDiagram
    autonumber
    actor User as Caregiver / Educator
    participant Router as Future LLMQuery Router
    participant Ret as retrieve_similar_chunks()
    participant Qd as Qdrant (--collection)
    participant My as MySQL (--database)

    User->>Router: "What sensory-friendly process art helps a 4-year-old autistic child?"
    Router-->>Ret: semantic_query="sensory-friendly process art", metadata_filters={neurotype:"Autism", age_band:"2-6"}
    Ret->>Qd: TopLevelQdrantVectorStore.similarity_search_with_score(query, filter=build_qdrant_filter(metadata_filters))
    Qd-->>Ret: Matched (Document, score) hits with chunk_id / table_id / image_id / formula_id
    Ret->>My: _hydrate_qdrant_hits() fetches intact tables, formulas, images, or chunk records by ID
    My-->>Ret: Pristine Markdown / LaTeX / visual descriptions
    Ret-->>User: Grounded context block with metadata references
```

---

## 2. Shared Foreign Key & Identifier Contracts

Table names are configurable via `.env` (`TABLE_NAME_DOCUMENTS`, `TABLE_NAME_CHUNKS`, `TABLE_NAME_TABLES`, `TABLE_NAME_IMAGES`, `TABLE_NAME_FORMULAS`):

| Entity Type | Shared Key | Deterministic Formula | MySQL Table & Unique Column | Qdrant Payload & Index |
|---|---|---|---|---|
| **Document** | `document_id` | `uuid5(NAMESPACE_URL, resolved_file_path)` | `rag_document_metadata.document_id` | `payload["document_id"]` (`KEYWORD`) |
| **Text Chunk** | `chunk_id` | `{file_name}#chunk_{index:05d}` | `rag_chunk_metadata.chunk_id` | `payload["chunk_id"]` (`KEYWORD`) |
| **Table** | `table_id` | `{document_id}#table_{index:03d}` | `rag_extracted_tables.table_id` | `payload["table_id"]` (`KEYWORD`) |
| **LaTeX Formula** | `formula_id` | `{document_id}#formula_{index:03d}` | `rag_extracted_formulas.formula_id` | `payload["formula_id"]` (`KEYWORD`) |
| **Image** | `image_id` | `{document_id}#image_{index:03d}` | `rag_extracted_images.image_id` | `payload["image_id"]` (`KEYWORD`) |
| **Qdrant Point** | `qdrant_point_id` | `uuid5(NAMESPACE_DNS, entry_id)` | `rag_chunk_metadata.qdrant_point_id` | Point UUID `id` |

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
# Wipe both Qdrant collection + MySQL database and ingest DATA/true_data
python -m app.ingestion.processor --wipe --sub-dir true_data --collection dyxi_stag --database rag_metadata

# Target a separate eval collection + eval database (zero impact on production)
python -m app.ingestion.processor --wipe --sub-dir true_data --max-files 2 --collection neuro_eval --database rag_neuro_eval

# Wipe ONLY Qdrant collection (keeps MySQL intact)
python -m app.ingestion.processor --wipe-qdrant-only --collection neuro_eval

# Wipe ONLY MySQL database tables (keeps Qdrant intact)
python -m app.ingestion.processor --wipe-mysql-only --database rag_neuro_eval

# Wipe BOTH Qdrant collection and MySQL tables without ingesting
python -m app.ingestion.processor --wipe-only --collection neuro_eval --database rag_neuro_eval

# Verify/create Qdrant payload indexes on an existing collection without wiping vectors
python -m app.ingestion.processor --recreate-indexes --collection dyxi_stag
```

### 3.3 Python API for Future `LLMQuery` & Auditing

```python
from app.ingestion.processor import (
    MySQLMetadataManager,
    create_qdrant_vector_store,
    retrieve_similar_chunks,
)

db_mgr = MySQLMetadataManager(database_name="rag_metadata")
vs = create_qdrant_vector_store(collection_name="dyxi_stag")

# Hard-filtered vector retrieval via langchain_qdrant.QdrantVectorStore + MySQL hydration
hits = retrieve_similar_chunks(
    query="sensory-friendly process art activities",
    top_k=5,
    collection_name="dyxi_stag",
    vector_store=vs,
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