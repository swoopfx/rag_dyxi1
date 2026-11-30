# Neurodivergent Education & Developmental Neuroscience RAG: Architecture, Traceability & Runnable Scripts

This document specifies the complete technical architecture, contextual metadata prepending + separated hard-filtering contract, bidirectional MySQL $\leftrightarrow$ Qdrant (`dyxi_stag`) traceability, database schema, and **all runnable CLI/PowerShell/Bash scripts** for ingestion, wiping, index maintenance, and targeting specific collections, indexes, or databases.

---

## 1. Architectural Design

### 1.1 Three-Layer Separated Architecture: Semantic Vectors + Hard Filters + Traceability

See [INGESTION_DATA_LAYERS.md](file:///c:/llm/RAG/docs/INGESTION_DATA_LAYERS.md) for the complete field-by-field reference specification.

When a future query-time `LLMQuery` router splits a user prompt into structured hard filters and a stripped semantic query—for example:

- **User Question**: *"What sensory-friendly process art activities help a 4-year-old autistic child?"*
- **Router Extraction**: `filter = {"neurotypes": ["Autism"], "age_band": "2-6"}`, `semantic_query = "sensory-friendly process art activities"`

standard naive chunking loses document-level context across paragraphs, while mixing filter tags or duplicated fields into raw text pollutes embeddings and bloats payloads. This system solves both problems using a **three-layer non-duplicated contract**:

1. **Layer 1 — Semantic Embedding Before Vectorization** ([chunker.py](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py), [metadata_optimizer.py](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py)):
   - [`chunk_document`](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py#L1120) and [`chunk_text`](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py#L931) run [`enrich_chunks_with_contextual_metadata`](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py#L906) by default (`enable_metadata_optimization=True`, `enable_prepending=True`).
   - Extracts document-level context once ([`extract_document_level_tags`](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py#L745)) and merges it with chunk-level / element-level tags ([`merge_metadata_tags`](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py#L315)), so attributes like `neurotypes=["Autism", "ADHD"]`, `cognitive_domains=["Tactile Processing", "Emotional Regulation"]`, or `age_band="2-6"` propagate even to chunks, tables, images, and formulas that do not repeat them locally.
   - [`format_prepended_chunk_text`](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py) injects **only Layer 1 signals** (`headings`, `domain_terminology`, `summary`) around `contextualized_text` inside `chunk.prepended_text` (`chunk.embedding_text`):
     ```text
     [Semantic Context | Headings: Open-ended process art | Domain Terminology: sensory modulation, tactile defensiveness, open-ended process art | Summary: NAEYC describes process art as choice-driven and open-ended.]

     Open-ended process art NAEYC describes process art as choice-driven and open-ended...
     ```
   - Layer 2 filter tags (`neurotypes`, `age_band`, `is_deprecated`, etc.) and Layer 3 identifiers (`source_file`, `chunk_id`) are omitted from the embedded string so vector similarity reflects pure semantic meaning.

2. **Layer 2 (Structured Filters) & Layer 3 (Traceability & Evidence) in Qdrant** ([processor.py](file:///c:/llm/RAG/app/ingestion/processor.py)):
   - [`ProcessedChunk.to_qdrant_payload`](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py) stores `content_type` + Layer 2 (`age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`) + Layer 3 (`document_id`, `chunk_id`, `source_file`, `page_numbers`, `entities`, `evidence_source`, `raw_text`) with zero duplicated alias fields (`text`, `neurotype`, `cognitive_domain`, `structured_metadata`, `prepended_metadata_header`, `attributes` removed).
   - [`QdrantVectorManager.ensure_payload_indexes`](file:///c:/llm/RAG/app/ingestion/processor.py) registers Qdrant `KEYWORD`, `INTEGER`, and `BOOL` payload indexes on `ensure_collection()` so Qdrant Cloud and server instances execute hard `FieldCondition` filters (supporting both singular `"neurotype"` / `"cognitive_domain"` / `"entity"` query aliases and list `"neurotypes"` / `"cognitive_domains"` / `"entities"` queries) with minimal latency.
   - Table, image, and formula summaries go through [`enrich_multimodal_element_summary`](file:///c:/llm/RAG/app/ingestion/metadata_optimizer.py) so filtered queries also match multimodal elements.

3. **Full Three-Layer Persistence & Artifact Hydration in MySQL** ([processor.py](file:///c:/llm/RAG/app/ingestion/processor.py), [init_schema.sql](file:///c:/llm/RAG/scripts/init_schema.sql)):
   - [`ChunkMetadataRecord`](file:///c:/llm/RAG/app/ingestion/processor.py) (`rag_chunk_metadata`) persists Layer 1 (`summary`, `contextualized_text`, `headings_json`, `domain_terminology_json`), Layer 2 (`age_band`, `neurotypes_json`, `cognitive_domains_json`, `support_focus`, `audience`, `doc_type`, `category`, `is_deprecated`), Layer 3 (`document_id`, `chunk_id`, `source_file`, `page_numbers_json`, `entities_json`, `evidence_source`, `raw_text`), and `qdrant_point_id`.
   - Intact Markdown tables, raw JSON rows, exact LaTeX formulas, and Gemini Vision image descriptions are stored in `rag_extracted_tables`, `rag_extracted_formulas`, and `rag_extracted_images`.

```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion Pipeline (LangChain LCEL)"]
        DOCS["Raw Documents in DATA/\n(.md, .pdf, .docx, .pptx, .xlsx, .png)"] --> LOAD["load.py\nMultimodal Extraction + Gemini Vision"]
        LOAD -->|"Document + Extra Metadata"| CHUNK["chunker.py\nHybridChunker + GeminiTokenEstimator"]
        CHUNK -->|"3-Layer Extraction"| OPT["metadata_optimizer.py\nGemini Flash-Lite / Heuristic Fallback"]
        OPT -->|"Layer 1: Headings + Terminology + Summary + Context"| DENSE["chunk.embedding_text & Enriched Summaries"]
        OPT -->|"Layer 2 (Filters) + Layer 3 (Evidence)"| STRUCT["to_qdrant_payload() (Zero Duplicates)"]
        DENSE --> EMBED["embeddings.py\nPrimary: gemini-embedding-2 (768-dim)\nFallout: jina-embeddings-v4"]
    end

    subgraph Storage ["Dual-Store Persistence Layer"]
        EMBED -->|"768-dim Vectors + Layer 2/3 Payloads"| QDRANT[("Qdrant Vector DB\nCollection: dyxi_stag (or --collection)")]
        STRUCT -->|"chunk_id <-> qdrant_point_id <-> document_id"| MYSQL[("MySQL / SQLite Fallback\nrag_chunk_metadata (L1+L2+L3) + Artifacts")]
    end

    subgraph QueryTime ["Query-Time Retrieval (Future LLMQuery Compatible)"]
        ROUTER["Future LLMQuery Router\nSplits Prompt -> filter + semantic_query"] --> QEMBED["embeddings.py\nRETRIEVAL_QUERY Vector"]
        ROUTER -->|"metadata_filters dict"| QFILT["build_qdrant_filter()\nQdrant FieldCondition / Range / MatchAny"]
        QEMBED --> QSEARCH["Qdrant Hard-Filtered Cosine Search"]
        QFILT --> QSEARCH
        QSEARCH -->|"chunk_id / table_id / formula_id / image_id"| MYSQL
        MYSQL -->|"Pristine Tables, LaTeX, Vision, Layer 1+3 Chunks"| FUSION["build_augmented_llm_context()"]
    end
```

---

### 1.2 Three-Layer Educational & Developmental Neuroscience Schema

| Layer | Field | Type | Qdrant Payload Index | MySQL Column (`rag_chunk_metadata`) | Examples / Purpose |
|---|---|---|---|---|---|
| **Layer 1** | `summary` | `str \| None` | *(Vector embedded)* | `summary` (`TEXT`) | Concise 1-sentence insight |
| **Layer 1** | `contextualized_text` | `str` | *(Vector embedded)* | `contextualized_text` (`LONGTEXT`) | Hierarchy-enriched text from Docling `HybridChunker` |
| **Layer 1** | `headings` | `List[str]` | *(Vector embedded)* | `headings_json` (`TEXT`) | Ordered section heading breadcrumbs |
| **Layer 1** | `domain_terminology` | `List[str]` | *(Vector embedded)* | `domain_terminology_json` (`TEXT`) | Concept terms e.g. `["Executive Function", "Sensory Modulation", "ZPD"]` |
| **Layer 2** | `age_band` | `str \| None` | `KEYWORD` | `age_band` (`VARCHAR(64)`) | Normalized `"2-4"`, `"2-6"`, `"4-8"`, `"6-12"`, `"12-18"` |
| **Layer 2** | `neurotypes` | `List[str]` | `KEYWORD` (array) | `neurotypes_json` (`TEXT`) | `["Autism", "ADHD", "Dyslexia", "Dyscalculia", "Dysgraphia", "Dyspraxia", "Sensory Processing", "Auditory Processing", "Speech & Language", "Tourette Syndrome", "Twice-Exceptional (2e)", "Neurodivergent"]` |
| **Layer 2** | `cognitive_domains` | `List[str]` | `KEYWORD` (array) | `cognitive_domains_json` (`TEXT`) | Granular domains: `["Working Memory", "Inhibitory Control", "Cognitive Flexibility", "Tactile Processing", "Auditory Processing", "Proprioceptive Processing", "Emotional Regulation", "Joint Attention", "Fine Motor Control", "Pretend & Process Play"]` |
| **Layer 2** | `support_focus` | `str \| None` | `KEYWORD` | `support_focus` (`VARCHAR(128)`) | `"Scaffolding"`, `"Process Art"`, `"Sensory Accommodation"`, `"Visual Supports"`, `"Clinical Guardrails"` |
| **Layer 2** | `audience` | `str \| None` | `KEYWORD` | `audience` (`VARCHAR(64)`) | `"Caregiver"`, `"Educator"`, `"Clinician"`, `"Researcher"` |
| **Layer 2** | `doc_type` | `str \| None` | `KEYWORD` | `doc_type` (`VARCHAR(128)`) | `"Research Notes"`, `"Reflection Prompt"`, `"Caregiver Guide"`, `"Clinical Guideline"` |
| **Layer 2** | `category` | `str` | `KEYWORD` | `category` (`VARCHAR(128)`) | `"Developmental Neuroscience"`, `"Sensory Regulation"`, `"Executive Function"`, `"Pedagogy & Scaffolding"`, `"Clinical Guardrails"`, `"General"` |
| **Layer 2** | `is_deprecated` | `bool` | `BOOL` | `is_deprecated` (`TINYINT(1)`) | `False` (excludes debunked/superseded guidance when `True`) |
| **Layer 3** | `document_id` | `str` | `KEYWORD` | `document_id` (`VARCHAR(128)`) | `uuid5(NAMESPACE_URL, resolved_file_path)` |
| **Layer 3** | `chunk_id` | `str` | `KEYWORD` | `chunk_id` (`VARCHAR(255)`) | `"{file_name}#chunk_{index:05d}"` (or `table_id`/`image_id`/`formula_id`) |
| **Layer 3** | `source_file` | `str \| None` | `KEYWORD` | `source_file` (`VARCHAR(1024)`) | Source document path/filename |
| **Layer 3** | `page_numbers` | `List[int]` | `INTEGER` | `page_numbers_json` (`TEXT`) | 1-based page numbers |
| **Layer 3** | `entities` | `List[str]` | `KEYWORD` | `entities_json` (`TEXT`) | `["Piaget", "Vygotsky", "ZPD", "CDC", "NAEYC", "Santillo et al. 2025"]` |
| **Layer 3** | `evidence_source` | `str \| None` | `KEYWORD` | `evidence_source` (`VARCHAR(255)`) | Authoritative source e.g. `"NAEYC"`, `"CDC"`, `"AAP"`, `"WHO"`, `"Piaget"`, `"Vygotsky"` |
| **Layer 3** | `raw_text` | `str` | Payload text | `raw_text` (`LONGTEXT`) | Exact unpolluted text (or table/image/formula raw artifact summary) |

---

### 1.3 Structure-Aware Chunking & Contextual Extraction ([chunker.py](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py))

1. **Docling `HybridChunker` (`merge_peers=True`)**: Merges short sibling DOM items under the same parent heading up to `max_tokens=1200` using the zero-dependency `GeminiTokenEstimator`.
2. **Decoupled PDF Page Batching**: Large PDFs are sliced into 30-page `DocumentStream` batches and converted concurrently via `ThreadedPdfPipelineOptions`, skipping OCR automatically when a digital text layer is detected (`is_digital_pdf`).
3. **Default Contextual Enrichment**: `chunk_document(...)`, `chunk_text(...)`, and `stream_chunks(...)` run [`enrich_chunks_with_contextual_metadata`](file:///c:/llm/RAG/app/ingestion/chunking/chunker.py#L906) by default (`enable_metadata_optimization=True`, `enable_prepending=True`), using fast deterministic heuristics unless `enable_llm_tagging=True` is enabled (which `LangChainIngestionWorkflow` enables via `settings.ENABLE_LLM_CHUNK_TAGGING`).

---

## 2. Traceability & Queryable Relationship (`MySQL <-> Qdrant`)

### 2.1 Entity-Relationship Diagram

```mermaid
erDiagram
    RAG_DOCUMENT_METADATA ||--o{ RAG_CHUNK_METADATA : "contains (1:N)"
    RAG_DOCUMENT_METADATA ||--o{ RAG_EXTRACTED_TABLES : "contains (1:N)"
    RAG_DOCUMENT_METADATA ||--o{ RAG_EXTRACTED_FORMULAS : "contains (1:N)"
    RAG_DOCUMENT_METADATA ||--o{ RAG_EXTRACTED_IMAGES : "contains (1:N)"
    RAG_CHUNK_METADATA ||--|| QDRANT_VECTOR_POINTS : "1:1 via chunk_id & qdrant_point_id"
    RAG_EXTRACTED_TABLES ||--|| QDRANT_VECTOR_POINTS : "1:1 via table_id"
    RAG_EXTRACTED_FORMULAS ||--|| QDRANT_VECTOR_POINTS : "1:1 via formula_id"
    RAG_EXTRACTED_IMAGES ||--|| QDRANT_VECTOR_POINTS : "1:1 via image_id"

    RAG_DOCUMENT_METADATA {
        int id PK
        varchar document_id UK "UUID5(NAMESPACE_URL, resolved_file_path)"
        varchar file_path
        varchar file_name
        varchar file_extension
        bigint file_size_bytes
        varchar mime_type
        int num_pages
        int tables_count
        int images_count
        int formulas_count
        datetime created_at
    }

    RAG_CHUNK_METADATA {
        int id PK
        varchar chunk_id UK "{file_name}#chunk_{index:05d}"
        varchar document_id FK "References document_id"
        varchar qdrant_point_id "UUID5(NAMESPACE_DNS, chunk_id)"
        int chunk_index
        text summary "Layer 1: Concise insight"
        longtext contextualized_text "Layer 1: Hierarchical text"
        text headings_json "Layer 1: Section breadcrumbs"
        text domain_terminology_json "Layer 1: Domain concepts"
        varchar age_band "Layer 2"
        text neurotypes_json "Layer 2"
        text cognitive_domains_json "Layer 2"
        varchar support_focus "Layer 2"
        varchar audience "Layer 2"
        varchar doc_type "Layer 2"
        varchar category "Layer 2"
        tinyint is_deprecated "Layer 2"
        varchar source_file "Layer 3"
        text page_numbers_json "Layer 3"
        text entities_json "Layer 3"
        varchar evidence_source "Layer 3"
        longtext raw_text "Layer 3: Unpolluted chunk text"
        datetime created_at
    }

    RAG_EXTRACTED_TABLES {
        int id PK
        varchar table_id UK "{document_id}#table_{index:03d}"
        varchar document_id FK
        int page_no
        text caption
        text summary
        longtext markdown
        longtext html
        longtext data_rows_json
        int num_rows
        int num_cols
    }

    RAG_EXTRACTED_FORMULAS {
        int id PK
        varchar formula_id UK "{document_id}#formula_{index:03d}"
        varchar document_id FK
        int page_no
        longtext latex
        text context
        text summary
    }

    RAG_EXTRACTED_IMAGES {
        int id PK
        varchar image_id UK "{document_id}#image_{index:03d}"
        varchar document_id FK
        int page_no
        text caption
        longtext description
        text summary
        varchar label
        varchar saved_path
        longtext base64_uri
    }

    QDRANT_VECTOR_POINTS {
        uuid id PK "UUID5(NAMESPACE_DNS, entry_id)"
        vector vector "768-dim Cosine Layer 1 dense vector"
        varchar content_type "text | table_summary | image_summary | formula_summary"
        varchar age_band "Layer 2"
        keyword_array neurotypes "Layer 2"
        keyword_array cognitive_domains "Layer 2"
        varchar support_focus "Layer 2"
        varchar audience "Layer 2"
        varchar doc_type "Layer 2"
        varchar category "Layer 2"
        boolean is_deprecated "Layer 2"
        varchar document_id "Layer 3"
        varchar chunk_id "Layer 3 (text)"
        varchar table_id "Layer 3 (table)"
        varchar formula_id "Layer 3 (formula)"
        varchar image_id "Layer 3 (image)"
        varchar source_file "Layer 3"
        integer_array page_numbers "Layer 3"
        keyword_array entities "Layer 3"
        varchar evidence_source "Layer 3"
        text raw_text "Layer 3"
    }
```

### 2.2 Deterministic Identifier Contracts & Qdrant Payload Indexes

| Record Type | Shared Key Formula | MySQL Table | Qdrant Indexed Fields |
|---|---|---|---|
| **Document** | `uuid5(NAMESPACE_URL, str(Path(file_path).resolve()))` | `rag_document_metadata` | `document_id` (`KEYWORD`), `source_file` (`KEYWORD`) |
| **Text Chunk** | `f"{file_name}#chunk_{index:05d}"` | `rag_chunk_metadata` | `chunk_id`, `age_band`, `neurotypes`, `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`, `entities`, `evidence_source` (`KEYWORD`), `page_numbers` (`INTEGER`), `is_deprecated` (`BOOL`) |
| **Table Summary** | `f"{document_id}#table_{index:03d}"` | `rag_extracted_tables` | `table_id`, `content_type="table_summary"`, plus Layer 2/3 indexed fields |
| **Image Summary** | `f"{document_id}#image_{index:03d}"` | `rag_extracted_images` | `image_id`, `content_type="image_summary"`, plus Layer 2/3 indexed fields |
| **Formula Summary** | `f"{document_id}#formula_{index:03d}"` | `rag_extracted_formulas` | `formula_id`, `content_type="formula_summary"`, plus Layer 2/3 indexed fields |
| **Qdrant Point ID** | `uuid5(NAMESPACE_DNS, entry_id)` | Stored in `qdrant_point_id` | Point UUID `id` |

### 2.3 Automatic In-Place Schema Migration

`MySQLMetadataManager._sync_schema_columns()` runs automatically after `Base.metadata.create_all()` during initialization:
- Drops legacy or collapsed duplicate columns/indexes on `rag_chunk_metadata` (`branch`, `year`, `quarter`, `department`, `neurotype`, `cognitive_domain`, `prepended_metadata_header`, `attributes_json`) if present.
- Adds any missing 3-layer columns (`domain_terminology_json`, `evidence_source`, etc.) on existing tables, preventing `(1054, Unknown column ...)` errors when upgrading older databases.
- Ensures missing indexes on the target database are created.

---

## 3. Complete Runnable Scripts & Targeting Guide

> [!IMPORTANT]
> Run `python` commands from the workspace root with your local `.venv` activated (`.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux/macOS) so `app` resolves cleanly.

### 3.1 All CLI Flags for `app.ingestion.processor`

| Category | Flag | Alias | Default | Description |
|---|---|---|---|---|
| **Target Input** | `--data-dir <dir>` | `-d` | `DATA` | Root directory to scan recursively |
| | `--sub-dir <folder>` | `--subdir`, `-s` | `None` | Target a specific subfolder inside `--data-dir` (e.g. `true_data`, `finetunes`) |
| | `--file <path>` | `-f` | `None` | Ingest a single file instead of scanning a directory |
| | `--max-files <N>` | `-m` | `None` | Cap the number of files processed |
| | `--non-recursive` | | `False` | Only scan top-level files in the target directory |
| **Target Collection / Index / Database** | `--collection <name>` | `-c` | `QDRANT_COLLECTION` (`dyxi_stag`) | Target Qdrant vector collection / index |
| | `--database <name>` | `--db` | `MYSQL_DATABASE` (`rag_metadata`) | Target MySQL database name override |
| | `--db-url <url>` | | `None` | Explicit SQLAlchemy URL override (`sqlite:///custom.db` or `mysql+pymysql://...`) |
| | `--recreate-indexes` | | `False` | Ensure/rebuild all Qdrant payload indexes on `--collection` without deleting vectors |
| **Wiping Operations** | `--wipe` | `-w` | `False` | Wipe target Qdrant collection + MySQL tables before ingesting (acts as wipe-only if no `--file`, `--data-dir`, `--sub-dir`, or `--max-files` is given) |
| | `--wipe-only` | | `False` | Wipe both Qdrant collection and MySQL tables without ingesting |
| | `--wipe-qdrant-only` | | `False` | Wipe and recreate **only** the target Qdrant collection (`--collection`) |
| | `--wipe-mysql-only` | | `False` | Wipe **only** the target MySQL/SQLite tables (`--database` / `--db-url`) |
| **Models & Enrichment** | `--fallout` | | `False` | Use `jina-embeddings-v4` instead of `gemini-embedding-2` |
| | `--no-tagging` | | `False` | Disable LLM chunk tagging (uses fast deterministic heuristics instead) |
| | `--no-prepending` | | `False` | Disable prepending contextual headers before embedding |
| **Retrieval Testing & Hard Filters** | `--query "<text>"` | `-q` | `None` | Run semantic search (standalone or post-ingestion) |
| | `--top-k <N>` | `-k` | `RETRIEVAL_TOP_K` (`5`) | Number of results to retrieve |
| | `--neurotype <val>` | | `None` | Hard-filter by one or more `neurotypes` (repeatable or comma-separated, e.g. `Autism,ADHD`) |
| | `--age-band <val>` | | `None` | Hard-filter by `age_band` (e.g. `2-6`, `6-12`) |
| | `--cognitive-domain <val>` | | `None` | Hard-filter by one or more `cognitive_domains` (repeatable or comma-separated, e.g. `'Working Memory','Inhibitory Control'`) |
| | `--support-focus <val>` | | `None` | Hard-filter by `support_focus` |
| | `--audience <val>` | | `None` | Hard-filter by `audience` (`Caregiver`, `Educator`, `Clinician`, `Researcher`) |
| | `--doc-type <val>` | | `None` | Hard-filter by `doc_type` |
| | `--category <val>` | | `None` | Hard-filter by `category` |
| | `--entity <val>` | | `None` | Hard-filter by `entities` |
| | `--exclude-deprecated` | | `False` | Hard-filter `is_deprecated == False` |

---

### 3.2 Database Initialization & Migration Scripts (`scripts/`)

#### Windows PowerShell (`setup_database.ps1`)
```powershell
# Initialize default database (rag_metadata) and all 5 tables from .env
.\scripts\setup_database.ps1

# Target a specific database name and host
.\scripts\setup_database.ps1 -HostName localhost -Port 3306 -User root -Password "your_pass" -Database rag_neuro_staging

# Use a custom SQL schema file
.\scripts\setup_database.ps1 -Database rag_neuro_eval -File .\scripts\init_schema.sql
```

#### Linux / macOS / WSL / Git Bash (`setup_database.sh`)
```bash
# Initialize default database from .env (supports TABLE_NAME_CHUNKS & all 5 tables)
./scripts/setup_database.sh

# Target a specific MySQL database and prompt securely for password
./scripts/setup_database.sh -h localhost -P 3306 -u root -p -d rag_neuro_staging
```

#### Cross-Platform Python Helper (`scripts/init_db.py`)
```powershell
# Initialize or verify a specific database directly via PyMySQL
python scripts\init_db.py -H localhost -P 3306 -u root -p "your_pass" -d rag_neuro_eval
```

---

### 3.3 Ingestion, Collection, Index & Database Targeting Commands

```powershell
# 1. Ingest default DATA/ into default collection (dyxi_stag) and default DB (rag_metadata)
python -m app.ingestion.processor

# 2. Target a specific subdirectory with clean wipe into default collection/database
python -m app.ingestion.processor --wipe --sub-dir true_data

# 3. Target a specific Qdrant collection AND a specific MySQL database (e.g., staging/eval isolation)
python -m app.ingestion.processor `
  --wipe --sub-dir true_data --collection neuro_eval_col --database rag_neuro_eval

# 4. Target a custom local SQLite database file + specific Qdrant collection
python -m app.ingestion.processor `
  --sub-dir true_data --collection local_neuro_col --db-url sqlite:///local_neuro.db

# 5. Ingest a single file into a specific collection (no wipe)
python -m app.ingestion.processor `
  --file DATA\true_data\RESEARCH_NOTES.md --collection dyxi_stag

# 6. Cap ingestion volume (--max-files) or disable recursive subfolder scanning
python -m app.ingestion.processor `
  --data-dir DATA --sub-dir finetunes --max-files 5 --non-recursive

# 7. Use deterministic heuristic tagging only (zero LLM tagging API calls)
python -m app.ingestion.processor --sub-dir true_data --no-tagging

# 8. Force fallback embedding model (jina-embeddings-v4, 768-dim MRL)
python -m app.ingestion.processor --sub-dir true_data --fallout

# 9. Using the PowerShell / Batch wrapper scripts from repo root
.\run.ps1 -m app.ingestion.processor --sub-dir true_data --collection dyxi_stag
```

---

### 3.4 Wiping & Payload Index Maintenance Commands

```powershell
# 1. Wipe BOTH Qdrant collection AND MySQL tables without ingesting anything
python -m app.ingestion.processor --wipe-only --collection dyxi_stag --database rag_metadata

# 2. Same using --wipe with no target file/directory
python -m app.ingestion.processor --wipe --collection neuro_eval_col --database rag_neuro_eval

# 3. Wipe ONLY a specific Qdrant collection (preserves MySQL tables)
python -m app.ingestion.processor --wipe-qdrant-only --collection neuro_eval_col

# 4. Wipe ONLY MySQL tables in a specific database (preserves Qdrant vectors)
python -m app.ingestion.processor --wipe-mysql-only --database rag_neuro_eval

# 5. Rebuild / ensure Qdrant payload indexes on an existing collection without wiping vectors
python -m app.ingestion.processor --recreate-indexes --collection dyxi_stag
```

---

### 3.5 Query-Time Filtered Retrieval & Test Suite Commands

```powershell
# Standalone filtered semantic query against a specific collection & database
python -m app.ingestion.processor `
  --query "sensory-friendly process art activities" `
  --collection dyxi_stag --database rag_metadata `
  --neurotype Autism,ADHD --cognitive-domain "Tactile Processing" --age-band 2-6 --exclude-deprecated --top-k 5

# Run the full automated test suite
python -m pytest -v
```

---

## 4. Programmatic Python API

### 4.1 Targeted Ingestion, Wiping & Index Setup

```python
from app.ingestion.processor import (
    MySQLMetadataManager,
    QdrantVectorManager,
    ingest_directory,
    wipe_all_storage,
)

# Target a specific database and Qdrant collection
db_mgr = MySQLMetadataManager(database_name="rag_neuro_eval")
qd_mgr = QdrantVectorManager(default_collection="neuro_eval_col")

# Optional standalone wipes:
# qd_mgr.wipe_collection(collection_name="neuro_eval_col")
# db_mgr.wipe_all_data()
# wipe_all_storage(collection_name="neuro_eval_col", mysql_manager=db_mgr, qdrant_manager=qd_mgr)

summary = ingest_directory(
    directory_path="DATA",
    sub_dir="true_data",
    max_files=10,
    wipe=True,
    collection_name="neuro_eval_col",
    mysql_manager=db_mgr,
    qdrant_manager=qd_mgr,
)
```

### 4.2 Future `LLMQuery` Router Integration

```python
from app.ingestion.processor import build_augmented_llm_context, retrieve_similar_chunks

# Suppose your LLMQuery router splits:
#   "What sensory-friendly process art activities help a 4-year-old autistic child?"
# into:
semantic_query = "sensory-friendly process art activities"
extracted_filters = {
    "neurotypes": ["Autism", "Sensory Processing"],
    "cognitive_domains": ["Tactile Processing"],
    "age_band": "2-6",
    "evidence_source": "NAEYC",
}

context_bundle = build_augmented_llm_context(
    query=semantic_query,
    top_k=5,
    collection_name="dyxi_stag",
    exclude_deprecated=True,
    metadata_filters=extracted_filters,
)
print(context_bundle["llm_context_string"])
```

---

## 5. Centralized Configuration (`.env` / [app/config.py](file:///c:/llm/RAG/app/config.py))

| Group | Key | Default | Description |
|---|---|---|---|
| **Qdrant Vector DB** | `QDRANT_COLLECTION` | `dyxi_stag` | Default Qdrant collection / vector index |
| | `QDRANT_CLUSTER_ENDPOINT` | *(Cloud URL)* | Managed Qdrant cluster endpoint |
| | `QDRANT_LOCAL_PATH` | `./qdrant_storage` | Local persistent Qdrant fallback |
| | `QDRANT_DISTANCE_METRIC` | `Cosine` | Vector similarity metric |
| **MySQL / SQLite** | `MYSQL_HOST`, `MYSQL_PORT` | `localhost`, `3306` | MySQL host & port |
| | `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` | `root`, *(env)*, `rag_metadata` | Default relational credentials & DB |
| | `SQLITE_FALLBACK_URL` | `sqlite:///rag_nontextual_metadata.db` | Automatic fallback if MySQL is unreachable |
| **Table Names** | `TABLE_NAME_DOCUMENTS` | `rag_document_metadata` | Root document metadata table |
| | `TABLE_NAME_CHUNKS` | `rag_chunk_metadata` | Structured chunk metadata & raw text table |
| | `TABLE_NAME_TABLES` | `rag_extracted_tables` | Intact Markdown/HTML/JSON tables |
| | `TABLE_NAME_IMAGES` | `rag_extracted_images` | Vision descriptions & image assets |
| | `TABLE_NAME_FORMULAS` | `rag_extracted_formulas` | Exact LaTeX formulas |
| **Embeddings & Tagging** | `PRIMARY_EMBEDDING_MODEL` | `gemini-embedding-2` | Primary dense embedder (768-dim) |
| | `FALLBACK_EMBEDDING_MODEL` | `jina-embeddings-v4` | Fallback embedder (768-dim MRL) |
| | `ENABLE_METADATA_PREPENDING` | `true` | Prepend `[Context | ...]` header before embedding |
| | `ENABLE_LLM_CHUNK_TAGGING` | `true` | Fast LLM structured extraction (with heuristic fallback) |
| | `METADATA_EXTRACTION_MODEL` | `gemini-3.5-flash-lite` | Primary extraction model |
| | `METADATA_EXTRACTION_FALLBACK_MODEL` | `gemini-3.1-flash-lite` | Fallback extraction model |
| | `METADATA_EXTRACTION_CONCURRENCY` | `8` | Thread pool workers for chunk tagging |

---

## 6. Resilience & Fallback Guarantees

1. **MySQL Outage Fallback**: Automatically falls back to local SQLite (`SQLITE_FALLBACK_URL`) when MySQL is unreachable.
2. **Automatic Schema Evolution**: `_sync_schema_columns()` upgrades pre-existing `rag_chunk_metadata` tables in-place before ingestion.
3. **Qdrant Network Fallback**: Automatically falls back to `./qdrant_storage` if the remote Qdrant cluster cannot be reached.
4. **LLM & Embedding Failover**: Automatic retry + backoff to `jina-embeddings-v4` for embeddings, `gemini-3.1-flash-lite` for tagging/vision, and zero-latency heuristic extraction (`_fallback_heuristic_tags`) when offline.
