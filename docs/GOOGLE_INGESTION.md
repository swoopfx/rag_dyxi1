# Google Ingestion Guide (`scripts/google_ingestion.py`)

This document explains the architecture, configuration, Google Cloud CLI (`gcloud`) execution workflows, function-by-function implementation, and practical usage examples for **Google Ingestion** — an isolated script that ingests documents from a Google Cloud Storage (GCS) folder into the RAG vector database (Qdrant, Weaviate, or both) and SQL metadata store, then moves **only successfully ingested files** into a GCS archive while **maintaining the exact file and folder structure**.

- **Script**: [scripts/google_ingestion.py](file:///C:/llm/RAG/scripts/google_ingestion.py)
- **Config Section**: Section `10. Google Ingestion` in [app/config.py](file:///C:/llm/RAG/app/config.py#L133-L162)
- **Automated Tests**: [tests/test_google_ingestion.py](file:///C:/llm/RAG/tests/test_google_ingestion.py)

---

## 1. Design Goals & Code Isolation

1. **Zero Impact on Existing Code**: No existing ingestion, chunking, loader, vector store, SQL store, or agent modules (`app/ingestion/*`, `app/agents/*`, `app/services/*`) were modified.
2. **Self-Contained Script**: All GCS URI parsing, folder-structure mapping, `gcloud storage` CLI integration, `google-cloud-storage` SDK fallback, staged ingestion orchestration, archival verification, and CLI parsing live exclusively in [scripts/google_ingestion.py](file:///C:/llm/RAG/scripts/google_ingestion.py).
3. **Config Inference & Clear Designation**:
   - Infers active vector database, collection, SQL metadata database, embedding model, tagging, and supported file extension settings directly from [app/config.py](file:///C:/llm/RAG/app/config.py).
   - New GCS-specific configuration keys in `app/config.py` are isolated in their own dedicated section (`# --- 10. Google Ingestion ---`) and strictly prefixed with `GOOGLE_INGESTION_` to clearly differentiate them from all other configuration settings.
4. **Safe Archive-After-Verify Guarantee**: A file is moved to the archive **only after** download, Docling parsing, 3-layer chunking, SQL persistence, vector upsert, and post-ingestion vector verification succeed. Failed or empty files remain untouched in the source GCS folder for inspection or retry.

---

## 2. End-to-End Architecture & Workflow

```mermaid
flowchart TD
    A["GCS Source Folder<br/>gs://bucket/incoming/..."] --> B["List Objects<br/>gcloud storage ls --recursive<br/>(or GCS Python SDK)"]
    B --> C{"Filter & Guard Checks<br/>1. Not inside archive prefix<br/>2. Extension in SUPPORTED_FILE_EXTENSIONS"}
    C -- "Skipped" --> S["Record skipped status<br/>(Leave untouched in GCS)"]
    C -- "Eligible" --> D{"Dry Run?"}
    D -- "Yes" --> DR["Report planned source -> archive<br/>mappings (no DB/GCS writes)"]
    D -- "No" --> E["Download to Local Staging<br/>gcloud storage cp<br/>Preserves folder hierarchy"]
    E --> F["Invoke Existing RAG Pipeline<br/>LangChainIngestionWorkflow.invoke()"]
    F --> G["Persist to SQL (MySQL/SQLite)<br/>& Vector DB (Qdrant/Weaviate/Both)"]
    G --> H{"Verify Ingestion Succeeded<br/>(no error & vectors_count > 0)"}
    H -- "Failed" --> FAIL["Record failed_ingestion<br/>Leave file in GCS source folder"]
    H -- "Verified" --> I["Move to GCS Archive<br/>gcloud storage mv<br/>gs://archive-bucket/archive/<relative_path>"]
    I --> J["Clean Up Staged Local File<br/>& Emit Summary Report"]
```

---

## 3. Preserving File & Folder Structure in the Archive

Every eligible object beneath the source GCS folder has its **relative path** computed by stripping `gs://<source_bucket>/<source_prefix>/`, and that exact relative path is appended under `gs://<archive_bucket>/<archive_prefix>/`.

### Visual Before & After Example

**Before ingestion (`gs://edu-rag-docs/incoming/`):**
```text
gs://edu-rag-docs/
├── incoming/
│   ├── overview.md
│   ├── curriculum/
│   │   ├── autism/
│   │   │   └── sensory_play.pdf
│   │   └── adhd/
│   │       └── executive_function.docx
│   └── clinical/
│       └── 2026/
│           ├── guidelines.pdf
│           └── notes.tmp            <-- unsupported extension (skipped)
└── archive/
```

**After successful ingestion (`gs://edu-rag-docs/archive/`):**
```text
gs://edu-rag-docs/
├── incoming/
│   └── clinical/
│       └── 2026/
│           └── notes.tmp            <-- untouched (skipped)
└── archive/
    ├── overview.md
    ├── curriculum/
    │   ├── autism/
    │   │   └── sensory_play.pdf
    │   └── adhd/
    │       └── executive_function.docx
    └── clinical/
        └── 2026/
            └── guidelines.pdf
```

### Path Mapping Matrix

| Source Location | Archive Location | Source Object URI | Relative Path | Resulting Archive URI | Staged `source_folder` |
|---|---|---|---|---|---|
| `gs://rag/incoming` | `gs://rag/archive` | `gs://rag/incoming/overview.md` | `overview.md` | `gs://rag/archive/overview.md` | `incoming` |
| `gs://rag/incoming` | `gs://rag/archive` | `gs://rag/incoming/curriculum/autism/play.pdf` | `curriculum/autism/play.pdf` | `gs://rag/archive/curriculum/autism/play.pdf` | `autism` |
| `gs://rag-in/2026/q4` | `gs://rag-arch/done` | `gs://rag-in/2026/q4/clinical/notes.docx` | `clinical/notes.docx` | `gs://rag-arch/done/clinical/notes.docx` | `clinical` |
| `gs://rag` *(bucket root)* | `gs://rag/archive` | `gs://rag/archive/old.pdf` | `archive/old.pdf` | *(Skipped: `skipped_archive_overlap`)* | — |

> [!NOTE]
> Because `build_local_staging_path()` places downloaded files under `<staging_root>/<source_leaf>/<relative_path>`, the existing `extract_source_folder()` helper in `app/ingestion/chunking/chunker.py` automatically captures the authentic parent folder name (`autism`, `clinical`, or `incoming`) in Layer 3 metadata without modifying any existing ingestion code.

---

## 4. Configuration Reference (`app/config.py` & `.env`)

### 4.1 Dedicated Google Ingestion Settings (`GOOGLE_INGESTION_*`)

Defined under `# --- 10. Google Ingestion ---` in [app/config.py](file:///C:/llm/RAG/app/config.py#L133-L162):

| Environment Variable | Default | Description |
|---|---|---|
| `GOOGLE_INGESTION_PROJECT_ID` | `GOOGLE_CLOUD_PROJECT` or `None` | GCP project ID passed to `gcloud --project` or the GCS SDK client. |
| `GOOGLE_INGESTION_SOURCE_URI` | `""` | Full GCS source folder URI (e.g., `gs://my-bucket/incoming`). Takes precedence over `GOOGLE_INGESTION_BUCKET` + `GOOGLE_INGESTION_SOURCE_PREFIX`. |
| `GOOGLE_INGESTION_BUCKET` | `""` | GCS source bucket name when not using `GOOGLE_INGESTION_SOURCE_URI`. |
| `GOOGLE_INGESTION_SOURCE_PREFIX` | `"incoming"` | Folder prefix inside `GOOGLE_INGESTION_BUCKET`. Set to `""` to scan bucket root. |
| `GOOGLE_INGESTION_ARCHIVE_URI` | `""` | Full GCS archive folder URI (e.g., `gs://my-archive-bucket/archive`). Takes precedence over `GOOGLE_INGESTION_ARCHIVE_BUCKET` + `GOOGLE_INGESTION_ARCHIVE_PREFIX`. |
| `GOOGLE_INGESTION_ARCHIVE_BUCKET` | `""` *(defaults to source bucket)* | Destination GCS bucket for archived files (supports cross-bucket archiving). |
| `GOOGLE_INGESTION_ARCHIVE_PREFIX` | `"archive"` | Destination folder prefix inside the archive bucket. |
| `GOOGLE_INGESTION_BACKEND` | `"auto"` | Storage backend: `auto` (uses `gcloud storage` CLI if available, otherwise falls back to `google-cloud-storage` SDK), `gcloud`, or `sdk`. |
| `GOOGLE_INGESTION_GCLOUD_BIN` | `"gcloud"` | Custom path or binary name for the Google Cloud CLI executable. |
| `GOOGLE_INGESTION_IMPERSONATE_SERVICE_ACCOUNT` | `""` | Optional service account email forwarded to `gcloud --impersonate-service-account`. |
| `GOOGLE_INGESTION_CREDENTIALS_PATH` | `GOOGLE_APPLICATION_CREDENTIALS` or `None` | Optional service account JSON key path used when running with `--gcs-backend sdk`. |
| `GOOGLE_INGESTION_STAGING_DIR` | `""` *(auto-cleaned temp dir)* | Optional fixed local staging directory for downloaded files. |
| `GOOGLE_INGESTION_KEEP_STAGED_FILES` | `false` | If `true`, retains locally staged files after processing instead of deleting them. |
| `GOOGLE_INGESTION_RECURSIVE` | `true` | Recursively scan nested subfolders under the GCS source prefix. |
| `GOOGLE_INGESTION_VERIFY_VECTORS_BEFORE_ARCHIVE` | `true` | Require `vectors_count > 0` before moving a file into the GCS archive. |
| `GOOGLE_INGESTION_DRY_RUN` | `false` | List eligible files and planned archive URIs without ingesting or moving anything. |
| `GOOGLE_INGESTION_FAIL_FAST` | `false` | Stop immediately on the first file error instead of processing remaining files. |

### 4.2 Inherited Existing Settings from `app/config.py`

Google Ingestion automatically infers these existing settings from `.env` (all overridable via CLI flags):

- **Vector DB**: `VECTOR_DB_PROVIDER` (`qdrant`, `weaviate`, or `both`), `QDRANT_*`, `WEAVIATE_*`
- **SQL Metadata Store**: `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`, `MYSQL_URL`, `SQLITE_FALLBACK_URL`
- **Embeddings & Tagging**: `GEMINI_API_KEY`, `PRIMARY_EMBEDDING_MODEL`, `FALLBACK_EMBEDDING_MODEL`, `USE_FALLOUT_MODEL`, `ENABLE_METADATA_PREPENDING`, `ENABLE_LLM_CHUNK_TAGGING`
- **Supported Extensions**: `SUPPORTED_FILE_EXTENSIONS` (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.md`, `.txt`, `.html`, `.json`, images, etc.)

### 4.3 Example `.env` Block

```env
# --- Google Ingestion (GCS CLI Document Ingestion & Archival) ---
GOOGLE_INGESTION_PROJECT_ID=my-gcp-project-id
GOOGLE_INGESTION_SOURCE_URI=gs://my-rag-documents/incoming
GOOGLE_INGESTION_ARCHIVE_URI=gs://my-rag-documents/archive
GOOGLE_INGESTION_BACKEND=auto
GOOGLE_INGESTION_RECURSIVE=true
GOOGLE_INGESTION_VERIFY_VECTORS_BEFORE_ARCHIVE=true
```

---

## 5. Prerequisites & Google Cloud CLI (`gcloud`) Setup

### 5.1 Required IAM Permissions

The user or service account running Google Ingestion needs GCS read + move (copy & delete) permissions on the source and archive buckets:

- **Recommended role**: `roles/storage.objectUser` (covers list, read, create, and delete objects without bucket-level IAM admin privileges), or `roles/storage.objectAdmin`.
- If source and archive are in **different buckets**:
  - Source bucket: `storage.objects.list`, `storage.objects.get`, `storage.objects.delete`
  - Archive bucket: `storage.objects.create`, `storage.objects.get`

### 5.2 Authenticating via Google Cloud CLI

```bash
# 1. Sign in to Google Cloud CLI (powers `--gcs-backend gcloud` and `auto`)
gcloud auth login

# 2. Set your active GCP project
gcloud config set project my-gcp-project-id

# 3. (Optional) Configure Application Default Credentials if using `--gcs-backend sdk`
gcloud auth application-default login

# 4. Verify access to your GCS source folder
gcloud storage ls --recursive gs://my-rag-documents/incoming/
```

---

## 6. Running via Google Cloud Command Line (Examples)

### 6.1 Preview Planned Ingestion & Archive Paths (`--dry-run`)

Always validate folder discovery and archive mapping first with `--dry-run` (does not initialize vector DBs or move any files):

```bash
python scripts/google_ingestion.py \
  --source-uri gs://my-rag-documents/incoming \
  --archive-uri gs://my-rag-documents/archive \
  --gcs-backend gcloud \
  --dry-run
```

### 6.2 Standard Run Using `.env` Defaults

When `GOOGLE_INGESTION_SOURCE_URI` (or `GOOGLE_INGESTION_BUCKET`) and `GOOGLE_INGESTION_ARCHIVE_URI` are configured in `.env`:

```bash
python scripts/google_ingestion.py
```

### 6.3 Explicit `gcloud` Backend with Bucket + Prefixes (PowerShell / Google Cloud SDK Shell)

```powershell
.\.venv\Scripts\python.exe scripts\google_ingestion.py `
  --bucket my-rag-documents `
  --source-prefix incoming/curriculum `
  --archive-prefix archive/curriculum `
  --project my-gcp-project-id `
  --gcs-backend gcloud `
  --vector-db qdrant `
  --collection dyxi_stag `
  --database rag_metadata
```

### 6.4 Cross-Bucket Archival with Service Account Impersonation (Google Cloud Shell / Bash)

```bash
python3 scripts/google_ingestion.py \
  --source-uri gs://rag-incoming-prod/2026/q4 \
  --archive-uri gs://rag-archive-prod/ingested/2026/q4 \
  --project my-gcp-project-id \
  --gcs-backend gcloud \
  --impersonate-service-account rag-ingestor@my-gcp-project-id.iam.gserviceaccount.com \
  --vector-db both \
  --json
```

### 6.5 Targeted Batch, Non-Recursive, or Fast Testing Runs

```bash
# Ingest only top-level files in incoming/ (do not recurse into subfolders), max 5 files
python scripts/google_ingestion.py \
  --source-uri gs://my-rag-documents/incoming \
  --archive-uri gs://my-rag-documents/archive \
  --non-recursive \
  --max-files 5

# Use Python SDK backend with explicit service account key and disable LLM tagging
python scripts/google_ingestion.py \
  --source-uri gs://my-rag-documents/incoming \
  --archive-uri gs://my-rag-documents/archive \
  --gcs-backend sdk \
  --credentials /path/to/service-account.json \
  --no-tagging \
  --fail-fast
```

### 6.6 Executing on Google Cloud Run Jobs via `gcloud` CLI

You can package this repository into a container and trigger isolated batch runs directly from the Google Cloud CLI:

```bash
# 1. Create a Cloud Run Job pointing at scripts/google_ingestion.py
gcloud run jobs create rag-google-ingestion \
  --image gcr.io/my-gcp-project-id/rag-ingestion:latest \
  --region us-central1 \
  --service-account rag-ingestor@my-gcp-project-id.iam.gserviceaccount.com \
  --command python \
  --args "scripts/google_ingestion.py,--source-uri,gs://my-rag-documents/incoming,--archive-uri,gs://my-rag-documents/archive,--gcs-backend,auto,--json" \
  --set-env-vars VECTOR_DB_PROVIDER=qdrant,QDRANT_COLLECTION=dyxi_stag

# 2. Execute the job on demand from the Google Cloud CLI
gcloud run jobs execute rag-google-ingestion --region us-central1 --wait
```

---

## 7. Complete CLI Reference

Defined in `build_cli_parser()` ([scripts/google_ingestion.py](file:///C:/llm/RAG/scripts/google_ingestion.py#L1300-L1445)):

### Google Cloud Storage Source & Archive

| Flag | Aliases | Default | Description |
|---|---|---|---|
| `--source-uri` | — | `GOOGLE_INGESTION_SOURCE_URI` | Full GCS source folder URI (`gs://bucket/folder`). |
| `--bucket` | `-b` | `GOOGLE_INGESTION_BUCKET` | Source GCS bucket name (used when `--source-uri` is unset). |
| `--source-prefix` | `--source-folder` | `GOOGLE_INGESTION_SOURCE_PREFIX` (`incoming`) | Source folder prefix inside `--bucket`. |
| `--archive-uri` | — | `GOOGLE_INGESTION_ARCHIVE_URI` | Full GCS archive folder URI (`gs://archive-bucket/archive`). |
| `--archive-bucket` | — | `GOOGLE_INGESTION_ARCHIVE_BUCKET` or source bucket | Archive GCS bucket name. |
| `--archive-prefix` | `--archive-folder` | `GOOGLE_INGESTION_ARCHIVE_PREFIX` (`archive`) | Archive folder prefix inside archive bucket. |

### Google Cloud CLI & Authentication

| Flag | Aliases | Default | Description |
|---|---|---|---|
| `--gcs-backend` | — | `GOOGLE_INGESTION_BACKEND` (`auto`) | GCS backend: `auto`, `gcloud`, or `sdk`. |
| `--gcloud-bin` | — | `GOOGLE_INGESTION_GCLOUD_BIN` (`gcloud`) | Path or command name for `gcloud`. |
| `--project` | `--project-id` | `GOOGLE_INGESTION_PROJECT_ID` / `GOOGLE_CLOUD_PROJECT` | GCP project ID. |
| `--impersonate-service-account` | — | `GOOGLE_INGESTION_IMPERSONATE_SERVICE_ACCOUNT` | Service account email for `gcloud --impersonate-service-account`. |
| `--credentials` | — | `GOOGLE_INGESTION_CREDENTIALS_PATH` / `GOOGLE_APPLICATION_CREDENTIALS` | Service account JSON key path for `--gcs-backend sdk`. |

### RAG Vector DB & Ingestion Options

| Flag | Aliases | Default | Description |
|---|---|---|---|
| `--vector-db` | `--provider` | `.env VECTOR_DB_PROVIDER` | Target vector DB (`qdrant`, `weaviate`, or `both`). |
| `--collection` | `-c` | `.env` collection default | Vector collection override. |
| `--database` | `--db` | `.env MYSQL_DATABASE` | MySQL database name override. |
| `--db-url` | — | `None` | Explicit SQLAlchemy database URL override (e.g. `sqlite:///custom.db`). |
| `--max-files` | `-m` | `None` | Maximum number of supported files to process in one run. |
| `--non-recursive` | — | `False` | Only read files directly inside the source folder (skip nested subfolders). |
| `--fallout` | — | `False` | Use the configured fallback embedding model. |
| `--no-tagging` | — | `False` | Disable LLM chunk tagging. |
| `--no-prepending` | — | `False` | Disable Layer 1 semantic metadata header prepending. |

### Execution, Staging & Output Options

| Flag | Default | Description |
|---|---|---|
| `--dry-run` | `GOOGLE_INGESTION_DRY_RUN` (`False`) | Plan file discovery and archive paths without ingesting or moving files. |
| `--fail-fast` | `GOOGLE_INGESTION_FAIL_FAST` (`False`) | Stop immediately on the first error instead of continuing. |
| `--allow-empty-archive` | `False` | Archive files even when `vectors_count == 0` (disables vector count guard). |
| `--staging-dir` | Auto-cleaned temp dir | Custom local directory for staged downloads. |
| `--keep-staged-files` | `GOOGLE_INGESTION_KEEP_STAGED_FILES` (`False`) | Preserve locally staged files after processing. |
| `--json` | `False` | Print strict JSON summary to `stdout` (redirects intermediate logs to `stderr`). |

---

## 8. Implementation Guide: Functions & Classes

This section explains how each core function and class in [scripts/google_ingestion.py](file:///C:/llm/RAG/scripts/google_ingestion.py) works and how to call them programmatically in Python.

### 8.1 URI & Folder Structure Functions

| Symbol | Responsibility |
|---|---|
| `GCSLocation` | Frozen dataclass representing a normalized `(bucket, prefix)` pair with `.uri`, `.folder_uri`, and `.object_uri(relative_path)`. Rejects invalid bucket names and `..` traversal segments. |
| `parse_gcs_uri(uri)` | Parses `gs://bucket` or `gs://bucket/a/b/` into a validated `GCSLocation`. |
| `split_gcs_object_uri(object_uri)` | Splits `gs://bucket/path/to/file.pdf` into `(bucket, "path/to/file.pdf")`. |
| `resolve_gcs_locations(...)` | Resolves source and archive `GCSLocation` from explicit arguments or `GOOGLE_INGESTION_*` settings and verifies source != archive. |
| `compute_relative_object_path(object_uri, source)` | Extracts the POSIX relative path beneath `source` (e.g., `curriculum/autism/play.pdf`). |
| `build_archive_uri(object_uri, source, archive)` | Computes the exact destination URI under `archive` using `compute_relative_object_path`, maintaining 1:1 folder and file structure. |
| `is_inside_location(object_uri, location)` | Detects whether an object already lives inside `location` (prevents re-ingesting archived files when `source` is an ancestor of `archive`). |
| `build_local_staging_path(staging_root, object_uri, source)` | Maps a GCS object to a safe local path under `staging_root`, preserving relative subfolders and the leaf folder of `source.prefix` so `extract_source_folder()` stays accurate. |
| `get_supported_extensions()` / `is_supported_gcs_object()` | Infers `settings.SUPPORTED_FILE_EXTENSIONS` and filters out folder markers (`/`, `:`) and unsupported file formats. |

#### Programmatic Example — Path & Archive Mapping

```python
from scripts.google_ingestion import (
    build_archive_uri,
    compute_relative_object_path,
    parse_gcs_uri,
)

source = parse_gcs_uri("gs://edu-rag-docs/incoming")
archive = parse_gcs_uri("gs://edu-rag-docs/archive")

obj = "gs://edu-rag-docs/incoming/curriculum/autism/sensory_play.pdf"
rel = compute_relative_object_path(obj, source)
dest = build_archive_uri(obj, source, archive)

print(rel)   # curriculum/autism/sensory_play.pdf
print(dest)  # gs://edu-rag-docs/archive/curriculum/autism/sensory_play.pdf
```

### 8.2 Pluggable GCS Storage Backends

| Symbol | Responsibility |
|---|---|
| `BaseGCSBackend` | Abstract interface defining `list_objects(source, recursive)`, `download_object(source_uri, destination_path)`, and `move_object(source_uri, destination_uri)`. |
| `GCloudCLIStorageBackend` | Executes `gcloud storage ls [--recursive]`, `gcloud storage cp`, and `gcloud storage mv` via `subprocess.run(..., shell=False)` with automatic Windows/POSIX binary resolution (`resolve_gcloud_executable`), `--project`, and `--impersonate-service-account`. Treats `"One or more URLs matched no objects"` cleanly as `[]`. |
| `GCSSDKStorageBackend` | Uses `google.cloud.storage.Client` (ADC or service account JSON). For `move_object`, performs `copy_blob`, verifies destination existence (`copied_blob.exists()`), and only then deletes the source blob. |
| `create_gcs_backend(...)` | Factory supporting `auto` (prefers `gcloud` CLI when installed on `PATH`, falls back to `sdk`), `gcloud`, and `sdk`. |

### 8.3 Orchestration & Verification

| Symbol | Responsibility |
|---|---|
| `_verify_ingestion_succeeded(file_summary, verify_vectors_before_archive)` | Guards archival by checking that ingestion produced a valid summary and (`verify_vectors_before_archive=True`) indexed `vectors_count > 0`. |
| `_create_existing_ingestion_stack(...)` | Lazily imports and wires existing `MySQLMetadataManager`, `create_vector_store_manager`, and `LangChainIngestionWorkflow` without modifying any existing file. |
| `GoogleCloudIngestionPipeline` | Executes the full per-file lifecycle (`list` -> `filter` -> `stage download` -> `ingest` -> `verify` -> `archive move` -> `cleanup`) and returns a structured `GCSIngestionSummary`. |
| `ingest_from_gcs(...)` | Top-level Python API combining location resolution, backend creation, `.env` defaults, and `GoogleCloudIngestionPipeline.run()`. |
| `main(argv)` | CLI entrypoint returning exit code `0` on success / dry-run / no-files and `1` on configuration errors or failed files. |

#### Programmatic Example — Running the Pipeline from Python

```python
from scripts.google_ingestion import ingest_from_gcs

summary = ingest_from_gcs(
    source_uri="gs://my-rag-documents/incoming",
    archive_uri="gs://my-rag-documents/archive",
    gcs_backend="gcloud",
    project_id="my-gcp-project-id",
    vector_db_provider="qdrant",
    collection_name="dyxi_stag",
    database_name="rag_metadata",
    recursive=True,
    dry_run=False,
)

print(summary.status, summary.archived_files, summary.failed_files)
for record in summary.records:
    print(f"{record.status}: {record.source_uri} -> {record.archive_uri}")
```

---

## 9. Failure Handling, Idempotency & Operational Notes

| Failure Stage | Recorded Status | Source GCS File | Archive GCS File | Behavior |
|---|---|---|---|---|
| Unsupported extension | `skipped_unsupported` | Untouched | Not created | Skipped cleanly |
| Object inside archive prefix | `skipped_archive_overlap` | Untouched | Untouched | Skipped to prevent re-ingestion loops |
| Download error | `failed_download` | Untouched | Not created | Logged; continues unless `--fail-fast` |
| Ingestion error or `vectors_count == 0` | `failed_ingestion` | Untouched | Not created | Logged; staged local file removed; continues unless `--fail-fast` |
| Archive move error (after ingestion succeeded) | `failed_archive` | Remains in source | Not verified | Logged clearly so operator knows vectors exist and only GCS move failed |
| Success | `ingested_and_archived` | Moved out of source | Created at exact mirrored relative path | Staged local file cleaned up |

> [!TIP]
> **Deterministic `document_id` across manual re-runs**: The existing `sql_store._compute_document_id()` computes a UUIDv5 from the resolved local file path. When using the default temporary staging folder, each run gets a fresh temp root (which is ideal because ingested files are immediately moved to the archive). If you ever re-ingest the same file manually and want identical `document_id` values across runs, pass a fixed `--staging-dir` (e.g., `--staging-dir ./gcs_staging`).

---

## 10. Sample JSON Output (`--json`)

```json
{
  "status": "success",
  "backend": "gcloud",
  "source_uri": "gs://my-rag-documents/incoming",
  "archive_uri": "gs://my-rag-documents/archive",
  "vector_db": "qdrant",
  "collection": "dyxi_stag",
  "dry_run": false,
  "recursive": true,
  "total_objects_listed": 3,
  "supported_files_found": 2,
  "skipped_files": 1,
  "ingested_files": 2,
  "archived_files": 2,
  "failed_files": 0,
  "total_chunks": 14,
  "total_tables": 1,
  "total_images": 0,
  "total_formulas": 0,
  "total_vectors": 15,
  "duration_seconds": 8.42,
  "records": [
    {
      "source_uri": "gs://my-rag-documents/incoming/curriculum/autism/sensory_play.pdf",
      "relative_path": "curriculum/autism/sensory_play.pdf",
      "archive_uri": "gs://my-rag-documents/archive/curriculum/autism/sensory_play.pdf",
      "local_staging_path": null,
      "status": "ingested_and_archived",
      "archived": true,
      "document_id": "5c12b4f2-8c6a-5e32-9b19-28b4231d41f1",
      "chunks_count": 9,
      "tables_count": 1,
      "images_count": 0,
      "formulas_count": 0,
      "vectors_count": 10,
      "vector_db": "qdrant",
      "model_used": "gemini-embedding-2",
      "time_taken_seconds": 5.11,
      "error": null
    }
  ],
  "errors": {}
}
```

---

## 11. Running the Automated Tests

The isolated test suite verifies URI parsing, folder-structure preservation, archive-overlap prevention, `GCloudCLIStorageBackend` command construction and error handling, `GCSSDKStorageBackend` copy-verify-delete semantics, end-to-end ingestion into in-memory Qdrant + SQLite without live cloud credentials, partial-failure archival protection, and CLI exit codes:

```powershell
python -m pytest tests\test_google_ingestion.py -v
```
