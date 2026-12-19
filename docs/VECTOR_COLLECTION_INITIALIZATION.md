# Vector Database Collection Initialization Guide (`init_vector_collection.py`)

This document describes how to create, verify, or recreate vector database collections and their 3-layer metadata indexes/schemas using [init_vector_collection.py](file:///C:/llm/RAG/scripts/init_vector_collection.py).

The script supports **Qdrant**, **Weaviate**, or **both** (`qdrant`, `weaviate`, `both`), reads defaults from `.env` via [config.py](file:///C:/llm/RAG/app/config.py), and initializes collections without requiring embedding API keys (`validate_embeddings=False`).

---

## 1. Overview & Purpose

Running ingestion against a collection that has not been provisioned yet can produce a `404 (Not Found)` error (for example, `Collection 'dyxi-stag' doesn't exist!`). `scripts/init_vector_collection.py` provides a dedicated, idempotent setup workflow—analogous to [init_db.py](file:///C:/llm/RAG/scripts/init_db.py) for MySQL—that:

1. Connects to **Qdrant**, **Weaviate**, or **both** using `.env` configuration or CLI overrides.
2. Creates the target collection if it does not exist, verifies and updates its indexes/properties if it already exists, or deletes and recreates it when `--recreate` / `--wipe` is passed.
3. Configures the full 3-layer RAG schema:
  - **Qdrant**: Dense vector configuration (`size`, `distance`) plus all payload indexes in `DEFAULT_QDRANT_PAYLOAD_INDEXES` (`KEYWORD`, `INTEGER`, `BOOL`, and BM25 `TEXT` indexes including `summary`, `table_summary`, `image_summary`, `structured_metadata_text`, `prepended_metadata_header`, `source_folder`, and Layer 2/3 keys).
  - **Weaviate**: Self-provided vector collection (`Configure.Vectors.self_provided` with HNSW), BM25 inverted index (`bm25_b=0.75`, `bm25_k1=1.2`), and all typed properties in `DEFAULT_WEAVIATE_PROPERTIES` (adding any missing properties onto pre-existing collections).
4. Reports verification status (existence, vector dimension, distance metric, index/property count, and point/object count) as either a formatted summary banner or strict JSON (`--json`).

---

## 2. Quick Start (CLI Examples)

> [!TIP]
> Run commands from the project root (`C:\llm\RAG`) with your virtual environment active (`.\.venv\Scripts\Activate.ps1`), or invoke `.\.venv\Scripts\python.exe` directly.

```powershell
# 1. Initialize using defaults from .env (VECTOR_DB_PROVIDER, collection names, dimension, distance)
python scripts\init_vector_collection.py

# 2. Create or verify a specific Qdrant collection
python scripts\init_vector_collection.py --vector-db qdrant --collection dyxi-stag

# 3. Create or verify a specific Weaviate collection (names are normalized to PascalCase)
python scripts\init_vector_collection.py --vector-db weaviate --collection DyxiStag

# 4. Initialize both Qdrant and Weaviate collections in one command
python scripts\init_vector_collection.py --vector-db both

# 5. Interactive mode (prompts for provider, collection, dimension, distance, and recreate)
python scripts\init_vector_collection.py --interactive

# 6. Delete and recreate an existing collection from scratch
python scripts\init_vector_collection.py --vector-db qdrant --collection dyxi-stag --recreate

# 7. Fail fast if a remote Qdrant cluster is unreachable (disable local storage fallback)
python scripts\init_vector_collection.py --vector-db qdrant --collection dyxi-stag --no-local-fallback

# 8. Target a specific local persistent Qdrant folder directly
python scripts\init_vector_collection.py --vector-db qdrant --collection dyxi-stag --qdrant-local-path .\qdrant_storage

# 9. Emit machine-readable JSON output for automation / CI pipelines
python scripts\init_vector_collection.py --vector-db qdrant --collection dyxi-stag --json
```

---

## 3. Environment Variables (`.env`)

On startup, `main()` loads `<PROJECT_ROOT>/.env` (falling back to default `load_dotenv()`). Any CLI flag overrides its corresponding environment variable.

### General Settings

| Variable | Default | Description |
|---|---|---|
| `VECTOR_DB_PROVIDER` | `both` *(via `app/config.py`)* | Active vector DB selector: `qdrant`, `weaviate`, or `both` |
| `EMBEDDING_DIMENSION` | `1024` | Dense vector dimensionality (must be a positive integer) |

### Qdrant Settings

| Variable | Default | Description |
|---|---|---|
| `QDRANT_CLUSTER_ENDPOINT` | `None` | Qdrant Cloud / server HTTP(S) URL |
| `QDRANT_API_KEY` | `None` | Qdrant API key |
| `QDRANT_COLLECTION` | `dyxi_stag` | Default Qdrant collection name |
| `QDRANT_LOCAL_PATH` | `./qdrant_storage` | Local persistent Qdrant path used when no endpoint is set or as fallback |
| `QDRANT_TIMEOUT_SECONDS` | `30.0` | Client request timeout in seconds |
| `QDRANT_DISTANCE_METRIC` | `Cosine` | Distance metric (`Cosine`, `Dot`, `Euclid`, `Manhattan`) |

### Weaviate Settings

| Variable | Default | Description |
|---|---|---|
| `WEAVIATE_URL` | `""` | Weaviate Cloud (WCS) or custom HTTPS URL |
| `WEAVIATE_API_KEY` | `""` | Weaviate API key |
| `WEAVIATE_COLLECTION` | `DyxiStag` | Default Weaviate collection name (normalized to PascalCase) |
| `WEAVIATE_HTTP_HOST` | `localhost` | Local/custom Weaviate HTTP host (used when `WEAVIATE_URL` is empty) |
| `WEAVIATE_HTTP_PORT` | `8080` | Weaviate HTTP port |
| `WEAVIATE_HTTP_SECURE` | `false` | Use HTTPS for custom host connections |
| `WEAVIATE_GRPC_HOST` | `localhost` | Weaviate gRPC host |
| `WEAVIATE_GRPC_PORT` | `50051` | Weaviate gRPC port |
| `WEAVIATE_GRPC_SECURE` | `false` | Use TLS for gRPC connections |
| `WEAVIATE_TIMEOUT_SECONDS` | `30.0` | Client init/query timeout in seconds |
| `WEAVIATE_DISTANCE_METRIC` | `cosine` | HNSW vector distance metric (`cosine`, `dot`, `l2`, `manhattan`, `hamming`) |

---

## 4. Complete CLI Reference

Defined in `build_cli_parser()` ([init_vector_collection.py](file:///C:/llm/RAG/scripts/init_vector_collection.py#L98-L213)):

### Core Options

| Flag | Aliases | Type / Default | Description |
|---|---|---|---|
| `--vector-db` | `-v`, `--provider` | `str` / `.env VECTOR_DB_PROVIDER` | Target database (`qdrant`, `weaviate`, `both`, or supported alias) |
| `--collection` | `-c` | `str` / `.env` default | Target collection name override |
| `--dimension` | `-d`, `--dim` | `int` / `EMBEDDING_DIMENSION` (`1024`) | Vector embedding size (must be `> 0`) |
| `--distance` | — | `str` / `.env` default | Distance metric override |
| `--recreate` | `--wipe` | flag (`False`) | Delete and recreate the collection if it already exists |
| `--interactive` | `-i` | flag (`False`) | Launch interactive prompts for provider and collection settings |
| `--json` | — | flag (`False`) | Print pure JSON to `stdout` (redirects intermediate logs/prompts to `stderr`) |

### Qdrant Connection Options

| Flag | Aliases | Default | Description |
|---|---|---|---|
| `--qdrant-endpoint` | `--qdrant-url` | `QDRANT_CLUSTER_ENDPOINT` | Qdrant cluster/server URL |
| `--qdrant-api-key` | — | `QDRANT_API_KEY` | Qdrant API key |
| `--qdrant-local-path` | — | `QDRANT_LOCAL_PATH` | Local Qdrant storage directory (if set without `--qdrant-endpoint`, opens local storage directly without contacting `QDRANT_CLUSTER_ENDPOINT`) |
| `--no-local-fallback` | — | `False` | Fail immediately if the remote Qdrant endpoint cannot be reached instead of falling back to local storage |

### Weaviate Connection Options

| Flag | Default | Description |
|---|---|---|
| `--weaviate-url` | `WEAVIATE_URL` | Weaviate Cloud / HTTPS cluster URL |
| `--weaviate-api-key` | `WEAVIATE_API_KEY` | Weaviate API key |
| `--weaviate-host` | `WEAVIATE_HTTP_HOST` | Weaviate HTTP host |
| `--weaviate-port` | `WEAVIATE_HTTP_PORT` | Weaviate HTTP port (`int`) |
| `--weaviate-grpc-host` | `WEAVIATE_GRPC_HOST` | Weaviate gRPC host |
| `--weaviate-grpc-port` | `WEAVIATE_GRPC_PORT` | Weaviate gRPC port (`int`) |

---

## 5. Provider Selection, Aliases & Validation Rules

### Supported Providers & Aliases (`normalize_provider`)

`SUPPORTED_PROVIDERS = ("qdrant", "weaviate", "both")`. Input is trimmed and lowercased before matching `PROVIDER_ALIASES`:

| Canonical Provider | Accepted Values |
|---|---|
| `qdrant` | `qdrant` |
| `weaviate` | `weaviate`, `weviate` |
| `both` | `both`, `all`, `qdrant+weaviate`, `qdrant,weaviate`, `weaviate+qdrant`, `weaviate,qdrant` |

Passing any other value raises a `ValueError` (CLI exit code `1`).

### Qdrant Distance Metric Aliases (`resolve_qdrant_distance`)

| Input (case-insensitive) | Resolved `qdrant_models.Distance` |
|---|---|
| `COSINE` | `Distance.COSINE` |
| `DOT`, `DOT_PRODUCT` | `Distance.DOT` |
| `EUCLID`, `EUCLIDEAN`, `L2` | `Distance.EUCLID` |
| `MANHATTAN` | `Distance.MANHATTAN` |

Any unrecognized Qdrant distance raises a `ValueError`.

### Weaviate Collection Name Normalization

Weaviate requires collection identifiers matching `^[A-Z][_0-9A-Za-z]*$`. `init_weaviate_collection()` normalizes names via `normalize_weaviate_collection_name()`:

- Non-alphanumeric characters (such as `-` or `.`) are replaced with `_`.
- Names not starting with an ASCII letter are prefixed with `C_`.
- The first character is capitalized.

Examples:

- `dyxi-stag` → `Dyxi_stag`
- `my-index.v2` → `My_index_v2`
- `123test` → `C_123test`

Both the normalized `collection` and original `requested_collection` are included in the output.

### Qdrant Client Connection Precedence (`_init_strict_qdrant_client`)

1. **Injected `client**` *(programmatic API only)*: Uses the provided `QdrantClient` (`target = "injected client"`).
2. **Explicit `local_path` with `endpoint=None**`: Opens `QdrantClient(path=local_path)` directly (`target = "local (<path>)"`), ignoring `.env` `QDRANT_CLUSTER_ENDPOINT`.
3. **Remote endpoint + `no_local_fallback=True**`: Connects via REST (`prefer_grpc=False`) and calls `client.get_collections()` to verify connectivity; raises on failure instead of falling back.
4. **Default behavior**: Calls `_init_qdrant_client(...)`, which connects to `QDRANT_CLUSTER_ENDPOINT` via REST and falls back to `QDRANT_LOCAL_PATH` if the remote cluster is unreachable (`target = "local fallback (<path>)"`).

### Action Lifecycle

| Collection Existed Before? | `--recreate` / `--wipe` | Operation Executed | Returned `action` |
|---|---|---|---|
| No | `False` or `True` | `manager.ensure_collection(...)` | `"created"` |
| Yes | `False` | `manager.ensure_collection(...)` *(verifies & adds missing indexes/properties)* | `"verified"` |
| Yes | `True` | `manager.wipe_collection(...)` *(deletes & recreates empty collection)* | `"recreated"` |

---

## 6. Interactive Mode (`--interactive` / `-i`)

Running with `--interactive` walks through five prompts with sensible defaults from CLI arguments or `.env`:

```text
Select Vector Database:
  1) qdrant
  2) weaviate
  3) both
Vector database [qdrant/weaviate/both] (default: both): 1
Collection name (default: dyxi_stag): dyxi-stag
Vector dimension (default: 1024): 1024
Distance metric (default: Cosine): Cosine
Recreate (wipe) collection if it already exists? [y/N]: n
```

- Shortcuts accepted for the provider prompt: `1` or `q` (`qdrant`), `2` or `w` (`weaviate`), `3` or `b` (`both`), or any value accepted by `normalize_provider()`.
- When `both` is selected interactively, leaving the collection name or distance metric blank uses each database's own `.env` defaults (`QDRANT_COLLECTION`/`WEAVIATE_COLLECTION` and `QDRANT_DISTANCE_METRIC`/`WEAVIATE_DISTANCE_METRIC`).

---

## 7. Output Formats & Exit Codes

### Standard Console Banner

```text
======================================================================
 Enterprise Agentic RAG: QDRANT Collection Initialization
======================================================================
 Vector DB:       QDRANT
 Target:          cluster (https://your-cluster.qdrant.io)
 Collection:      dyxi-stag
 Action:          CREATED
 Dimension:       1024
 Distance Metric: Cosine
 Payload Indexes: 44
 Points:          0
----------------------------------------------------------------------
[SUCCESS] QDRANT collection 'dyxi-stag' is ready (exists=True).
======================================================================
```

When `provider` is `both`, `_print_summary()` prints the Qdrant banner followed by the Weaviate banner.

### JSON Output (`--json`)

When `--json` is enabled, intermediate `stdout` output (such as Logfire span lines or interactive prompts) is redirected to `stderr` so `stdout` contains only valid JSON.

**Qdrant success response:**

```json
{
  "status": "success",
  "vector_db": "qdrant",
  "target": "local (./qdrant_storage)",
  "collection": "dyxi-stag",
  "action": "created",
  "existed_before": false,
  "exists": true,
  "dimension": 1024,
  "distance": "Cosine",
  "points_count": 0,
  "indexes_count": 44,
  "indexes": ["content_type", "summary", "table_summary", "..."]
}
```

**Weaviate success response:**

```json
{
  "status": "success",
  "vector_db": "weaviate",
  "target": "endpoint (localhost:8080)",
  "collection": "Dyxi_stag",
  "requested_collection": "dyxi-stag",
  "action": "created",
  "existed_before": false,
  "exists": true,
  "dimension": 1024,
  "distance": "cosine",
  "objects_count": 0,
  "properties_count": 46,
  "properties": ["page_content", "content_type", "summary", "..."]
}
```

**Dual (`both`) success response:**

```json
{
  "status": "success",
  "vector_db": "both",
  "qdrant": { "...": "Qdrant result object" },
  "weaviate": { "...": "Weaviate result object" }
}
```

**Error response (`--json`):**

```json
{
  "status": "error",
  "error": "Unsupported vector database provider 'pinecone'. Choose one of: qdrant, weaviate, both."
}
```

### Exit Codes

- `0`: Collection(s) created, verified, or recreated successfully.
- `1`: Configuration, validation, or connection error occurred.

---

## 8. Programmatic Python API

All core functions in `scripts/init_vector_collection.py` can be imported directly in Python scripts or tests:

```python
from scripts.init_vector_collection import (
    create_vector_collection,
    init_qdrant_collection,
    init_weaviate_collection,
    normalize_provider,
    resolve_qdrant_distance,
)

# 1. Dispatch automatically by provider ('qdrant', 'weaviate', or 'both')
result = create_vector_collection(
    provider="qdrant",
    collection_name="dyxi-stag",
    dimension=1024,
    distance="Cosine",
    recreate=False,
)

# 2. Target Weaviate explicitly
wv_result = init_weaviate_collection(
    collection_name="DyxiStag",
    dimension=1024,
    distance="cosine",
    http_host="localhost",
    http_port=8080,
)

# 3. Initialize both backends (optionally passing pre-initialized clients for tests)
dual_result = create_vector_collection(
    provider="both",
    collection_name="dyxi-stag",
    dimension=1024,
)
```

### Function Reference

- `normalize_provider(raw_provider: Optional[str]) -> str` — Resolves and validates `"qdrant"`, `"weaviate"`, or `"both"`.
- `resolve_qdrant_distance(raw_distance: Optional[str]) -> qdrant_models.Distance` — Converts a string metric/alias into `qdrant_models.Distance`.
- `init_qdrant_collection(...) -> Dict[str, Any]` — Ensures or recreates a Qdrant collection + payload indexes and closes any internally opened `QdrantClient`.
- `init_weaviate_collection(...) -> Dict[str, Any]` — Normalizes the name, ensures or recreates a Weaviate collection + 3-layer properties, and closes any internally opened `WeaviateClient`.
- `create_vector_collection(...) -> Dict[str, Any]` — Top-level dispatcher supporting `"qdrant"`, `"weaviate"`, and `"both"`, including `client`, `qdrant_client`, and `weaviate_client` injection parameters.
- `main(argv: Optional[Sequence[str]] = None) -> int` — Programmatic CLI entry point returning exit code `0` or `1`.

---

## 9. Testing & Verification

Unit and regression tests for `scripts/init_vector_collection.py` (including Qdrant/Weaviate/`both` lifecycles, CLI `--json` and `--interactive` flows, and automatic collection creation during ingestion) live in [test_init_vector_collection.py](file:///C:/llm/RAG/tests/test_init_vector_collection.py).

Run the test suite from the project root:

```powershell
python -m pytest tests\test_init_vector_collection.py -v
```

&nbsp;