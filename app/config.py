import os
from pathlib import Path
from typing import Optional
import urllib.parse
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    load_dotenv(dotenv_path=_ENV_FILE)
else:
    load_dotenv()


class Settings:
    # --- 1. API Keys & LLM Gateways ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    JINA_API_KEY = os.getenv("JINA_API_KEY") or os.getenv("JINA_AI_API_TOKEN")
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
    BACKEND_URL = os.getenv("BACKEND_URL")
    USER_PROFILE_ENDPOINT = os.getenv("USER_PROFILE_ENDPOINT", "/users/{user_id}/profile")
    USER_EVALUATIONS_ENDPOINT = os.getenv("USER_EVALUATIONS_ENDPOINT", "/users/{user_id}/evaluations")
    JUDGE_GROQ = os.getenv("JUDGE_GROQ")

    # --- 2. Vector Database Selector & Settings ---
    VECTOR_DB_PROVIDER = os.getenv("VECTOR_DB_PROVIDER", "both").strip().lower() or "both"
    _INITIAL_VECTOR_DB_PROVIDER = VECTOR_DB_PROVIDER

    def get_vector_db_provider(self) -> str:
        """Resolve the active vector DB provider ('qdrant', 'weaviate', or 'both') from settings or env."""
        if self.VECTOR_DB_PROVIDER != self._INITIAL_VECTOR_DB_PROVIDER:
            raw = self.VECTOR_DB_PROVIDER
        else:
            raw = os.getenv("VECTOR_DB_PROVIDER", self.VECTOR_DB_PROVIDER)
        return (str(raw or "both").strip().lower() or "both")

    # --- 2a. Qdrant Vector DB Settings ---
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_CLUSTER_ENDPOINT = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "dyxi_stag")
    QDRANT_LOCAL_PATH = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_storage")
    QDRANT_TIMEOUT_SECONDS = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "30.0"))
    QDRANT_DISTANCE_METRIC = os.getenv("QDRANT_DISTANCE_METRIC", "Cosine")

    # --- 2b. Weaviate Vector DB Settings ---
    WEAVIATE_URL = os.getenv("WEAVIATE_URL", "")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "")
    WEAVIATE_COLLECTION = os.getenv("WEAVIATE_COLLECTION", "DyxiStag")
    WEAVIATE_HTTP_HOST = os.getenv("WEAVIATE_HTTP_HOST", "localhost")
    WEAVIATE_HTTP_PORT = int(os.getenv("WEAVIATE_HTTP_PORT", "8080"))
    WEAVIATE_HTTP_SECURE = os.getenv("WEAVIATE_HTTP_SECURE", "false").lower() in ("true", "1", "yes")
    WEAVIATE_GRPC_HOST = os.getenv("WEAVIATE_GRPC_HOST", "localhost")
    WEAVIATE_GRPC_PORT = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))
    WEAVIATE_GRPC_SECURE = os.getenv("WEAVIATE_GRPC_SECURE", "false").lower() in ("true", "1", "yes")
    WEAVIATE_TIMEOUT_SECONDS = float(os.getenv("WEAVIATE_TIMEOUT_SECONDS", "30.0"))
    WEAVIATE_DISTANCE_METRIC = os.getenv("WEAVIATE_DISTANCE_METRIC", "cosine")

    # --- 3. MySQL Relational DB Settings ---
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "rag_metadata")
    MYSQL_URL = os.getenv("MYSQL_URL")  # Full override if provided
    SQLITE_FALLBACK_URL = os.getenv("SQLITE_FALLBACK_URL", "sqlite:///rag_nontextual_metadata.db")

    # --- 4. Relational Database Table Names (Constant Configuration) ---
    TABLE_NAME_DOCUMENTS = os.getenv("TABLE_NAME_DOCUMENTS", "rag_document_metadata")
    TABLE_NAME_CHUNKS = os.getenv("TABLE_NAME_CHUNKS", "rag_chunk_metadata")
    TABLE_NAME_TABLES = os.getenv("TABLE_NAME_TABLES", "rag_extracted_tables")
    TABLE_NAME_IMAGES = os.getenv("TABLE_NAME_IMAGES", "rag_extracted_images")
    TABLE_NAME_FORMULAS = os.getenv("TABLE_NAME_FORMULAS", "rag_extracted_formulas")

    # --- 5. Embedding & Model Configuration ---
    PRIMARY_EMBEDDING_MODEL = os.getenv("PRIMARY_EMBEDDING_MODEL", "gemini-embedding-2")
    FALLBACK_EMBEDDING_MODEL = os.getenv("FALLBACK_EMBEDDING_MODEL", "jina-embeddings-v4")
    EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1024"))
    EMBEDDING_RPM_LIMIT = int(os.getenv("EMBEDDING_RPM_LIMIT", "600"))
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    USE_FALLOUT_MODEL = os.getenv("USE_FALLOUT_MODEL", "false").lower() in ("true", "1", "yes")

    # --- 5b. Cohere Reranker Configuration ---
    COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v4.0-pro")
    COHERE_RERANK_TOP_N = int(os.getenv("COHERE_RERANK_TOP_N", "5"))
    COHERE_RERANK_MAX_TOKENS_PER_DOC = int(os.getenv("COHERE_RERANK_MAX_TOKENS_PER_DOC", "4096"))

    # --- 6. Vision & Multimodal Model Configuration ---
    GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-flash-latest")
    FALLBACK_VISION_MODEL = os.getenv("FALLBACK_VISION_MODEL", "gemini-3.1-flash-lite")
    ENABLE_VISION_IMAGE_DESCRIPTION = os.getenv("ENABLE_VISION_IMAGE_DESCRIPTION", "true").lower() in ("true", "1", "yes")
    VISION_MAX_OUTPUT_TOKENS = int(os.getenv("VISION_MAX_OUTPUT_TOKENS", "150"))
    VISION_TEMPERATURE = float(os.getenv("VISION_TEMPERATURE", "0.2"))

    # --- 7. Document Chunking & Ingestion Constants ---
    DATA_DIR = os.getenv("DATA_DIR", "DATA")
    SUPPORTED_FILE_EXTENSIONS = [
        ext.strip().lower()
        for ext in os.getenv(
            "SUPPORTED_FILE_EXTENSIONS",
            ".pdf,.docx,.doc,.pptx,.ppt,.xlsx,.xls,.csv,.html,.htm,.md,.markdown,.mdown,.mkd,.txt,.text,.json,.png,.jpg,.jpeg,.tiff,.tif,.bmp,.webp,.gif",
        ).split(",")
        if ext.strip()
    ]
    CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "1200"))
    CHUNK_MERGE_PEERS = os.getenv("CHUNK_MERGE_PEERS", "true").lower() in ("true", "1", "yes")
    PDF_PAGE_BATCH_SIZE = int(os.getenv("PDF_PAGE_BATCH_SIZE", "30"))
    RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))

    # --- 8. Logfire & Observability ---
    LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")
    LOGFIRE_INGESTION_SERVICE_NAME = os.getenv("LOGFIRE_INGESTION_SERVICE_NAME", "rag-ingestion-service")
    LOGFIRE_EMBEDDINGS_SERVICE_NAME = os.getenv("LOGFIRE_EMBEDDINGS_SERVICE_NAME", "rag-embeddings-service")
    LOGFIRE_TRACING_ENABLED = os.getenv("LOGFIRE_TRACING_ENABLED", "true").lower() in ("true", "1", "yes")

    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true").lower() in ("true", "1", "yes")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "")
    LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")

    # --- 9. Metadata Optimization & Lightweight LLM Tagging ---
    ENABLE_METADATA_PREPENDING = os.getenv("ENABLE_METADATA_PREPENDING", "true").lower() in ("true", "1", "yes")
    ENABLE_LLM_CHUNK_TAGGING = os.getenv("ENABLE_LLM_CHUNK_TAGGING", "true").lower() in ("true", "1", "yes")
    METADATA_EXTRACTION_MODEL = os.getenv("METADATA_EXTRACTION_MODEL", "gemini-3.1-flash-lite")
    METADATA_EXTRACTION_FALLBACK_MODEL = os.getenv("METADATA_EXTRACTION_FALLBACK_MODEL", "gemini-2.5-flash-lite")
    METADATA_EXTRACTION_CONCURRENCY = int(os.getenv("METADATA_EXTRACTION_CONCURRENCY", "8"))

    # --- 10. Google Ingestion (Isolated GCS CLI Document Ingestion & Archival) ---
    GOOGLE_INGESTION_PROJECT_ID = os.getenv("GOOGLE_INGESTION_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT")
    GOOGLE_INGESTION_SOURCE_URI = os.getenv("GOOGLE_INGESTION_SOURCE_URI", "")
    GOOGLE_INGESTION_BUCKET = os.getenv("GOOGLE_INGESTION_BUCKET", "")
    GOOGLE_INGESTION_SOURCE_PREFIX = os.getenv("GOOGLE_INGESTION_SOURCE_PREFIX", "incoming")
    GOOGLE_INGESTION_ARCHIVE_URI = os.getenv("GOOGLE_INGESTION_ARCHIVE_URI", "")
    GOOGLE_INGESTION_ARCHIVE_BUCKET = os.getenv("GOOGLE_INGESTION_ARCHIVE_BUCKET", "")
    GOOGLE_INGESTION_ARCHIVE_PREFIX = os.getenv("GOOGLE_INGESTION_ARCHIVE_PREFIX", "archive")
    GOOGLE_INGESTION_BACKEND = os.getenv("GOOGLE_INGESTION_BACKEND", "auto").strip().lower() or "auto"
    GOOGLE_INGESTION_GCLOUD_BIN = os.getenv("GOOGLE_INGESTION_GCLOUD_BIN", "gcloud")
    GOOGLE_INGESTION_IMPERSONATE_SERVICE_ACCOUNT = os.getenv("GOOGLE_INGESTION_IMPERSONATE_SERVICE_ACCOUNT", "")
    GOOGLE_INGESTION_CREDENTIALS_PATH = (
        os.getenv("GOOGLE_INGESTION_CREDENTIALS_PATH") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    )
    GOOGLE_INGESTION_STAGING_DIR = os.getenv("GOOGLE_INGESTION_STAGING_DIR", "")
    GOOGLE_INGESTION_KEEP_STAGED_FILES = (
        os.getenv("GOOGLE_INGESTION_KEEP_STAGED_FILES", "false").lower() in ("true", "1", "yes")
    )
    GOOGLE_INGESTION_RECURSIVE = (
        os.getenv("GOOGLE_INGESTION_RECURSIVE", "true").lower() in ("true", "1", "yes")
    )
    GOOGLE_INGESTION_VERIFY_VECTORS_BEFORE_ARCHIVE = (
        os.getenv("GOOGLE_INGESTION_VERIFY_VECTORS_BEFORE_ARCHIVE", "true").lower() in ("true", "1", "yes")
    )
    GOOGLE_INGESTION_DRY_RUN = (
        os.getenv("GOOGLE_INGESTION_DRY_RUN", "false").lower() in ("true", "1", "yes")
    )
    GOOGLE_INGESTION_FAIL_FAST = (
        os.getenv("GOOGLE_INGESTION_FAIL_FAST", "false").lower() in ("true", "1", "yes")
    )

    # --- 11. LiteLLM Gateway & Fallback Routing Configuration ---
    LITELLM_PRIMARY_MODEL = os.getenv("LITELLM_PRIMARY_MODEL", "gemini/gemini-3.5-flash-lite").strip()
    LITELLM_FALLBACK_MODEL_1 = os.getenv("LITELLM_FALLBACK_MODEL_1", "gpt-6-luna").strip()
    LITELLM_FALLBACK_MODEL_2 = os.getenv("LITELLM_FALLBACK_MODEL_2", "deepseek/deepseek-v4-flash").strip()
    _RAW_LITELLM_FALLBACK_MODELS = os.getenv("LITELLM_FALLBACK_MODELS", "").strip()
    LITELLM_FALLBACK_MODELS = (
        [m.strip() for m in _RAW_LITELLM_FALLBACK_MODELS.split(",") if m.strip()]
        if _RAW_LITELLM_FALLBACK_MODELS
        else [m for m in (LITELLM_FALLBACK_MODEL_1, LITELLM_FALLBACK_MODEL_2) if m]
    )
    LITELLM_ROUTING_STRATEGY = os.getenv("LITELLM_ROUTING_STRATEGY", "least-busy").strip() or "least-busy"
    LITELLM_TIMEOUT_SECONDS = float(os.getenv("LITELLM_TIMEOUT_SECONDS", "30.0"))
    LITELLM_NUM_RETRIES = int(os.getenv("LITELLM_NUM_RETRIES", "2"))
    LITELLM_ALLOWED_FAILS = int(os.getenv("LITELLM_ALLOWED_FAILS", "1"))
    LITELLM_COOLDOWN_TIME = float(os.getenv("LITELLM_COOLDOWN_TIME", "60.0"))
    LITELLM_TEMPERATURE = float(os.getenv("LITELLM_TEMPERATURE", "0.2"))
    LITELLM_MAX_TOKENS = (
        int(os.getenv("LITELLM_MAX_TOKENS"))
        if os.getenv("LITELLM_MAX_TOKENS")
        else None
    )

    def get_litellm_primary_model(self) -> str:
        """Return the configured primary LiteLLM model name loaded from `.env`."""
        return str(self.LITELLM_PRIMARY_MODEL or "").strip()

    def get_litellm_fallback_models(self) -> list[str]:
        """Return the configured fallback LiteLLM model names loaded from `.env`."""
        if self.LITELLM_FALLBACK_MODELS:
            return [str(m).strip() for m in self.LITELLM_FALLBACK_MODELS if str(m).strip()]
        return [
            str(m).strip()
            for m in (self.LITELLM_FALLBACK_MODEL_1, self.LITELLM_FALLBACK_MODEL_2)
            if m and str(m).strip()
        ]

    def get_litellm_api_key(self, model_name: str) -> Optional[str]:
        """Resolve the `.env` provider API key for a LiteLLM model identifier via `Settings`."""
        lower = str(model_name or "").strip().lower()
        if lower.startswith("gemini/") or "gemini" in lower:
            return self.GEMINI_API_KEY
        if lower.startswith("deepseek/") or "deepseek" in lower:
            return self.DEEPSEEK_API_KEY
        if (
            lower.startswith("openai/")
            or lower.startswith("gpt-")
            or lower.startswith("o1")
            or lower.startswith("o3")
        ):
            return self.OPENAI_API_KEY
        if lower.startswith("anthropic/") or "claude" in lower:
            return self.ANTHROPIC_API_KEY
        if lower.startswith("groq/"):
            return self.GROQ_API_KEY
        return None

    def get_mysql_url(self, database_name: Optional[str] = None) -> str:
        """Construct a standardized SQLAlchemy MySQL connection URL with pymysql."""
        if self.MYSQL_URL and not database_name:
            return self.MYSQL_URL
        user = urllib.parse.quote_plus(self.MYSQL_USER) if self.MYSQL_USER else "root"
        password = (
            f":{urllib.parse.quote_plus(self.MYSQL_PASSWORD)}"
            if self.MYSQL_PASSWORD
            else ""
        )
        host = self.MYSQL_HOST or "localhost"
        port = self.MYSQL_PORT or 3306
        db = database_name or self.MYSQL_DATABASE or "rag_metadata"
        return f"mysql+pymysql://{user}{password}@{host}:{port}/{db}?charset=utf8mb4"

    def _resolve_user_endpoint_url(
        self,
        raw_endpoint: Optional[str],
        *,
        user_id: Optional[str] = None,
        backend_url: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve a user-scoped backend endpoint URL from a template and base URL.

        What: Substitutes `{user_id}` / `{uuid}` placeholders (defaulting to `'me'`)
            and joins relative paths against `BACKEND_URL` or `backend_url`.
        Who: Shared helper called by `get_user_profile_url` and `get_user_evaluations_url`.
        """
        clean_uid = (user_id or "").strip() or "me"
        endpoint_str = (raw_endpoint or "").strip()
        if not endpoint_str:
            return None

        formatted_endpoint = endpoint_str.replace("{user_id}", clean_uid).replace("{uuid}", clean_uid)
        if formatted_endpoint.startswith(("http://", "https://")):
            return formatted_endpoint

        base = backend_url if backend_url is not None else self.BACKEND_URL
        if not base or not str(base).strip():
            return None
        return f"{str(base).strip().rstrip('/')}/{formatted_endpoint.lstrip('/')}"

    def get_user_profile_url(
        self,
        user_id: Optional[str] = None,
        *,
        backend_url: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve the full user profile endpoint URL from settings or explicit overrides.

        What: Formats `{user_id}` into `USER_PROFILE_ENDPOINT` (defaulting empty
            `user_id` to `'me'`) and joins relative paths with `BACKEND_URL`.
        Who: Called by `EntryPoint._resolve_profile_url` (and ultimately the
            `retrieve_user_profile` LangGraph node) when fetching user profiles.
        """
        target_endpoint = endpoint if endpoint is not None else self.USER_PROFILE_ENDPOINT
        return self._resolve_user_endpoint_url(
            target_endpoint,
            user_id=user_id,
            backend_url=backend_url,
        )

    def get_user_evaluations_url(
        self,
        user_id: Optional[str] = None,
        *,
        backend_url: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve the full user evaluations endpoint URL from settings or explicit overrides.

        What: Formats `{user_id}` / `{uuid}` into `USER_EVALUATIONS_ENDPOINT` and
            joins relative paths with `BACKEND_URL`.
        Who: Called by `EntryPoint._resolve_evaluation_url` and
            `EntryPoint.retrieve_evaluation` when retrieving non-deprecated evaluations.
        """
        target_endpoint = endpoint if endpoint is not None else self.USER_EVALUATIONS_ENDPOINT
        return self._resolve_user_endpoint_url(
            target_endpoint,
            user_id=user_id,
            backend_url=backend_url,
        )


settings = Settings()
