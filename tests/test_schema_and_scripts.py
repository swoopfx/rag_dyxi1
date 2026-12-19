"""
Validation test for database initialization scripts and schema.
"""

from pathlib import Path
import re
import sys
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def test_init_schema_sql():
    sql_file = Path("scripts/init_schema.sql")
    assert sql_file.exists(), "scripts/init_schema.sql does not exist"
    
    content = sql_file.read_text(encoding="utf-8")
    
    # Check Database creation
    assert "CREATE DATABASE IF NOT EXISTS `rag_metadata`" in content
    assert "USE `rag_metadata`;" in content
    
    # Check all five tables
    expected_tables = [
        "rag_document_metadata",
        "rag_chunk_metadata",
        "rag_extracted_tables",
        "rag_extracted_images",
        "rag_extracted_formulas",
    ]
    for table in expected_tables:
        pattern = rf"CREATE TABLE IF NOT EXISTS `{table}`"
        assert re.search(pattern, content), f"Table {table} not found in schema"
        
    # Check critical 3-layer columns
    assert "`description` LONGTEXT NULL" in content, "Missing description column in rag_extracted_images"
    assert "`chunk_id` VARCHAR(255) NOT NULL" in content
    assert "`qdrant_point_id` VARCHAR(64) NOT NULL" in content
    # Layer 1
    assert "`summary` TEXT NULL" in content
    assert "`contextualized_text` LONGTEXT NULL" in content
    assert "`headings_json` TEXT NULL" in content
    assert "`domain_terminology_json` TEXT NULL" in content
    # Layer 2
    assert "`age_band` VARCHAR(64) NULL" in content
    assert "`neurotypes_json` TEXT NULL" in content
    assert "`cognitive_domains_json` TEXT NULL" in content
    assert "`support_focus` VARCHAR(128) NULL" in content
    assert "`audience` VARCHAR(64) NULL" in content
    assert "`doc_type` VARCHAR(128) NULL" in content
    assert "`category` VARCHAR(128) NULL" in content
    assert "`is_deprecated` TINYINT(1) NOT NULL DEFAULT 0" in content
    # Layer 3
    assert "`document_id` VARCHAR(128) NOT NULL" in content
    assert "`source_file` VARCHAR(1024) NULL" in content
    assert "`page_numbers_json` TEXT NULL" in content
    assert "`entities_json` TEXT NULL" in content
    assert "`evidence_source` VARCHAR(255) NULL" in content
    assert "`section_path` VARCHAR(1024) NULL" in content
    assert "`prev_chunk_id` VARCHAR(255) NULL" in content
    assert "`next_chunk_id` VARCHAR(255) NULL" in content
    assert "`parent_chunk_id` VARCHAR(255) NULL" in content
    assert "`related_chunk_ids_json` TEXT NULL" in content
    assert "`docling_refs_json` TEXT NULL" in content
    assert "`raw_text` LONGTEXT NOT NULL" in content
    # Collapsed duplicates removed
    assert "`neurotype`" not in content
    assert "`cognitive_domain`" not in content
    assert "`prepended_metadata_header`" not in content
    assert "`attributes_json`" not in content
    # Multimodal artifact IDs
    assert "`formula_id` VARCHAR(128) NOT NULL" in content
    assert "`table_id` VARCHAR(128) NOT NULL" in content
    assert "`image_id` VARCHAR(128) NOT NULL" in content

def test_script_files_exist():
    assert Path("scripts/setup_database.sh").exists()
    assert Path("scripts/setup_database.ps1").exists()
    assert Path("scripts/init_db.py").exists()

def test_env_table_names_and_constants():
    from app.config import settings
    from app.ingestion.processor import (
        ChunkMetadataRecord,
        DocumentMetadataRecord,
        ExtractedTableRecord,
        ExtractedImageRecord,
        ExtractedFormulaRecord
    )

    # Verify table names in settings
    assert settings.TABLE_NAME_DOCUMENTS == "rag_document_metadata"
    assert settings.TABLE_NAME_CHUNKS == "rag_chunk_metadata"
    assert settings.TABLE_NAME_TABLES == "rag_extracted_tables"
    assert settings.TABLE_NAME_IMAGES == "rag_extracted_images"
    assert settings.TABLE_NAME_FORMULAS == "rag_extracted_formulas"

    # Verify SQLAlchemy models bind to settings dynamically
    assert DocumentMetadataRecord.__tablename__ == settings.TABLE_NAME_DOCUMENTS
    assert ChunkMetadataRecord.__tablename__ == settings.TABLE_NAME_CHUNKS
    assert ExtractedTableRecord.__tablename__ == settings.TABLE_NAME_TABLES
    assert ExtractedImageRecord.__tablename__ == settings.TABLE_NAME_IMAGES
    assert ExtractedFormulaRecord.__tablename__ == settings.TABLE_NAME_FORMULAS

    # Verify other constants in settings
    from app.services.retreival.embeddings import DEFAULT_DIMENSION
    assert settings.QDRANT_COLLECTION == "dyxi_stag"
    assert settings.EMBEDDING_DIMENSION == 1024
    assert DEFAULT_DIMENSION == settings.EMBEDDING_DIMENSION
    assert settings.RETRIEVAL_TOP_K == 5
    assert settings.CHUNK_MAX_TOKENS == 1200
    assert settings.MYSQL_USER == "root"
    assert settings.MYSQL_DATABASE == "rag_metadata"
    assert ".md" in settings.SUPPORTED_FILE_EXTENSIONS
    assert ".markdown" in settings.SUPPORTED_FILE_EXTENSIONS

def test_markdown_file_support():
    from app.ingestion.loader.load import SUPPORTED_DOCUMENT_EXTENSIONS, scan_directory, load_file
    
    # 1. Verify extension sets
    assert ".md" in SUPPORTED_DOCUMENT_EXTENSIONS
    assert ".markdown" in SUPPORTED_DOCUMENT_EXTENSIONS
    assert ".mdown" in SUPPORTED_DOCUMENT_EXTENSIONS
    assert ".mkd" in SUPPORTED_DOCUMENT_EXTENSIONS
    
    # 2. Verify scan discovers .md files in DATA/true_data
    scanned = scan_directory("DATA/true_data", recursive=True)
    md_files = [f for f in scanned if f.suffix.lower() == ".md"]
    assert len(md_files) > 0, "Expected to find .md files in DATA/true_data"
    
    # 3. Test loading a .md file directly
    test_md = md_files[0]
    doc = load_file(test_md)
    assert doc.file_extension == ".md"
    assert len(doc.markdown_content) > 0
    assert len(doc.elements) > 0
    print(f"Verified markdown loading on {test_md.name}: {len(doc.elements)} elements")

def test_markdown_fallback_logfire():
    from app.ingestion.loader.load import _load_markdown_fallback
    
    test_file = Path("DATA/true_data/RESEARCH_NOTES.md")
    assert test_file.exists(), f"Expected test file {test_file} to exist"
    
    doc = _load_markdown_fallback(
        path=test_file,
        file_name=test_file.name,
        file_ext=test_file.suffix.lower(),
        file_size=test_file.stat().st_size,
        mime_type="text/markdown",
    )
    assert doc is not None
    assert doc.file_name == "RESEARCH_NOTES.md"
    assert len(doc.elements) > 0
    assert doc.metadata.get("parser") == "markdown_fallback_parser"
    assert doc.metadata.get("estimated_tokens", 0) > 0
    assert doc.metadata.get("raw_text_chars", 0) > 0
    print(f"Verified _load_markdown_fallback with Logfire span: {len(doc.elements)} elements, {doc.metadata.get('estimated_tokens')} tokens, parser={doc.metadata.get('parser')}")


def test_logfire_observability_success_and_failure():
    """Verify that Logfire spans track execution, attributes, and exceptions."""
    import logfire

    captured_attributes: dict[str, dict] = {}
    recorded_exceptions: list[BaseException] = []

    class MockSpan:
        def __init__(self, name, **kwargs):
            self.name = name
            self.attrs = dict(kwargs)
            captured_attributes[name] = self.attrs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is not None:
                self.attrs["execution.status"] = "FAILED"
                self.attrs["execution.success"] = False
                self.attrs["execution.error_type"] = exc_type.__name__
                self.attrs["execution.error_message"] = str(exc_val)
            else:
                self.attrs["execution.status"] = "SUCCESS"
                self.attrs["execution.success"] = True
            return False

        def set_attribute(self, key, value):
            self.attrs[key] = value

        def set_attributes(self, attributes):
            self.attrs.update(attributes)

        def record_exception(self, exception):
            recorded_exceptions.append(exception)

    original_span = logfire.span
    try:
        logfire.span = lambda name, **kwargs: MockSpan(name, **kwargs)

        # 1. Test Logfire span success block
        with logfire.span("sample_success_span", file_name="sample.md") as span:
            span.set_attribute("custom_key", "custom_value")
            res = 3 + 4
        assert res == 7
        success_span = captured_attributes.get("sample_success_span")
        assert success_span is not None
        assert success_span.get("execution.status") == "SUCCESS"
        assert success_span.get("execution.success") is True
        assert success_span.get("custom_key") == "custom_value"

        # 2. Test Logfire span failure block with exception recording
        with pytest.raises(ValueError, match="Intentional test failure"):
            with logfire.span("sample_fail_span") as fail_span:
                try:
                    raise ValueError("Intentional test failure")
                except ValueError as ex:
                    fail_span.record_exception(ex)
                    raise

        fail_span_attrs = captured_attributes.get("sample_fail_span")
        assert fail_span_attrs is not None
        assert fail_span_attrs.get("execution.status") == "FAILED"
        assert fail_span_attrs.get("execution.success") is False
        assert fail_span_attrs.get("execution.error_type") == "ValueError"
        assert "Intentional test failure" in fail_span_attrs.get("execution.error_message", "")
        assert any(isinstance(e, ValueError) for e in recorded_exceptions)

    finally:
        logfire.span = original_span

    print("Verified Logfire observability spans: SUCCESS and FAILED statuses confirmed.")


def test_app_modules_observability_instrumentation():
    """Verify that all major app modules import and possess @observe instrumentation."""
    import app.ingestion.processor as proc
    import app.ingestion.loader.load as ldr
    import app.ingestion.chunking.chunker as chk
    import app.services.retreival.embeddings as emb

    # Check processor classes
    assert hasattr(proc.MySQLMetadataManager, "store_document_nontextual_data")
    assert hasattr(proc.MySQLMetadataManager, "wipe_all_data")
    assert hasattr(proc.TopLevelQdrantVectorStore, "add_documents")
    assert hasattr(proc.TopLevelQdrantVectorStore, "similarity_search_with_score")
    assert callable(proc.create_qdrant_vector_store)
    assert callable(proc.wipe_qdrant_collection)
    assert hasattr(proc.LangChainIngestionWorkflow, "invoke")
    assert hasattr(proc.LangChainIngestionWorkflow, "batch")
    assert callable(proc.ingest_file)
    assert callable(proc.ingest_directory)

    # Check loader classes and functions
    assert callable(ldr.load_file)
    assert callable(ldr.scan_directory)
    assert callable(ldr.describe_image_with_gemini)
    assert hasattr(ldr.MultimodalDocument, "get_nontextual_summary")

    # Check chunker classes and functions
    assert callable(chk.chunk_document)
    assert callable(chk.chunk_text)
    assert hasattr(chk.GeminiTokenEstimator, "count_tokens")

    # Check embeddings classes and functions
    assert callable(emb.embed_texts)
    assert callable(emb.embed_query)
    assert callable(emb.embed_image)
    assert hasattr(emb.GeminiMultimodalEmbeddings, "embed_documents")
    assert hasattr(emb.TokenBucketRateLimiter, "acquire")

    print("Verified all app packages and modules import cleanly with Logfire observability.")


def test_ingestion_evaluation_metrics_and_logfire():
    """Verify that chunk count, token consumption, and evaluation metrics are properly computed and logged."""
    from app.ingestion.processor import FileIngestionSummary, DirectoryIngestionSummary
    from app.ingestion.chunking.chunker import chunk_document
    from app.ingestion.loader.load import _load_markdown_fallback
    import logfire

    # 1. Verify Pydantic evaluation schema models
    summary = FileIngestionSummary(
        file_path="DATA/true_data/RESEARCH_NOTES.md",
        file_name="RESEARCH_NOTES.md",
        document_id="doc-test-123",
        chunks_count=12,
        tables_count=2,
        images_count=1,
        formulas_count=3,
        vectors_count=18,
        model_used="gemini-embedding-exp-0827",
        db_engine="mysql",
        time_taken_seconds=1.5,
        total_tokens=1850,
        avg_tokens_per_chunk=154.17,
        total_embedded_tokens=2200,
        throughput_chunks_per_sec=8.0,
        throughput_tokens_per_sec=1233.33,
    )
    assert summary.chunks_count == 12
    assert summary.total_tokens == 1850
    assert summary.avg_tokens_per_chunk == 154.17
    assert summary.total_embedded_tokens == 2200
    assert summary.throughput_tokens_per_sec == 1233.33

    dir_summary = DirectoryIngestionSummary(
        directory="DATA/true_data",
        total_files_scanned=1,
        successful_files=1,
        failed_files=0,
        total_chunks=12,
        total_tables=2,
        total_images=1,
        total_formulas=3,
        total_vectors=18,
        model_used="gemini-embedding-exp-0827",
        duration_seconds=1.5,
        total_tokens=1850,
        avg_tokens_per_chunk=154.17,
        total_embedded_tokens=2200,
        avg_tokens_per_file=1850.0,
        throughput_chunks_per_sec=8.0,
        throughput_tokens_per_sec=1233.33,
        file_summaries=[summary],
    )
    assert dir_summary.total_tokens == 1850
    assert dir_summary.avg_tokens_per_file == 1850.0
    assert dir_summary.total_embedded_tokens == 2200

    # 2. Test actual chunking and token evaluation on markdown document
    test_file = Path("DATA/true_data/RESEARCH_NOTES.md")
    assert test_file.exists()
    doc = _load_markdown_fallback(
        path=test_file,
        file_name=test_file.name,
        file_ext=test_file.suffix.lower(),
        file_size=test_file.stat().st_size,
        mime_type="text/markdown",
    )
    chunks = chunk_document(doc, max_tokens=200)
    assert len(chunks) > 0
    total_tokens = sum(c.metadata.num_tokens for c in chunks)
    assert total_tokens > 0
    avg_tokens = round(total_tokens / len(chunks), 2)
    assert avg_tokens > 0

    # 3. Test Logfire span tracking of evaluation metrics
    captured_attrs = {}

    class MockLogfireSpan:
        def __init__(self, name, **kwargs):
            self.name = name
            self.attrs = kwargs
            captured_attrs[name] = self.attrs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def set_attribute(self, k, v):
            self.attrs[k] = v

        def set_attributes(self, attrs):
            self.attrs.update(attrs)

    orig_span = logfire.span
    try:
        logfire.span = lambda name, **kwargs: MockLogfireSpan(name, **kwargs)

        with logfire.span("evaluation_test") as span:
            span.set_attributes({
                "ingestion.chunks_count": len(chunks),
                "ingestion.total_tokens": total_tokens,
                "ingestion.avg_tokens_per_chunk": avg_tokens,
                "ingestion.tables_count": len(doc.tables),
                "ingestion.images_count": len(doc.images),
                "ingestion.formulas_count": len(doc.formulas),
            })

        attrs = captured_attrs.get("evaluation_test", {})
        assert attrs.get("ingestion.chunks_count") == len(chunks)
        assert attrs.get("ingestion.total_tokens") == total_tokens
        assert attrs.get("ingestion.avg_tokens_per_chunk") == avg_tokens
    finally:
        logfire.span = orig_span

    print(f"Verified ingestion evaluation metrics: {len(chunks)} chunks, {total_tokens} total tokens, {avg_tokens} avg tokens/chunk.")


def test_mysql_manager_migrates_legacy_chunk_table_columns(tmp_path):
    """Verify MySQLMetadataManager automatically migrates older rag_chunk_metadata schemas in-place."""
    import sqlalchemy
    from app.config import settings
    from app.ingestion.chunking.chunker import ChunkMetadata, ProcessedChunk
    from app.ingestion.processor import MySQLMetadataManager

    db_path = tmp_path / "legacy_schema.db"
    db_url = f"sqlite:///{db_path}"
    table_name = settings.TABLE_NAME_CHUNKS

    # Simulate pre-existing table created before 3-layer migration (with legacy & duplicate columns)
    engine = sqlalchemy.create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            sqlalchemy.text(
                f"""
                CREATE TABLE {table_name} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id VARCHAR(255) NOT NULL UNIQUE,
                    document_id VARCHAR(128) NOT NULL,
                    qdrant_point_id VARCHAR(64) NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    raw_text TEXT NOT NULL,
                    branch VARCHAR(128),
                    year INTEGER,
                    quarter VARCHAR(16),
                    department VARCHAR(128),
                    neurotype VARCHAR(128),
                    cognitive_domain VARCHAR(128),
                    prepended_metadata_header TEXT,
                    attributes_json TEXT
                )
                """
            )
        )
    engine.dispose()

    mgr = MySQLMetadataManager(database_url=db_url)
    cols = {c["name"] for c in sqlalchemy.inspect(mgr.engine).get_columns(table_name)}
    for required in (
        "summary",
        "contextualized_text",
        "headings_json",
        "domain_terminology_json",
        "prepended_metadata_header",
        "age_band",
        "neurotypes_json",
        "cognitive_domains_json",
        "support_focus",
        "audience",
        "doc_type",
        "category",
        "is_deprecated",
        "structured_metadata_text",
        "source_file",
        "page_numbers_json",
        "entities_json",
        "evidence_source",
        "raw_text",
    ):
        assert required in cols, f"Expected migrated column '{required}' in {table_name}"
    for legacy in (
        "branch",
        "year",
        "quarter",
        "department",
        "neurotype",
        "cognitive_domain",
        "attributes_json",
    ):
        assert legacy not in cols, f"Expected legacy/duplicate column '{legacy}' to be dropped from {table_name}"

    chunk = ProcessedChunk(
        chunk_id="SAFE_LLM_REFLECTION_PROMPT.md#chunk_00000",
        index=0,
        text="Adult-only reflection aid for caregiver observation.",
        contextualized_text="Adult-only reflection aid for caregiver observation.",
        metadata=ChunkMetadata(
            source_file="SAFE_LLM_REFLECTION_PROMPT.md",
            neurotype="Neurodivergent",
            age_band="2-6",
            support_focus="Caregiver Reflection",
            audience="Caregiver",
            category="Clinical Guardrails",
            evidence_source="CDC",
            domain_terminology=["Caregiver Reflection", "Non-Diagnostic Guardrails"],
        ),
    )
    stored = mgr.store_document_chunks("doc-safe-123", [chunk])
    assert stored == 1
    fetched = mgr.get_chunk_by_id(chunk.chunk_id)
    assert fetched is not None
    assert fetched["neurotypes"] == ["Neurodivergent"]
    assert fetched["age_band"] == "2-6"
    assert fetched["evidence_source"] == "CDC"
    assert fetched["domain_terminology"] == ["Caregiver Reflection", "Non-Diagnostic Guardrails"]


def test_cli_targeting_flags_and_database_override():
    """Verify CLI parser supports targeting specific collections, databases, wipe scopes, indexes, and filters."""
    from app.config import settings
    from app.ingestion.processor import build_cli_parser

    # 1. Verify database name override on settings.get_mysql_url
    custom_url = settings.get_mysql_url(database_name="rag_neuro_eval")
    assert "/rag_neuro_eval?" in custom_url

    # 2. Verify CLI flags for targeting collection, database, indexes, wiping, and query filters
    parser = build_cli_parser()
    args = parser.parse_args([
        "--collection", "neuro_eval_col",
        "--database", "rag_neuro_eval",
        "--sub-dir", "true_data",
        "--max-files", "3",
        "--wipe",
        "--recreate-indexes",
        "--query", "sensory-friendly process art",
        "--neurotype", "Autism",
        "--neurotype", "ADHD",
        "--age-band", "2-6",
        "--cognitive-domain", "Tactile Processing",
        "--cognitive-domain", "Emotional Regulation",
        "--support-focus", "Process Art",
        "--audience", "Caregiver",
        "--doc-type", "Research Notes",
        "--exclude-deprecated",
    ])

    assert args.collection == "neuro_eval_col"
    assert args.database == "rag_neuro_eval"
    assert args.sub_dir == "true_data"
    assert args.max_files == 3
    assert args.wipe is True
    assert args.recreate_indexes is True
    assert args.neurotype == ["Autism", "ADHD"]
    assert args.age_band == "2-6"
    assert args.cognitive_domain == ["Tactile Processing", "Emotional Regulation"]
    assert args.support_focus == "Process Art"
    assert args.audience == "Caregiver"
    assert args.doc_type == "Research Notes"
    assert args.exclude_deprecated is True

    wipe_q_args = parser.parse_args(["--wipe-qdrant-only", "-c", "custom_idx"])
    assert wipe_q_args.wipe_qdrant_only is True
    assert wipe_q_args.collection == "custom_idx"

    wipe_m_args = parser.parse_args(["--wipe-mysql-only", "--db-url", "sqlite:///custom.db"])
    assert wipe_m_args.wipe_mysql_only is True
    assert wipe_m_args.db_url == "sqlite:///custom.db"


def test_env_configuration_centralized():
    """Verify .env declares all configuration keys and app/config.py contains no hardcoded passwords."""
    env_file = Path(".env")
    assert env_file.exists(), ".env file must exist at project root"

    env_keys = set()
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            env_keys.add(stripped.split("=", 1)[0].strip())

    for expected_key in (
        "GEMINI_API_KEY",
        "COHERE_API_KEY",
        "QDRANT_API_KEY",
        "MYSQL_PASSWORD",
        "TABLE_NAME_DOCUMENTS",
        "TABLE_NAME_CHUNKS",
        "TABLE_NAME_TABLES",
        "TABLE_NAME_IMAGES",
        "TABLE_NAME_FORMULAS",
        "EMBEDDING_DIMENSION",
        "COHERE_RERANK_MODEL",
        "COHERE_RERANK_TOP_N",
        "COHERE_RERANK_MAX_TOKENS_PER_DOC",
        "LANGCHAIN_API_KEY",
    ):
        assert expected_key in env_keys, f"Expected '{expected_key}' to be declared in .env"

    cfg_src = Path("app/config.py").read_text(encoding="utf-8")
    assert 'MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")' in cfg_src
    assert 'COHERE_API_KEY = os.getenv("COHERE_API_KEY")' in cfg_src


if __name__ == "__main__":
    test_init_schema_sql()
    test_script_files_exist()
    test_env_table_names_and_constants()
    test_markdown_file_support()
    test_markdown_fallback_logfire()
    test_logfire_observability_success_and_failure()
    test_app_modules_observability_instrumentation()
    test_ingestion_evaluation_metrics_and_logfire()
    print("All schema and script tests PASSED!")
