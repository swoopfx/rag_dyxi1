"""Tests for the rewritten processor.py CLI entrypoint, active DB selection, ingestion, and wipe modes."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.ingestion import processor
from app.ingestion.vector_stores import (
    DualVectorStoreManager,
    QdrantVectorStoreManager,
    WeaviateVectorStoreManager,
    get_active_vector_db_provider,
)
from tests.test_vector_db_providers import _InMemoryWeaviateClient


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[0.25, 0.25, 0.25, 0.25] for _ in texts]

    def embed_query(self, text):
        return [0.25, 0.25, 0.25, 0.25]


def test_provider_aliases_accept_weviate_and_env_switching(monkeypatch):
    """Verify .env / settings provider selection supports qdrant, weaviate, weviate alias, and both."""
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "weviate")
    assert get_active_vector_db_provider() == "weaviate"

    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "weaviate")
    assert get_active_vector_db_provider() == "weaviate"

    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "qdrant")
    assert get_active_vector_db_provider() == "qdrant"

    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "both")
    assert get_active_vector_db_provider() == "both"

    assert get_active_vector_db_provider("weviate") == "weaviate"
    assert get_active_vector_db_provider("qdrant+weaviate") == "both"


def test_cli_main_weaviate_ingest_and_wipe_from_env(tmp_path, monkeypatch, capsys):
    """Verify CLI uses Weaviate when VECTOR_DB_PROVIDER=weaviate in .env for both ingest and wipe."""
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "weaviate")

    md_file = tmp_path / "Autism_Play_Guide.md"
    md_file.write_text(
        "# Sensory Play\n\nNAEYC process art supports autistic learners aged 2-6.",
        encoding="utf-8",
    )
    db_url = f"sqlite:///{tmp_path / 'cli_weaviate.db'}"
    wv_client = _InMemoryWeaviateClient()
    wv_mgr = WeaviateVectorStoreManager(
        collection_name="CliWeaviateTest",
        client=wv_client,
        embedding=_FakeEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )

    with patch(
        "app.ingestion.processor.create_vector_store_manager",
        return_value=wv_mgr,
    ) as factory_mock:
        processor.main([
            "--file", str(md_file),
            "--db-url", db_url,
            "--no-tagging",
        ])

        assert factory_mock.call_args_list[0].kwargs["validate_embeddings"] is True
        out = capsys.readouterr().out
        assert "FILE INGESTION SUMMARY" in out
        summary = json.loads(out.split("--- FILE INGESTION SUMMARY ---", 1)[1])
        assert summary["vector_db"] == "weaviate"
        assert summary["vectors_count"] >= 1
        assert wv_mgr.get_points_count() >= 1

        # Standalone --wipe-only should wipe Weaviate + SQL without requiring embeddings validation
        factory_mock.reset_mock()
        processor.main([
            "--wipe-only",
            "--db-url", db_url,
        ])
        assert factory_mock.call_args_list[0].kwargs["validate_embeddings"] is False
        wipe_out = capsys.readouterr().out
        assert "STORAGE WIPE SUMMARY" in wipe_out
        wipe_summary = json.loads(wipe_out.split("--- STORAGE WIPE SUMMARY ---", 1)[1])
        assert wipe_summary["vector_db_provider"] == "weaviate"
        assert wipe_summary["weaviate_objects_remaining"] == 0
        assert wipe_summary["mysql_deleted"]["chunks_deleted"] >= 1


def test_cli_main_dual_both_ingest_and_wipe_preserves_each_collection(tmp_path, monkeypatch, capsys):
    """Verify CLI with VECTOR_DB_PROVIDER=both ingests & wipes BOTH Qdrant and Weaviate cleanly."""
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "both")

    data_dir = tmp_path / "DATA"
    sub = data_dir / "true_data"
    sub.mkdir(parents=True)
    (sub / "ADHD_Tips.md").write_text(
        "# Executive Function\n\nVisual schedules reduce working memory load for ADHD learners.",
        encoding="utf-8",
    )
    db_url = f"sqlite:///{tmp_path / 'cli_both.db'}"

    qd_client = QdrantClient(":memory:")
    wv_client = _InMemoryWeaviateClient()
    dual_mgr = DualVectorStoreManager(
        qdrant_collection_name="qdrant_active_col",
        weaviate_collection_name="WeaviateActiveCol",
        qdrant_client=qd_client,
        weaviate_client=wv_client,
        embedding=_FakeEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )

    with patch(
        "app.ingestion.processor.create_vector_store_manager",
        return_value=dual_mgr,
    ):
        processor.main([
            "--data-dir", str(data_dir),
            "--sub-dir", "true_data",
            "--db-url", db_url,
            "--no-tagging",
        ])
        out = capsys.readouterr().out
        dir_summary = json.loads(out.split("--- DIRECTORY INGESTION SUMMARY ---", 1)[1])
        assert dir_summary["vector_db"] == "both"
        assert dir_summary["successful_files"] == 1
        counts = dual_mgr.get_points_counts()
        assert counts["qdrant"] >= 1
        assert counts["weaviate"] >= 1

        # --wipe with no target acts as wipe-only and wipes BOTH backends using their own collections
        processor.main([
            "--wipe",
            "--db-url", db_url,
        ])
        wipe_out = capsys.readouterr().out
        wipe_summary = json.loads(wipe_out.split("--- STORAGE WIPE SUMMARY ---", 1)[1])
        assert wipe_summary["vector_db_provider"] == "both"
        assert wipe_summary["qdrant_collection_wiped"] == "qdrant_active_col"
        assert wipe_summary["weaviate_collection_wiped"] == "WeaviateActiveCol"
        assert wipe_summary["qdrant_points_remaining"] == 0
        assert wipe_summary["weaviate_objects_remaining"] == 0


def test_cli_sql_only_and_vector_only_wipe_lazy_init(tmp_path, capsys):
    """Verify --wipe-mysql-only skips vector DB init, and --wipe-vector-only skips SQL init."""
    db_url = f"sqlite:///{tmp_path / 'sql_only.db'}"

    with patch("app.ingestion.processor.create_vector_store_manager") as vec_mock:
        processor.main(["--wipe-mysql-only", "--db-url", db_url])
        vec_mock.assert_not_called()
        out = capsys.readouterr().out
        assert "SQL WIPE SUMMARY" in out

    qd_mgr = QdrantVectorStoreManager(
        collection_name="vec_only_col",
        client=QdrantClient(":memory:"),
        embedding=_FakeEmbeddings(),
        dimension=4,
    )
    with patch("app.ingestion.processor.MySQLMetadataManager") as sql_mock, patch(
        "app.ingestion.processor.create_vector_store_manager",
        return_value=qd_mgr,
    ) as vec_mock:
        processor.main(["--wipe-vector-only", "--vector-db", "qdrant"])
        sql_mock.assert_not_called()
        assert vec_mock.call_args.kwargs["validate_embeddings"] is False
        out = capsys.readouterr().out
        assert "QDRANT VECTOR WIPE SUMMARY" in out
