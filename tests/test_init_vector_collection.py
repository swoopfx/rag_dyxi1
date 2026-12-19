"""Tests for scripts/init_vector_collection.py and automatic collection creation during ingestion."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import pytest
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.ingestion.processor import MySQLMetadataManager, ingest_directory
from app.ingestion.vector_stores import (
    DualVectorStoreManager,
    QdrantVectorStoreManager,
    WeaviateVectorStoreManager,
    create_vector_store_manager,
)
from app.ingestion.vector_stores.qdrant_store import _collection_exists as _qdrant_collection_exists
from app.ingestion.vector_stores.weaviate_store import (
    DEFAULT_WEAVIATE_PROPERTY_NAMES,
    _weaviate_collection_exists,
)
from scripts import init_vector_collection as ivc
from tests.test_vector_db_providers import _InMemoryWeaviateClient


class _DummyEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[0.25, 0.25, 0.25, 0.25] for _ in texts]

    def embed_query(self, text):
        return [0.25, 0.25, 0.25, 0.25]


def test_normalize_provider_and_distance_resolution(monkeypatch):
    """Verify provider normalization (including 'weviate' alias and 'both') and Qdrant distance parsing."""
    monkeypatch.setattr(settings, "VECTOR_DB_PROVIDER", "qdrant")
    assert ivc.normalize_provider(None) == "qdrant"
    assert ivc.normalize_provider("QDRANT") == "qdrant"
    assert ivc.normalize_provider("weaviate") == "weaviate"
    assert ivc.normalize_provider("weviate") == "weaviate"
    assert ivc.normalize_provider("both") == "both"
    assert ivc.normalize_provider("qdrant+weaviate") == "both"

    with pytest.raises(ValueError, match="Unsupported vector database provider"):
        ivc.normalize_provider("pinecone")

    assert ivc.resolve_qdrant_distance("Cosine").value == "Cosine"
    assert ivc.resolve_qdrant_distance("dot_product").value == "Dot"
    assert ivc.resolve_qdrant_distance("l2").value == "Euclid"
    assert ivc.resolve_qdrant_distance("manhattan").value == "Manhattan"

    with pytest.raises(ValueError, match="Unsupported Qdrant distance metric"):
        ivc.resolve_qdrant_distance("invalid_metric")


def test_create_vector_collection_qdrant_lifecycle():
    """Verify Qdrant collection creation, idempotent verification, and recreate wipe."""
    qd_client = QdrantClient(":memory:")

    created = ivc.create_vector_collection(
        provider="qdrant",
        collection_name="dyxi-stag",
        dimension=4,
        distance="Cosine",
        client=qd_client,
    )
    assert created["status"] == "success"
    assert created["vector_db"] == "qdrant"
    assert created["collection"] == "dyxi-stag"
    assert created["action"] == "created"
    assert created["existed_before"] is False
    assert created["exists"] is True
    assert created["dimension"] == 4
    assert _qdrant_collection_exists(qd_client, "dyxi-stag")

    mgr = QdrantVectorStoreManager(
        collection_name="dyxi-stag",
        client=qd_client,
        embedding=_DummyEmbeddings(),
        dimension=4,
    )
    mgr.add_documents(
        [Document(page_content="Test reflection chunk", metadata={"chunk_id": "c1"})],
        ids=["00000000-0000-5000-8000-000000000001"],
    )
    assert mgr.get_points_count() == 1

    verified = ivc.create_vector_collection(
        provider="qdrant",
        collection_name="dyxi-stag",
        dimension=4,
        client=qd_client,
    )
    assert verified["action"] == "verified"
    assert verified["existed_before"] is True
    assert verified["points_count"] == 1

    recreated = ivc.create_vector_collection(
        provider="qdrant",
        collection_name="dyxi-stag",
        dimension=4,
        recreate=True,
        client=qd_client,
    )
    assert recreated["action"] == "recreated"
    assert recreated["points_count"] == 0


def test_create_vector_collection_weaviate_lifecycle():
    """Verify Weaviate collection creation, name normalization, verification, and recreate."""
    wv_client = _InMemoryWeaviateClient()

    created = ivc.create_vector_collection(
        provider="weviate",
        collection_name="dyxi-stag",
        dimension=4,
        distance="cosine",
        client=wv_client,
    )
    assert created["status"] == "success"
    assert created["vector_db"] == "weaviate"
    assert created["collection"] == "Dyxi_stag"
    assert created["requested_collection"] == "dyxi-stag"
    assert created["action"] == "created"
    assert created["exists"] is True
    assert set(DEFAULT_WEAVIATE_PROPERTY_NAMES) <= set(created["properties"])
    assert _weaviate_collection_exists(wv_client, "Dyxi_stag")

    verified = ivc.create_vector_collection(
        provider="weaviate",
        collection_name="dyxi-stag",
        dimension=4,
        client=wv_client,
    )
    assert verified["action"] == "verified"
    assert verified["existed_before"] is True

    recreated = ivc.create_vector_collection(
        provider="weaviate",
        collection_name="dyxi-stag",
        dimension=4,
        recreate=True,
        client=wv_client,
    )
    assert recreated["action"] == "recreated"
    assert recreated["objects_count"] == 0


def test_create_vector_collection_both_providers():
    """Verify 'both' provider creates collections in both Qdrant and Weaviate."""
    qd_client = QdrantClient(":memory:")
    wv_client = _InMemoryWeaviateClient()

    res = ivc.create_vector_collection(
        provider="both",
        collection_name="dyxi-stag",
        dimension=4,
        qdrant_client=qd_client,
        weaviate_client=wv_client,
    )
    assert res["status"] == "success"
    assert res["vector_db"] == "both"
    assert res["qdrant"]["collection"] == "dyxi-stag"
    assert res["weaviate"]["collection"] == "Dyxi_stag"
    assert _qdrant_collection_exists(qd_client, "dyxi-stag")
    assert _weaviate_collection_exists(wv_client, "Dyxi_stag")


def test_cli_main_qdrant_local_json_and_interactive(tmp_path, capsys, monkeypatch):
    """Verify CLI execution for Qdrant local storage (--json) and interactive Weaviate selection."""
    monkeypatch.setattr(settings, "QDRANT_CLUSTER_ENDPOINT", None)
    local_dir = tmp_path / "qdrant_local"
    exit_code = ivc.main([
        "--vector-db", "qdrant",
        "--collection", "dyxi-stag",
        "--dimension", "16",
        "--distance", "Cosine",
        "--qdrant-local-path", str(local_dir),
        "--json",
    ])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "success"
    assert payload["vector_db"] == "qdrant"
    assert payload["collection"] == "dyxi-stag"
    assert payload["action"] == "created"
    assert payload["dimension"] == 16

    capsys.readouterr()
    wv_client = _InMemoryWeaviateClient()
    answers = iter(["2", "DyxiCustom", "8", "dot", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    with patch(
        "app.ingestion.vector_stores.weaviate_store._init_weaviate_client",
        return_value=wv_client,
    ):
        rc = ivc.main(["--interactive"])

    assert rc == 0
    banner_out = capsys.readouterr().out
    assert "WEAVIATE" in banner_out
    assert "DyxiCustom" in banner_out
    assert _weaviate_collection_exists(wv_client, "DyxiCustom")

    bad_rc = ivc.main(["--vector-db", "unknown_db", "--json"])
    assert bad_rc == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["status"] == "error"


def test_ingestion_auto_creates_missing_collection_when_manager_precreated(tmp_path):
    """Regression test: passing a manager created with ensure_collection_exists=False must still auto-create on ingest."""
    qd_client = QdrantClient(":memory:")
    precreated_mgr = QdrantVectorStoreManager(
        collection_name="dyxi-stag",
        client=qd_client,
        embedding=_DummyEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )
    assert not _qdrant_collection_exists(qd_client, "dyxi-stag")

    ensured_mgr = create_vector_store_manager(
        vector_store_manager=precreated_mgr,
        ensure_collection_exists=True,
    )
    assert ensured_mgr is precreated_mgr
    assert _qdrant_collection_exists(qd_client, "dyxi-stag")

    qd_client_2 = QdrantClient(":memory:")
    lazy_mgr = QdrantVectorStoreManager(
        collection_name="dyxi-stag",
        client=qd_client_2,
        embedding=_DummyEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )
    assert not _qdrant_collection_exists(qd_client_2, "dyxi-stag")
    added = lazy_mgr.add_documents(
        [Document(page_content="Caregiver reflection aid.", metadata={"chunk_id": "c-auto"})],
        ids=["00000000-0000-5000-8000-000000000002"],
    )
    assert len(added) == 1
    assert _qdrant_collection_exists(qd_client_2, "dyxi-stag")

    data_dir = tmp_path / "DATA"
    sub_dir = data_dir / "true_data"
    sub_dir.mkdir(parents=True)
    md_file = sub_dir / "SAFE_LLM_REFLECTION_PROMPT.md"
    md_file.write_text(
        "# Reflection Prompt\n\nAdult-only caregiver reflection guidance for sensory regulation.",
        encoding="utf-8",
    )

    qd_client_3 = QdrantClient(":memory:")
    cli_style_mgr = QdrantVectorStoreManager(
        collection_name="dyxi-stag",
        client=qd_client_3,
        embedding=_DummyEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )
    assert not _qdrant_collection_exists(qd_client_3, "dyxi-stag")

    mysql_mgr = MySQLMetadataManager(database_url=f"sqlite:///{tmp_path / 'ingest_auto.db'}")
    summary = ingest_directory(
        directory_path=data_dir,
        sub_dir="true_data",
        wipe=False,
        ignore_errors=False,
        mysql_manager=mysql_mgr,
        vector_store_manager=cli_style_mgr,
        enable_metadata_prepending=True,
        enable_llm_tagging=False,
    )
    assert summary.successful_files == 1
    assert summary.failed_files == 0
    assert _qdrant_collection_exists(qd_client_3, "dyxi-stag")
    assert cli_style_mgr.get_points_count() >= 1


def test_create_vector_store_manager_auto_creates_weaviate_and_dual():
    """Verify factory auto-creates missing Weaviate and Dual collections when passed precreated managers."""
    wv_client = _InMemoryWeaviateClient()
    precreated_wv = WeaviateVectorStoreManager(
        collection_name="dyxi-stag",
        client=wv_client,
        embedding=_DummyEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )
    assert not _weaviate_collection_exists(wv_client, "Dyxi_stag")

    create_vector_store_manager(
        vector_store_manager=precreated_wv,
        ensure_collection_exists=True,
    )
    assert _weaviate_collection_exists(wv_client, "Dyxi_stag")

    qd_client = QdrantClient(":memory:")
    wv_client_2 = _InMemoryWeaviateClient()
    dual_mgr = DualVectorStoreManager(
        qdrant_collection_name="dyxi-stag",
        weaviate_collection_name="DyxiStag",
        qdrant_client=qd_client,
        weaviate_client=wv_client_2,
        embedding=_DummyEmbeddings(),
        dimension=4,
        ensure_collection_exists=False,
    )
    assert not _qdrant_collection_exists(qd_client, "dyxi-stag")
    assert not _weaviate_collection_exists(wv_client_2, "DyxiStag")

    create_vector_store_manager(
        vector_store_manager=dual_mgr,
        ensure_collection_exists=True,
    )
    assert _qdrant_collection_exists(qd_client, "dyxi-stag")
    assert _weaviate_collection_exists(wv_client_2, "DyxiStag")


def test_default_embedding_dimension_is_1024_from_env():
    """Verify default vector dimension is 1024 from .env across settings, embeddings, stores, and script."""
    from app.services.retreival.embeddings import DEFAULT_DIMENSION

    assert settings.EMBEDDING_DIMENSION == 1024
    assert DEFAULT_DIMENSION == settings.EMBEDDING_DIMENSION

    qd_client = QdrantClient(":memory:")
    res = ivc.create_vector_collection(
        provider="qdrant",
        collection_name="default_dim_check",
        client=qd_client,
    )
    assert res["dimension"] == 1024
    col_info = qd_client.get_collection(collection_name="default_dim_check")
    assert col_info.config.params.vectors.size == 1024

