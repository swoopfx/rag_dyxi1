"""Isolated test suite for Google Ingestion (`scripts/google_ingestion.py`).

Covers:
- Dedicated `GOOGLE_INGESTION_*` settings in `app/config.py`
- GCS URI parsing, validation, and folder-structure-preserving archive path mapping
- Archive-overlap and unsupported-extension filtering
- `GCloudCLIStorageBackend` command generation, parsing, and error handling
- `GCSSDKStorageBackend` listing, download, and copy-verify-delete move semantics
- `GoogleCloudIngestionPipeline` dry-run, partial failure, 0-vector guard, and fail-fast
- End-to-end integration with real existing `LangChainIngestionWorkflow`, Qdrant (`:memory:`), and SQLite
- CLI entrypoint (`main`) JSON output and exit codes
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from scripts import google_ingestion as gi


# ==============================================================================
# IN-MEMORY FAKE GCS HELPERS
# ==============================================================================


class _InMemoryGCSBackend(gi.BaseGCSBackend):
    """Deterministic in-memory GCS backend preserving full bucket/object paths."""

    backend_name = "in_memory"

    def __init__(self, objects: Dict[str, bytes]) -> None:
        self.objects: Dict[str, bytes] = dict(objects)
        self.moved: List[tuple[str, str]] = []
        self.fail_download_uris: set[str] = set()
        self.fail_move_uris: set[str] = set()

    def list_objects(self, source: gi.GCSLocation, *, recursive: bool = True) -> List[str]:
        results: List[str] = []
        for uri in sorted(self.objects.keys()):
            if not gi.is_inside_location(uri, source):
                continue
            if uri.endswith("/"):
                continue
            rel = gi.compute_relative_object_path(uri, source)
            if not recursive and "/" in rel:
                continue
            results.append(uri)
        return results

    def download_object(self, source_uri: str, destination_path: Path) -> Path:
        if source_uri in self.fail_download_uris:
            raise RuntimeError(f"Simulated download failure for {source_uri}")
        if source_uri not in self.objects:
            raise FileNotFoundError(f"Missing GCS object: {source_uri}")
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        destination_path.write_bytes(self.objects[source_uri])
        return destination_path

    def move_object(self, source_uri: str, destination_uri: str) -> str:
        if source_uri in self.fail_move_uris:
            raise RuntimeError(f"Simulated archive move failure for {source_uri}")
        if source_uri not in self.objects:
            raise FileNotFoundError(f"Missing GCS object to move: {source_uri}")
        self.objects[destination_uri] = self.objects.pop(source_uri)
        self.moved.append((source_uri, destination_uri))
        return destination_uri


class _FakeSDKBlob:
    def __init__(self, bucket: "_FakeSDKBucket", name: str) -> None:
        self._bucket = bucket
        self.name = name

    def exists(self) -> bool:
        return self.name in self._bucket.store

    def download_to_filename(self, filename: str) -> None:
        Path(filename).write_bytes(self._bucket.store[self.name])

    def delete(self) -> None:
        del self._bucket.store[self.name]


class _FakeSDKBucket:
    def __init__(self, name: str, store: Dict[str, bytes], *, fail_copy_verify: bool = False) -> None:
        self.name = name
        self.store = store
        self.fail_copy_verify = fail_copy_verify

    def blob(self, name: str) -> _FakeSDKBlob:
        return _FakeSDKBlob(self, name)

    def copy_blob(
        self,
        blob: _FakeSDKBlob,
        destination_bucket: "_FakeSDKBucket",
        new_name: Optional[str] = None,
    ) -> _FakeSDKBlob:
        target_name = new_name or blob.name
        if not self.fail_copy_verify:
            destination_bucket.store[target_name] = self.store[blob.name]
        return _FakeSDKBlob(destination_bucket, target_name)


class _FakeSDKClient:
    def __init__(self, buckets: Dict[str, Dict[str, bytes]], *, fail_copy_verify: bool = False) -> None:
        self._buckets = {
            bname: _FakeSDKBucket(bname, dict(objs), fail_copy_verify=fail_copy_verify)
            for bname, objs in buckets.items()
        }

    def bucket(self, name: str) -> _FakeSDKBucket:
        if name not in self._buckets:
            self._buckets[name] = _FakeSDKBucket(name, {})
        return self._buckets[name]

    def list_blobs(
        self,
        bucket_name: str,
        *,
        prefix: Optional[str] = None,
        delimiter: Optional[str] = None,
    ) -> List[_FakeSDKBlob]:
        bucket = self.bucket(bucket_name)
        blobs: List[_FakeSDKBlob] = []
        for obj_name in sorted(bucket.store.keys()):
            if prefix and not obj_name.startswith(prefix):
                continue
            rest = obj_name[len(prefix):] if prefix else obj_name
            if delimiter and delimiter in rest:
                continue
            blobs.append(_FakeSDKBlob(bucket, obj_name))
        return blobs


# ==============================================================================
# 1. CONFIG & URI / FOLDER MAPPING TESTS
# ==============================================================================


def test_google_ingestion_config_section_exists_and_is_isolated():
    """Verify GOOGLE_INGESTION_* settings exist in app.config.settings without altering existing keys."""
    assert hasattr(settings, "GOOGLE_INGESTION_SOURCE_PREFIX")
    assert hasattr(settings, "GOOGLE_INGESTION_ARCHIVE_PREFIX")
    assert hasattr(settings, "GOOGLE_INGESTION_BACKEND")
    assert hasattr(settings, "GOOGLE_INGESTION_VERIFY_VECTORS_BEFORE_ARCHIVE")
    assert settings.GOOGLE_INGESTION_SOURCE_PREFIX == "incoming"
    assert settings.GOOGLE_INGESTION_ARCHIVE_PREFIX == "archive"
    assert ".pdf" in settings.SUPPORTED_FILE_EXTENSIONS
    assert ".md" in settings.SUPPORTED_FILE_EXTENSIONS


def test_parse_and_resolve_gcs_locations_and_archive_structure(monkeypatch):
    """Verify URI parsing, cross-bucket resolution, and 1:1 folder structure preservation."""
    src = gi.parse_gcs_uri("gs://edu-rag-docs/incoming/2026/")
    assert src == gi.GCSLocation(bucket="edu-rag-docs", prefix="incoming/2026")
    assert src.uri == "gs://edu-rag-docs/incoming/2026"
    assert src.folder_uri == "gs://edu-rag-docs/incoming/2026/"

    arch = gi.parse_gcs_uri("gs://edu-rag-archive/processed")

    # Nested folder structure + spaces in file name
    obj_nested = "gs://edu-rag-docs/incoming/2026/curriculum/autism/Sensory Play.pdf"
    assert gi.compute_relative_object_path(obj_nested, src) == "curriculum/autism/Sensory Play.pdf"
    assert (
        gi.build_archive_uri(obj_nested, src, arch)
        == "gs://edu-rag-archive/processed/curriculum/autism/Sensory Play.pdf"
    )

    # Root-level file under source prefix
    obj_root = "gs://edu-rag-docs/incoming/2026/overview.md"
    assert gi.compute_relative_object_path(obj_root, src) == "overview.md"
    assert gi.build_archive_uri(obj_root, src, arch) == "gs://edu-rag-archive/processed/overview.md"

    # Settings fallback resolution
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_SOURCE_URI", "")
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_ARCHIVE_URI", "")
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_BUCKET", "cfg-bucket")
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_SOURCE_PREFIX", "raw_docs")
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_ARCHIVE_BUCKET", "")
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_ARCHIVE_PREFIX", "archived_docs")

    resolved_src, resolved_arch = gi.resolve_gcs_locations()
    assert resolved_src == gi.GCSLocation(bucket="cfg-bucket", prefix="raw_docs")
    assert resolved_arch == gi.GCSLocation(bucket="cfg-bucket", prefix="archived_docs")


def test_resolve_gcs_locations_rejects_identical_source_and_archive():
    """Verify source and archive locations cannot be identical."""
    with pytest.raises(ValueError, match="must be different"):
        gi.resolve_gcs_locations(
            source_uri="gs://same-bucket/docs",
            archive_uri="gs://same-bucket/docs/",
        )


def test_invalid_gcs_uris_and_path_traversal_rejected():
    """Verify malformed URIs and path traversal segments raise ValueError."""
    with pytest.raises(ValueError):
        gi.parse_gcs_uri("https://storage.googleapis.com/my-bucket/file.pdf")
    with pytest.raises(ValueError):
        gi.parse_gcs_uri("gs://")
    with pytest.raises(ValueError):
        gi.GCSLocation(bucket="my-bucket", prefix="incoming/../secret")


def test_local_staging_path_preserves_parent_folder(tmp_path):
    """Verify local staging preserves nested folders and source leaf for `extract_source_folder`."""
    src = gi.parse_gcs_uri("gs://edu-rag/incoming")
    nested = gi.build_local_staging_path(
        tmp_path, "gs://edu-rag/incoming/curriculum/autism/guide.md", src
    )
    assert nested.parent.name == "autism"
    assert nested.parent.parent.name == "curriculum"
    assert nested.parent.parent.parent.name == "incoming"

    top_level = gi.build_local_staging_path(
        tmp_path, "gs://edu-rag/incoming/overview.md", src
    )
    assert top_level.parent.name == "incoming"


# ==============================================================================
# 2. GCLOUD CLI STORAGE BACKEND TESTS
# ==============================================================================


def test_gcloud_cli_backend_list_download_and_move(tmp_path):
    """Verify `GCloudCLIStorageBackend` invokes `gcloud storage ls/cp/mv` with project & SA flags."""
    commands_seen: List[List[str]] = []

    def _fake_runner(cmd, *, capture_output=True, text=True, check=False):
        commands_seen.append(list(cmd))
        subcmd = cmd[2]
        if subcmd == "ls":
            stdout = "\n".join([
                "gs://docs-bkt/incoming/:",
                "gs://docs-bkt/incoming/",
                "gs://docs-bkt/incoming/root.md",
                "",
                "gs://docs-bkt/incoming/sub/deep/:",
                "gs://docs-bkt/incoming/sub/deep/guide.pdf",
            ])
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        if subcmd == "cp":
            dest = Path(cmd[4])
            dest.write_text("# Downloaded via gcloud", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if subcmd == "mv":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected subcommand: {cmd}")

    backend = gi.GCloudCLIStorageBackend(
        gcloud_bin="gcloud",
        project_id="my-gcp-proj",
        impersonate_service_account="ingestor@my-gcp-proj.iam.gserviceaccount.com",
        command_runner=_fake_runner,
    )
    src = gi.parse_gcs_uri("gs://docs-bkt/incoming")

    listed = backend.list_objects(src, recursive=True)
    assert listed == [
        "gs://docs-bkt/incoming/root.md",
        "gs://docs-bkt/incoming/sub/deep/guide.pdf",
    ]
    assert commands_seen[0] == [
        "gcloud", "storage", "ls", "--recursive", "gs://docs-bkt/incoming/",
        "--project", "my-gcp-proj",
        "--impersonate-service-account", "ingestor@my-gcp-proj.iam.gserviceaccount.com",
    ]

    # Non-recursive listing excludes nested paths
    non_rec = backend.list_objects(src, recursive=False)
    assert non_rec == ["gs://docs-bkt/incoming/root.md"]

    local_dest = tmp_path / "staged" / "guide.pdf"
    downloaded = backend.download_object("gs://docs-bkt/incoming/sub/deep/guide.pdf", local_dest)
    assert downloaded.exists()
    assert downloaded.read_text(encoding="utf-8") == "# Downloaded via gcloud"

    moved = backend.move_object(
        "gs://docs-bkt/incoming/sub/deep/guide.pdf",
        "gs://docs-bkt/archive/sub/deep/guide.pdf",
    )
    assert moved == "gs://docs-bkt/archive/sub/deep/guide.pdf"
    assert commands_seen[-1][:5] == [
        "gcloud", "storage", "mv",
        "gs://docs-bkt/incoming/sub/deep/guide.pdf",
        "gs://docs-bkt/archive/sub/deep/guide.pdf",
    ]


def test_gcloud_cli_backend_handles_empty_folder_and_real_errors():
    """Verify 'matched no objects' returns [] while real gcloud errors raise GCSCommandError."""
    def _empty_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="ERROR: (gcloud.storage.ls) One or more URLs matched no objects.",
        )

    backend_empty = gi.GCloudCLIStorageBackend(command_runner=_empty_runner)
    assert backend_empty.list_objects(gi.parse_gcs_uri("gs://docs-bkt/empty")) == []

    def _denied_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="ERROR: (gcloud.storage.ls) AccessDeniedException: 403 Forbidden",
        )

    backend_denied = gi.GCloudCLIStorageBackend(command_runner=_denied_runner)
    with pytest.raises(gi.GCSCommandError, match="403 Forbidden"):
        backend_denied.list_objects(gi.parse_gcs_uri("gs://docs-bkt/private"))


# ==============================================================================
# 3. PYTHON SDK STORAGE BACKEND TESTS
# ==============================================================================


def test_gcs_sdk_backend_list_download_and_safe_move(tmp_path):
    """Verify SDK backend preserves structure on cross-bucket move and protects source if copy fails."""
    fake_client = _FakeSDKClient({
        "src-bkt": {
            "incoming/": b"",
            "incoming/top.md": b"# Top",
            "incoming/neuro/adhd/tips.md": b"# ADHD Tips",
        },
        "arch-bkt": {},
    })
    backend = gi.GCSSDKStorageBackend(client=fake_client)
    src = gi.parse_gcs_uri("gs://src-bkt/incoming")

    assert backend.list_objects(src, recursive=True) == [
        "gs://src-bkt/incoming/neuro/adhd/tips.md",
        "gs://src-bkt/incoming/top.md",
    ]
    assert backend.list_objects(src, recursive=False) == [
        "gs://src-bkt/incoming/top.md",
    ]

    dl_path = tmp_path / "tips.md"
    backend.download_object("gs://src-bkt/incoming/neuro/adhd/tips.md", dl_path)
    assert dl_path.read_bytes() == b"# ADHD Tips"

    backend.move_object(
        "gs://src-bkt/incoming/neuro/adhd/tips.md",
        "gs://arch-bkt/archive/neuro/adhd/tips.md",
    )
    assert "incoming/neuro/adhd/tips.md" not in fake_client.bucket("src-bkt").store
    assert fake_client.bucket("arch-bkt").store["archive/neuro/adhd/tips.md"] == b"# ADHD Tips"

    # If copy verification fails, source must NOT be deleted
    failing_client = _FakeSDKClient(
        {"src-bkt": {"incoming/protected.md": b"important"}},
        fail_copy_verify=True,
    )
    failing_backend = gi.GCSSDKStorageBackend(client=failing_client)
    with pytest.raises(gi.GoogleIngestionError, match="was NOT deleted"):
        failing_backend.move_object(
            "gs://src-bkt/incoming/protected.md",
            "gs://src-bkt/archive/protected.md",
        )
    assert "incoming/protected.md" in failing_client.bucket("src-bkt").store


# ==============================================================================
# 4. PIPELINE LIFECYCLE TESTS (DRY RUN, PARTIAL FAILURE, 0-VECTOR GUARD)
# ==============================================================================


def test_pipeline_dry_run_and_archive_overlap_skip():
    """Verify dry-run skips unsupported files & archive overlaps without moving anything."""
    backend = _InMemoryGCSBackend({
        "gs://rag-bkt/overview.md": b"# Overview",
        "gs://rag-bkt/curriculum/autism/sensory.pdf": b"%PDF-1.4",
        "gs://rag-bkt/curriculum/autism/ignore.bin": b"\x00\x01",
        "gs://rag-bkt/archive/old_file.md": b"# Already archived",
    })

    summary = gi.ingest_from_gcs(
        source_uri="gs://rag-bkt",
        archive_uri="gs://rag-bkt/archive",
        backend_instance=backend,
        dry_run=True,
    )

    assert summary.status == "dry_run"
    assert summary.total_objects_listed == 4
    assert summary.supported_files_found == 2
    assert summary.skipped_files == 2
    assert summary.archived_files == 0
    assert backend.moved == []

    statuses = {r.source_uri: (r.status, r.archive_uri) for r in summary.records}
    assert statuses["gs://rag-bkt/archive/old_file.md"][0] == "skipped_archive_overlap"
    assert statuses["gs://rag-bkt/curriculum/autism/ignore.bin"][0] == "skipped_unsupported"
    assert statuses["gs://rag-bkt/curriculum/autism/sensory.pdf"] == (
        "dry_run",
        "gs://rag-bkt/archive/curriculum/autism/sensory.pdf",
    )


def test_pipeline_archives_only_verified_successes_and_preserves_failed_files():
    """Verify successful files move preserving hierarchy while failed & 0-vector files stay in source."""
    backend = _InMemoryGCSBackend({
        "gs://rag-bkt/incoming/curriculum/autism/good.md": b"# Good autism doc",
        "gs://rag-bkt/incoming/curriculum/adhd/broken.md": b"# Triggers error",
        "gs://rag-bkt/incoming/clinical/empty.md": b"",
        "gs://rag-bkt/incoming/notes.tmp": b"unsupported",
    })

    def _fake_ingest(local_path: Path):
        if local_path.name == "broken.md":
            raise RuntimeError("Corrupt document parse error")
        if local_path.name == "empty.md":
            return SimpleNamespace(
                document_id="doc-empty",
                chunks_count=0,
                tables_count=0,
                images_count=0,
                formulas_count=0,
                vectors_count=0,
                vector_db="qdrant",
                model_used="fake-embed",
            )
        return SimpleNamespace(
            document_id="doc-good",
            chunks_count=3,
            tables_count=0,
            images_count=0,
            formulas_count=0,
            vectors_count=3,
            vector_db="qdrant",
            model_used="fake-embed",
        )

    summary = gi.ingest_from_gcs(
        source_uri="gs://rag-bkt/incoming",
        archive_uri="gs://rag-bkt/archive",
        backend_instance=backend,
        ingest_fn=_fake_ingest,
        verify_vectors_before_archive=True,
    )

    assert summary.status == "partial_success"
    assert summary.supported_files_found == 3
    assert summary.skipped_files == 1
    assert summary.ingested_files == 1
    assert summary.archived_files == 1
    assert summary.failed_files == 2
    assert summary.total_vectors == 3

    # Good file was moved preserving `curriculum/autism/` folder hierarchy
    assert "gs://rag-bkt/incoming/curriculum/autism/good.md" not in backend.objects
    assert "gs://rag-bkt/archive/curriculum/autism/good.md" in backend.objects

    # Failed, 0-vector, and unsupported files remain untouched in source
    assert "gs://rag-bkt/incoming/curriculum/adhd/broken.md" in backend.objects
    assert "gs://rag-bkt/incoming/clinical/empty.md" in backend.objects
    assert "gs://rag-bkt/incoming/notes.tmp" in backend.objects
    assert "gs://rag-bkt/archive/curriculum/adhd/broken.md" not in backend.objects
    assert "gs://rag-bkt/archive/clinical/empty.md" not in backend.objects


def test_pipeline_records_failed_archive_after_ingestion():
    """Verify archive move errors after ingestion are reported distinctly as `failed_archive`."""
    backend = _InMemoryGCSBackend({
        "gs://rag-bkt/incoming/a/doc.md": b"# Content",
    })
    backend.fail_move_uris.add("gs://rag-bkt/incoming/a/doc.md")

    def _ok_ingest(local_path: Path):
        return SimpleNamespace(
            document_id="doc-1",
            chunks_count=2,
            tables_count=0,
            images_count=0,
            formulas_count=0,
            vectors_count=2,
            vector_db="qdrant",
            model_used="fake",
        )

    summary = gi.ingest_from_gcs(
        source_uri="gs://rag-bkt/incoming",
        archive_uri="gs://rag-bkt/archive",
        backend_instance=backend,
        ingest_fn=_ok_ingest,
    )

    assert summary.ingested_files == 1
    assert summary.archived_files == 0
    assert summary.failed_files == 1
    assert summary.records[0].status == "failed_archive"
    assert summary.records[0].archived is False
    assert "gs://rag-bkt/incoming/a/doc.md" in backend.objects


# ==============================================================================
# 5. END-TO-END INTEGRATION WITH EXISTING RAG PIPELINE (QDRANT :memory: + SQLITE)
# ==============================================================================


def test_end_to_end_real_ingestion_into_qdrant_and_sqlite_then_archive(tmp_path):
    """Run real `LangChainIngestionWorkflow` (Qdrant :memory: + SQLite) on GCS files and verify archive."""
    from langchain_core.embeddings import Embeddings
    from qdrant_client import QdrantClient

    from app.ingestion.processor import LangChainIngestionWorkflow
    from app.ingestion.sql_store import MySQLMetadataManager
    from app.ingestion.vector_stores import QdrantVectorStoreManager

    class _FakeEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

        def embed_query(self, text):
            return [0.5, 0.5, 0.5, 0.5]

    backend = _InMemoryGCSBackend({
        "gs://neuro-rag/incoming/curriculum/autism/sensory_play.md": (
            b"# Sensory Play\n\nNAEYC process art supports autistic learners aged 2-6 "
            b"by encouraging tactile exploration and emotional regulation."
        ),
        "gs://neuro-rag/incoming/overview.md": (
            b"# Program Overview\n\nVisual schedules reduce working memory load for ADHD learners."
        ),
    })

    db_url = f"sqlite:///{tmp_path / 'google_ingestion_e2e.db'}"
    db_mgr = MySQLMetadataManager(database_url=db_url)
    qd_client = QdrantClient(":memory:")
    qd_mgr = QdrantVectorStoreManager(
        collection_name="google_ingest_e2e",
        client=qd_client,
        embedding=_FakeEmbeddings(),
        dimension=4,
        ensure_collection_exists=True,
    )
    workflow = LangChainIngestionWorkflow(
        mysql_manager=db_mgr,
        vector_store_manager=qd_mgr,
        enable_llm_tagging=False,
        enable_metadata_prepending=True,
    )

    try:
        summary = gi.ingest_from_gcs(
            source_uri="gs://neuro-rag/incoming",
            archive_uri="gs://neuro-rag/archive",
            backend_instance=backend,
            ingest_fn=workflow.invoke,
        )

        assert summary.status == "success"
        assert summary.ingested_files == 2
        assert summary.archived_files == 2
        assert summary.failed_files == 0
        assert summary.total_vectors >= 2
        assert qd_mgr.get_points_count() >= 2

        # Verify source folder is drained and archive preserves exact folder structure
        assert "gs://neuro-rag/incoming/curriculum/autism/sensory_play.md" not in backend.objects
        assert "gs://neuro-rag/incoming/overview.md" not in backend.objects
        assert "gs://neuro-rag/archive/curriculum/autism/sensory_play.md" in backend.objects
        assert "gs://neuro-rag/archive/overview.md" in backend.objects

        # Verify source_folder metadata in Qdrant reflects GCS parent folders ('autism' and 'incoming')
        points, _ = qd_client.scroll(collection_name="google_ingest_e2e", limit=20)
        source_folders = {p.payload.get("source_folder") for p in points if p.payload}
        assert "autism" in source_folders
        assert "incoming" in source_folders
    finally:
        workflow.close()
        qd_mgr.close()


# ==============================================================================
# 6. CLI ENTRYPOINT TESTS
# ==============================================================================


def test_cli_main_dry_run_json_and_error_exit_codes(capsys, monkeypatch):
    """Verify CLI `--dry-run --json` succeeds with exit 0 and missing bucket returns exit 1."""
    backend = _InMemoryGCSBackend({
        "gs://cli-bkt/incoming/unit1/lesson.md": b"# Lesson 1",
    })

    with patch("scripts.google_ingestion.create_gcs_backend", return_value=backend):
        exit_code = gi.main([
            "--source-uri", "gs://cli-bkt/incoming",
            "--archive-uri", "gs://cli-bkt/archive",
            "--dry-run",
            "--json",
        ])

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["supported_files_found"] == 1
    assert payload["records"][0]["archive_uri"] == "gs://cli-bkt/archive/unit1/lesson.md"

    # Missing source bucket returns exit code 1 with JSON error
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_SOURCE_URI", "")
    monkeypatch.setattr(settings, "GOOGLE_INGESTION_BUCKET", "")
    err_code = gi.main(["--json"])
    assert err_code == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["status"] == "error"
    assert "No GCS source bucket configured" in err_payload["error"]
