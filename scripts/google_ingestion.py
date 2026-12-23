"""Isolated Google Cloud Storage (GCS) Document Ingestion & Archival CLI Script.

Google Ingestion Workflow:
    1. Connects to Google Cloud Storage via the Google Cloud CLI (`gcloud storage`)
       by default when available, or via the `google-cloud-storage` Python SDK
       (`--gcs-backend auto|gcloud|sdk`).
    2. Lists supported documents under a target GCS folder (`gs://<bucket>/<source-prefix>/`).
    3. Stages each file locally while preserving its folder hierarchy so existing
       `source_folder` metadata extraction remains accurate.
    4. Runs the existing RAG ingestion workflow (`LangChainIngestionWorkflow`:
       Docling load -> 3-layer chunking -> SQL metadata persistence -> Vector DB upsert)
       without modifying any existing ingestion code.
    5. Verifies ingestion succeeded, then moves ONLY successfully ingested files
       into the GCS archive location (`gs://<archive-bucket>/<archive-prefix>/...`),
       preserving the exact relative file and folder structure.
    6. Leaves failed files untouched in the source GCS folder and reports full
       per-file metrics and errors.

Usage examples:
    python scripts/google_ingestion.py \\
        --source-uri gs://my-rag-bucket/incoming \\
        --archive-uri gs://my-rag-bucket/archive

    python scripts/google_ingestion.py \\
        --bucket my-rag-bucket \\
        --source-prefix incoming/curriculum \\
        --archive-prefix archive/curriculum \\
        --gcs-backend gcloud \\
        --vector-db qdrant
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Indented under sys.path guard so formatters never hoist above sys.path.insert
if str(PROJECT_ROOT) in sys.path:
    from app.config import settings

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


# ==============================================================================
# GOOGLE INGESTION CONSTANTS & EXCEPTIONS
# ==============================================================================

SUPPORTED_GCS_BACKENDS = ("auto", "gcloud", "sdk")
GCS_BACKEND_ALIASES = {
    "auto": "auto",
    "gcloud": "gcloud",
    "cli": "gcloud",
    "gcloud-cli": "gcloud",
    "sdk": "sdk",
    "python": "sdk",
    "gcs-sdk": "sdk",
}


class GoogleIngestionError(RuntimeError):
    """Base exception raised by the isolated Google Ingestion pipeline."""


class GCSCommandError(GoogleIngestionError):
    """Raised when a `gcloud storage` CLI command exits with a non-zero status."""

    def __init__(
        self,
        message: str,
        *,
        command: Sequence[str],
        returncode: int,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.command = list(command)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


# ==============================================================================
# GCS LOCATION & PATH STRUCTURE HELPERS
# ==============================================================================


def _normalize_prefix(prefix: Optional[str]) -> str:
    """Normalize a GCS folder prefix to clean POSIX format without leading/trailing slashes."""
    if not prefix:
        return ""
    cleaned = str(prefix).strip().replace("\\", "/")
    parts = [segment for segment in cleaned.split("/") if segment]
    if any(segment in (".", "..") for segment in parts):
        raise ValueError(f"Invalid GCS prefix '{prefix}': path traversal segments are not allowed.")
    return "/".join(parts)


@dataclass(frozen=True)
class GCSLocation:
    """Normalized Google Cloud Storage bucket + folder prefix pointer."""

    bucket: str
    prefix: str = ""

    def __post_init__(self) -> None:
        clean_bucket = str(self.bucket or "").strip()
        if clean_bucket.startswith("gs://"):
            clean_bucket = clean_bucket[5:]
        clean_bucket = clean_bucket.strip("/")
        if not clean_bucket or "/" in clean_bucket:
            raise ValueError(
                f"Invalid GCS bucket name '{self.bucket}'. Provide a valid bucket name without slashes."
            )
        clean_prefix = _normalize_prefix(self.prefix)
        object.__setattr__(self, "bucket", clean_bucket)
        object.__setattr__(self, "prefix", clean_prefix)

    @property
    def uri(self) -> str:
        """Canonical GCS URI without a trailing slash (e.g. `gs://bucket/incoming`)."""
        return f"gs://{self.bucket}/{self.prefix}" if self.prefix else f"gs://{self.bucket}"

    @property
    def folder_uri(self) -> str:
        """Canonical GCS folder URI with a trailing slash (e.g. `gs://bucket/incoming/`)."""
        return f"{self.uri}/"

    def object_uri(self, relative_path: str) -> str:
        """Build a full `gs://` object URI under this location from a POSIX relative path."""
        clean_rel = _normalize_prefix(relative_path)
        if not clean_rel:
            raise ValueError("Relative object path must be non-empty.")
        if self.prefix:
            return f"gs://{self.bucket}/{self.prefix}/{clean_rel}"
        return f"gs://{self.bucket}/{clean_rel}"


def parse_gcs_uri(uri: str) -> GCSLocation:
    """Parse a `gs://bucket` or `gs://bucket/folder/subfolder` URI into a `GCSLocation`."""
    raw = str(uri or "").strip()
    if not raw.startswith("gs://"):
        raise ValueError(
            f"Invalid GCS URI '{uri}'. Expected a URI starting with 'gs://' (e.g. 'gs://my-bucket/incoming')."
        )
    without_scheme = raw[5:].strip("/")
    if not without_scheme:
        raise ValueError(f"Invalid GCS URI '{uri}': bucket name is missing.")
    parts = without_scheme.split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""
    return GCSLocation(bucket=bucket, prefix=prefix)


def split_gcs_object_uri(object_uri: str) -> Tuple[str, str]:
    """Split a full `gs://bucket/path/to/file.pdf` URI into `(bucket, object_name)`."""
    raw = str(object_uri or "").strip()
    if not raw.startswith("gs://"):
        raise ValueError(f"Invalid GCS object URI '{object_uri}': must start with 'gs://'.")
    without_scheme = raw[5:]
    if "/" not in without_scheme:
        raise ValueError(
            f"Invalid GCS object URI '{object_uri}': expected 'gs://<bucket>/<object_path>'."
        )
    bucket, obj_path = without_scheme.split("/", 1)
    clean_obj = _normalize_prefix(obj_path)
    if not bucket.strip() or not clean_obj:
        raise ValueError(f"Invalid GCS object URI '{object_uri}': bucket or object path is empty.")
    return bucket.strip(), clean_obj


def resolve_gcs_locations(
    *,
    source_uri: Optional[str] = None,
    bucket: Optional[str] = None,
    source_prefix: Optional[str] = None,
    archive_uri: Optional[str] = None,
    archive_bucket: Optional[str] = None,
    archive_prefix: Optional[str] = None,
) -> Tuple[GCSLocation, GCSLocation]:
    """Resolve and validate GCS source and archive locations from CLI args or `app.config.settings`."""
    effective_source_uri = (
        source_uri
        if source_uri is not None
        else getattr(settings, "GOOGLE_INGESTION_SOURCE_URI", "")
    )
    if effective_source_uri and str(effective_source_uri).strip():
        source_loc = parse_gcs_uri(effective_source_uri)
        if source_prefix is not None and str(source_prefix).strip():
            # Allow appending or overriding prefix explicitly only when bucket is also supplied;
            # if source_uri is explicit and source_prefix is provided, join cleanly under source_loc.
            joined = "/".join(p for p in (source_loc.prefix, _normalize_prefix(source_prefix)) if p)
            source_loc = GCSLocation(bucket=source_loc.bucket, prefix=joined)
    else:
        effective_bucket = (
            bucket
            if bucket is not None
            else getattr(settings, "GOOGLE_INGESTION_BUCKET", "")
        )
        effective_src_prefix = (
            source_prefix
            if source_prefix is not None
            else getattr(settings, "GOOGLE_INGESTION_SOURCE_PREFIX", "incoming")
        )
        if not effective_bucket or not str(effective_bucket).strip():
            raise ValueError(
                "No GCS source bucket configured. Pass --source-uri gs://<bucket>/<folder> or "
                "--bucket <bucket> (or set GOOGLE_INGESTION_SOURCE_URI / GOOGLE_INGESTION_BUCKET in .env)."
            )
        source_loc = GCSLocation(bucket=effective_bucket, prefix=effective_src_prefix)

    effective_archive_uri = (
        archive_uri
        if archive_uri is not None
        else getattr(settings, "GOOGLE_INGESTION_ARCHIVE_URI", "")
    )
    if effective_archive_uri and str(effective_archive_uri).strip():
        archive_loc = parse_gcs_uri(effective_archive_uri)
    else:
        effective_arch_bucket = (
            archive_bucket
            if archive_bucket is not None
            else getattr(settings, "GOOGLE_INGESTION_ARCHIVE_BUCKET", "")
        ) or source_loc.bucket
        effective_arch_prefix = (
            archive_prefix
            if archive_prefix is not None
            else getattr(settings, "GOOGLE_INGESTION_ARCHIVE_PREFIX", "archive")
        )
        archive_loc = GCSLocation(bucket=effective_arch_bucket, prefix=effective_arch_prefix)

    if source_loc.bucket == archive_loc.bucket and source_loc.prefix == archive_loc.prefix:
        raise ValueError(
            f"GCS source location ({source_loc.uri}) and archive location ({archive_loc.uri}) "
            "must be different to prevent overwriting or infinite re-ingestion."
        )

    return source_loc, archive_loc


def compute_relative_object_path(object_uri: str, source: GCSLocation) -> str:
    """Compute the POSIX relative path of a GCS object beneath `source`.

    Example:
        object_uri = "gs://my-bucket/incoming/curriculum/autism/sensory.pdf"
        source     = GCSLocation(bucket="my-bucket", prefix="incoming")
        returns    = "curriculum/autism/sensory.pdf"
    """
    obj_bucket, obj_path = split_gcs_object_uri(object_uri)
    if obj_bucket != source.bucket:
        raise ValueError(
            f"Object '{object_uri}' belongs to bucket '{obj_bucket}', "
            f"expected source bucket '{source.bucket}'."
        )
    if not source.prefix:
        return obj_path

    expected_prefix = f"{source.prefix}/"
    if not obj_path.startswith(expected_prefix):
        raise ValueError(
            f"Object '{object_uri}' does not reside inside source folder '{source.folder_uri}'."
        )
    rel = obj_path[len(expected_prefix):]
    if not rel:
        raise ValueError(f"Object '{object_uri}' resolves to an empty relative path.")
    return rel


def build_archive_uri(object_uri: str, source: GCSLocation, archive: GCSLocation) -> str:
    """Map a source GCS object URI to its archive URI, preserving file and folder structure.

    Example:
        source  = gs://docs-bucket/incoming
        archive = gs://docs-bucket/archive
        input   = gs://docs-bucket/incoming/clinical/2026/guide.pdf
        output  = gs://docs-bucket/archive/clinical/2026/guide.pdf
    """
    relative_path = compute_relative_object_path(object_uri, source)
    return archive.object_uri(relative_path)


def is_inside_location(object_uri: str, location: GCSLocation) -> bool:
    """Return True if `object_uri` is stored inside `location` (same bucket and prefix)."""
    try:
        obj_bucket, obj_path = split_gcs_object_uri(object_uri)
    except ValueError:
        return False
    if obj_bucket != location.bucket:
        return False
    if not location.prefix:
        return True
    return obj_path == location.prefix or obj_path.startswith(f"{location.prefix}/")


def build_local_staging_path(
    staging_root: Path,
    object_uri: str,
    source: GCSLocation,
) -> Path:
    """Build a safe local staging path preserving the GCS folder hierarchy.

    Includes the leaf directory of `source.prefix` (if non-empty) so existing
    `extract_source_folder()` logic records the authentic GCS parent folder name
    even for files located directly under the source folder.
    """
    rel_posix = PurePosixPath(compute_relative_object_path(object_uri, source))
    source_leaf = PurePosixPath(source.prefix).name if source.prefix else ""

    parts: List[str] = []
    if source_leaf:
        parts.append(source_leaf)
    parts.extend(rel_posix.parts)

    root_resolved = staging_root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to stage GCS object '{object_uri}' outside staging directory '{root_resolved}'."
        ) from exc
    return candidate


def get_supported_extensions(
    extensions: Optional[Sequence[str]] = None,
) -> frozenset[str]:
    """Infer supported file extensions from `app.config.settings` or an explicit list."""
    raw = (
        extensions
        if extensions is not None
        else getattr(settings, "SUPPORTED_FILE_EXTENSIONS", [])
    )
    normalized = set()
    for ext in raw:
        clean = str(ext or "").strip().lower()
        if not clean:
            continue
        if not clean.startswith("."):
            clean = f".{clean}"
        normalized.add(clean)
    return frozenset(normalized)


def is_supported_gcs_object(
    object_uri: str,
    supported_extensions: Optional[Sequence[str]] = None,
) -> bool:
    """Return True when `object_uri` is a non-directory object with a supported file extension."""
    raw = str(object_uri or "").strip()
    if not raw or raw.endswith("/") or raw.endswith(":"):
        return False
    try:
        _, obj_path = split_gcs_object_uri(raw)
    except ValueError:
        return False
    suffix = PurePosixPath(obj_path).suffix.lower()
    if not suffix:
        return False
    allowed = (
        frozenset(supported_extensions)
        if isinstance(supported_extensions, frozenset)
        else get_supported_extensions(supported_extensions)
    )
    return suffix in allowed


# ==============================================================================
# PLUGGABLE GCS STORAGE BACKENDS (GCLOUD CLI + PYTHON SDK)
# ==============================================================================


def normalize_gcs_backend(raw_backend: Optional[str]) -> str:
    """Normalize backend selector to `'auto'`, `'gcloud'`, or `'sdk'`."""
    candidate = (
        raw_backend
        if raw_backend is not None and str(raw_backend).strip()
        else getattr(settings, "GOOGLE_INGESTION_BACKEND", "auto")
    )
    cleaned = str(candidate or "auto").strip().lower()
    if cleaned in GCS_BACKEND_ALIASES:
        return GCS_BACKEND_ALIASES[cleaned]
    raise ValueError(
        f"Unsupported GCS backend '{candidate}'. Choose one of: {', '.join(SUPPORTED_GCS_BACKENDS)}."
    )


def resolve_gcloud_executable(gcloud_bin: Optional[str] = None) -> Optional[str]:
    """Locate the `gcloud` CLI executable across Windows, macOS, and Linux."""
    candidate = (
        (gcloud_bin or "").strip()
        or getattr(settings, "GOOGLE_INGESTION_GCLOUD_BIN", "gcloud")
        or "gcloud"
    )
    direct = shutil.which(candidate)
    if direct:
        return direct
    if os.name == "nt" and not candidate.lower().endswith((".cmd", ".exe", ".bat")):
        for suffix in (".cmd", ".exe", ".bat"):
            found = shutil.which(f"{candidate}{suffix}")
            if found:
                return found
    return None


class BaseGCSBackend(ABC):
    """Abstract storage interface for listing, downloading, and moving GCS objects."""

    backend_name: str = "base"

    @abstractmethod
    def list_objects(self, source: GCSLocation, *, recursive: bool = True) -> List[str]:
        """List all file object `gs://` URIs under `source` (excluding directory markers)."""

    @abstractmethod
    def download_object(self, source_uri: str, destination_path: Path) -> Path:
        """Download `source_uri` to `destination_path`, creating parent folders as needed."""

    @abstractmethod
    def move_object(self, source_uri: str, destination_uri: str) -> str:
        """Move `source_uri` to `destination_uri` in GCS (copy + delete) and return `destination_uri`."""


class GCloudCLIStorageBackend(BaseGCSBackend):
    """GCS backend powered directly by Google Cloud CLI (`gcloud storage ls/cp/mv`)."""

    backend_name: str = "gcloud"

    def __init__(
        self,
        *,
        gcloud_bin: Optional[str] = None,
        project_id: Optional[str] = None,
        impersonate_service_account: Optional[str] = None,
        command_runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    ) -> None:
        self._runner = command_runner or subprocess.run
        if command_runner is not None:
            self.gcloud_executable = (gcloud_bin or "gcloud").strip() or "gcloud"
        else:
            resolved = resolve_gcloud_executable(gcloud_bin)
            if not resolved:
                raise GoogleIngestionError(
                    f"Google Cloud CLI executable '{gcloud_bin or 'gcloud'}' was not found on PATH. "
                    "Install the Google Cloud SDK, pass --gcloud-bin, or use --gcs-backend sdk."
                )
            self.gcloud_executable = resolved

        self.project_id = (
            project_id
            if project_id is not None
            else getattr(settings, "GOOGLE_INGESTION_PROJECT_ID", None)
        )
        self.impersonate_service_account = (
            impersonate_service_account
            if impersonate_service_account is not None
            else getattr(settings, "GOOGLE_INGESTION_IMPERSONATE_SERVICE_ACCOUNT", "")
        )

    def _build_command(self, storage_args: Sequence[str]) -> List[str]:
        cmd = [self.gcloud_executable, "storage", *storage_args]
        if self.project_id and str(self.project_id).strip():
            cmd.extend(["--project", str(self.project_id).strip()])
        if self.impersonate_service_account and str(self.impersonate_service_account).strip():
            cmd.extend(
                ["--impersonate-service-account", str(self.impersonate_service_account).strip()]
            )
        return cmd

    def _run_gcloud(
        self,
        storage_args: Sequence[str],
        *,
        allow_no_matches: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self._build_command(storage_args)
        logger.debug(f"[Google Ingestion] Executing CLI command: {' '.join(cmd)}")
        completed = self._runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            stderr_text = (completed.stderr or "").strip()
            stdout_text = (completed.stdout or "").strip()
            combined = f"{stderr_text}\n{stdout_text}".lower()
            if allow_no_matches and (
                "matched no objects" in combined
                or "no urls matched" in combined
                or "not found" in combined and "bucket" not in combined
            ):
                return completed
            raise GCSCommandError(
                f"gcloud storage command failed (exit {completed.returncode}): {stderr_text or stdout_text}",
                command=cmd,
                returncode=completed.returncode,
                stdout=stdout_text,
                stderr=stderr_text,
            )
        return completed

    def list_objects(self, source: GCSLocation, *, recursive: bool = True) -> List[str]:
        args = ["ls"]
        if recursive:
            args.append("--recursive")
        args.append(source.folder_uri)

        completed = self._run_gcloud(args, allow_no_matches=True)
        if completed.returncode != 0:
            return []

        objects: List[str] = []
        seen: set[str] = set()
        for raw_line in (completed.stdout or "").splitlines():
            line = raw_line.strip()
            if not line or not line.startswith("gs://"):
                continue
            # `gcloud storage ls --recursive` emits folder headers ending with ':' and folder markers ending with '/'
            if line.endswith(":") or line.endswith("/"):
                continue
            try:
                rel = compute_relative_object_path(line, source)
            except ValueError:
                continue
            if not recursive and "/" in rel:
                continue
            if line not in seen:
                seen.add(line)
                objects.append(line)

        objects.sort()
        return objects

    def download_object(self, source_uri: str, destination_path: Path) -> Path:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        self._run_gcloud(["cp", source_uri, str(destination_path)])
        if not destination_path.exists():
            raise GoogleIngestionError(
                f"gcloud storage cp reported success, but local file was not created: {destination_path}"
            )
        return destination_path

    def move_object(self, source_uri: str, destination_uri: str) -> str:
        self._run_gcloud(["mv", source_uri, destination_uri])
        return destination_uri


class GCSSDKStorageBackend(BaseGCSBackend):
    """GCS backend powered by the `google-cloud-storage` Python SDK (ADC / service account)."""

    backend_name: str = "sdk"

    def __init__(
        self,
        *,
        project_id: Optional[str] = None,
        credentials_path: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.project_id = (
            project_id
            if project_id is not None
            else getattr(settings, "GOOGLE_INGESTION_PROJECT_ID", None)
        )
        self.credentials_path = (
            credentials_path
            if credentials_path is not None
            else getattr(settings, "GOOGLE_INGESTION_CREDENTIALS_PATH", None)
        )
        if client is not None:
            self.client = client
        else:
            try:
                from google.cloud import storage as gcs_storage
            except ImportError as exc:
                raise GoogleIngestionError(
                    "The 'google-cloud-storage' package is required for --gcs-backend sdk. "
                    "Install it or use --gcs-backend gcloud."
                ) from exc

            if self.credentials_path and str(self.credentials_path).strip():
                self.client = gcs_storage.Client.from_service_account_json(
                    str(self.credentials_path).strip(),
                    project=self.project_id or None,
                )
            else:
                self.client = gcs_storage.Client(project=self.project_id or None)

    def list_objects(self, source: GCSLocation, *, recursive: bool = True) -> List[str]:
        prefix = f"{source.prefix}/" if source.prefix else None
        delimiter = None if recursive else "/"
        blobs = self.client.list_blobs(source.bucket, prefix=prefix, delimiter=delimiter)

        objects: List[str] = []
        seen: set[str] = set()
        for blob in blobs:
            name = getattr(blob, "name", "") or ""
            if not name or name.endswith("/"):
                continue
            uri = f"gs://{source.bucket}/{name}"
            try:
                rel = compute_relative_object_path(uri, source)
            except ValueError:
                continue
            if not recursive and "/" in rel:
                continue
            if uri not in seen:
                seen.add(uri)
                objects.append(uri)

        objects.sort()
        return objects

    def download_object(self, source_uri: str, destination_path: Path) -> Path:
        bucket_name, object_name = split_gcs_object_uri(source_uri)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(object_name)
        blob.download_to_filename(str(destination_path))
        if not destination_path.exists():
            raise GoogleIngestionError(
                f"GCS SDK download completed, but local file was not created: {destination_path}"
            )
        return destination_path

    def move_object(self, source_uri: str, destination_uri: str) -> str:
        src_bucket_name, src_object_name = split_gcs_object_uri(source_uri)
        dst_bucket_name, dst_object_name = split_gcs_object_uri(destination_uri)

        src_bucket = self.client.bucket(src_bucket_name)
        dst_bucket = self.client.bucket(dst_bucket_name)
        src_blob = src_bucket.blob(src_object_name)

        copied_blob = src_bucket.copy_blob(src_blob, dst_bucket, new_name=dst_object_name)
        if hasattr(copied_blob, "exists") and not copied_blob.exists():
            raise GoogleIngestionError(
                f"Copy verification failed for archive target '{destination_uri}'; "
                f"source object '{source_uri}' was NOT deleted."
            )
        src_blob.delete()
        return destination_uri


def create_gcs_backend(
    backend: Optional[str] = None,
    *,
    gcloud_bin: Optional[str] = None,
    project_id: Optional[str] = None,
    impersonate_service_account: Optional[str] = None,
    credentials_path: Optional[str] = None,
) -> BaseGCSBackend:
    """Instantiate the configured GCS backend (`auto`, `gcloud`, or `sdk`)."""
    normalized = normalize_gcs_backend(backend)
    if normalized == "gcloud":
        return GCloudCLIStorageBackend(
            gcloud_bin=gcloud_bin,
            project_id=project_id,
            impersonate_service_account=impersonate_service_account,
        )
    if normalized == "sdk":
        return GCSSDKStorageBackend(
            project_id=project_id,
            credentials_path=credentials_path,
        )

    # auto: prefer `gcloud storage` CLI when installed, otherwise fall back to Python SDK
    if resolve_gcloud_executable(gcloud_bin):
        return GCloudCLIStorageBackend(
            gcloud_bin=gcloud_bin,
            project_id=project_id,
            impersonate_service_account=impersonate_service_account,
        )
    logger.info(
        "[Google Ingestion] 'gcloud' CLI not found on PATH; falling back to google-cloud-storage SDK."
    )
    return GCSSDKStorageBackend(
        project_id=project_id,
        credentials_path=credentials_path,
    )


# ==============================================================================
# RESULT MODELS
# ==============================================================================


class GCSFileIngestionRecord(BaseModel):
    """Per-file outcome for a single GCS object processed by Google Ingestion."""

    source_uri: str
    relative_path: str
    archive_uri: str
    local_staging_path: Optional[str] = None
    status: Literal[
        "ingested_and_archived",
        "ingested_not_archived",
        "dry_run",
        "skipped_unsupported",
        "skipped_archive_overlap",
        "failed_download",
        "failed_ingestion",
        "failed_archive",
    ]
    archived: bool = False
    document_id: Optional[str] = None
    chunks_count: int = 0
    tables_count: int = 0
    images_count: int = 0
    formulas_count: int = 0
    vectors_count: int = 0
    vector_db: Optional[str] = None
    model_used: Optional[str] = None
    time_taken_seconds: float = 0.0
    error: Optional[str] = None


class GCSIngestionSummary(BaseModel):
    """Aggregated run report for a Google Cloud Storage ingestion & archival batch."""

    status: Literal["success", "partial_success", "dry_run", "no_files", "failed"]
    backend: str
    source_uri: str
    archive_uri: str
    vector_db: Optional[str] = None
    collection: Optional[str] = None
    dry_run: bool = False
    recursive: bool = True
    total_objects_listed: int = 0
    supported_files_found: int = 0
    skipped_files: int = 0
    ingested_files: int = 0
    archived_files: int = 0
    failed_files: int = 0
    total_chunks: int = 0
    total_tables: int = 0
    total_images: int = 0
    total_formulas: int = 0
    total_vectors: int = 0
    duration_seconds: float = 0.0
    records: List[GCSFileIngestionRecord] = Field(default_factory=list)
    errors: Dict[str, str] = Field(default_factory=dict)


# ==============================================================================
# ISOLATED GOOGLE INGESTION ORCHESTRATOR
# ==============================================================================


def _verify_ingestion_succeeded(
    file_summary: Any,
    *,
    verify_vectors_before_archive: bool = True,
) -> None:
    """Validate that a file ingestion result represents a genuine persisted ingestion."""
    if file_summary is None:
        raise GoogleIngestionError("Ingestion returned no summary result.")
    vectors_count = int(getattr(file_summary, "vectors_count", 0) or 0)
    if verify_vectors_before_archive and vectors_count <= 0:
        raise GoogleIngestionError(
            "Ingestion produced 0 indexed vectors (file may be empty or unreadable). "
            "Skipping archive move to protect source data. Pass --allow-empty-archive to override."
        )


def _create_existing_ingestion_stack(
    *,
    vector_db_provider: Optional[str] = None,
    collection_name: Optional[str] = None,
    database_name: Optional[str] = None,
    database_url: Optional[str] = None,
    prefer_fallback: bool = False,
    enable_metadata_prepending: bool = True,
    enable_llm_tagging: bool = True,
) -> Tuple[Any, Any, Any]:
    """Lazily instantiate the existing RAG ingestion workflow without modifying existing modules."""
    from app.ingestion.processor import LangChainIngestionWorkflow
    from app.ingestion.sql_store import MySQLMetadataManager
    from app.ingestion.vector_stores import create_vector_store_manager

    db_mgr = MySQLMetadataManager(
        database_url=database_url,
        database_name=database_name,
    )
    vec_mgr = create_vector_store_manager(
        provider=vector_db_provider,
        collection_name=collection_name,
        prefer_fallback=prefer_fallback,
        ensure_collection_exists=True,
        validate_embeddings=True,
    )
    workflow = LangChainIngestionWorkflow(
        mysql_manager=db_mgr,
        vector_store_manager=vec_mgr,
        prefer_fallback=prefer_fallback,
        collection_name=collection_name,
        enable_metadata_prepending=enable_metadata_prepending,
        enable_llm_tagging=enable_llm_tagging,
    )
    return db_mgr, vec_mgr, workflow


class GoogleCloudIngestionPipeline:
    """Isolated orchestrator that reads GCS files, ingests into RAG stores, and archives successes."""

    def __init__(
        self,
        *,
        source: GCSLocation,
        archive: GCSLocation,
        gcs_backend: BaseGCSBackend,
        supported_extensions: Optional[Sequence[str]] = None,
        recursive: bool = True,
        max_files: Optional[int] = None,
        dry_run: bool = False,
        fail_fast: bool = False,
        verify_vectors_before_archive: bool = True,
        staging_dir: Optional[str] = None,
        keep_staged_files: bool = False,
        vector_db_provider: Optional[str] = None,
        collection_name: Optional[str] = None,
        database_name: Optional[str] = None,
        database_url: Optional[str] = None,
        prefer_fallback: bool = False,
        enable_metadata_prepending: bool = getattr(settings, "ENABLE_METADATA_PREPENDING", True),
        enable_llm_tagging: bool = getattr(settings, "ENABLE_LLM_CHUNK_TAGGING", True),
        ingest_fn: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        if source.bucket == archive.bucket and source.prefix == archive.prefix:
            raise ValueError(
                f"Source ({source.uri}) and archive ({archive.uri}) locations must not be identical."
            )
        self.source = source
        self.archive = archive
        self.gcs_backend = gcs_backend
        self.supported_extensions = get_supported_extensions(supported_extensions)
        self.recursive = recursive
        self.max_files = max_files
        self.dry_run = dry_run
        self.fail_fast = fail_fast
        self.verify_vectors_before_archive = verify_vectors_before_archive
        self.staging_dir = staging_dir
        self.keep_staged_files = keep_staged_files
        self.vector_db_provider = vector_db_provider
        self.collection_name = collection_name
        self.database_name = database_name
        self.database_url = database_url
        self.prefer_fallback = prefer_fallback
        self.enable_metadata_prepending = enable_metadata_prepending
        self.enable_llm_tagging = enable_llm_tagging
        self._injected_ingest_fn = ingest_fn

    def run(self) -> GCSIngestionSummary:
        """Execute discovery, staged ingestion, verification, and structure-preserving archival."""
        start_time = time.time()
        all_objects = self.gcs_backend.list_objects(self.source, recursive=self.recursive)

        records: List[GCSFileIngestionRecord] = []
        eligible_objects: List[Tuple[str, str, str]] = []
        skipped_files = 0

        for obj_uri in all_objects:
            # Skip any object already residing inside the archive location (guards root-level sources)
            if is_inside_location(obj_uri, self.archive):
                skipped_files += 1
                rel = compute_relative_object_path(obj_uri, self.source)
                records.append(
                    GCSFileIngestionRecord(
                        source_uri=obj_uri,
                        relative_path=rel,
                        archive_uri=obj_uri,
                        status="skipped_archive_overlap",
                    )
                )
                continue

            rel = compute_relative_object_path(obj_uri, self.source)
            arch_uri = build_archive_uri(obj_uri, self.source, self.archive)

            if not is_supported_gcs_object(obj_uri, self.supported_extensions):
                skipped_files += 1
                records.append(
                    GCSFileIngestionRecord(
                        source_uri=obj_uri,
                        relative_path=rel,
                        archive_uri=arch_uri,
                        status="skipped_unsupported",
                    )
                )
                continue

            eligible_objects.append((obj_uri, rel, arch_uri))

        if self.max_files is not None:
            eligible_objects = [] if self.max_files <= 0 else eligible_objects[: self.max_files]

        if not eligible_objects:
            logger.info(
                f"[Google Ingestion] No supported files found under '{self.source.folder_uri}'."
            )
            return GCSIngestionSummary(
                status="no_files",
                backend=self.gcs_backend.backend_name,
                source_uri=self.source.uri,
                archive_uri=self.archive.uri,
                vector_db=self.vector_db_provider,
                collection=self.collection_name,
                dry_run=self.dry_run,
                recursive=self.recursive,
                total_objects_listed=len(all_objects),
                supported_files_found=0,
                skipped_files=skipped_files,
                duration_seconds=round(time.time() - start_time, 2),
                records=records,
            )

        if self.dry_run:
            for obj_uri, rel, arch_uri in eligible_objects:
                records.append(
                    GCSFileIngestionRecord(
                        source_uri=obj_uri,
                        relative_path=rel,
                        archive_uri=arch_uri,
                        status="dry_run",
                    )
                )
            return GCSIngestionSummary(
                status="dry_run",
                backend=self.gcs_backend.backend_name,
                source_uri=self.source.uri,
                archive_uri=self.archive.uri,
                vector_db=self.vector_db_provider,
                collection=self.collection_name,
                dry_run=True,
                recursive=self.recursive,
                total_objects_listed=len(all_objects),
                supported_files_found=len(eligible_objects),
                skipped_files=skipped_files,
                duration_seconds=round(time.time() - start_time, 2),
                records=records,
            )

        # Lazily initialize staging directory and ingestion pipeline
        created_temp_dir = False
        if self.staging_dir and str(self.staging_dir).strip():
            staging_root = Path(self.staging_dir).resolve()
            staging_root.mkdir(parents=True, exist_ok=True)
        else:
            staging_root = Path(tempfile.mkdtemp(prefix="google_ingestion_")).resolve()
            created_temp_dir = True

        vec_mgr = None
        workflow = None
        resolved_vector_db = self.vector_db_provider
        resolved_collection = self.collection_name

        try:
            if self._injected_ingest_fn is not None:
                ingest_callable = self._injected_ingest_fn
            else:
                _, vec_mgr, workflow = _create_existing_ingestion_stack(
                    vector_db_provider=self.vector_db_provider,
                    collection_name=self.collection_name,
                    database_name=self.database_name,
                    database_url=self.database_url,
                    prefer_fallback=self.prefer_fallback,
                    enable_metadata_prepending=self.enable_metadata_prepending,
                    enable_llm_tagging=self.enable_llm_tagging,
                )
                resolved_vector_db = getattr(vec_mgr, "provider_name", self.vector_db_provider)
                resolved_collection = getattr(vec_mgr, "collection_name", self.collection_name)
                ingest_callable = workflow.invoke

            ingested_files = 0
            archived_files = 0
            failed_files = 0
            total_chunks = 0
            total_tables = 0
            total_images = 0
            total_formulas = 0
            total_vectors = 0
            errors: Dict[str, str] = {}

            for idx, (obj_uri, rel, arch_uri) in enumerate(eligible_objects, 1):
                file_start = time.time()
                local_path = build_local_staging_path(staging_root, obj_uri, self.source)
                logger.info(
                    f"[Google Ingestion] [{idx}/{len(eligible_objects)}] Processing '{obj_uri}' -> '{arch_uri}'"
                )

                # Step 1: Download from GCS to structured local staging path
                try:
                    self.gcs_backend.download_object(obj_uri, local_path)
                except Exception as exc:
                    err_msg = f"Download failed: {exc}"
                    logger.error(f"[Google Ingestion] {obj_uri}: {err_msg}")
                    failed_files += 1
                    errors[obj_uri] = err_msg
                    records.append(
                        GCSFileIngestionRecord(
                            source_uri=obj_uri,
                            relative_path=rel,
                            archive_uri=arch_uri,
                            local_staging_path=str(local_path),
                            status="failed_download",
                            time_taken_seconds=round(time.time() - file_start, 2),
                            error=err_msg,
                        )
                    )
                    if self.fail_fast:
                        raise
                    continue

                # Step 2: Run existing ingestion workflow and verify persistence
                try:
                    file_summary = ingest_callable(local_path)
                    _verify_ingestion_succeeded(
                        file_summary,
                        verify_vectors_before_archive=self.verify_vectors_before_archive,
                    )
                except Exception as exc:
                    err_msg = f"Ingestion failed: {exc}"
                    logger.error(f"[Google Ingestion] {obj_uri}: {err_msg}")
                    failed_files += 1
                    errors[obj_uri] = err_msg
                    records.append(
                        GCSFileIngestionRecord(
                            source_uri=obj_uri,
                            relative_path=rel,
                            archive_uri=arch_uri,
                            local_staging_path=str(local_path),
                            status="failed_ingestion",
                            time_taken_seconds=round(time.time() - file_start, 2),
                            error=err_msg,
                        )
                    )
                    if not self.keep_staged_files and local_path.exists():
                        try:
                            local_path.unlink()
                        except OSError:
                            pass
                    if self.fail_fast:
                        raise
                    continue

                ingested_files += 1
                chunks_count = int(getattr(file_summary, "chunks_count", 0) or 0)
                tables_count = int(getattr(file_summary, "tables_count", 0) or 0)
                images_count = int(getattr(file_summary, "images_count", 0) or 0)
                formulas_count = int(getattr(file_summary, "formulas_count", 0) or 0)
                vectors_count = int(getattr(file_summary, "vectors_count", 0) or 0)
                doc_id = getattr(file_summary, "document_id", None)
                file_vdb = getattr(file_summary, "vector_db", resolved_vector_db)
                file_model = getattr(file_summary, "model_used", None)

                total_chunks += chunks_count
                total_tables += tables_count
                total_images += images_count
                total_formulas += formulas_count
                total_vectors += vectors_count

                # Step 3: Move successfully ingested object to GCS archive (maintaining folder structure)
                try:
                    self.gcs_backend.move_object(obj_uri, arch_uri)
                    archived_files += 1
                    records.append(
                        GCSFileIngestionRecord(
                            source_uri=obj_uri,
                            relative_path=rel,
                            archive_uri=arch_uri,
                            local_staging_path=str(local_path) if self.keep_staged_files else None,
                            status="ingested_and_archived",
                            archived=True,
                            document_id=doc_id,
                            chunks_count=chunks_count,
                            tables_count=tables_count,
                            images_count=images_count,
                            formulas_count=formulas_count,
                            vectors_count=vectors_count,
                            vector_db=file_vdb,
                            model_used=file_model,
                            time_taken_seconds=round(time.time() - file_start, 2),
                        )
                    )
                    logger.info(
                        f"[Google Ingestion] Ingested & archived '{rel}' "
                        f"({chunks_count} chunks, {vectors_count} vectors) -> '{arch_uri}'."
                    )
                except Exception as exc:
                    err_msg = f"Archive move failed after successful ingestion: {exc}"
                    logger.error(f"[Google Ingestion] {obj_uri}: {err_msg}")
                    failed_files += 1
                    errors[obj_uri] = err_msg
                    records.append(
                        GCSFileIngestionRecord(
                            source_uri=obj_uri,
                            relative_path=rel,
                            archive_uri=arch_uri,
                            local_staging_path=str(local_path) if self.keep_staged_files else None,
                            status="failed_archive",
                            archived=False,
                            document_id=doc_id,
                            chunks_count=chunks_count,
                            tables_count=tables_count,
                            images_count=images_count,
                            formulas_count=formulas_count,
                            vectors_count=vectors_count,
                            vector_db=file_vdb,
                            model_used=file_model,
                            time_taken_seconds=round(time.time() - file_start, 2),
                            error=err_msg,
                        )
                    )
                    if self.fail_fast:
                        raise
                finally:
                    if not self.keep_staged_files and local_path.exists():
                        try:
                            local_path.unlink()
                        except OSError:
                            pass

            if failed_files == 0:
                overall_status: Literal["success", "partial_success", "dry_run", "no_files", "failed"] = "success"
            elif archived_files > 0 or ingested_files > 0:
                overall_status = "partial_success"
            else:
                overall_status = "failed"

            return GCSIngestionSummary(
                status=overall_status,
                backend=self.gcs_backend.backend_name,
                source_uri=self.source.uri,
                archive_uri=self.archive.uri,
                vector_db=resolved_vector_db,
                collection=resolved_collection,
                dry_run=False,
                recursive=self.recursive,
                total_objects_listed=len(all_objects),
                supported_files_found=len(eligible_objects),
                skipped_files=skipped_files,
                ingested_files=ingested_files,
                archived_files=archived_files,
                failed_files=failed_files,
                total_chunks=total_chunks,
                total_tables=total_tables,
                total_images=total_images,
                total_formulas=total_formulas,
                total_vectors=total_vectors,
                duration_seconds=round(time.time() - start_time, 2),
                records=records,
                errors=errors,
            )
        finally:
            if workflow is not None:
                try:
                    workflow.close()
                except Exception:
                    pass
            if vec_mgr is not None:
                try:
                    vec_mgr.close()
                except Exception:
                    pass
            if created_temp_dir and not self.keep_staged_files and staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)


def ingest_from_gcs(
    *,
    source_uri: Optional[str] = None,
    bucket: Optional[str] = None,
    source_prefix: Optional[str] = None,
    archive_uri: Optional[str] = None,
    archive_bucket: Optional[str] = None,
    archive_prefix: Optional[str] = None,
    gcs_backend: Optional[str] = None,
    gcloud_bin: Optional[str] = None,
    project_id: Optional[str] = None,
    impersonate_service_account: Optional[str] = None,
    credentials_path: Optional[str] = None,
    backend_instance: Optional[BaseGCSBackend] = None,
    supported_extensions: Optional[Sequence[str]] = None,
    recursive: Optional[bool] = None,
    max_files: Optional[int] = None,
    dry_run: Optional[bool] = None,
    fail_fast: Optional[bool] = None,
    verify_vectors_before_archive: Optional[bool] = None,
    staging_dir: Optional[str] = None,
    keep_staged_files: Optional[bool] = None,
    vector_db_provider: Optional[str] = None,
    collection_name: Optional[str] = None,
    database_name: Optional[str] = None,
    database_url: Optional[str] = None,
    prefer_fallback: bool = False,
    enable_metadata_prepending: bool = getattr(settings, "ENABLE_METADATA_PREPENDING", True),
    enable_llm_tagging: bool = getattr(settings, "ENABLE_LLM_CHUNK_TAGGING", True),
    ingest_fn: Optional[Callable[[Path], Any]] = None,
) -> GCSIngestionSummary:
    """High-level entry point to run the isolated Google Cloud Storage ingestion & archival flow."""
    source_loc, archive_loc = resolve_gcs_locations(
        source_uri=source_uri,
        bucket=bucket,
        source_prefix=source_prefix,
        archive_uri=archive_uri,
        archive_bucket=archive_bucket,
        archive_prefix=archive_prefix,
    )
    active_backend = backend_instance or create_gcs_backend(
        backend=gcs_backend,
        gcloud_bin=gcloud_bin,
        project_id=project_id,
        impersonate_service_account=impersonate_service_account,
        credentials_path=credentials_path,
    )

    resolved_recursive = (
        recursive
        if recursive is not None
        else getattr(settings, "GOOGLE_INGESTION_RECURSIVE", True)
    )
    resolved_dry_run = (
        dry_run
        if dry_run is not None
        else getattr(settings, "GOOGLE_INGESTION_DRY_RUN", False)
    )
    resolved_fail_fast = (
        fail_fast
        if fail_fast is not None
        else getattr(settings, "GOOGLE_INGESTION_FAIL_FAST", False)
    )
    resolved_verify = (
        verify_vectors_before_archive
        if verify_vectors_before_archive is not None
        else getattr(settings, "GOOGLE_INGESTION_VERIFY_VECTORS_BEFORE_ARCHIVE", True)
    )
    resolved_staging_dir = (
        staging_dir
        if staging_dir is not None
        else getattr(settings, "GOOGLE_INGESTION_STAGING_DIR", "")
    )
    resolved_keep_staged = (
        keep_staged_files
        if keep_staged_files is not None
        else getattr(settings, "GOOGLE_INGESTION_KEEP_STAGED_FILES", False)
    )

    pipeline = GoogleCloudIngestionPipeline(
        source=source_loc,
        archive=archive_loc,
        gcs_backend=active_backend,
        supported_extensions=supported_extensions,
        recursive=resolved_recursive,
        max_files=max_files,
        dry_run=resolved_dry_run,
        fail_fast=resolved_fail_fast,
        verify_vectors_before_archive=resolved_verify,
        staging_dir=resolved_staging_dir or None,
        keep_staged_files=resolved_keep_staged,
        vector_db_provider=vector_db_provider,
        collection_name=collection_name,
        database_name=database_name,
        database_url=database_url,
        prefer_fallback=prefer_fallback,
        enable_metadata_prepending=enable_metadata_prepending,
        enable_llm_tagging=enable_llm_tagging,
        ingest_fn=ingest_fn,
    )
    return pipeline.run()


# ==============================================================================
# CLI PARSER & ENTRYPOINT
# ==============================================================================


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the isolated Google Cloud Storage ingestion & archival script."""
    parser = argparse.ArgumentParser(
        description=(
            "Google Ingestion CLI: Read documents from a Google Cloud Storage folder, "
            "ingest them into the RAG vector DB & SQL metadata store, and move successfully "
            "ingested files to an archive folder preserving the full folder structure."
        )
    )

    # GCS Source & Archive
    gcs_group = parser.add_argument_group("Google Cloud Storage Source & Archive")
    gcs_group.add_argument(
        "--source-uri",
        default=None,
        help="Full GCS source folder URI (e.g. gs://my-bucket/incoming). Overrides --bucket / --source-prefix.",
    )
    gcs_group.add_argument(
        "--bucket", "-b",
        default=None,
        help="GCS source bucket name (defaults to GOOGLE_INGESTION_BUCKET in .env).",
    )
    gcs_group.add_argument(
        "--source-prefix", "--source-folder",
        dest="source_prefix",
        default=None,
        help="Source folder prefix inside --bucket (defaults to GOOGLE_INGESTION_SOURCE_PREFIX, e.g. 'incoming').",
    )
    gcs_group.add_argument(
        "--archive-uri",
        default=None,
        help="Full GCS archive folder URI (e.g. gs://my-bucket/archive). Overrides --archive-bucket / --archive-prefix.",
    )
    gcs_group.add_argument(
        "--archive-bucket",
        default=None,
        help="GCS archive bucket name (defaults to GOOGLE_INGESTION_ARCHIVE_BUCKET or source bucket).",
    )
    gcs_group.add_argument(
        "--archive-prefix", "--archive-folder",
        dest="archive_prefix",
        default=None,
        help="Archive folder prefix inside archive bucket (defaults to GOOGLE_INGESTION_ARCHIVE_PREFIX, e.g. 'archive').",
    )

    # Google Cloud CLI & Auth
    gcp_group = parser.add_argument_group("Google Cloud CLI & Authentication")
    gcp_group.add_argument(
        "--gcs-backend",
        default=None,
        choices=list(SUPPORTED_GCS_BACKENDS),
        help="GCS transport backend: 'auto' (prefer gcloud CLI, fallback to SDK), 'gcloud', or 'sdk'.",
    )
    gcp_group.add_argument(
        "--gcloud-bin",
        default=None,
        help="Path or executable name for gcloud CLI (defaults to GOOGLE_INGESTION_GCLOUD_BIN or 'gcloud').",
    )
    gcp_group.add_argument(
        "--project", "--project-id",
        dest="project_id",
        default=None,
        help="GCP project ID (defaults to GOOGLE_INGESTION_PROJECT_ID / GOOGLE_CLOUD_PROJECT).",
    )
    gcp_group.add_argument(
        "--impersonate-service-account",
        default=None,
        help="Optional service account email passed to gcloud --impersonate-service-account.",
    )
    gcp_group.add_argument(
        "--credentials",
        dest="credentials_path",
        default=None,
        help="Optional service account JSON key file path (used by --gcs-backend sdk).",
    )

    # Vector DB & Ingestion overrides
    ingest_group = parser.add_argument_group("RAG Vector DB & Ingestion Options")
    ingest_group.add_argument(
        "--vector-db", "--provider",
        dest="vector_db",
        default=None,
        choices=["qdrant", "weaviate", "weviate", "both"],
        help="Vector DB override ('qdrant', 'weaviate', or 'both'). Defaults to .env VECTOR_DB_PROVIDER.",
    )
    ingest_group.add_argument(
        "--collection", "-c",
        default=None,
        help="Vector collection override (defaults to QDRANT_COLLECTION / WEAVIATE_COLLECTION in .env).",
    )
    ingest_group.add_argument(
        "--database", "--db",
        dest="database",
        default=None,
        help="MySQL database name override (defaults to MYSQL_DATABASE in .env).",
    )
    ingest_group.add_argument(
        "--db-url",
        default=None,
        help="Explicit SQLAlchemy database URL override (e.g. sqlite:///google_ingestion.db).",
    )
    ingest_group.add_argument("--max-files", "-m", type=int, default=None, help="Maximum supported files to ingest.")
    ingest_group.add_argument(
        "--non-recursive",
        action="store_true",
        help="Only read files directly in the source GCS folder without recursing into subfolders.",
    )
    ingest_group.add_argument("--fallout", action="store_true", help="Use fallback embedding model.")
    ingest_group.add_argument("--no-tagging", action="store_true", help="Disable LLM chunk tagging.")
    ingest_group.add_argument("--no-prepending", action="store_true", help="Disable semantic header prepending.")

    # Execution & Output
    exec_group = parser.add_argument_group("Execution, Staging & Output Options")
    exec_group.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching GCS files and planned archive destinations without ingesting or moving files.",
    )
    exec_group.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately on the first file error instead of continuing with remaining files.",
    )
    exec_group.add_argument(
        "--allow-empty-archive",
        action="store_true",
        help="Allow archiving a file even if ingestion yields 0 vectors (by default requires vectors_count > 0).",
    )
    exec_group.add_argument(
        "--staging-dir",
        default=None,
        help="Optional local staging directory for downloaded files (defaults to an auto-cleaned temp folder).",
    )
    exec_group.add_argument(
        "--keep-staged-files",
        action="store_true",
        help="Retain downloaded local staged files after processing instead of deleting them.",
    )
    exec_group.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout (redirects intermediate logs to stderr).",
    )

    return parser


def _print_summary(summary: GCSIngestionSummary) -> None:
    """Print a structured human-readable report for the Google Ingestion run."""
    print("=" * 74)
    print(" Enterprise Agentic RAG: Google Ingestion (GCS -> Vector DB -> Archive)")
    print("=" * 74)
    print(f" Status:             {summary.status.upper()}")
    print(f" GCS Backend:        {summary.backend}")
    print(f" Source Location:    {summary.source_uri}")
    print(f" Archive Location:   {summary.archive_uri}")
    if summary.vector_db:
        print(f" Vector DB:          {summary.vector_db}")
    if summary.collection:
        print(f" Collection:         {summary.collection}")
    print(f" Recursive:          {summary.recursive}")
    print(f" Dry Run:            {summary.dry_run}")
    print("-" * 74)
    print(f" Objects Listed:     {summary.total_objects_listed}")
    print(f" Supported Files:    {summary.supported_files_found}")
    print(f" Skipped Files:      {summary.skipped_files}")
    print(f" Ingested Files:     {summary.ingested_files}")
    print(f" Archived Files:     {summary.archived_files}")
    print(f" Failed Files:       {summary.failed_files}")
    print(
        f" Totals:             {summary.total_chunks} chunks | {summary.total_vectors} vectors | "
        f"{summary.total_tables}T / {summary.total_images}I / {summary.total_formulas}F"
    )
    print(f" Duration:           {summary.duration_seconds}s")

    if summary.records:
        print("-" * 74)
        for rec in summary.records:
            arrow = f"{rec.relative_path} -> {rec.archive_uri}"
            if rec.error:
                print(f" [{rec.status.upper()}] {arrow} | ERROR: {rec.error}")
            else:
                print(f" [{rec.status.upper()}] {arrow}")

    print("=" * 74)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for isolated Google Cloud Storage ingestion & archival."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    stdout_ctx = (
        contextlib.redirect_stdout(sys.stderr)
        if args.json_output
        else contextlib.nullcontext()
    )
    try:
        with stdout_ctx:
            summary = ingest_from_gcs(
                source_uri=args.source_uri,
                bucket=args.bucket,
                source_prefix=args.source_prefix,
                archive_uri=args.archive_uri,
                archive_bucket=args.archive_bucket,
                archive_prefix=args.archive_prefix,
                gcs_backend=args.gcs_backend,
                gcloud_bin=args.gcloud_bin,
                project_id=args.project_id,
                impersonate_service_account=args.impersonate_service_account,
                credentials_path=args.credentials_path,
                recursive=False if args.non_recursive else None,
                max_files=args.max_files,
                dry_run=True if args.dry_run else None,
                fail_fast=True if args.fail_fast else None,
                verify_vectors_before_archive=False if args.allow_empty_archive else None,
                staging_dir=args.staging_dir,
                keep_staged_files=True if args.keep_staged_files else None,
                vector_db_provider=args.vector_db,
                collection_name=args.collection,
                database_name=args.database,
                database_url=args.db_url,
                prefer_fallback=args.fallout,
                enable_metadata_prepending=not args.no_prepending,
                enable_llm_tagging=not args.no_tagging,
            )
    except Exception as exc:
        if args.json_output:
            print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        else:
            print(f"\n[ERROR] Google Ingestion failed: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(summary.model_dump(), indent=2))
    else:
        _print_summary(summary)

    return 1 if summary.failed_files > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
