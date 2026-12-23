"""Centralized, normalized error schema and reporting utility for RAG orchestration.

Every workflow failure—across config/payload validation, NeMo guardrails, entry
preprocessing, and parallel profile/evaluation retrieval—is normalized into a
single `WorkflowError` structure and persisted uniformly via `report_workflow_errors`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)


OrchestrationStatus = Literal[
    "pending",
    "config_failed",
    "guardrail_failed",
    "entry_failed",
    "retrieval_failed",
    "generation_failed",
    "completed",
]

ErrorStage = Literal[
    "config_validation",
    "guardrail",
    "entry_point",
    "retrieval",
    "generation",
    "unknown",
]

_SENSITIVE_FIELD_MARKERS = ("jwt", "token", "secret", "password", "api_key", "authorization")


class WorkflowError(BaseModel):
    """Uniform, normalized error payload shared by every node in the RAG workflow."""

    model_config = ConfigDict(validate_assignment=True)

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC ISO-8601 timestamp when the error was recorded.",
    )
    level: Literal["ERROR", "WARNING"] = Field(
        default="ERROR",
        description="Log severity level.",
    )
    stage: ErrorStage = Field(
        default="unknown",
        description="Normalized pipeline stage ('config_validation', 'guardrail', 'entry_point', 'retrieval').",
    )
    source: str = Field(
        ...,
        description="Canonical node or guardrail name that originated the failure.",
    )
    code: str = Field(
        default="workflow_error",
        description="Machine-readable normalized error or category code.",
    )
    message: str = Field(
        ...,
        description="Human-readable safe error description (never includes raw secrets).",
    )
    thread_id: Optional[str] = Field(
        default=None,
        description="LangGraph RunnableConfig thread_id for traceability.",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="User identifier from the incoming request payload, if provided.",
    )
    orchestration_status: OrchestrationStatus = Field(
        default="guardrail_failed",
        description="Workflow lifecycle status resulting from this error.",
    )
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="Structured, sanitized stage metadata (missing keys, matched rules, exception type, query preview).",
    )

    def to_log_dict(self) -> Dict[str, Any]:
        """Serialize into the canonical JSON-safe dictionary written to `error.log`."""
        return self.model_dump(mode="json")


def _extract_safe_thread_id(config: Optional[RunnableConfig]) -> Optional[str]:
    if not isinstance(config, Mapping):
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    raw = configurable.get("thread_id")
    return str(raw).strip() if raw is not None and str(raw).strip() else None


def _sanitize_details(details: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Strip any accidental raw secret values from error details before logging."""
    if not details:
        return {}
    sanitized: Dict[str, Any] = {}
    for key, val in details.items():
        key_str = str(key)
        key_lower = key_str.lower()
        # Preserve safe key-name lists (e.g. 'missing_config_keys'), redact raw secret values.
        if (
            any(marker in key_lower for marker in _SENSITIVE_FIELD_MARKERS)
            and not key_lower.endswith(("_keys", "_fields", "_names"))
        ):
            sanitized[key_str] = "[REDACTED]"
        elif isinstance(val, Mapping):
            sanitized[key_str] = _sanitize_details(val)
        else:
            sanitized[key_str] = val
    return sanitized


def build_workflow_error(
    *,
    stage: ErrorStage,
    source: str,
    code: str,
    message: str,
    orchestration_status: OrchestrationStatus,
    config: Optional[RunnableConfig] = None,
    thread_id: Optional[str] = None,
    user_id: Optional[str] = None,
    level: Literal["ERROR", "WARNING"] = "ERROR",
    details: Optional[Mapping[str, Any]] = None,
) -> WorkflowError:
    """Factory that normalizes any node failure into the canonical `WorkflowError` structure."""
    resolved_tid = thread_id or _extract_safe_thread_id(config)
    return WorkflowError(
        level=level,
        stage=stage,
        source=str(source).strip() or "unknown",
        code=str(code).strip() or "workflow_error",
        message=str(message).strip() or f"Workflow failure in {source}.",
        thread_id=resolved_tid,
        user_id=(str(user_id).strip() if user_id is not None and str(user_id).strip() else None),
        orchestration_status=orchestration_status,
        details=_sanitize_details(details),
    )


def report_workflow_errors(
    errors: Sequence[WorkflowError],
    *,
    error_log_path: Path,
) -> List[WorkflowError]:
    """Emit all normalized `WorkflowError` entries to the structured logger and `error.log`."""
    normalized: List[WorkflowError] = [
        err if isinstance(err, WorkflowError) else WorkflowError.model_validate(err)
        for err in errors
    ]
    if not normalized:
        return []

    error_log_path.parent.mkdir(parents=True, exist_ok=True)
    with error_log_path.open("a", encoding="utf-8") as fh:
        for err in normalized:
            logger.error(
                f"[{err.stage}:{err.source}] ({err.code}, status={err.orchestration_status}, "
                f"thread_id={err.thread_id}, user_id={err.user_id}): {err.message}"
            )
            fh.write(json.dumps(err.to_log_dict(), ensure_ascii=False) + "\n")
    return normalized


__all__ = [
    "OrchestrationStatus",
    "ErrorStage",
    "WorkflowError",
    "build_workflow_error",
    "report_workflow_errors",
]
