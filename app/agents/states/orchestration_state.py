"""Refined LangGraph orchestration and downstream handoff state schemas.

Separates orchestration-lifecycle concerns from `EntryPointState`:
- `AggregatedHandoffState`: Clean, refined state produced after parallel
  `retrieve_user_profile` + `retrieve_evaluation` succeed and handed off to
  the next downstream RAG / agent node (e.g., retrieval or `Curriculum`).
- `OrchestrationState`: LangGraph `StateGraph` working state extending
  `EntryPointState` with minimal guardrail, parallel-retrieval, normalized
  `WorkflowError`, and `handoff_state` tracking.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.agents.states.entry_state import EntryPointState, ExtractedContextEntities
from app.agents.states.error_state import OrchestrationStatus, WorkflowError
from app.agents.states.user_state import UserState


def _merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Merge per-guardrail verdict dicts across sequential LangGraph nodes."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class AggregatedHandoffState(BaseModel):
    """Refined, aggregated state handed off from orchestration to the next downstream node.

    What: Carries the hydrated `UserState` (from `retrieve_user_profile` with
        deduplicated active evaluations merged from `retrieve_evaluation`) plus
        the cleaned, formulated, entity-extracted, and decomposed query context—
        free of internal guardrail, config-validation, or error-tracking noise.
    Who: Produced by `aggregate_user_context` in `graph.py` and consumed by
        downstream retrieval, reranking, or `Curriculum` nodes.
    """

    model_config = ConfigDict(validate_assignment=True)

    user_state: UserState = Field(
        ...,
        description="Validated UserState hydrated by retrieve_user_profile with merged active evaluations.",
    )
    raw_query: str = Field(default="", description="Original user query.")
    cleaned_query: str = Field(default="", description="Deterministically cleaned query.")
    formulated_query: str = Field(default="", description="Standalone retrieval-ready query.")
    decomposed_queries: list[str] = Field(
        default_factory=list,
        description="Unique atomic sub-queries for downstream retrieval fan-out.",
    )
    extracted_entities: ExtractedContextEntities = Field(
        default_factory=ExtractedContextEntities,
        description="Structured Layer 1/2/3 context entities extracted from the query.",
    )
    metadata_filters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Flattened vector-store hard filter dictionary from extracted_entities.",
    )
    conversation_history: list[str] = Field(
        default_factory=list,
        description="Recent conversation turns carried forward for downstream synthesis.",
    )


class OrchestrationState(EntryPointState):
    """LangGraph working state for the guardrails + parallel-retrieval orchestration flow.

    Inherits `EntryPointState` (so `retrieve_user_profile` populates `user_state: UserState`
    directly and callers may pass `EntryPointState` as input) while keeping orchestration
    control, normalized `WorkflowError` records, and the refined `handoff_state` out of
    `EntryPointState`.
    """

    model_config = ConfigDict(validate_assignment=True)

    # Parallel retrieval branch output (disjoint from `user_state` for concurrent execution).
    retrieved_evaluations: list[str] = Field(
        default_factory=list,
        description="Active (non-deprecated) evaluation strings fetched by retrieve_evaluation.",
    )

    # Guardrail & runtime config verification outcomes.
    config_valid: bool = Field(
        default=False,
        description="True once RunnableConfig and user_id pass the LLMRails config-validation action.",
    )
    guardrail_passed: bool = Field(
        default=False,
        description="True once config validation and intent, jailbreak, and off-topic guardrails pass.",
    )
    guardrail_results: Annotated[Dict[str, Dict[str, Any]], _merge_dicts] = Field(
        default_factory=dict,
        description="Accumulated per-rail verdicts keyed by canonical rail name.",
    )

    # Centralized, normalized error tracking (reducer-safe for parallel branches).
    errors: Annotated[list[WorkflowError], operator.add] = Field(
        default_factory=list,
        description="Normalized WorkflowError records accumulated across workflow stages.",
    )
    last_error: Optional[WorkflowError] = Field(
        default=None,
        description="Primary normalized WorkflowError when the workflow halts early.",
    )
    final_response: Optional[str] = Field(
        default=None,
        description="Safe refusal or fallback message returned when orchestration halts early.",
    )
    orchestration_status: OrchestrationStatus = Field(
        default="pending",
        description="Workflow lifecycle status.",
    )

    # Refined aggregated output ready for the next downstream node.
    handoff_state: Optional[AggregatedHandoffState] = Field(
        default=None,
        description="Refined AggregatedHandoffState produced by aggregate_user_context for downstream nodes.",
    )

    # Downstream LLM synthesis inputs & response metadata (populated via LiteLLMGateway).
    retrieved_context: str = Field(
        default="",
        description="Hydrated retrieval context supplied to the LLM gateway for grounded generation.",
    )
    system_prompt_name: str = Field(
        default="rag_system",
        description="Named system prompt template in app.prompt_config used for generation.",
    )
    user_prompt_name: str = Field(
        default="rag_answer",
        description="Named user prompt template in app.prompt_config used for generation.",
    )
    prompt_variables: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional custom template variables forwarded to prompt_config rendering.",
    )
    llm_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Execution metadata returned by LiteLLMGateway (model, deployment ID, fallback, usage).",
    )
    structured_response: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Validated structured output serialized as a dictionary when response_schema is configured.",
    )


__all__ = [
    "AggregatedHandoffState",
    "OrchestrationState",
]
