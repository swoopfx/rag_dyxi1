"""LangGraph state schemas for the EntryPoint preprocessing and routing flow.

Defines:
- `ExtractedContextEntities`: Structured context entities and Layer 2/Layer 3
  retrieval filters extracted from a formulated user query.
- `QueryFormulationResult`: Structured LLM output schema for query cleaning
  and standalone formulation.
- `QueryDecompositionResult`: Structured LLM output schema for breaking one
  formulated query into unique atomic sub-queries.
- `EntryPointState`: Root Pydantic LangGraph state shared across every node
  inside `EntryPoint`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.agents.states.error_state import ErrorStage, OrchestrationStatus, WorkflowError
from app.agents.states.user_state import UserState


def _merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Merge per-guardrail result dictionaries across sequential LangGraph nodes."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class ExtractedContextEntities(BaseModel):
    """Structured context entities and retrieval filters extracted from a user query.

    What: Captures Layer 2 hard-filter fields (`age_band`, `neurotypes`,
        `cognitive_domains`, `support_focus`, `audience`, `doc_type`, `category`),
        Layer 3 traceability entities (`entities`, `evidence_source`), Layer 1
        `domain_terminology`, and situational `constraints`.
    Who: Populated by `EntryPoint.extract_context_entities` and consumed by
        downstream vector/MySQL retrieval nodes via `to_metadata_filters()`.
    """

    model_config = ConfigDict(validate_assignment=True)

    # Layer 2 structured metadata filters used for hard filtering in Qdrant/Weaviate.
    age_band: Optional[str] = Field(
        default=None,
        description="Normalized developmental age range if mentioned (e.g. '2-6', '4-8', '6-12').",
    )
    neurotypes: list[str] = Field(
        default_factory=list,
        description="Neurodevelopmental profiles referenced in the query (e.g. ['Autism', 'ADHD']).",
    )
    cognitive_domains: list[str] = Field(
        default_factory=list,
        description="Cognitive or neurodevelopmental domains referenced (e.g. ['Working Memory', 'Tactile Processing']).",
    )
    support_focus: Optional[str] = Field(
        default=None,
        description="Primary pedagogical or support focus (e.g. 'Scaffolding', 'Process Art', 'Sensory Accommodation').",
    )
    audience: Optional[str] = Field(
        default=None,
        description="Intended audience inferred from the query ('Caregiver', 'Educator', 'Clinician', or 'Researcher').",
    )
    doc_type: Optional[str] = Field(
        default=None,
        description="Target document classification if explicitly requested (e.g. 'Caregiver Guide', 'Clinical Guideline').",
    )
    category: Optional[str] = Field(
        default=None,
        description="Primary domain category (e.g. 'Sensory Regulation', 'Executive Function').",
    )

    # Layer 3 named entities & authoritative references for traceability/boosting.
    entities: list[str] = Field(
        default_factory=list,
        description="Specific named entities such as theorists, organizations, assessments, or frameworks.",
    )
    evidence_source: Optional[str] = Field(
        default=None,
        description="Authoritative source or guideline referenced (e.g. 'NAEYC', 'CDC Act Early').",
    )

    # Layer 1 semantic concepts and practical query constraints.
    domain_terminology: list[str] = Field(
        default_factory=list,
        description="Domain-specific concepts extracted to enrich semantic/BM25 retrieval.",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Situational or environmental constraints (e.g. 'classroom', 'home', 'non-speaking').",
    )

    def to_metadata_filters(self) -> Dict[str, Any]:
        """Convert extracted Layer 2/3 attributes into a vector-store filter dictionary.

        What: Collects all populated filter fields (excluding empty values and the
            generic `'General'` category) into a flat dictionary.
        Who: Called by downstream retrieval nodes and `retrieve_similar_chunks()`
            to apply hard metadata filtering in Qdrant or Weaviate.
        """
        filters: Dict[str, Any] = {}
        if self.age_band:
            filters["age_band"] = self.age_band
        if self.neurotypes:
            filters["neurotypes"] = list(self.neurotypes)
        if self.cognitive_domains:
            filters["cognitive_domains"] = list(self.cognitive_domains)
        if self.support_focus:
            filters["support_focus"] = self.support_focus
        if self.audience:
            filters["audience"] = self.audience
        if self.doc_type:
            filters["doc_type"] = self.doc_type
        if self.category and self.category != "General":
            filters["category"] = self.category
        if self.entities:
            filters["entities"] = list(self.entities)
        if self.evidence_source:
            filters["evidence_source"] = self.evidence_source
        return filters


class QueryFormulationResult(BaseModel):
    """Structured LLM response schema for query cleaning and standalone formulation.

    What: Validates the rewritten `formulated_query` and optional `rationale`
        returned by Gemini JSON generation.
    Who: Passed as `response_schema` by `EntryPoint.clean_and_formulate_query`
        when invoking `EntryPoint._invoke_structured_llm`.
    """

    formulated_query: str = Field(
        ...,
        description="Clear, standalone, retrieval-ready query preserving clinical and educational terms.",
    )
    rationale: str = Field(
        default="",
        description="Brief note explaining any ambiguity resolution or normalization applied.",
    )


class QueryDecompositionResult(BaseModel):
    """Structured LLM response schema for splitting one query into unique sub-queries.

    What: Holds the deduplicated `unique_queries` list and a boolean `is_compound`
        flag indicating whether the source query contained multiple sub-intents.
    Who: Passed as `response_schema` by `EntryPoint.decompose_query` when
        invoking `EntryPoint._invoke_structured_llm`.
    """

    unique_queries: list[str] = Field(
        default_factory=list,
        description="Deduplicated list of atomic, self-contained queries derived from the single formulated query.",
    )
    is_compound: bool = Field(
        default=False,
        description="True when the input query contained multiple distinct sub-questions or intents.",
    )


class AggregatedUserContext(BaseModel):
    """Unified state aggregating parallel user profile + active evaluation retrieval with query prep.

    What: Combines the hydrated `UserState` (with deduplicated `active_evaluations`
        merged from both `retrieve_user_profile` and `retrieve_evaluation`), the
        deduplicated `evaluations` list, and preprocessed query fields from
        `process_entry_point`.
    Who: Produced by the `aggregate_user_context` fan-in node in `graph.py` right
        before `END`.
    """

    model_config = ConfigDict(validate_assignment=True)

    user_state: UserState = Field(
        ...,
        description="Validated UserState containing merged, deduplicated active evaluations.",
    )
    evaluations: list[str] = Field(
        default_factory=list,
        description="Deduplicated list of active (non-deprecated) user evaluation strings.",
    )
    cleaned_query: str = Field(default="", description="Cleaned standalone query text.")
    formulated_query: str = Field(default="", description="Formulated retrieval query.")
    extracted_entities: ExtractedContextEntities = Field(
        default_factory=ExtractedContextEntities,
        description="Structured context entities and Layer 2/3 metadata filters.",
    )
    decomposed_queries: list[str] = Field(
        default_factory=list,
        description="Unique atomic sub-queries ready for downstream retrieval.",
    )
    metadata_filters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Flattened vector-store metadata filter dictionary derived from extracted_entities.",
    )


class EntryPointState(BaseModel):
    """Root LangGraph state shared across all `EntryPoint` preprocessing nodes.

    What: Carries incoming request inputs (`user_id`, `raw_query`,
        `conversation_history`), the hydrated `user_state`, the `cleaned_query`
        and `formulated_query`, `extracted_entities`, `decomposed_queries`, and
        non-fatal `node_errors`.
    Who: Instantiated by the graph caller or `EntryPoint.run()`, read and updated
        sequentially by each node inside `EntryPoint`, and handed off to
        downstream retrieval/generation LangGraph subgraphs.
    """

    model_config = ConfigDict(validate_assignment=True)

    # --- Caller / Request Inputs ---
    user_id: Optional[str] = Field(
        default=None,
        description="Identifier of the user whose profile should be fetched from the backend endpoint.",
    )
    auth_token: Optional[str] = Field(
        default=None,
        exclude=True,
        description="Optional bearer token forwarded to the user profile endpoint (excluded from serialization).",
    )
    raw_query: str = Field(
        default="",
        description="Original unmodified user query received at the entry point of the LangGraph flow.",
    )
    conversation_history: list[str] = Field(
        default_factory=list,
        description="Optional recent conversation turns used to resolve pronouns during query formulation.",
    )

    # --- Node 1 Output: User Profile Retrieval ---
    user_state: Optional[UserState] = Field(
        default=None,
        description="Validated UserState hydrated from the user profile endpoint.",
    )
    retrieved_evaluations: list[str] = Field(
        default_factory=list,
        description="Active (non-deprecated) evaluation strings retrieved in parallel by retrieve_evaluation.",
    )
    aggregated_result: Optional[AggregatedUserContext] = Field(
        default=None,
        description="Aggregated user profile, active evaluations, and preprocessed query context.",
    )

    # --- Node 2 Output: Query Cleaning & Formulation ---
    cleaned_query: str = Field(
        default="",
        description="Deterministically normalized query with noise, extra whitespace, and filler removed.",
    )
    formulated_query: str = Field(
        default="",
        description="Standalone, well-formed query ready for entity extraction and decomposition.",
    )

    # --- Node 3 Output: Context Entity Extraction ---
    extracted_entities: ExtractedContextEntities = Field(
        default_factory=ExtractedContextEntities,
        description="Context entities and Layer 2/3 metadata filters extracted from the formulated query.",
    )

    # --- Node 4 Output: Query Decomposition ---
    decomposed_queries: list[str] = Field(
        default_factory=list,
        description="Unique, non-overlapping sub-queries broken down from the single formulated query.",
    )

    # --- Diagnostics & Centralized Normalized Errors ---
    # Annotated with operator.add so parallel or sequential nodes append safely without conflicts.
    node_errors: Annotated[list[str], operator.add] = Field(
        default_factory=list,
        description="Accumulated non-fatal errors or fallback notices recorded by entry nodes.",
    )
    errors: Annotated[list[WorkflowError], operator.add] = Field(
        default_factory=list,
        description="Normalized, uniform WorkflowError records accumulated across workflow stages.",
    )
    last_error: Optional[WorkflowError] = Field(
        default=None,
        description="Primary normalized WorkflowError that caused the workflow to halt, if any.",
    )

    # --- Orchestration Config Validation & Guardrails ---
    config_valid: bool = Field(
        default=False,
        description="True once RunnableConfig validation passes via the LLMRails config-validation action.",
    )
    validated_config_keys: list[str] = Field(
        default_factory=list,
        description="Non-secret names of RunnableConfig keys verified before query guardrails execute.",
    )
    missing_config_keys: list[str] = Field(
        default_factory=list,
        description="Required or sensitive RunnableConfig key names that were missing or invalid.",
    )
    missing_payload_fields: list[str] = Field(
        default_factory=list,
        description="Required incoming query payload fields (e.g. 'user_id') that were missing or empty.",
    )
    config_validation_error: Optional[str] = Field(
        default=None,
        description="Safe validation error summary when RunnableConfig validation fails (never includes secret values).",
    )
    guardrail_passed: bool = Field(
        default=False,
        description="True only after config validation and intent, jailbreak, and off-topic guardrails all pass.",
    )
    failed_guardrail: Optional[str] = Field(
        default=None,
        description="Canonical name of the guardrail or validation rail that halted orchestration, if any.",
    )
    guardrail_error: Optional[str] = Field(
        default=None,
        description="Error or refusal rationale recorded when a guardrail fails.",
    )
    guardrail_results: Annotated[Dict[str, Dict[str, Any]], _merge_dicts] = Field(
        default_factory=dict,
        description="Accumulated per-rail verdict payloads keyed by canonical guardrail name.",
    )
    final_response: Optional[str] = Field(
        default=None,
        description="Safe refusal or short-circuit response returned when a guardrail halts the workflow.",
    )
    orchestration_status: OrchestrationStatus = Field(
        default="pending",
        description="Overall orchestration workflow lifecycle status.",
    )
