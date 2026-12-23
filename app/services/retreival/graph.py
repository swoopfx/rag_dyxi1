"""LangGraph Guardrails Orchestration Workflow using `LLMRails(rails_config)` and `LiteLLMGateway`.

Consumes NVIDIA NeMo Guardrails YAML/Colang configurations directly from
`app/guardrails/nemo/nemo_config/` via `app.guardrails.nemo.load_rails`, runs
`retrieve_user_profile` (populating `user_state: UserState`) and
`retrieve_evaluation` in parallel after `process_entry_point`, aggregates them
into the refined `AggregatedHandoffState`, invokes `LiteLLMGateway` (primary
`gemini/gemini-3.5-flash-lite` with `least-busy` fallback routing across
`gpt-6-luna` and `deepseek/deepseek-v4-flash`, rendered from `app.prompt_config`)
to generate the final response, and routes every config, guardrail, retrieval,
or generation failure through one centralized, normalized `WorkflowError`
reporting node:

    START
      -> validate_config      (LLMRails action: validate_runnable_config)
         |-- fail -> log_workflow_error -> END
         `-- pass -> check_intent       (LLMRails action: check_user_intent)
                       |-- fail -> log_workflow_error -> END
                       `-- pass -> check_jailbreak   (LLMRails action: detect_jailbreak_attempt)
                                     |-- fail -> log_workflow_error -> END
                                     `-- pass -> check_off_topic  (LLMRails action: check_topic_relevance)
                                                   |-- fail -> log_workflow_error -> END
                                                   `-- pass -> process_entry_point
                                                                 |-- (parallel) -> retrieve_user_profile --┐
                                                                 `-- (parallel) -> retrieve_evaluation   --┼-> verify_retrievals
                                                                                                                  |-- fail -> log_workflow_error -> END
                                                                                                                  `-- pass -> aggregate_user_context
                                                                                                                                -> generate_response (LiteLLMGateway)
                                                                                                                                     |-- fail -> log_workflow_error -> END
                                                                                                                                     `-- pass -> END
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Union

from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.runnables.graph import MermaidDrawMethod
from langgraph.graph import END, START, StateGraph
from nemoguardrails import LLMRails

from app.agents.nodes.entry import EntryPoint
from app.agents.states.entry_state import EntryPointState
from app.agents.states.error_state import (
    WorkflowError,
    build_workflow_error,
    report_workflow_errors,
)
from app.agents.states.orchestration_state import (
    AggregatedHandoffState,
    OrchestrationState,
)
from app.agents.states.user_state import UserState
from app.guardrails.nemo import NEMO_CONFIG_DIR, arun_rails, load_rails, run_rails
from app.services.gateway.litellm import (
    LiteLLMGateway,
    RAGStructuredResponse,
    StructuredOutputMethod,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ERROR_LOG_PATH = PROJECT_ROOT / "error.log"
DEFAULT_GRAPH_IMAGE_PATH = PROJECT_ROOT / "rag_orchestration_graph.png"

NODE_VALIDATE_CONFIG = "validate_config"
NODE_CHECK_INTENT = "check_intent"
NODE_CHECK_JAILBREAK = "check_jailbreak"
NODE_CHECK_OFF_TOPIC = "check_off_topic"
NODE_PROCESS_ENTRY_POINT = "process_entry_point"
NODE_RETRIEVE_USER_PROFILE = "retrieve_user_profile"
NODE_RETRIEVE_EVALUATION = "retrieve_evaluation"
NODE_VERIFY_RETRIEVALS = "verify_retrievals"
NODE_AGGREGATE_USER_CONTEXT = "aggregate_user_context"
NODE_GENERATE_RESPONSE = "generate_response"
NODE_LOG_WORKFLOW_ERROR = "log_workflow_error"
NODE_LOG_GUARDRAIL_ERROR = NODE_LOG_WORKFLOW_ERROR


def _coerce_state(
    state: Union[OrchestrationState, EntryPointState, Mapping[str, Any]],
) -> OrchestrationState:
    if isinstance(state, OrchestrationState):
        return state
    if isinstance(state, EntryPointState):
        data = state.model_dump()
        if state.auth_token is not None:
            data["auth_token"] = state.auth_token
        return OrchestrationState.model_validate(data)
    return OrchestrationState.model_validate(dict(state))


def _extract_query(state: EntryPointState) -> str:
    return (state.formulated_query or state.cleaned_query or state.raw_query or "").strip()


def _extract_payload(state: EntryPointState) -> Dict[str, Any]:
    return {
        "user_id": state.user_id,
        "raw_query": state.raw_query,
        "cleaned_query": state.cleaned_query,
        "formulated_query": state.formulated_query,
    }


def _dedup_preserve_order(items: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for raw in items:
        clean = str(raw or "").strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def load_nemo_rails(
    *,
    nemo_config_dir: Path = NEMO_CONFIG_DIR,
    required_sensitive_keys: Sequence[str] = (),
    strict_jwt_format: Optional[bool] = None,
) -> Dict[str, LLMRails]:
    """Instantiate the four `LLMRails(rails_config)` engines directly from `nemo_config/`."""
    return {
        "config_validation": load_rails(
            "config_validation",
            nemo_config_dir=nemo_config_dir,
            required_sensitive_keys=required_sensitive_keys,
            strict_jwt_format=strict_jwt_format,
        ),
        "intent_check": load_rails("intent_check", nemo_config_dir=nemo_config_dir),
        "jailbreak_control": load_rails("jailbreak_control", nemo_config_dir=nemo_config_dir),
        "off_topic_control": load_rails("off_topic_control", nemo_config_dir=nemo_config_dir),
    }


def build_orchestration_graph(
    *,
    nemo_config_dir: Path = NEMO_CONFIG_DIR,
    required_sensitive_keys: Sequence[str] = (),
    strict_jwt_format: Optional[bool] = None,
    entry_point: Optional[EntryPoint] = None,
    run_entry_point: bool = True,
    llm_gateway: Optional[LiteLLMGateway] = None,
    run_llm_generation: Optional[bool] = None,
    system_prompt_name: Optional[str] = None,
    user_prompt_name: Optional[str] = None,
    response_schema: Optional[Any] = None,
    structured_output_method: StructuredOutputMethod = "json_schema",
    error_log_path: Optional[Union[str, Path]] = None,
) -> StateGraph:
    """Build the LangGraph `StateGraph(OrchestrationState)` backed by `LLMRails` and `LiteLLMGateway`."""
    rails_map = load_nemo_rails(
        nemo_config_dir=nemo_config_dir,
        required_sensitive_keys=required_sensitive_keys,
        strict_jwt_format=strict_jwt_format,
    )
    entry = entry_point or EntryPoint()
    gateway = llm_gateway or LiteLLMGateway(
        system_prompt_name=system_prompt_name or "rag_system",
        user_prompt_name=user_prompt_name or "rag_answer",
    )
    should_run_llm = (
        bool(run_llm_generation)
        if run_llm_generation is not None
        else (
            llm_gateway is not None
            or (entry.use_llm and gateway.has_configured_credentials())
        )
    )
    log_path = Path(error_log_path) if error_log_path is not None else DEFAULT_ERROR_LOG_PATH

    def _config_state_update(
        cur: OrchestrationState,
        verdict: Dict[str, Any],
        config: Optional[RunnableConfig],
    ) -> Dict[str, Any]:
        meta = verdict.get("metadata") or {}
        missing_keys = list(meta.get("missing_keys") or []) + list(meta.get("invalid_keys") or [])
        missing_payload = list(meta.get("missing_payload_fields") or [])
        results = {"config_validation": verdict}

        if verdict.get("blocked"):
            reason = str(verdict.get("reason") or "Configuration or user payload validation failed.")
            err = build_workflow_error(
                stage="config_validation",
                source="config_validation",
                code=str(verdict.get("category") or "invalid_runnable_config"),
                message=reason,
                orchestration_status="config_failed",
                config=config,
                user_id=cur.user_id,
                details={
                    "missing_config_keys": missing_keys,
                    "missing_payload_fields": missing_payload,
                    "matched_rules": list(verdict.get("matched_rules") or []),
                    "query_preview": _extract_query(cur)[:200],
                },
            )
            return {
                "config_valid": False,
                "guardrail_passed": False,
                "guardrail_results": results,
                "final_response": verdict.get("response") or None,
                "orchestration_status": "config_failed",
                "errors": [err],
                "last_error": err,
                "node_errors": [f"config_validation: {reason}"],
            }
        return {
            "config_valid": True,
            "guardrail_results": results,
        }

    def _query_state_update(
        cur: OrchestrationState,
        rail_key: str,
        verdict: Dict[str, Any],
        config: Optional[RunnableConfig],
        *,
        is_final_rail: bool = False,
    ) -> Dict[str, Any]:
        results = {rail_key: verdict}
        if verdict.get("blocked"):
            reason = str(verdict.get("reason") or f"Blocked by {rail_key}.")
            err = build_workflow_error(
                stage="guardrail",
                source=rail_key,
                code=str(verdict.get("category") or "guardrail_blocked"),
                message=reason,
                orchestration_status="guardrail_failed",
                config=config,
                user_id=cur.user_id,
                details={
                    "matched_rules": list(verdict.get("matched_rules") or []),
                    "query_preview": _extract_query(cur)[:200],
                },
            )
            return {
                "guardrail_passed": False,
                "guardrail_results": results,
                "final_response": verdict.get("response") or None,
                "orchestration_status": "guardrail_failed",
                "errors": [err],
                "last_error": err,
                "node_errors": [f"{rail_key}: {reason}"],
            }
        update: Dict[str, Any] = {"guardrail_results": results}
        if is_final_rail:
            update["guardrail_passed"] = True
        return update

    def _validate_config_sync(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        cur = _coerce_state(state)
        verdict = run_rails(
            rails_map["config_validation"],
            _extract_query(cur) or "validate_config",
            rail_name="config_validation",
            config=config,
            payload=_extract_payload(cur),
        )
        return _config_state_update(cur, verdict, config)

    async def _validate_config_async(
        state: OrchestrationState,
        config: Optional[RunnableConfig] = None,
    ) -> Dict[str, Any]:
        cur = _coerce_state(state)
        verdict = await arun_rails(
            rails_map["config_validation"],
            _extract_query(cur) or "validate_config",
            rail_name="config_validation",
            config=config,
            payload=_extract_payload(cur),
        )
        return _config_state_update(cur, verdict, config)

    def _make_query_node(rail_key: str, *, is_final_rail: bool = False) -> RunnableLambda:
        def _sync(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
            cur = _coerce_state(state)
            verdict = run_rails(
                rails_map[rail_key],
                _extract_query(cur),
                rail_name=rail_key,
                conversation_history=cur.conversation_history,
                config=config,
            )
            return _query_state_update(cur, rail_key, verdict, config, is_final_rail=is_final_rail)

        async def _async(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
            cur = _coerce_state(state)
            verdict = await arun_rails(
                rails_map[rail_key],
                _extract_query(cur),
                rail_name=rail_key,
                conversation_history=cur.conversation_history,
                config=config,
            )
            return _query_state_update(cur, rail_key, verdict, config, is_final_rail=is_final_rail)

        return RunnableLambda(_sync, afunc=_async)

    def _run_entry_query_prep(cur: OrchestrationState) -> Dict[str, Any]:
        """Run EntryPoint query preprocessing (cleaning, entity extraction, decomposition)."""
        if not run_entry_point or cur.decomposed_queries:
            return {"guardrail_passed": True}

        errors: List[str] = []
        working = cur.model_copy(deep=True)

        clean_update = entry.clean_and_formulate_query(working)
        errors.extend(clean_update.get("node_errors") or [])
        working = working.model_copy(
            update={
                "cleaned_query": clean_update.get("cleaned_query", working.cleaned_query),
                "formulated_query": clean_update.get("formulated_query", working.formulated_query),
            }
        )

        entities_update = entry.extract_context_entities(working)
        errors.extend(entities_update.get("node_errors") or [])
        working = working.model_copy(
            update={"extracted_entities": entities_update.get("extracted_entities", working.extracted_entities)}
        )

        decomp_update = entry.decompose_query(working)
        errors.extend(decomp_update.get("node_errors") or [])

        update: Dict[str, Any] = {
            "cleaned_query": working.cleaned_query,
            "formulated_query": working.formulated_query,
            "extracted_entities": working.extracted_entities,
            "decomposed_queries": decomp_update.get("decomposed_queries", []),
            "guardrail_passed": True,
        }
        if errors:
            update["node_errors"] = errors
        return update

    def _process_entry_sync(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        return _run_entry_query_prep(_coerce_state(state))

    async def _process_entry_async(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        return await asyncio.to_thread(_run_entry_query_prep, _coerce_state(state))

    # ------------------------------------------------------------------
    # Parallel Branch 1: retrieve_user_profile -> `user_state: UserState`
    # ------------------------------------------------------------------

    def _run_profile_retrieval(cur: OrchestrationState, config: Optional[RunnableConfig]) -> Dict[str, Any]:
        try:
            # Returns {"user_state": UserState(...)} directly under state.user_state.
            return entry.retrieve_user_profile(cur, config=config, raise_on_error=True)
        except Exception as exc:
            err = build_workflow_error(
                stage="retrieval",
                source=NODE_RETRIEVE_USER_PROFILE,
                code="profile_retrieval_failed",
                message=str(exc) or "Failed to retrieve user profile.",
                orchestration_status="retrieval_failed",
                config=config,
                user_id=cur.user_id,
                details={
                    "exception_type": type(exc).__name__,
                    "query_preview": _extract_query(cur)[:200],
                },
            )
            return {
                "errors": [err],
                "node_errors": [f"{NODE_RETRIEVE_USER_PROFILE}: {err.message}"],
            }

    def _retrieve_profile_sync(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        return _run_profile_retrieval(_coerce_state(state), config)

    async def _retrieve_profile_async(
        state: OrchestrationState,
        config: Optional[RunnableConfig] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(_run_profile_retrieval, _coerce_state(state), config)

    # ------------------------------------------------------------------
    # Parallel Branch 2: retrieve_evaluation -> `retrieved_evaluations`
    # ------------------------------------------------------------------

    def _run_evaluation_retrieval(cur: OrchestrationState, config: Optional[RunnableConfig]) -> Dict[str, Any]:
        try:
            evals = entry.retrieve_evaluation(cur, config=config, raise_on_error=True)
            return {"retrieved_evaluations": list(evals)}
        except Exception as exc:
            err = build_workflow_error(
                stage="retrieval",
                source=NODE_RETRIEVE_EVALUATION,
                code="evaluation_retrieval_failed",
                message=str(exc) or "Failed to retrieve user evaluations.",
                orchestration_status="retrieval_failed",
                config=config,
                user_id=cur.user_id,
                details={
                    "exception_type": type(exc).__name__,
                    "query_preview": _extract_query(cur)[:200],
                },
            )
            return {
                "errors": [err],
                "node_errors": [f"{NODE_RETRIEVE_EVALUATION}: {err.message}"],
            }

    def _retrieve_evaluation_sync(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        return _run_evaluation_retrieval(_coerce_state(state), config)

    async def _retrieve_evaluation_async(
        state: OrchestrationState,
        config: Optional[RunnableConfig] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(_run_evaluation_retrieval, _coerce_state(state), config)

    # ------------------------------------------------------------------
    # Parallel Fan-In Gate: verify_retrievals
    # ------------------------------------------------------------------

    def verify_retrievals(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        """Synchronize parallel retrievals; halt via `log_workflow_error` if any retrieval failed."""
        cur = _coerce_state(state)
        retrieval_errors = [e for e in cur.errors if e.stage == "retrieval"]
        if not retrieval_errors and cur.user_state is None:
            fallback_err = build_workflow_error(
                stage="retrieval",
                source=NODE_RETRIEVE_USER_PROFILE,
                code="missing_user_state",
                message="User profile retrieval did not produce a valid UserState.",
                orchestration_status="retrieval_failed",
                config=config,
                user_id=cur.user_id,
                details={"query_preview": _extract_query(cur)[:200]},
            )
            return {
                "errors": [fallback_err],
                "last_error": fallback_err,
                "final_response": "Unable to retrieve required user context to complete your request.",
                "orchestration_status": "retrieval_failed",
            }

        if retrieval_errors:
            return {
                "last_error": retrieval_errors[0],
                "final_response": "Unable to retrieve required user context to complete your request.",
                "orchestration_status": "retrieval_failed",
            }

        return {}

    # ------------------------------------------------------------------
    # Fan-In Aggregation Node -> Refined `AggregatedHandoffState` -> END
    # ------------------------------------------------------------------

    def aggregate_user_context(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        """Merge parallel `user_state` + `retrieved_evaluations` into refined `AggregatedHandoffState`."""
        cur = _coerce_state(state)
        base_profile = cur.user_state or UserState(
            name="Guest User",
            uuid=(cur.user_id or "anonymous").strip() or "anonymous",
            email="guest@local.invalid",
            active_evaluations=[],
        )
        merged_evals = _dedup_preserve_order([*base_profile.active_evaluations, *cur.retrieved_evaluations])
        unified_user_state = UserState(
            name=base_profile.name,
            uuid=base_profile.uuid,
            email=base_profile.email,
            active_evaluations=merged_evals,
        )
        handoff = AggregatedHandoffState(
            user_state=unified_user_state,
            raw_query=cur.raw_query,
            cleaned_query=cur.cleaned_query,
            formulated_query=cur.formulated_query,
            decomposed_queries=list(cur.decomposed_queries),
            extracted_entities=cur.extracted_entities,
            metadata_filters=cur.extracted_entities.to_metadata_filters(),
            conversation_history=list(cur.conversation_history),
        )
        return {
            "user_state": unified_user_state,
            "retrieved_evaluations": merged_evals,
            "handoff_state": handoff,
            "guardrail_passed": True,
            "orchestration_status": "completed",
        }

    # ------------------------------------------------------------------
    # LLM Synthesis Node: generate_response via `LiteLLMGateway`
    # ------------------------------------------------------------------

    def _build_generation_variables(cur: OrchestrationState) -> Dict[str, Any]:
        """Assemble prompt_config template variables from `handoff_state` and `OrchestrationState`."""
        handoff = cur.handoff_state
        query_text = (
            (handoff.formulated_query or handoff.cleaned_query or handoff.raw_query)
            if handoff is not None
            else _extract_query(cur)
        ).strip()

        context_sections: List[str] = []
        if cur.retrieved_context and cur.retrieved_context.strip():
            context_sections.append(cur.retrieved_context.strip())

        if handoff is not None:
            user_state = handoff.user_state
            if user_state.active_evaluations:
                evals_joined = "; ".join(user_state.active_evaluations)
                context_sections.append(
                    f"User Profile ({user_state.name}) Active Evaluations: {evals_joined}"
                )
            if handoff.metadata_filters:
                context_sections.append(f"Extracted Context Filters: {handoff.metadata_filters}")

        resolved_context = "\n\n".join(context_sections) if context_sections else "No additional retrieved context provided."

        variables: Dict[str, Any] = {
            "question": query_text,
            "query": query_text,
            "context": resolved_context,
        }
        if handoff is not None and handoff.extracted_entities.audience:
            variables["audience"] = handoff.extracted_entities.audience
        if cur.prompt_variables:
            variables.update(cur.prompt_variables)
        return variables

    def _generation_error_update(
        cur: OrchestrationState,
        exc: Exception,
        config: Optional[RunnableConfig],
    ) -> Dict[str, Any]:
        err = build_workflow_error(
            stage="generation",
            source=NODE_GENERATE_RESPONSE,
            code="llm_generation_failed",
            message=str(exc) or "LiteLLM gateway failed across primary and fallback models.",
            orchestration_status="generation_failed",
            config=config,
            user_id=cur.user_id,
            details={
                "exception_type": type(exc).__name__,
                "primary_model": gateway.primary_model,
                "fallback_models": list(gateway.fallback_models),
                "routing_strategy": gateway.routing_strategy,
                "query_preview": _extract_query(cur)[:200],
            },
        )
        return {
            "errors": [err],
            "last_error": err,
            "final_response": "Unable to generate a response right now. Please try again shortly.",
            "orchestration_status": "generation_failed",
            "node_errors": [f"{NODE_GENERATE_RESPONSE}: {err.message}"],
        }

    def _resolve_generation_prompts(cur: OrchestrationState) -> tuple[str, str]:
        if response_schema is not None:
            resolved_sys = (
                system_prompt_name
                or (
                    cur.system_prompt_name
                    if cur.system_prompt_name != "rag_system"
                    else "structured_answer_system"
                )
            )
            resolved_usr = (
                user_prompt_name
                or (
                    cur.user_prompt_name
                    if cur.user_prompt_name != "rag_answer"
                    else "structured_answer"
                )
            )
            return resolved_sys, resolved_usr
        return (
            system_prompt_name or cur.system_prompt_name or gateway.system_prompt_name,
            user_prompt_name or cur.user_prompt_name or gateway.user_prompt_name,
        )

    def _generate_response_sync(
        state: OrchestrationState,
        config: Optional[RunnableConfig] = None,
    ) -> Dict[str, Any]:
        cur = _coerce_state(state)
        if not should_run_llm:
            return {"orchestration_status": "completed"}

        resolved_sys, resolved_usr = _resolve_generation_prompts(cur)
        variables = _build_generation_variables(cur)
        try:
            if response_schema is not None:
                envelope = gateway.invoke_structured(
                    response_schema,
                    system_prompt_name=resolved_sys,
                    user_prompt_name=resolved_usr,
                    conversation_history=cur.conversation_history,
                    method=structured_output_method,
                    include_raw=True,
                    config=config,
                    **variables,
                )
                parsed = envelope["parsed"]
                return {
                    "final_response": gateway.format_structured_text(parsed),
                    "structured_response": gateway.serialize_structured_output(parsed),
                    "llm_metadata": envelope["metadata"],
                    "orchestration_status": "completed",
                }

            ai_message = gateway.invoke(
                system_prompt_name=resolved_sys,
                user_prompt_name=resolved_usr,
                conversation_history=cur.conversation_history,
                config=config,
                **variables,
            )
            return {
                "final_response": gateway.extract_text(ai_message),
                "llm_metadata": gateway.extract_response_metadata(ai_message),
                "orchestration_status": "completed",
            }
        except Exception as exc:
            return _generation_error_update(cur, exc, config)

    async def _generate_response_async(
        state: OrchestrationState,
        config: Optional[RunnableConfig] = None,
    ) -> Dict[str, Any]:
        cur = _coerce_state(state)
        if not should_run_llm:
            return {"orchestration_status": "completed"}

        resolved_sys, resolved_usr = _resolve_generation_prompts(cur)
        variables = _build_generation_variables(cur)
        try:
            if response_schema is not None:
                envelope = await gateway.ainvoke_structured(
                    response_schema,
                    system_prompt_name=resolved_sys,
                    user_prompt_name=resolved_usr,
                    conversation_history=cur.conversation_history,
                    method=structured_output_method,
                    include_raw=True,
                    config=config,
                    **variables,
                )
                parsed = envelope["parsed"]
                return {
                    "final_response": gateway.format_structured_text(parsed),
                    "structured_response": gateway.serialize_structured_output(parsed),
                    "llm_metadata": envelope["metadata"],
                    "orchestration_status": "completed",
                }

            ai_message = await gateway.ainvoke(
                system_prompt_name=resolved_sys,
                user_prompt_name=resolved_usr,
                conversation_history=cur.conversation_history,
                config=config,
                **variables,
            )
            return {
                "final_response": gateway.extract_text(ai_message),
                "llm_metadata": gateway.extract_response_metadata(ai_message),
                "orchestration_status": "completed",
            }
        except Exception as exc:
            return _generation_error_update(cur, exc, config)

    # ------------------------------------------------------------------
    # Centralized, Uniform Error Reporting Node -> END
    # ------------------------------------------------------------------

    def log_workflow_error(state: OrchestrationState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        """Report all normalized `WorkflowError` records uniformly to logger and `<PROJECT_ROOT>/error.log`."""
        cur = _coerce_state(state)
        errors_to_report: List[WorkflowError] = list(cur.errors)
        if not errors_to_report:
            fallback = build_workflow_error(
                stage="unknown",
                source="unknown",
                code="workflow_error",
                message="Workflow halted with an unspecified error.",
                orchestration_status=cur.orchestration_status if cur.orchestration_status != "pending" else "guardrail_failed",
                config=config,
                user_id=cur.user_id,
                details={"query_preview": _extract_query(cur)[:200]},
            )
            errors_to_report = [fallback]

        reported = report_workflow_errors(errors_to_report, error_log_path=log_path)
        return {"last_error": cur.last_error or reported[0]}

    # ------------------------------------------------------------------
    # Conditional Routers
    # ------------------------------------------------------------------

    def _route_after_config(state: OrchestrationState) -> Literal["pass", "fail"]:
        cur = _coerce_state(state)
        return "pass" if cur.config_valid and not cur.errors else "fail"

    def _route_after_rail(state: OrchestrationState) -> Literal["pass", "fail"]:
        return "fail" if _coerce_state(state).errors else "pass"

    def _route_after_retrievals(state: OrchestrationState) -> Literal["pass", "fail"]:
        cur = _coerce_state(state)
        return "fail" if (cur.orchestration_status == "retrieval_failed" or cur.errors) else "pass"

    def _route_after_generation(state: OrchestrationState) -> Literal["pass", "fail"]:
        cur = _coerce_state(state)
        return "fail" if (cur.orchestration_status == "generation_failed" or cur.errors) else "pass"

    graph = StateGraph(OrchestrationState)
    graph.add_node(NODE_VALIDATE_CONFIG, RunnableLambda(_validate_config_sync, afunc=_validate_config_async))
    graph.add_node(NODE_CHECK_INTENT, _make_query_node("intent_check"))
    graph.add_node(NODE_CHECK_JAILBREAK, _make_query_node("jailbreak_control"))
    graph.add_node(NODE_CHECK_OFF_TOPIC, _make_query_node("off_topic_control", is_final_rail=True))
    graph.add_node(NODE_PROCESS_ENTRY_POINT, RunnableLambda(_process_entry_sync, afunc=_process_entry_async))
    graph.add_node(NODE_RETRIEVE_USER_PROFILE, RunnableLambda(_retrieve_profile_sync, afunc=_retrieve_profile_async))
    graph.add_node(NODE_RETRIEVE_EVALUATION, RunnableLambda(_retrieve_evaluation_sync, afunc=_retrieve_evaluation_async))
    graph.add_node(NODE_VERIFY_RETRIEVALS, verify_retrievals)
    graph.add_node(NODE_AGGREGATE_USER_CONTEXT, aggregate_user_context)
    graph.add_node(
        NODE_GENERATE_RESPONSE,
        RunnableLambda(_generate_response_sync, afunc=_generate_response_async),
    )
    graph.add_node(NODE_LOG_WORKFLOW_ERROR, log_workflow_error)

    graph.add_edge(START, NODE_VALIDATE_CONFIG)
    graph.add_conditional_edges(
        NODE_VALIDATE_CONFIG,
        _route_after_config,
        {"pass": NODE_CHECK_INTENT, "fail": NODE_LOG_WORKFLOW_ERROR},
    )
    graph.add_conditional_edges(
        NODE_CHECK_INTENT,
        _route_after_rail,
        {"pass": NODE_CHECK_JAILBREAK, "fail": NODE_LOG_WORKFLOW_ERROR},
    )
    graph.add_conditional_edges(
        NODE_CHECK_JAILBREAK,
        _route_after_rail,
        {"pass": NODE_CHECK_OFF_TOPIC, "fail": NODE_LOG_WORKFLOW_ERROR},
    )
    graph.add_conditional_edges(
        NODE_CHECK_OFF_TOPIC,
        _route_after_rail,
        {"pass": NODE_PROCESS_ENTRY_POINT, "fail": NODE_LOG_WORKFLOW_ERROR},
    )

    graph.add_edge(NODE_PROCESS_ENTRY_POINT, NODE_RETRIEVE_USER_PROFILE)
    graph.add_edge(NODE_PROCESS_ENTRY_POINT, NODE_RETRIEVE_EVALUATION)
    graph.add_edge(NODE_RETRIEVE_USER_PROFILE, NODE_VERIFY_RETRIEVALS)
    graph.add_edge(NODE_RETRIEVE_EVALUATION, NODE_VERIFY_RETRIEVALS)
    graph.add_conditional_edges(
        NODE_VERIFY_RETRIEVALS,
        _route_after_retrievals,
        {"pass": NODE_AGGREGATE_USER_CONTEXT, "fail": NODE_LOG_WORKFLOW_ERROR},
    )
    graph.add_edge(NODE_AGGREGATE_USER_CONTEXT, NODE_GENERATE_RESPONSE)
    graph.add_conditional_edges(
        NODE_GENERATE_RESPONSE,
        _route_after_generation,
        {"pass": END, "fail": NODE_LOG_WORKFLOW_ERROR},
    )
    graph.add_edge(NODE_LOG_WORKFLOW_ERROR, END)
    return graph


def compile_orchestration_graph(*, checkpointer: Optional[Any] = None, **graph_kwargs: Any) -> Any:
    """Compile and return the executable LangGraph orchestration runnable."""
    return build_orchestration_graph(**graph_kwargs).compile(checkpointer=checkpointer)


def run_orchestration(
    entry_state: Union[OrchestrationState, EntryPointState, Mapping[str, Any]],
    config: Optional[RunnableConfig] = None,
    *,
    checkpointer: Optional[Any] = None,
    **graph_kwargs: Any,
) -> OrchestrationState:
    """Execute the LangGraph guardrails orchestration workflow synchronously."""
    compiled = compile_orchestration_graph(checkpointer=checkpointer, **graph_kwargs)
    return OrchestrationState.model_validate(compiled.invoke(_coerce_state(entry_state), config=config))


async def arun_orchestration(
    entry_state: Union[OrchestrationState, EntryPointState, Mapping[str, Any]],
    config: Optional[RunnableConfig] = None,
    *,
    checkpointer: Optional[Any] = None,
    **graph_kwargs: Any,
) -> OrchestrationState:
    """Execute the LangGraph guardrails orchestration workflow asynchronously."""
    compiled = compile_orchestration_graph(checkpointer=checkpointer, **graph_kwargs)
    return OrchestrationState.model_validate(await compiled.ainvoke(_coerce_state(entry_state), config=config))


def export_orchestration_graph_image(
    output_path: Optional[Union[str, Path]] = None,
    *,
    xray: bool = False,
    draw_method: MermaidDrawMethod = MermaidDrawMethod.API,
    **graph_kwargs: Any,
) -> Path:
    """Export the compiled LangGraph orchestration workflow diagram to a PNG file."""
    target = Path(output_path) if output_path is not None else DEFAULT_GRAPH_IMAGE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    compiled = compile_orchestration_graph(**graph_kwargs)
    compiled.get_graph(xray=xray).draw_mermaid_png(
        draw_method=draw_method,
        output_file_path=str(target),
    )
    return target


__all__ = [
    "PROJECT_ROOT",
    "NEMO_CONFIG_DIR",
    "DEFAULT_ERROR_LOG_PATH",
    "DEFAULT_GRAPH_IMAGE_PATH",
    "NODE_VALIDATE_CONFIG",
    "NODE_CHECK_INTENT",
    "NODE_CHECK_JAILBREAK",
    "NODE_CHECK_OFF_TOPIC",
    "NODE_PROCESS_ENTRY_POINT",
    "NODE_RETRIEVE_USER_PROFILE",
    "NODE_RETRIEVE_EVALUATION",
    "NODE_VERIFY_RETRIEVALS",
    "NODE_AGGREGATE_USER_CONTEXT",
    "NODE_GENERATE_RESPONSE",
    "NODE_LOG_WORKFLOW_ERROR",
    "NODE_LOG_GUARDRAIL_ERROR",
    "LiteLLMGateway",
    "RAGStructuredResponse",
    "load_nemo_rails",
    "build_orchestration_graph",
    "compile_orchestration_graph",
    "run_orchestration",
    "arun_orchestration",
    "export_orchestration_graph_image",
]


if __name__ == "__main__":
    exported = export_orchestration_graph_image()
    print(f"Exported LangGraph orchestration visualization to: {exported}")
