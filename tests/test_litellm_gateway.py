"""Unit and integration tests for `LiteLLMGateway` and its `graph.py` implementation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import httpx
import litellm
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)
from langchain_litellm import ChatLiteLLMRouter
from litellm.types.utils import Choices, Message, ModelResponse, Usage
from pydantic import BaseModel, Field
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.nodes.entry import EntryPoint
from app.agents.states import EntryPointState, OrchestrationState, WorkflowError
from app.config import Settings
from app.prompt_config import PromptConfig, PromptTemplate, prompt_config
from app.services.gateway.litellm import (
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_ROUTING_STRATEGY,
    FALLBACK_MODEL_GROUP,
    PRIMARY_MODEL_GROUP,
    LiteLLMGateway,
    RAGStructuredResponse,
    get_litellm_gateway,
    normalize_litellm_model_name,
)
from app.services.retreival.graph import (
    NODE_GENERATE_RESPONSE,
    arun_orchestration,
    run_orchestration,
)


def _fake_model_response(model: str, content: str) -> ModelResponse:
    """Build a realistic LiteLLM `ModelResponse` object for mocked completion calls."""
    return ModelResponse(
        id=f"chatcmpl-test-{model.replace('/', '-')}",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(role="assistant", content=content),
            )
        ],
        created=1766500000,
        model=model,
        object="chat.completion",
        usage=Usage(prompt_tokens=18, completion_tokens=12, total_tokens=30),
    )


def _make_mock_entry_point() -> EntryPoint:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/evaluations"):
            return httpx.Response(
                200,
                json={
                    "evaluations": [
                        {
                            "user_id": "user-42",
                            "is_deprecated": False,
                            "evaluation": "Visual schedule baseline Q1",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "profile": {
                    "name": "Maya Lin",
                    "uuid": "user-42",
                    "email": "maya@example.org",
                    "active_evaluations": ["Visual schedule baseline Q1"],
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return EntryPoint(backend_url="https://api.example.test", http_client=client, use_llm=False)


def _make_gateway(**kwargs: Any) -> LiteLLMGateway:
    defaults: Dict[str, Any] = {
        "gemini_api_key": "test-gemini-key",
        "openai_api_key": "test-openai-key",
        "deepseek_api_key": "test-deepseek-key",
        "num_retries": 2,
        "allowed_fails": 1,
        "cooldown_time": 60.0,
    }
    defaults.update(kwargs)
    return LiteLLMGateway(**defaults)


def test_normalize_litellm_model_name_handles_aliases_and_typo():
    assert normalize_litellm_model_name("gemini-3.5-flas-lite") == "gemini/gemini-3.5-flash-lite"
    assert normalize_litellm_model_name("gemini-3.5-flash-lite") == "gemini/gemini-3.5-flash-lite"
    assert normalize_litellm_model_name("gemini/gemini-3.5-flash-lite") == "gemini/gemini-3.5-flash-lite"
    assert normalize_litellm_model_name("gpt-6-luna") == "gpt-6-luna"
    assert normalize_litellm_model_name("openai/gpt-6-luna") == "gpt-6-luna"
    assert normalize_litellm_model_name("deepseek-v4-flash") == "deepseek/deepseek-v4-flash"
    assert normalize_litellm_model_name("deepseek/deepseek-v4-flash") == "deepseek/deepseek-v4-flash"


def test_gateway_reads_models_and_api_keys_from_env_through_config_settings():
    """Verify `LiteLLMGateway` resolves model names, routing config, and API keys via `app.config.Settings`."""

    class CustomEnvSettings(Settings):
        GEMINI_API_KEY = "env-gemini-secret"
        OPENAI_API_KEY = "env-openai-secret"
        DEEPSEEK_API_KEY = "env-deepseek-secret"
        LITELLM_PRIMARY_MODEL = "gemini/gemini-3.5-flash-lite"
        LITELLM_FALLBACK_MODEL_1 = "gpt-6-luna"
        LITELLM_FALLBACK_MODEL_2 = "deepseek/deepseek-v4-flash"
        LITELLM_FALLBACK_MODELS = ["gpt-6-luna", "deepseek/deepseek-v4-flash"]
        LITELLM_ROUTING_STRATEGY = "least-busy"

    custom_settings = CustomEnvSettings()
    gateway = LiteLLMGateway(app_settings=custom_settings)

    assert gateway.primary_model == "gemini/gemini-3.5-flash-lite"
    assert gateway.fallback_models == ("gpt-6-luna", "deepseek/deepseek-v4-flash")
    assert gateway.routing_strategy == "least-busy"
    assert gateway.has_configured_credentials() is True

    deployments = {d["litellm_params"]["model"]: d for d in gateway.build_model_list()}
    assert deployments["gemini/gemini-3.5-flash-lite"]["litellm_params"]["api_key"] == "env-gemini-secret"
    assert deployments["gpt-6-luna"]["litellm_params"]["api_key"] == "env-openai-secret"
    assert deployments["deepseek/deepseek-v4-flash"]["litellm_params"]["api_key"] == "env-deepseek-secret"


def test_gateway_router_and_langchain_chat_model_configuration():
    gateway = get_litellm_gateway(
        gemini_api_key="test-gemini-key",
        openai_api_key="test-openai-key",
        deepseek_api_key="test-deepseek-key",
    )

    assert gateway.primary_model == "gemini/gemini-3.5-flash-lite"
    assert gateway.fallback_models == ("gpt-6-luna", "deepseek/deepseek-v4-flash")
    assert gateway.routing_strategy == "least-busy"
    assert DEFAULT_PRIMARY_MODEL == "gemini/gemini-3.5-flash-lite"
    assert DEFAULT_FALLBACK_MODELS == ("gpt-6-luna", "deepseek/deepseek-v4-flash")
    assert DEFAULT_ROUTING_STRATEGY == "least-busy"

    model_list = gateway.build_model_list()
    assert len(model_list) == 3

    primary_entries = [d for d in model_list if d["model_name"] == PRIMARY_MODEL_GROUP]
    fallback_entries = [d for d in model_list if d["model_name"] == FALLBACK_MODEL_GROUP]
    assert len(primary_entries) == 1
    assert primary_entries[0]["litellm_params"]["model"] == "gemini/gemini-3.5-flash-lite"
    assert primary_entries[0]["litellm_params"]["api_key"] == "test-gemini-key"

    assert len(fallback_entries) == 2
    assert {d["litellm_params"]["model"] for d in fallback_entries} == {
        "gpt-6-luna",
        "deepseek/deepseek-v4-flash",
    }
    assert gateway.build_fallbacks() == [{PRIMARY_MODEL_GROUP: [FALLBACK_MODEL_GROUP]}]

    router = gateway.router
    router_settings = router.settings()
    assert router_settings.routing_strategy == "least-busy"
    assert router_settings.fallbacks == [{PRIMARY_MODEL_GROUP: [FALLBACK_MODEL_GROUP]}]

    chat_model = gateway.chat_model
    assert isinstance(chat_model, ChatLiteLLMRouter)
    assert chat_model.model == PRIMARY_MODEL_GROUP
    assert chat_model.router is router


def test_gateway_resolves_system_and_user_prompts_from_prompt_config():
    custom_registry = PromptConfig(include_defaults=True)
    custom_registry.register_system_prompt(
        "gateway_sys_test",
        "You assist with {topic} in a {style} way.",
        defaults={"style": "concise"},
    )
    custom_registry.register_user_prompt(
        "gateway_usr_test",
        "Context: {context}\nQuestion: {question}",
    )

    gateway = _make_gateway(
        prompt_registry=custom_registry,
        system_prompt_name="gateway_sys_test",
        user_prompt_name="gateway_usr_test",
    )

    messages = gateway.build_messages(
        topic="executive function",
        context="Visual timers support transitions.",
        question="How do timers help?",
        conversation_history=["Earlier we discussed classroom routines."],
    )
    assert len(messages) == 3
    assert isinstance(messages[0], SystemMessage)
    assert "executive function" in messages[0].content
    assert "concise" in messages[0].content
    assert isinstance(messages[1], HumanMessage)
    assert "classroom routines" in messages[1].content
    assert isinstance(messages[2], HumanMessage)
    assert "Visual timers support transitions." in messages[2].content
    assert "How do timers help?" in messages[2].content

    # Default registry (`app.prompt_config.prompt_config`) works out of the box too.
    default_gateway = _make_gateway()
    assert default_gateway.prompt_registry is prompt_config
    default_msgs = default_gateway.build_messages(
        context="Visual schedules reduce transition anxiety.",
        question="How do visual schedules help a 5-year-old with ADHD?",
    )
    assert isinstance(default_msgs[0], SystemMessage)
    assert "neurodivergent education" in default_msgs[0].content
    assert isinstance(default_msgs[1], HumanMessage)
    assert "Visual schedules reduce transition anxiety." in default_msgs[1].content


def test_gateway_invoke_primary_and_as_chain(monkeypatch: pytest.MonkeyPatch):
    called_models: List[str] = []

    def fake_completion(*args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model", ""))
        called_models.append(model)
        return _fake_model_response(model, f"Response from {model}")

    monkeypatch.setattr(litellm, "completion", fake_completion)

    gateway = _make_gateway()
    reply = gateway.invoke(
        context="Visual schedules support classroom transitions.",
        question="What supports classroom transitions for ADHD?",
    )

    assert isinstance(reply, AIMessage)
    assert called_models == ["gemini/gemini-3.5-flash-lite"]
    assert "gemini/gemini-3.5-flash-lite" in gateway.extract_text(reply)

    meta = gateway.extract_response_metadata(reply)
    assert meta["model_name"] == "gemini/gemini-3.5-flash-lite"
    assert meta["used_fallback"] is False
    assert meta["routing_strategy"] == "least-busy"

    # Also verify LangChain LCEL chain composition (`ChatPromptTemplate | ChatLiteLLMRouter`).
    chain = gateway.as_chain()
    chain_reply = chain.invoke(
        {
            "context": "Structured visual cues lower cognitive load.",
            "question": "Why do visual cues help?",
        }
    )
    assert isinstance(chain_reply, AIMessage)
    assert called_models[-1] == "gemini/gemini-3.5-flash-lite"


def test_gateway_falls_back_from_gemini_to_least_busy_fallback_pool_and_cross_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    """Primary Gemini failure falls back to the fallback group, and secondary failure hits the other fallback."""
    attempted_models: List[str] = []
    first_fallback_seen: List[str] = []

    def fake_completion(*args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model", ""))
        attempted_models.append(model)
        if model == "gemini/gemini-3.5-flash-lite":
            raise RuntimeError("Gemini primary 429 rate limit")

        # Fail whichever fallback deployment is tried first, succeed on the other fallback deployment.
        if not first_fallback_seen:
            first_fallback_seen.append(model)
            raise RuntimeError(f"Transient error on {model}")
        if model == first_fallback_seen[0]:
            raise RuntimeError(f"Still failing on {model}")
        return _fake_model_response(model, f"Recovered via fallback model {model}")

    monkeypatch.setattr(litellm, "completion", fake_completion)

    gateway = _make_gateway(num_retries=2, allowed_fails=1, cooldown_time=60.0)
    reply = gateway.invoke(
        context="Sensory breaks help self-regulation.",
        question="How do sensory breaks help?",
    )

    assert isinstance(reply, AIMessage)
    assert "gemini/gemini-3.5-flash-lite" in attempted_models
    assert len(first_fallback_seen) == 1
    assert first_fallback_seen[0] in {"gpt-6-luna", "deepseek/deepseek-v4-flash"}

    expected_second_fallback = (
        "deepseek/deepseek-v4-flash"
        if first_fallback_seen[0] == "gpt-6-luna"
        else "gpt-6-luna"
    )
    assert expected_second_fallback in attempted_models
    assert expected_second_fallback in gateway.extract_text(reply)

    meta = gateway.extract_response_metadata(reply)
    assert meta["used_fallback"] is True
    assert meta["model_name"] == expected_second_fallback
    assert meta["routing_strategy"] == "least-busy"


def test_gateway_least_busy_routing_balances_concurrent_async_fallback_requests(
    monkeypatch: pytest.MonkeyPatch,
):
    """Concurrent fallback requests under `least-busy` distribute across both gpt-6-luna and deepseek-v4-flash."""
    served_by: List[str] = []
    gate = asyncio.Event()
    in_flight = 0

    async def fake_acompletion(*args: Any, **kwargs: Any) -> ModelResponse:
        nonlocal in_flight
        model = str(kwargs.get("model", ""))
        if model == "gemini/gemini-3.5-flash-lite":
            raise RuntimeError("Primary Gemini unavailable")

        served_by.append(model)
        in_flight += 1
        if in_flight >= 2:
            gate.set()
        try:
            await asyncio.wait_for(gate.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            pass
        return _fake_model_response(model, f"Async fallback reply from {model}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    gateway = _make_gateway(num_retries=1, allowed_fails=1, cooldown_time=60.0)

    async def _run_two_concurrent() -> List[AIMessage]:
        return list(
            await asyncio.gather(
                gateway.ainvoke(context="Context A", question="Question A?"),
                gateway.ainvoke(context="Context B", question="Question B?"),
            )
        )

    replies = asyncio.run(_run_two_concurrent())
    assert len(replies) == 2
    assert set(served_by) == {"gpt-6-luna", "deepseek/deepseek-v4-flash"}
    for reply in replies:
        meta = gateway.extract_response_metadata(reply)
        assert meta["used_fallback"] is True
        assert meta["routing_strategy"] == "least-busy"


def test_graph_orchestration_implements_litellm_gateway_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """`app/services/retreival/graph.py` executes `LiteLLMGateway` in `generate_response` node."""
    error_log = tmp_path / "error.log"
    entry = _make_mock_entry_point()
    captured_messages: List[Any] = []

    def fake_completion(*args: Any, **kwargs: Any) -> ModelResponse:
        captured_messages.append(kwargs.get("messages"))
        model = str(kwargs.get("model", ""))
        return _fake_model_response(model, "Use a laminated First-Then visual schedule with predictable cues.")

    async def fake_acompletion(*args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model", ""))
        if model == "gemini/gemini-3.5-flash-lite":
            raise RuntimeError("Simulated primary Gemini outage")
        return _fake_model_response(model, f"Fallback guidance from {model}")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    gateway = _make_gateway()
    cfg = {"configurable": {"thread_id": "t-gw-1", "jwt_token": "valid-jwt"}}

    sync_state = OrchestrationState(
        user_id="user-42",
        raw_query="What visual supports help a 5-year-old with ADHD in the classroom?",
        retrieved_context="Evidence: First-Then boards and visual timers ease classroom transitions (NAEYC).",
    )
    sync_result = run_orchestration(
        sync_state,
        config=cfg,
        entry_point=entry,
        llm_gateway=gateway,
        error_log_path=error_log,
    )

    assert sync_result.orchestration_status == "completed"
    assert sync_result.errors == []
    assert sync_result.final_response == "Use a laminated First-Then visual schedule with predictable cues."
    assert sync_result.llm_metadata["model_name"] == "gemini/gemini-3.5-flash-lite"
    assert sync_result.llm_metadata["used_fallback"] is False
    assert sync_result.llm_metadata["routing_strategy"] == "least-busy"
    assert captured_messages, "Expected LiteLLM completion to receive rendered prompt_config messages"
    assert any(
        msg.get("role") == "system" and "neurodivergent education" in str(msg.get("content", ""))
        for msg in captured_messages[0]
    )
    assert any(
        msg.get("role") == "user" and "First-Then boards" in str(msg.get("content", ""))
        for msg in captured_messages[0]
    )
    assert not error_log.exists()

    # Async path with primary failure falling back to least-busy fallback pool.
    async_gateway = _make_gateway()
    async_result = asyncio.run(
        arun_orchestration(
            EntryPointState(
                user_id="user-42",
                raw_query="How can we support sensory transitions for a 5-year-old with ADHD?",
            ),
            config={"configurable": {"thread_id": "t-gw-2", "jwt_token": "valid-jwt"}},
            entry_point=entry,
            llm_gateway=async_gateway,
            error_log_path=error_log,
        )
    )
    assert async_result.orchestration_status == "completed"
    assert async_result.llm_metadata["used_fallback"] is True
    assert async_result.llm_metadata["model_name"] in {"gpt-6-luna", "deepseek/deepseek-v4-flash"}
    assert "Fallback guidance from" in (async_result.final_response or "")


def test_graph_orchestration_logs_uniform_error_when_all_gateway_models_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    error_log = tmp_path / "error.log"
    entry = _make_mock_entry_point()
    secret_jwt = "secret-jwt-never-logged"

    def always_fail(*args: Any, **kwargs: Any) -> ModelResponse:
        raise RuntimeError("All LLM upstream providers unavailable")

    monkeypatch.setattr(litellm, "completion", always_fail)

    gateway = _make_gateway(num_retries=0, allowed_fails=1, cooldown_time=1.0)
    result = run_orchestration(
        EntryPointState(
            user_id="user-42",
            raw_query="What visual supports help a 5-year-old with ADHD in the classroom?",
        ),
        config={"configurable": {"thread_id": "t-gw-fail", "jwt_token": secret_jwt}},
        entry_point=entry,
        llm_gateway=gateway,
        error_log_path=error_log,
    )

    assert result.orchestration_status == "generation_failed"
    assert result.last_error is not None
    assert result.last_error.stage == "generation"
    assert result.last_error.source == NODE_GENERATE_RESPONSE
    assert result.last_error.code == "llm_generation_failed"
    assert result.last_error.details["primary_model"] == "gemini/gemini-3.5-flash-lite"
    assert result.last_error.details["routing_strategy"] == "least-busy"

    raw_log = error_log.read_text(encoding="utf-8")
    assert secret_jwt not in raw_log
    records = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
    assert len(records) == 1
    WorkflowError.model_validate(records[0])
    assert records[0]["stage"] == "generation"
    assert records[0]["source"] == NODE_GENERATE_RESPONSE


def test_gateway_structured_output_custom_class_chain_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify LangChain `with_structured_output` returns validated Pydantic instances (sync, LCEL, and async fallback)."""

    class SupportPlan(BaseModel):
        summary: str = Field(..., description="Short support plan summary.")
        strategies: List[str] = Field(..., description="Actionable strategies.")
        confidence: float = Field(..., ge=0.0, le=1.0)

    captured_response_formats: List[Any] = []

    def fake_completion(*args: Any, **kwargs: Any) -> ModelResponse:
        captured_response_formats.append(kwargs.get("response_format"))
        model = str(kwargs.get("model", ""))
        payload = {
            "summary": "Structured visual schedule support plan.",
            "strategies": ["Use First-Then board", "Add 2-minute visual timer"],
            "confidence": 0.92,
        }
        return _fake_model_response(model, json.dumps(payload))

    async def fake_acompletion(*args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model", ""))
        if model == "gemini/gemini-3.5-flash-lite":
            raise RuntimeError("Primary Gemini rate limited during structured call")
        payload = {
            "answer": "Scheduled movement breaks improve self-regulation.",
            "key_strategies": ["2-minute stretch break", "Quiet sensory corner"],
            "citations": ["NAEYC", "CDC"],
            "confidence": 0.88,
            "follow_up_questions": ["Would a visual break card help?"],
            "needs_clarification": False,
        }
        return _fake_model_response(model, json.dumps(payload))

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    gateway = _make_gateway()

    # 1. Direct sync invoke_structured returning validated Pydantic class instance.
    plan = gateway.invoke_structured(
        SupportPlan,
        query="What visual supports help a 5-year-old with ADHD?",
        context="NAEYC recommends First-Then boards and visual timers.",
        query_params={"age_band": "4-8", "neurotypes": ["ADHD"]},
    )
    assert isinstance(plan, SupportPlan)
    assert plan.summary == "Structured visual schedule support plan."
    assert plan.strategies == ["Use First-Then board", "Add 2-minute visual timer"]
    assert plan.confidence == pytest.approx(0.92)
    assert captured_response_formats[0]["type"] == "json_schema"
    assert captured_response_formats[0]["json_schema"]["name"] == "SupportPlan"

    # 2. LangChain LCEL structured chain (`ChatPromptTemplate | ChatLiteLLMRouter.with_structured_output`).
    structured_chain = gateway.as_structured_chain(SupportPlan)
    chain_plan = structured_chain.invoke(
        {
            "query": "Give a transition support plan.",
            "context": "Use predictable visual cues.",
        }
    )
    assert isinstance(chain_plan, SupportPlan)
    assert chain_plan.confidence == pytest.approx(0.92)

    # 3. Async structured invocation with primary failure -> least-busy fallback + `include_raw=True`.
    envelope = asyncio.run(
        gateway.ainvoke_structured(
            RAGStructuredResponse,
            query="How do sensory breaks support self-regulation?",
            context="Short movement breaks lower sensory overload.",
            include_raw=True,
        )
    )
    parsed = envelope["parsed"]
    assert isinstance(parsed, RAGStructuredResponse)
    assert parsed.answer == "Scheduled movement breaks improve self-regulation."
    assert parsed.citations == ["NAEYC", "CDC"]
    assert isinstance(envelope["raw"], AIMessage)
    assert envelope["metadata"]["used_fallback"] is True
    assert envelope["metadata"]["model_name"] in {"gpt-6-luna", "deepseek/deepseek-v4-flash"}
    assert envelope["metadata"]["routing_strategy"] == "least-busy"


def test_graph_orchestration_supports_structured_output_class_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """`graph.py` populates `structured_response`, `final_response`, and `llm_metadata` when `response_schema` is set."""
    error_log = tmp_path / "error.log"
    entry = _make_mock_entry_point()

    structured_payload = {
        "answer": "Pair a laminated First-Then board with a 2-minute visual timer.",
        "key_strategies": ["First-Then board", "2-minute visual countdown"],
        "citations": ["NAEYC"],
        "confidence": 0.95,
        "follow_up_questions": ["Should we include home-school visual cards?"],
        "needs_clarification": False,
    }

    def fake_completion(*args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model", ""))
        return _fake_model_response(model, json.dumps(structured_payload))

    async def fake_acompletion(*args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model", ""))
        if model == "gemini/gemini-3.5-flash-lite":
            raise RuntimeError("Primary Gemini unavailable")
        return _fake_model_response(model, json.dumps(structured_payload))

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    cfg = {"configurable": {"thread_id": "t-struct-1", "jwt_token": "valid-jwt"}}
    sync_result = run_orchestration(
        OrchestrationState(
            user_id="user-42",
            raw_query="What visual supports help a 5-year-old with ADHD in the classroom?",
            retrieved_context="NAEYC guidance supports First-Then boards and visual timers.",
        ),
        config=cfg,
        entry_point=entry,
        llm_gateway=_make_gateway(),
        response_schema=RAGStructuredResponse,
        error_log_path=error_log,
    )

    assert sync_result.orchestration_status == "completed"
    assert sync_result.structured_response is not None
    validated = RAGStructuredResponse.model_validate(sync_result.structured_response)
    assert validated.answer == structured_payload["answer"]
    assert validated.key_strategies == ["First-Then board", "2-minute visual countdown"]
    assert sync_result.final_response == structured_payload["answer"]
    assert sync_result.llm_metadata["used_fallback"] is False
    assert not error_log.exists()

    async_result = asyncio.run(
        arun_orchestration(
            EntryPointState(
                user_id="user-42",
                raw_query="How do visual supports help a 5-year-old with ADHD?",
            ),
            config={"configurable": {"thread_id": "t-struct-2", "jwt_token": "valid-jwt"}},
            entry_point=entry,
            llm_gateway=_make_gateway(),
            response_schema=RAGStructuredResponse,
            error_log_path=error_log,
        )
    )
    assert async_result.orchestration_status == "completed"
    assert async_result.structured_response is not None
    assert RAGStructuredResponse.model_validate(async_result.structured_response).citations == ["NAEYC"]
    assert async_result.llm_metadata["used_fallback"] is True
    assert async_result.llm_metadata["model_name"] in {"gpt-6-luna", "deepseek/deepseek-v4-flash"}


def test_gateway_uses_prompt_template_objects_and_to_langchain_with_embedded_variables(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify `PromptTemplate` from `prompt_config.py` embeds variables into both system & user prompts."""
    captured_payloads: List[List[Dict[str, Any]]] = []

    def fake_completion(*args: Any, **kwargs: Any) -> ModelResponse:
        captured_payloads.append(list(kwargs.get("messages") or []))
        model = str(kwargs.get("model", ""))
        return _fake_model_response(model, "Tailored guidance for Maya.")

    monkeypatch.setattr(litellm, "completion", fake_completion)

    sys_tpl = PromptTemplate(
        name="custom_coach_system",
        role="system",
        defaults={"tone": "warm and evidence-based"},
        template=(
            "You are a specialist for {neurotype} learners (age band: {age_band}, "
            "focus: {focus}). Use a {tone} tone."
        ),
    )
    usr_tpl = PromptTemplate(
        name="custom_coach_user",
        role="user",
        defaults={"setting": "classroom"},
        template=(
            "Learner: {learner_name} | Age Band: {age_band} | Setting: {setting} | Focus: {focus}\n"
            "Context: {context}\n"
            "Question: {question}"
        ),
    )

    gateway = _make_gateway(system_prompt=sys_tpl, user_prompt=usr_tpl)

    # 1. `build_chat_prompt_template` uses `PromptTemplate.to_langchain()` with System/HumanMessagePromptTemplate.
    chat_prompt = gateway.build_chat_prompt_template(
        system_variables={"neurotype": "ADHD", "focus": "clinical framing"},
        user_variables={"focus": "practical steps"},
        include_history=True,
    )
    assert isinstance(chat_prompt, ChatPromptTemplate)
    assert isinstance(chat_prompt.messages[0], SystemMessagePromptTemplate)
    assert isinstance(chat_prompt.messages[1], MessagesPlaceholder)
    assert isinstance(chat_prompt.messages[2], HumanMessagePromptTemplate)
    assert set(chat_prompt.input_variables) == {"age_band", "learner_name", "context", "question"}

    # 2. `invoke` embeds shared + distinct per-role variables into both system and user prompts.
    reply = gateway.invoke(
        age_band="4-8",
        system_variables={
            "neurotype": "ADHD",
            "focus": "neuroscience guardrails",
            "tone": "structured and supportive",
        },
        user_variables={
            "learner_name": "Maya",
            "setting": "preschool classroom",
            "focus": "visual transitions",
            "context": "First-Then boards reduce transition anxiety.",
            "question": "What routine should we start with?",
        },
    )
    assert isinstance(reply, AIMessage)
    sent_messages = captured_payloads[0]
    assert sent_messages[0]["role"] == "system"
    assert "ADHD" in sent_messages[0]["content"]
    assert "4-8" in sent_messages[0]["content"]
    assert "neuroscience guardrails" in sent_messages[0]["content"]
    assert "structured and supportive" in sent_messages[0]["content"]
    assert sent_messages[1]["role"] == "user"
    assert "Maya" in sent_messages[1]["content"]
    assert "4-8" in sent_messages[1]["content"]
    assert "preschool classroom" in sent_messages[1]["content"]
    assert "visual transitions" in sent_messages[1]["content"]
    assert "First-Then boards" in sent_messages[1]["content"]

    # 3. `as_chain` uses `PromptTemplate.to_langchain()` + per-role pre-bound variables + runtime overrides.
    chain = gateway.as_chain(
        system_variables={"neurotype": "Autism", "focus": "sensory safety"},
        user_variables={"focus": "classroom checklist"},
        include_history=True,
    )
    chain_reply = chain.invoke(
        {
            "age_band": "6-12",
            "tone": "concise",
            "learner_name": "Leo",
            "conversation_history": [HumanMessage(content="Prior turn about noise sensitivity.")],
            "context": "Noise-canceling headphones reduce auditory overload.",
            "question": "How should we introduce headphones?",
        }
    )
    assert isinstance(chain_reply, AIMessage)
    chain_msgs = captured_payloads[1]
    assert "Autism" in chain_msgs[0]["content"]
    assert "6-12" in chain_msgs[0]["content"]
    assert "concise" in chain_msgs[0]["content"]
    assert "Prior turn about noise sensitivity." in chain_msgs[1]["content"]
    assert "Leo" in chain_msgs[2]["content"]
    assert "classroom checklist" in chain_msgs[2]["content"]
