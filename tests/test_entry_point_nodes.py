"""Unit tests for the LangGraph EntryPoint class, nodes, and state schemas."""

import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.nodes.curriculum import Curriculum
from app.agents.nodes.entry import EntryPoint
from app.agents.states import EntryPointState, ExtractedContextEntities, UserState


class _MockGenAIClient:
    """Minimal mock of `google.genai.Client` supporting `models.generate_content`."""

    def __init__(self, responses_by_schema: Dict[str, Dict[str, Any]]) -> None:
        self._responses = responses_by_schema
        self.calls: list[Dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: str, config: Any = None) -> SimpleNamespace:
        schema_cls = getattr(config, "response_schema", None)
        schema_name = schema_cls.__name__ if schema_cls is not None else ""
        self.calls.append({"model": model, "contents": contents, "schema": schema_name})
        payload = self._responses.get(schema_name, {})
        return SimpleNamespace(text=json.dumps(payload))


def test_retrieve_user_profile_calls_endpoint_and_returns_user_state():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "profile": {
                    "name": "Maya Lin",
                    "uuid": "user-123",
                    "email": "maya@example.org",
                    "active_evaluations": [
                        "Sensory regulation baseline Q1",
                        {"summary": "Fine motor observation notes"},
                    ],
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    entry = EntryPoint(
        backend_url="https://api.example.test",
        http_client=client,
        use_llm=False,
    )

    state = EntryPointState(
        user_id="user-123",
        raw_query="How do I support transitions?",
    )
    run_config = {"configurable": {"jwt_token": "secret-jwt-token"}}
    update = entry.retrieve_user_profile(state, config=run_config)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert str(req.url) == "https://api.example.test/users/user-123/profile"
    assert req.headers["Authorization"] == "Bearer secret-jwt-token"

    user_state = update["user_state"]
    assert isinstance(user_state, UserState)
    assert user_state.name == "Maya Lin"
    assert user_state.uuid == "user-123"
    assert user_state.email == "maya@example.org"
    assert user_state.active_evaluations == [
        "Sensory regulation baseline Q1",
        "Fine motor observation notes",
    ]


def test_retrieve_user_profile_strict_vs_fallback_on_http_error():
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Service unavailable"})

    client = httpx.Client(transport=httpx.MockTransport(failing_handler))

    strict_entry = EntryPoint(
        backend_url="https://api.example.test",
        http_client=client,
        strict_profile_fetch=True,
        use_llm=False,
    )
    with pytest.raises(httpx.HTTPStatusError):
        strict_entry.retrieve_user_profile(EntryPointState(user_id="u-err"))

    resilient_entry = EntryPoint(
        backend_url="https://api.example.test",
        http_client=client,
        strict_profile_fetch=False,
        use_llm=False,
    )
    update = resilient_entry.retrieve_user_profile(EntryPointState(user_id="u-err"))
    assert isinstance(update["user_state"], UserState)
    assert update["user_state"].uuid == "u-err"
    assert update["node_errors"]


def test_clean_and_formulate_query_normalizes_noise_and_resolves_context():
    entry = EntryPoint(use_llm=False)

    state = EntryPointState(
        raw_query="  Hi,   can you please tell me   what helps with it\u200b during   transitions???  ",
        conversation_history=[
            "We are working on tactile defensiveness in a 4-year-old autistic child."
        ],
    )
    update = entry.clean_and_formulate_query(state)

    assert update["cleaned_query"] == "What helps with it during transitions?"
    assert "What helps with it during transitions?" in update["formulated_query"]
    assert "4-year-old autistic child" in update["formulated_query"]


def test_extract_context_entities_populates_structured_filters_and_constraints():
    entry = EntryPoint(use_llm=False)

    state = EntryPointState(
        formulated_query=(
            "What sensory-friendly process art scaffolding strategies from NAEYC help a "
            "4-year-old autistic child with tactile processing in the preschool classroom?"
        )
    )
    update = entry.extract_context_entities(state)
    entities = update["extracted_entities"]

    assert isinstance(entities, ExtractedContextEntities)
    assert "Autism" in entities.neurotypes
    assert "Tactile Processing" in entities.cognitive_domains
    assert entities.age_band == "4"
    assert entities.support_focus == "Process Art"
    assert entities.audience == "Educator"
    assert entities.evidence_source == "NAEYC"
    assert "NAEYC" in entities.entities
    assert "classroom" in entities.constraints

    filters = entities.to_metadata_filters()
    assert filters["neurotypes"] == ["Autism"]
    assert filters["evidence_source"] == "NAEYC"


def test_decompose_query_breaks_compound_query_into_unique_queries():
    entry = EntryPoint(use_llm=False)

    compound_state = EntryPointState(
        formulated_query=(
            "How does working memory affect ADHD in ages 6-12? "
            "What visual supports help in the classroom? "
            "How does working memory affect ADHD in ages 6-12?"
        )
    )
    compound_update = entry.decompose_query(compound_state)
    assert compound_update["decomposed_queries"] == [
        "How does working memory affect ADHD in ages 6-12?",
        "What visual supports help in the classroom?",
    ]

    # Single-intent query containing 'and' between noun phrases should remain one query.
    atomic_state = EntryPointState(
        formulated_query="What visual schedules support children with Autism and ADHD?"
    )
    atomic_update = entry.decompose_query(atomic_state)
    assert atomic_update["decomposed_queries"] == [
        "What visual schedules support children with Autism and ADHD?"
    ]


def test_entry_point_full_langgraph_flow_with_llm_and_async():
    seen_auth_headers: list[str | None] = []

    def profile_handler(request: httpx.Request) -> httpx.Response:
        seen_auth_headers.append(request.headers.get("Authorization"))
        return httpx.Response(
            200,
            json={
                "name": "Jordan Patel",
                "uuid": "uuid-999",
                "email": "jordan@school.edu",
                "active_evaluations": ["Classroom sensory audit"],
            },
        )

    mock_llm = _MockGenAIClient(
        {
            "QueryFormulationResult": {
                "formulated_query": (
                    "What sensory accommodation and scaffolding strategies support a "
                    "6-12 year old child with ADHD and Autism during classroom transitions?"
                ),
                "rationale": "Cleaned greeting and preserved clinical/setting context.",
            },
            "ExtractedContextEntities": {
                "age_band": "6 to 12",
                "neurotypes": ["ADHD", "Autism"],
                "cognitive_domains": ["Executive Function"],
                "support_focus": "Sensory Accommodation",
                "audience": "Educator",
                "entities": ["Vygotsky"],
                "constraints": ["classroom", "transitions"],
            },
            "QueryDecompositionResult": {
                "unique_queries": [
                    "What sensory accommodation strategies support ages 6-12 with ADHD and Autism during classroom transitions?",
                    "What scaffolding strategies support ages 6-12 with ADHD and Autism during classroom transitions?",
                    "what sensory accommodation strategies support ages 6-12 with adhd and autism during classroom transitions",
                ],
                "is_compound": True,
            },
        }
    )

    entry = EntryPoint(
        backend_url="https://backend.local",
        http_client=httpx.Client(transport=httpx.MockTransport(profile_handler)),
        llm_client=mock_llm,
        use_llm=True,
    )

    final_state = entry.run(
        raw_query="Hello, could you help me find sensory accommodation and scaffolding strategies for ages 6-12 with ADHD and Autism during classroom transitions?",
        user_id="uuid-999",
        jwt_token="run-jwt-999",
    )

    assert isinstance(final_state, EntryPointState)
    assert final_state.user_state is not None
    assert final_state.user_state.name == "Jordan Patel"
    assert final_state.user_state.active_evaluations == ["Classroom sensory audit"]
    assert final_state.cleaned_query.startswith("Find sensory accommodation")
    assert "classroom transitions" in final_state.formulated_query
    assert final_state.extracted_entities.age_band == "6-12"
    assert "ADHD" in final_state.extracted_entities.neurotypes
    assert "Autism" in final_state.extracted_entities.neurotypes
    assert "Vygotsky" in final_state.extracted_entities.entities
    assert "transitions" in final_state.extracted_entities.constraints
    # Duplicate differing only by casing/trailing punctuation is removed.
    assert len(final_state.decomposed_queries) == 2

    # Verify the compiled graph also executes cleanly asynchronously.
    compiled = entry.compile()
    async_result = asyncio.run(
        compiled.ainvoke(
            EntryPointState(
                user_id="uuid-999",
                raw_query="What helps working memory in ages 6-12?",
            )
        )
    )
    validated = EntryPointState.model_validate(async_result)
    assert validated.user_state is not None
    assert validated.user_state.uuid == "uuid-999"
    assert len(validated.decomposed_queries) == 2
    assert seen_auth_headers[0] == "Bearer run-jwt-999"


def test_config_user_profile_url_resolution():
    from app.config import settings

    assert settings.get_user_profile_url(
        user_id="abc-1",
        backend_url="https://api.example.com/",
        endpoint="/api/v1/users/{user_id}/profile",
    ) == "https://api.example.com/api/v1/users/abc-1/profile"
    assert settings.get_user_profile_url(
        user_id="abc-1",
        endpoint="https://auth.example.com/profile/{user_id}",
    ) == "https://auth.example.com/profile/abc-1"
    assert settings.get_user_evaluations_url(
        user_id="abc-1",
        backend_url="https://api.example.com/",
        endpoint="/api/v1/users/{uuid}/evaluations",
    ) == "https://api.example.com/api/v1/users/abc-1/evaluations"


def test_retrieve_evaluation_filters_non_deprecated_strings_for_user():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "evaluations": [
                    {
                        "user_id": "uuid-42",
                        "_is_deprecacted": False,
                        "evaluation": "Baseline tactile modulation progress",
                    },
                    {
                        "user_id": "uuid-42",
                        "_is_deprecacted": True,
                        "evaluation": "Superseded baseline Q1",
                    },
                    {
                        "user_id": "uuid-42",
                        "is_deprecated": False,
                        "summary": "Classroom visual schedule adherence",
                    },
                    {
                        "user_id": "other-user",
                        "is_deprecated": False,
                        "evaluation": "Other user's evaluation should be excluded",
                    },
                    "Direct active string evaluation",
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    entry = EntryPoint(
        backend_url="https://api.example.test",
        http_client=client,
        use_llm=False,
    )

    evals = entry.retrieve_evaluation(
        uuid="uuid-42",
        config={"configurable": {"jwt_token": "eval-jwt-42"}},
    )

    assert len(captured_requests) == 1
    assert str(captured_requests[0].url) == "https://api.example.test/users/uuid-42/evaluations"
    assert captured_requests[0].headers["Authorization"] == "Bearer eval-jwt-42"
    assert evals == [
        "Baseline tactile modulation progress",
        "Classroom visual schedule adherence",
        "Direct active string evaluation",
    ]
    assert all(isinstance(item, str) for item in evals)


def test_retrieve_evaluation_query_params_and_error_handling():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json=[
                {"_is_deprecated": False, "evaluation_text": "Active speech clarity notes"},
                {"_is_deprecated": "true", "evaluation_text": "Old speech notes"},
            ],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    entry = EntryPoint(
        backend_url="https://api.example.test",
        evaluation_endpoint="/evaluations",
        http_client=client,
        use_llm=False,
    )

    state = EntryPointState(user_id="user-77")
    evals = entry.retrieve_evaluation(state, config={"configurable": {"jwt_token": "tok-77"}})

    assert len(captured_requests) == 1
    assert captured_requests[0].url.params["user_id"] == "user-77"
    assert captured_requests[0].url.params["is_deprecated"] == "false"
    assert evals == ["Active speech clarity notes"]

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "db down"})

    failing_client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    resilient = EntryPoint(
        backend_url="https://api.example.test",
        http_client=failing_client,
        strict_profile_fetch=False,
        use_llm=False,
    )
    assert resilient.retrieve_evaluation("user-77") == []

    strict = EntryPoint(
        backend_url="https://api.example.test",
        http_client=failing_client,
        strict_profile_fetch=True,
        use_llm=False,
    )
    with pytest.raises(httpx.HTTPStatusError):
        strict.retrieve_evaluation("user-77")


def test_curriculum_class_exposes_three_lifecycle_methods():
    curriculum = Curriculum()
    state = EntryPointState(user_id="u-1", raw_query="Build sensory routine")
    cfg = {"configurable": {"thread_id": "t-1"}}

    assert curriculum.pre_generate(state, cfg) == {}
    assert curriculum.generate(state, cfg) == {}
    assert curriculum.post_generate(state, cfg) == {}
