"""Tests for centralized named system & user prompt templates and custom variable rendering."""

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Optional, TypedDict

from pydantic import BaseModel, Field
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.prompt_config import (
    PromptConfig,
    PromptTemplate,
    RenderedPromptPair,
    describe_output_schema,
    prompt_config,
)


def test_default_prompt_config_separates_system_and_user_prompts():
    expected_system = {
        "rag_system",
        "entry_router_system",
        "query_router_system",
        "query_rewrite_system",
        "context_grader_system",
        "hallucination_check_system",
        "summarization_system",
        "metadata_extraction_system",
        "structured_answer_system",
        "query_formulation_system",
        "context_entity_extraction_system",
        "query_decomposition_system",
    }
    expected_user = {
        "entry_router",
        "query_router",
        "query_rewrite",
        "rag_answer",
        "context_grader",
        "hallucination_check",
        "summarization",
        "metadata_extraction",
        "structured_answer",
        "query_formulation",
        "context_entity_extraction",
        "query_decomposition",
    }

    assert expected_system.issubset(set(prompt_config.system_names))
    assert expected_user.issubset(set(prompt_config.user_names))
    assert set(prompt_config.system_names).isdisjoint(set(prompt_config.user_names))
    assert len(prompt_config) == len(prompt_config.system_names) + len(prompt_config.user_names)

    for name in expected_system:
        assert prompt_config.has_system_prompt(name)
        assert not prompt_config.has_user_prompt(name)
        tpl = prompt_config.get_system_prompt(name)
        assert tpl.role == "system"

    for name in expected_user:
        assert prompt_config.has_user_prompt(name)
        assert not prompt_config.has_system_prompt(name)
        tpl = prompt_config.get_user_prompt(name)
        assert tpl.role == "user"


def test_dedicated_system_and_user_render_and_format():
    sys_prompt = prompt_config.render_system_prompt(
        "summarization_system",
        audience="Pediatric Occupational Therapists",
    )
    assert "Pediatric Occupational Therapists" in sys_prompt

    entry_sys = prompt_config.format_system_prompt(
        "entry_router_system",
        allowed_routes="'rag_retrieval', 'clarify'",
    )
    assert "'rag_retrieval', 'clarify'" in entry_sys

    user_prompt = prompt_config.render_user_prompt(
        "rag_answer",
        question="What process art supports tactile regulation?",
        context="Open-ended clay and finger-paint trays support graded tactile exploration.",
        audience="Educator",
    )
    assert "Target Audience: Educator" in user_prompt
    assert "What process art supports tactile regulation?" in user_prompt

    # Mapping + default fallback via unified render/format also still works
    rendered_system = prompt_config.format(
        "rag_system",
        {"tone": "concise and clinical-adjacent"},
    )
    assert "neurodivergent education and developmental neuroscience" in rendered_system
    assert "concise and clinical-adjacent" in rendered_system

    # Templates containing literal JSON braces
    graded = prompt_config.get_user_prompt("context_grader").format(
        question="How does working memory relate to ADHD?",
        context="Working memory capacity is frequently taxed during multi-step tasks.",
    )
    assert '{"relevant": true|false' in graded


def test_same_name_isolation_between_system_and_user_registries():
    cfg = PromptConfig(include_defaults=False)

    cfg.register_system_prompt(
        "entry_node",
        "You are a {role_name} classifier for {domain}.",
        defaults={"role_name": "strict JSON"},
    )
    cfg.register_user_prompt(
        "entry_node",
        "Classify message for {domain}: {query}",
    )

    assert cfg.system_names == ["entry_node"]
    assert cfg.user_names == ["entry_node"]
    assert cfg.has_system_prompt("entry_node")
    assert cfg.has_user_prompt("entry_node")

    assert cfg.get_system_variables("entry_node") == ("role_name", "domain")
    assert cfg.get_required_system_variables("entry_node") == ("domain",)
    assert cfg.get_user_variables("entry_node") == ("domain", "query")
    assert cfg.get_required_user_variables("entry_node") == ("domain", "query")

    sys_out = cfg.render_system_prompt("entry_node", domain="NeuroRAG")
    usr_out = cfg.render_user_prompt("entry_node", domain="NeuroRAG", query="Help with focus")
    assert sys_out == "You are a strict JSON classifier for NeuroRAG."
    assert usr_out == "Classify message for NeuroRAG: Help with focus"

    # Pair rendering with shared + role-specific variables
    pair = cfg.render_pair(
        "entry_node",
        "entry_node",
        domain="NeuroRAG",
        query="Help with focus",
        system_variables={"role_name": "multilingual"},
    )
    assert isinstance(pair, RenderedPromptPair)
    sys_unpacked, usr_unpacked = pair
    assert sys_unpacked == "You are a multilingual classifier for NeuroRAG."
    assert usr_unpacked == "Classify message for NeuroRAG: Help with focus"


def test_partial_binding_and_validation_errors():
    cfg = PromptConfig()
    partial_sys = cfg.partial_system_prompt("rag_system", domain="sensory processing")
    assert partial_sys.role == "system"
    assert "sensory processing" in partial_sys.render()

    partial_user = cfg.partial_user_prompt(
        "rag_answer",
        audience="Clinician",
        instructions="Keep clinical disclaimers visible.",
    )
    assert partial_user.role == "user"
    assert partial_user.required_variables == ("context", "question")
    rendered = partial_user.render(
        context="Visual schedules reduce transition anxiety.",
        question="How do visual schedules help?",
    )
    assert "Target Audience: Clinician" in rendered

    # Missing required variables raise KeyError
    with pytest.raises(KeyError, match="Missing required variable"):
        cfg.render_user_prompt("rag_answer", question="Only question")

    # Unknown system/user lookup errors are role-specific
    with pytest.raises(KeyError, match="Unknown system prompt template"):
        cfg.get_system_prompt("rag_answer")

    with pytest.raises(KeyError, match="Unknown user prompt template"):
        cfg.get_user_prompt("rag_system")

    # strict=True rejects unused variables
    with pytest.raises(ValueError, match="Unexpected variable"):
        cfg.render_user_prompt(
            "summarization",
            content="Short text.",
            extra_unused="boom",
            strict=True,
        )

    # Invalid role raises ValueError
    with pytest.raises(ValueError, match="invalid role"):
        PromptTemplate(name="bad_role", template="Hi {x}", role="assistant")  # type: ignore[arg-type]


def test_register_unregister_and_langchain_interop():
    cfg = PromptConfig(
        system_prompts={"sys": "Act as {persona}."},
        user_prompts={"usr": "Topic: {topic}, Detail: {detail}"},
        include_defaults=False,
    )
    assert cfg.render_pair("sys", "usr", persona="Tutor", topic="Sensory", detail="Tactile") == (
        "Act as Tutor.",
        "Topic: Sensory, Detail: Tactile",
    )

    with pytest.raises(ValueError, match="already registered"):
        cfg.register_system_prompt("sys", "Duplicate {x}", overwrite=False)

    with pytest.raises(ValueError, match="already registered"):
        cfg.register_user_prompt("usr", "Duplicate {x}", overwrite=False)

    with pytest.raises(ValueError, match="Invalid placeholder syntax"):
        cfg.register_system_prompt("bad_syntax", "Unclosed {brace")

    lc_prompt = cfg.get_user_prompt("usr").to_langchain()
    assert lc_prompt.format(topic="ADHD", detail="Executive Function") == (
        "Topic: ADHD, Detail: Executive Function"
    )

    removed_sys = cfg.unregister_system_prompt("sys")
    removed_usr = cfg.unregister_user_prompt("usr")
    assert removed_sys.role == "system"
    assert removed_usr.role == "user"
    assert not cfg.has_system_prompt("sys")
    assert not cfg.has_user_prompt("usr")


class _StrategyAnswerModel(BaseModel):
    summary: str = Field(description="Concise evidence-backed summary")
    strategies: List[str]
    age_band: Optional[str] = None


@dataclass
class _DataclassAnswer:
    title: str
    steps: List[str]
    caution: str = "Non-diagnostic"


class _TypedDictAnswer(TypedDict):
    answer: str
    citations: List[str]


def test_structured_answer_template_with_class_structures_and_custom_params():
    # 1. Pydantic BaseModel via render_structured_prompt with custom query params
    pair = prompt_config.render_structured_prompt(
        query="What process art supports tactile modulation?",
        output_structure=_StrategyAnswerModel,
        context="Open-ended clay trays support graded tactile exploration.",
        query_params={"age_band": "4-8", "audience": "Educator"},
        neurotype="Autism",
        max_strategies=3,
    )
    assert isinstance(pair, RenderedPromptPair)
    assert "Class: _StrategyAnswerModel" in pair.system
    assert '"summary"' in pair.system
    assert '"Concise evidence-backed summary"' in pair.system
    assert "Class: _StrategyAnswerModel" in pair.user
    assert '"age_band": "4-8"' in pair.user
    assert '"neurotype": "Autism"' in pair.user
    assert '"max_strategies": 3' in pair.user
    assert "What process art supports tactile modulation?" in pair.user

    # 2. Direct render_user_prompt passing a class + dict directly
    direct_user = prompt_config.render_user_prompt(
        "structured_answer",
        query="How do visual timers help?",
        output_schema=_DataclassAnswer,
        query_params={"age_band": "6-12", "setting": "classroom"},
    )
    assert "Class: _DataclassAnswer" in direct_user
    assert '"caution"' in direct_user
    assert '"default": "Non-diagnostic"' in direct_user
    assert '"setting": "classroom"' in direct_user

    # 3. TypedDict and raw JSON schema dict
    td_schema = describe_output_schema(_TypedDictAnswer)
    assert "Class: _TypedDictAnswer" in td_schema
    assert '"citations"' in td_schema

    dict_schema = describe_output_schema(
        {"type": "object", "properties": {"answer": {"type": "string"}}}
    )
    assert '"answer"' in dict_schema

    # 4. Empty/unannotated class raises ValueError; unsupported type raises TypeError
    class _EmptyClass:
        pass

    with pytest.raises(ValueError, match="no type annotations"):
        describe_output_schema(_EmptyClass)

    with pytest.raises(TypeError, match="Unsupported output_structure type"):
        describe_output_schema(12345)
