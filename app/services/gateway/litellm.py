"""LiteLLM Gateway using LangChain (`ChatLiteLLMRouter`) with least-busy fallback routing.

Routes LLM chat completions through `litellm.Router` wrapped by `langchain_litellm.ChatLiteLLMRouter`:
- Model names, routing settings, and provider API keys are loaded from `.env` via `app.config.settings`.
- Primary group (`"primary"`): `settings.LITELLM_PRIMARY_MODEL` (`gemini/gemini-3.5-flash-lite`).
- Fallback group (`"fallback"`): `settings.LITELLM_FALLBACK_MODELS` (`gpt-6-luna`,
  `deepseek/deepseek-v4-flash`) load-balanced under `routing_strategy="least-busy"`.
- System and user `PromptTemplate` instances are resolved from `app.prompt_config` and converted
  via `PromptTemplate.to_langchain()` for LangChain chains and structured outputs.

Defined here in `app/services/gateway/litellm.py` and wired into `app/services/retreival/graph.py`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Type, TypeVar, Union

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, Field

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

from app import observe_block as _logfire_span
from app.config import Settings, settings
from app.prompt_config import (
    PromptConfig,
    PromptRole,
    PromptTemplate,
    RenderedPromptPair,
    describe_output_schema,
    prompt_config,
)

TModel = TypeVar("TModel", bound=BaseModel)
StructuredOutputMethod = Literal["json_schema", "function_calling", "json_mode"]
PromptSpec = Union[str, PromptTemplate]


class RAGStructuredResponse(BaseModel):
    """Default Pydantic structured output schema for grounded RAG answers via `LiteLLMGateway`."""

    answer: str = Field(..., description="Direct, evidence-grounded answer addressing the user's question.")
    key_strategies: List[str] = Field(
        default_factory=list,
        description="Actionable pedagogical, sensory, or support strategies drawn from the context.",
    )
    citations: List[str] = Field(
        default_factory=list,
        description="Source documents, guidelines, or authorities referenced in the answer.",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 based on evidence sufficiency.",
    )
    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="Optional suggested follow-up questions to refine support.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when retrieved context or user constraints are insufficient.",
    )


# ==============================================================================
# CONFIGURATION CONSTANTS (SOURCED FROM `.env` VIA `app.config.settings`)
# ==============================================================================

PRIMARY_MODEL_GROUP = "primary"
FALLBACK_MODEL_GROUP = "fallback"

DEFAULT_PRIMARY_MODEL: str = settings.get_litellm_primary_model()
DEFAULT_FALLBACK_MODELS: Tuple[str, ...] = tuple(settings.get_litellm_fallback_models())
DEFAULT_ROUTING_STRATEGY: str = settings.LITELLM_ROUTING_STRATEGY

_MODEL_ALIASES: Dict[str, str] = {
    "gemini-3.5-flas-lite": "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.5-flas-lite": "gemini/gemini-3.5-flash-lite",
    "gemini-3.5-flash-lite": "gemini/gemini-3.5-flash-lite",
    "openai/gpt-6-luna": "gpt-6-luna",
    "deepseek-v4-flash": "deepseek/deepseek-v4-flash",
}


def normalize_litellm_model_name(model_name: str) -> str:
    """Normalize shorthand or misspelled model identifiers to canonical LiteLLM model strings."""
    cleaned = str(model_name or "").strip()
    if not cleaned:
        raise ValueError("Model name must be a non-empty string.")
    lower = cleaned.lower()
    if lower in _MODEL_ALIASES:
        return _MODEL_ALIASES[lower]
    if lower.startswith("gemini-") and "/" not in cleaned:
        return f"gemini/{cleaned}"
    if lower.startswith("deepseek-") and "/" not in cleaned:
        return f"deepseek/{cleaned}"
    return cleaned


def _slugify_model_id(prefix: str, model_name: str) -> str:
    """Build a deterministic, readable LiteLLM deployment identifier."""
    slug = model_name.replace("/", "-").replace(":", "-").strip("-").lower()
    return f"{prefix}-{slug}"


def _infer_provider(model_name: str) -> Optional[str]:
    """Map a LiteLLM model identifier to its canonical provider key."""
    lower = model_name.lower()
    if lower.startswith("gemini/") or "gemini" in lower:
        return "gemini"
    if lower.startswith("deepseek/") or "deepseek" in lower:
        return "deepseek"
    if lower.startswith(("openai/", "gpt-", "o1", "o3")):
        return "openai"
    if lower.startswith("anthropic/") or "claude" in lower:
        return "anthropic"
    if lower.startswith("groq/"):
        return "groq"
    return None


# ==============================================================================
# LITELLM GATEWAY CLASS (LANGCHAIN + LITELLM ROUTER)
# ==============================================================================


class LiteLLMGateway:
    """LangChain-backed LiteLLM gateway with primary model and least-busy fallback pool."""

    def __init__(
        self,
        *,
        app_settings: Optional[Settings] = None,
        primary_model: Optional[str] = None,
        fallback_models: Optional[Sequence[str]] = None,
        routing_strategy: Optional[str] = None,
        primary_group: str = PRIMARY_MODEL_GROUP,
        fallback_group: str = FALLBACK_MODEL_GROUP,
        prompt_registry: Optional[PromptConfig] = None,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: str = "rag_system",
        user_prompt_name: str = "rag_answer",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        num_retries: Optional[int] = None,
        allowed_fails: Optional[int] = None,
        cooldown_time: Optional[float] = None,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        deepseek_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        router: Optional[Any] = None,
        chat_model: Optional[Any] = None,
        router_kwargs: Optional[Mapping[str, Any]] = None,
        chat_model_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.app_settings: Settings = app_settings if app_settings is not None else settings

        raw_primary = (
            primary_model if primary_model is not None else self.app_settings.get_litellm_primary_model()
        )
        self.primary_model = normalize_litellm_model_name(raw_primary)

        raw_fallbacks = (
            self.app_settings.get_litellm_fallback_models()
            if fallback_models is None
            else fallback_models
        )
        self.fallback_models: Tuple[str, ...] = tuple(
            normalize_litellm_model_name(m) for m in raw_fallbacks if str(m).strip()
        )
        self.routing_strategy = (
            str(
                routing_strategy
                if routing_strategy is not None
                else self.app_settings.LITELLM_ROUTING_STRATEGY
            ).strip()
            or "least-busy"
        )
        self.primary_group = str(primary_group).strip() or PRIMARY_MODEL_GROUP
        self.fallback_group = str(fallback_group).strip() or FALLBACK_MODEL_GROUP

        self.prompt_registry: PromptConfig = prompt_registry if prompt_registry is not None else prompt_config
        self.system_prompt: PromptSpec = system_prompt if system_prompt is not None else system_prompt_name
        self.user_prompt: PromptSpec = user_prompt if user_prompt is not None else user_prompt_name
        self.system_prompt_name: str = self._prompt_label(self.system_prompt)
        self.user_prompt_name: str = self._prompt_label(self.user_prompt)

        self.temperature = (
            float(self.app_settings.LITELLM_TEMPERATURE) if temperature is None else float(temperature)
        )
        self.max_tokens = self.app_settings.LITELLM_MAX_TOKENS if max_tokens is None else int(max_tokens)
        self.timeout = float(self.app_settings.LITELLM_TIMEOUT_SECONDS) if timeout is None else float(timeout)
        self.num_retries = int(self.app_settings.LITELLM_NUM_RETRIES) if num_retries is None else int(num_retries)
        self.allowed_fails = (
            int(self.app_settings.LITELLM_ALLOWED_FAILS) if allowed_fails is None else int(allowed_fails)
        )
        self.cooldown_time = (
            float(self.app_settings.LITELLM_COOLDOWN_TIME) if cooldown_time is None else float(cooldown_time)
        )

        self._api_key_overrides: Dict[str, str] = {
            provider: key
            for provider, key in (
                ("gemini", gemini_api_key),
                ("openai", openai_api_key),
                ("deepseek", deepseek_api_key),
                ("anthropic", anthropic_api_key),
                ("groq", groq_api_key),
            )
            if key
        }
        self._router: Optional[Any] = router
        self._chat_model: Optional[Any] = chat_model
        self._router_kwargs: Dict[str, Any] = dict(router_kwargs or {})
        self._chat_model_kwargs: Dict[str, Any] = dict(chat_model_kwargs or {})

    # ------------------------------------------------------------------
    # Router & LangChain ChatLiteLLMRouter Construction
    # ------------------------------------------------------------------

    def _resolve_api_key(self, model_name: str) -> Optional[str]:
        """Resolve provider API key from explicit overrides or `.env` via `app.config.settings`."""
        provider = _infer_provider(model_name)
        if provider and provider in self._api_key_overrides:
            return self._api_key_overrides[provider]
        return self.app_settings.get_litellm_api_key(model_name)

    def _build_deployment(self, group: str, id_prefix: str, model_name: str) -> Dict[str, Any]:
        params: Dict[str, Any] = {"model": model_name}
        api_key = self._resolve_api_key(model_name)
        if api_key:
            params["api_key"] = api_key
        return {
            "model_name": group,
            "litellm_params": params,
            "model_info": {"id": _slugify_model_id(id_prefix, model_name)},
        }

    def build_model_list(self) -> List[Dict[str, Any]]:
        """Build the LiteLLM Router `model_list` separating primary and least-busy fallback pools."""
        deployments = [self._build_deployment(self.primary_group, "primary", self.primary_model)]
        deployments.extend(
            self._build_deployment(self.fallback_group, "fallback", fb_model)
            for fb_model in self.fallback_models
        )
        return deployments

    def build_fallbacks(self) -> List[Dict[str, List[str]]]:
        """Build the LiteLLM Router fallback map from the primary group to the fallback pool."""
        return [{self.primary_group: [self.fallback_group]}] if self.fallback_models else []

    def build_router(self) -> Any:
        """Instantiate `litellm.Router` configured with `least-busy` fallback routing."""
        from litellm import Router

        kwargs: Dict[str, Any] = {
            "model_list": self.build_model_list(),
            "routing_strategy": self.routing_strategy,
            "fallbacks": self.build_fallbacks(),
            "num_retries": self.num_retries,
            "allowed_fails": self.allowed_fails,
            "cooldown_time": self.cooldown_time,
            "timeout": self.timeout,
            **self._router_kwargs,
        }
        return Router(**kwargs)

    @property
    def router(self) -> Any:
        """Return the cached `litellm.Router` instance (lazily constructed)."""
        if self._router is None:
            self._router = self.build_router()
        return self._router

    def build_chat_model(self) -> Any:
        """Instantiate LangChain's `ChatLiteLLMRouter` bound to `self.router`."""
        from langchain_litellm import ChatLiteLLMRouter

        kwargs: Dict[str, Any] = {
            "router": self.router,
            "model": self.primary_group,
            "temperature": self.temperature,
            **self._chat_model_kwargs,
        }
        if self.max_tokens is not None:
            kwargs.setdefault("max_tokens", self.max_tokens)
        return ChatLiteLLMRouter(**kwargs)

    @property
    def chat_model(self) -> Any:
        """Return the cached LangChain `ChatLiteLLMRouter` instance (lazily constructed)."""
        if self._chat_model is None:
            self._chat_model = self.build_chat_model()
        return self._chat_model

    def has_configured_credentials(self) -> bool:
        """Return True when at least one configured primary/fallback provider key is available."""
        return any(self._resolve_api_key(m) for m in (self.primary_model, *self.fallback_models))

    # ------------------------------------------------------------------
    # Prompt Resolution via `PromptTemplate` in `app/prompt_config.py`
    # ------------------------------------------------------------------

    @staticmethod
    def _prompt_label(spec: PromptSpec) -> str:
        return spec.name if isinstance(spec, PromptTemplate) else str(spec)

    def _resolve_template(
        self,
        role: PromptRole,
        prompt: Optional[PromptSpec],
        prompt_name: Optional[str],
    ) -> PromptTemplate:
        default_spec = self.system_prompt if role == "system" else self.user_prompt
        target: PromptSpec = (
            prompt if prompt is not None else (prompt_name if prompt_name is not None else default_spec)
        )
        if isinstance(target, PromptTemplate):
            return target
        return self.prompt_registry.get_template(str(target), role=role)

    def resolve_system_template(
        self,
        system_prompt: Optional[PromptSpec] = None,
        *,
        system_prompt_name: Optional[str] = None,
    ) -> PromptTemplate:
        """Resolve a system `PromptTemplate` from an explicit `PromptTemplate` or `prompt_config` name."""
        return self._resolve_template("system", system_prompt, system_prompt_name)

    def resolve_user_template(
        self,
        user_prompt: Optional[PromptSpec] = None,
        *,
        user_prompt_name: Optional[str] = None,
    ) -> PromptTemplate:
        """Resolve a user `PromptTemplate` from an explicit `PromptTemplate` or `prompt_config` name."""
        return self._resolve_template("user", user_prompt, user_prompt_name)

    def build_chat_prompt_template(
        self,
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: Optional[str] = None,
        user_prompt_name: Optional[str] = None,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        include_history: bool = False,
        history_variable: str = "conversation_history",
    ) -> ChatPromptTemplate:
        """Convert system & user `PromptTemplate` instances into a LangChain `ChatPromptTemplate`."""
        sys_tpl = self.resolve_system_template(system_prompt, system_prompt_name=system_prompt_name)
        usr_tpl = self.resolve_user_template(user_prompt, user_prompt_name=user_prompt_name)
        if system_variables:
            sys_tpl = sys_tpl.partial(system_variables)
        if user_variables:
            usr_tpl = usr_tpl.partial(user_variables)

        prompt_messages: List[Any] = [SystemMessagePromptTemplate(prompt=sys_tpl.to_langchain())]
        if include_history:
            prompt_messages.append(MessagesPlaceholder(variable_name=history_variable, optional=True))
        prompt_messages.append(HumanMessagePromptTemplate(prompt=usr_tpl.to_langchain()))
        return ChatPromptTemplate.from_messages(prompt_messages)

    def render_prompts(
        self,
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: Optional[str] = None,
        user_prompt_name: Optional[str] = None,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        strict: bool = False,
        **shared_variables: Any,
    ) -> RenderedPromptPair:
        """Resolve and render the `(system, user)` `PromptTemplate` pair from `prompt_config.py`."""
        if rendered_prompts is not None:
            return rendered_prompts

        sys_tpl = self.resolve_system_template(system_prompt, system_prompt_name=system_prompt_name)
        usr_tpl = self.resolve_user_template(user_prompt, user_prompt_name=user_prompt_name)
        sys_vars = {**shared_variables, **(system_variables or {})}
        usr_vars = {**shared_variables, **(user_variables or {})}
        return RenderedPromptPair(
            system=sys_tpl.format(sys_vars, strict=strict),
            user=usr_tpl.format(usr_vars, strict=strict),
        )

    def build_messages(
        self,
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: Optional[str] = None,
        user_prompt_name: Optional[str] = None,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        conversation_history: Optional[Sequence[Union[str, BaseMessage]]] = None,
        strict: bool = False,
        **shared_variables: Any,
    ) -> List[BaseMessage]:
        """Build LangChain chat messages `[SystemMessage, *history, HumanMessage]` from `PromptTemplate`."""
        pair = self.render_prompts(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
            rendered_prompts=rendered_prompts,
            strict=strict,
            **shared_variables,
        )
        messages: List[BaseMessage] = [SystemMessage(content=pair.system)]
        for turn in conversation_history or ():
            if isinstance(turn, BaseMessage):
                messages.append(turn)
            elif isinstance(turn, str) and turn.strip():
                messages.append(HumanMessage(content=turn.strip()))
        messages.append(HumanMessage(content=pair.user))
        return messages

    def as_chain(
        self,
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: Optional[str] = None,
        user_prompt_name: Optional[str] = None,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        include_history: bool = False,
        history_variable: str = "conversation_history",
    ) -> Runnable:
        """Create a LangChain LCEL runnable (`ChatPromptTemplate | ChatLiteLLMRouter`)."""
        return (
            self.build_chat_prompt_template(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                system_prompt_name=system_prompt_name,
                user_prompt_name=user_prompt_name,
                system_variables=system_variables,
                user_variables=user_variables,
                include_history=include_history,
                history_variable=history_variable,
            )
            | self.chat_model
        )

    # ------------------------------------------------------------------
    # Structured Output via LangChain (`with_structured_output`)
    # ------------------------------------------------------------------

    def with_structured_output(
        self,
        output_schema: Union[Type[TModel], type, Dict[str, Any]],
        *,
        method: StructuredOutputMethod = "json_schema",
        include_raw: bool = False,
        strict: Optional[bool] = None,
    ) -> Runnable:
        """Return a LangChain `Runnable` bound to `output_schema` (Pydantic class, TypedDict, or JSON schema)."""
        return self.chat_model.with_structured_output(
            output_schema,
            method=method,
            include_raw=include_raw,
            strict=strict,
        )

    def _prepare_structured_templates(
        self,
        output_schema: Union[Type[TModel], type, Dict[str, Any]],
        *,
        system_prompt: Optional[PromptSpec],
        user_prompt: Optional[PromptSpec],
        system_prompt_name: str,
        user_prompt_name: str,
        system_variables: Optional[Mapping[str, Any]],
        user_variables: Optional[Mapping[str, Any]],
        query_params: Optional[Mapping[str, Any]] = None,
        shared_keys: Sequence[str] = (),
    ) -> Tuple[PromptTemplate, PromptTemplate, Dict[str, Any], Dict[str, Any]]:
        """Resolve structured templates and auto-inject serialized `output_schema` / `query_params`."""
        sys_tpl = self.resolve_system_template(system_prompt, system_prompt_name=system_prompt_name)
        usr_tpl = self.resolve_user_template(user_prompt, user_prompt_name=user_prompt_name)
        schema_description = describe_output_schema(output_schema)
        shared_set = set(shared_keys)

        sys_vars = dict(system_variables or {})
        usr_vars = dict(user_variables or {})
        if "output_schema" in sys_tpl.variables and "output_schema" not in sys_vars and "output_schema" not in shared_set:
            sys_vars["output_schema"] = schema_description
        if "output_schema" in usr_tpl.variables and "output_schema" not in usr_vars and "output_schema" not in shared_set:
            usr_vars["output_schema"] = schema_description
        if query_params is not None and "query_params" not in usr_vars:
            usr_vars["query_params"] = query_params
        return sys_tpl, usr_tpl, sys_vars, usr_vars

    def as_structured_chain(
        self,
        output_schema: Union[Type[TModel], type, Dict[str, Any]],
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: str = "structured_answer_system",
        user_prompt_name: str = "structured_answer",
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        include_history: bool = False,
        history_variable: str = "conversation_history",
        method: StructuredOutputMethod = "json_schema",
        include_raw: bool = False,
        strict: Optional[bool] = None,
    ) -> Runnable:
        """Build a LangChain LCEL chain (`ChatPromptTemplate | ChatLiteLLMRouter.with_structured_output`)."""
        sys_tpl, usr_tpl, sys_vars, usr_vars = self._prepare_structured_templates(
            output_schema,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
        )
        chat_prompt = self.build_chat_prompt_template(
            system_prompt=sys_tpl,
            user_prompt=usr_tpl,
            system_variables=sys_vars or None,
            user_variables=usr_vars or None,
            include_history=include_history,
            history_variable=history_variable,
        )
        return chat_prompt | self.with_structured_output(
            output_schema, method=method, include_raw=include_raw, strict=strict
        )

    def _build_structured_messages(
        self,
        output_schema: Union[Type[TModel], type, Dict[str, Any]],
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: str = "structured_answer_system",
        user_prompt_name: str = "structured_answer",
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        query_params: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        conversation_history: Optional[Sequence[Union[str, BaseMessage]]] = None,
        strict: bool = False,
        **shared_variables: Any,
    ) -> List[BaseMessage]:
        if rendered_prompts is not None:
            return self.build_messages(
                rendered_prompts=rendered_prompts,
                conversation_history=conversation_history,
            )
        sys_tpl, usr_tpl, sys_vars, usr_vars = self._prepare_structured_templates(
            output_schema,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
            query_params=query_params,
            shared_keys=tuple(shared_variables.keys()),
        )
        return self.build_messages(
            system_prompt=sys_tpl,
            user_prompt=usr_tpl,
            system_variables=sys_vars,
            user_variables=usr_vars,
            conversation_history=conversation_history,
            strict=strict,
            **shared_variables,
        )

    def _finalize_structured_result(self, raw_envelope: Mapping[str, Any], *, include_raw: bool) -> Any:
        """Validate `include_raw=True` structured output envelope and attach normalized metadata."""
        parsing_error = raw_envelope.get("parsing_error")
        parsed = raw_envelope.get("parsed")
        raw_message = raw_envelope.get("raw")

        if parsing_error is not None:
            if isinstance(parsing_error, BaseException):
                raise parsing_error
            raise ValueError(f"Structured output parsing failed: {parsing_error}")
        if parsed is None:
            raise ValueError("Structured output invocation returned no parsed object.")
        if not include_raw:
            return parsed

        return {
            "parsed": parsed,
            "raw": raw_message,
            "parsing_error": None,
            "metadata": self.extract_response_metadata(raw_message) if raw_message is not None else {},
        }

    @staticmethod
    def serialize_structured_output(structured_obj: Any) -> Dict[str, Any]:
        """Serialize a Pydantic model or mapping structured response into a JSON-safe dict."""
        if isinstance(structured_obj, BaseModel):
            return structured_obj.model_dump(mode="json")
        if isinstance(structured_obj, Mapping):
            return dict(structured_obj)
        return {"value": structured_obj}

    @classmethod
    def format_structured_text(cls, structured_obj: Any) -> str:
        """Extract a human-readable summary string from a structured response object."""
        if isinstance(structured_obj, (BaseModel, Mapping)):
            data = cls.serialize_structured_output(structured_obj)
            for field_name in ("answer", "response", "summary", "content"):
                val = data.get(field_name)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            return json.dumps(data, indent=2, ensure_ascii=False, default=str)
        return str(structured_obj)

    def invoke_structured(
        self,
        output_schema: Union[Type[TModel], type, Dict[str, Any]],
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: str = "structured_answer_system",
        user_prompt_name: str = "structured_answer",
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        query_params: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        conversation_history: Optional[Sequence[Union[str, BaseMessage]]] = None,
        method: StructuredOutputMethod = "json_schema",
        include_raw: bool = False,
        strict_schema: Optional[bool] = None,
        strict_prompts: bool = False,
        config: Optional[RunnableConfig] = None,
        invoke_kwargs: Optional[Mapping[str, Any]] = None,
        **shared_variables: Any,
    ) -> Any:
        """Synchronously invoke `ChatLiteLLMRouter` and return a validated structured output instance."""
        messages = self._build_structured_messages(
            output_schema,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
            query_params=query_params,
            rendered_prompts=rendered_prompts,
            conversation_history=conversation_history,
            strict=strict_prompts,
            **shared_variables,
        )
        schema_label = getattr(output_schema, "__name__", type(output_schema).__name__)
        with _logfire_span(
            "litellm_gateway.invoke_structured",
            primary_model=self.primary_model,
            routing_strategy=self.routing_strategy,
            output_schema=schema_label,
            method=method,
        ):
            logger.debug(
                f"LiteLLMGateway structured invoke '{schema_label}' via '{self.primary_group}' "
                f"({self.primary_model}) with method='{method}'"
            )
            runnable = self.with_structured_output(
                output_schema, method=method, include_raw=True, strict=strict_schema
            )
            envelope = runnable.invoke(messages, config=config, **dict(invoke_kwargs or {}))
            return self._finalize_structured_result(envelope, include_raw=include_raw)

    async def ainvoke_structured(
        self,
        output_schema: Union[Type[TModel], type, Dict[str, Any]],
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: str = "structured_answer_system",
        user_prompt_name: str = "structured_answer",
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        query_params: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        conversation_history: Optional[Sequence[Union[str, BaseMessage]]] = None,
        method: StructuredOutputMethod = "json_schema",
        include_raw: bool = False,
        strict_schema: Optional[bool] = None,
        strict_prompts: bool = False,
        config: Optional[RunnableConfig] = None,
        invoke_kwargs: Optional[Mapping[str, Any]] = None,
        **shared_variables: Any,
    ) -> Any:
        """Asynchronously invoke `ChatLiteLLMRouter` and return a validated structured output instance."""
        messages = self._build_structured_messages(
            output_schema,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
            query_params=query_params,
            rendered_prompts=rendered_prompts,
            conversation_history=conversation_history,
            strict=strict_prompts,
            **shared_variables,
        )
        schema_label = getattr(output_schema, "__name__", type(output_schema).__name__)
        with _logfire_span(
            "litellm_gateway.ainvoke_structured",
            primary_model=self.primary_model,
            routing_strategy=self.routing_strategy,
            output_schema=schema_label,
            method=method,
        ):
            logger.debug(
                f"LiteLLMGateway async structured invoke '{schema_label}' via '{self.primary_group}' "
                f"({self.primary_model}) with method='{method}'"
            )
            runnable = self.with_structured_output(
                output_schema, method=method, include_raw=True, strict=strict_schema
            )
            envelope = await runnable.ainvoke(messages, config=config, **dict(invoke_kwargs or {}))
            return self._finalize_structured_result(envelope, include_raw=include_raw)

    # ------------------------------------------------------------------
    # Response Metadata & Sync / Async Execution
    # ------------------------------------------------------------------

    def extract_response_metadata(self, message: BaseMessage) -> Dict[str, Any]:
        """Extract normalized model, routing, fallback, and token usage metadata from an `AIMessage`."""
        raw_meta = dict(getattr(message, "response_metadata", None) or {})
        model_id = raw_meta.get("model_id")
        model_name = raw_meta.get("model_name") or self.primary_model
        used_fallback = (
            (isinstance(model_id, str) and model_id.startswith("fallback-"))
            or (isinstance(model_name, str) and model_name in self.fallback_models)
        )

        usage = getattr(message, "usage_metadata", None)
        if usage is None and raw_meta.get("token_usage") is not None:
            token_usage = raw_meta["token_usage"]
            usage = (
                token_usage.model_dump()
                if hasattr(token_usage, "model_dump")
                else dict(token_usage)
                if isinstance(token_usage, Mapping)
                else str(token_usage)
            )

        return {
            "model_name": model_name,
            "model_id": model_id,
            "model_provider": raw_meta.get("model_provider", "litellm"),
            "primary_model": self.primary_model,
            "fallback_models": list(self.fallback_models),
            "routing_strategy": self.routing_strategy,
            "used_fallback": used_fallback,
            "finish_reason": raw_meta.get("finish_reason"),
            "response_cost": raw_meta.get("response_cost"),
            "usage": usage,
        }

    @staticmethod
    def extract_text(message: Any) -> str:
        """Extract plain text content from a LangChain message or content block list."""
        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                block if isinstance(block, str) else str(block.get("text") or block.get("content") or "")
                if isinstance(block, (str, Mapping))
                else str(block)
                for block in content
            ]
            return "\n".join(p for p in parts if p).strip()
        return str(content or "")

    def invoke(
        self,
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: Optional[str] = None,
        user_prompt_name: Optional[str] = None,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        conversation_history: Optional[Sequence[Union[str, BaseMessage]]] = None,
        config: Optional[RunnableConfig] = None,
        strict: bool = False,
        invoke_kwargs: Optional[Mapping[str, Any]] = None,
        **shared_variables: Any,
    ) -> AIMessage:
        """Synchronously render `PromptTemplate` pair from `prompt_config` and invoke `ChatLiteLLMRouter`."""
        messages = self.build_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
            rendered_prompts=rendered_prompts,
            conversation_history=conversation_history,
            strict=strict,
            **shared_variables,
        )
        sys_label = self._prompt_label(system_prompt or system_prompt_name or self.system_prompt)
        usr_label = self._prompt_label(user_prompt or user_prompt_name or self.user_prompt)
        with _logfire_span(
            "litellm_gateway.invoke",
            primary_model=self.primary_model,
            routing_strategy=self.routing_strategy,
            system_prompt=sys_label,
            user_prompt=usr_label,
        ):
            logger.debug(
                f"LiteLLMGateway invoking '{self.primary_group}' ({self.primary_model}) "
                f"with least-busy fallbacks {list(self.fallback_models)}"
            )
            return self.chat_model.invoke(messages, config=config, **dict(invoke_kwargs or {}))

    async def ainvoke(
        self,
        *,
        system_prompt: Optional[PromptSpec] = None,
        user_prompt: Optional[PromptSpec] = None,
        system_prompt_name: Optional[str] = None,
        user_prompt_name: Optional[str] = None,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        rendered_prompts: Optional[RenderedPromptPair] = None,
        conversation_history: Optional[Sequence[Union[str, BaseMessage]]] = None,
        config: Optional[RunnableConfig] = None,
        strict: bool = False,
        invoke_kwargs: Optional[Mapping[str, Any]] = None,
        **shared_variables: Any,
    ) -> AIMessage:
        """Asynchronously render `PromptTemplate` pair from `prompt_config` and invoke `ChatLiteLLMRouter`."""
        messages = self.build_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            system_prompt_name=system_prompt_name,
            user_prompt_name=user_prompt_name,
            system_variables=system_variables,
            user_variables=user_variables,
            rendered_prompts=rendered_prompts,
            conversation_history=conversation_history,
            strict=strict,
            **shared_variables,
        )
        sys_label = self._prompt_label(system_prompt or system_prompt_name or self.system_prompt)
        usr_label = self._prompt_label(user_prompt or user_prompt_name or self.user_prompt)
        with _logfire_span(
            "litellm_gateway.ainvoke",
            primary_model=self.primary_model,
            routing_strategy=self.routing_strategy,
            system_prompt=sys_label,
            user_prompt=usr_label,
        ):
            logger.debug(
                f"LiteLLMGateway async invoking '{self.primary_group}' ({self.primary_model}) "
                f"with least-busy fallbacks {list(self.fallback_models)}"
            )
            return await self.chat_model.ainvoke(messages, config=config, **dict(invoke_kwargs or {}))


def get_litellm_gateway(**kwargs: Any) -> LiteLLMGateway:
    """Factory helper returning a configured `LiteLLMGateway` instance."""
    return LiteLLMGateway(**kwargs)


__all__ = [
    "PRIMARY_MODEL_GROUP",
    "FALLBACK_MODEL_GROUP",
    "DEFAULT_PRIMARY_MODEL",
    "DEFAULT_FALLBACK_MODELS",
    "DEFAULT_ROUTING_STRATEGY",
    "PromptSpec",
    "StructuredOutputMethod",
    "RAGStructuredResponse",
    "LiteLLMGateway",
    "get_litellm_gateway",
    "normalize_litellm_model_name",
]
