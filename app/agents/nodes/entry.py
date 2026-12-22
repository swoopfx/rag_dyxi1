"""LangGraph EntryPoint class and preprocessing node implementations.

`EntryPoint` is the first point of call in the RAG LangGraph workflow.
Each preprocessing stage is implemented as its own dedicated LangGraph node
member function operating on `EntryPointState`:

1. `retrieve_user_profile(state, config)`: Reads `jwt_token` from LangGraph
   `RunnableConfig`, calls the user profile endpoint configured in
   `app.config.settings`, and returns a validated `UserState` from `user_state.py`.
2. `clean_and_formulate_query(state)`: Deterministically cleans raw query text
   and formulates a standalone retrieval query using `app.prompt_config`.
3. `extract_context_entities(state)`: Extracts structured context entities and
   Layer 2/3 metadata filters (`ExtractedContextEntities`) using `app.prompt_config`.
4. `decompose_query(state)`: Breaks the single formulated query into unique,
   non-overlapping atomic sub-queries using `app.prompt_config`.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar, Union

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

from app import observe_block as _logfire_span
from app.agents.states.entry_state import (
    EntryPointState,
    ExtractedContextEntities,
    QueryDecompositionResult,
    QueryFormulationResult,
)
from app.agents.states.user_state import UserState
from app.config import settings
from app.ingestion.metadata_optimizer import (
    _clean_optional_str,
    _dedup_clean_list,
    _fallback_heuristic_tags,
)
from app.prompt_config import PromptConfig, prompt_config


TModel = TypeVar("TModel", bound=BaseModel)


# ==============================================================================
# HEURISTIC EXTRACTION & QUERY NORMALIZATION PATTERNS
# ==============================================================================

# Leading conversational filler phrases stripped during deterministic query cleaning.
_LEADING_FILLER_PATTERN = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))[\s,!.:-]*"
    r"|(?:please|kindly)[\s,:-]*"
    r"|(?:can|could|would)\s+you\s+(?:please\s+)?(?:tell\s+me|explain|help\s+me(?:\s+understand)?|share|give\s+me)[\s,:-]*"
    r"|(?:i\s+(?:want|would\s+like|need)\s+to\s+know)[\s,:-]*"
    r")+",
    re.IGNORECASE,
)

# Pronouns that signal conversational coreference dependency on prior turns.
_COREFERENCE_PRONOUN_PATTERN = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|he|him|his|she|her)\b",
    re.IGNORECASE,
)

# Situational and practical constraints commonly stated in educational/caregiver queries.
_CONSTRAINT_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(classroom|school|preschool|kindergarten)\b", "classroom"),
    (r"\b(at\s+home|home\s+setting|living\s+room|bedroom)\b", "home"),
    (r"\b(bedtime|sleep|nighttime)\b", "bedtime"),
    (r"\b(transition|transitions|routine\s+change)\b", "transitions"),
    (r"\b(non[\s\-]?speaking|non[\s\-]?verbal|minimally\s+speaking)\b", "non-speaking"),
    (r"\b(group\s+setting|small\s+group|peer\s+play|circle\s+time)\b", "group setting"),
    (r"\b(noisy|loud|crowded|overstimulating)\b", "high-sensory environment"),
    (r"\b(visual|printable|low[\s\-]?prep|step[\s\-]?by[\s\-]?step)\b", "practical visual steps"),
]

# Known domain acronyms/entities extracted reliably regardless of casing.
_ENTITY_ACRONYM_PATTERNS: List[Tuple[str, str]] = [
    (r"\biep\b", "IEP"),
    (r"\b504\s+plan\b|\bsection\s+504\b", "Section 504 Plan"),
    (r"\baba\b", "ABA"),
    (r"\baac\b", "AAC"),
    (r"\bzpd\b", "ZPD"),
    (r"\bcdc\b", "CDC"),
    (r"\bnaeyc\b", "NAEYC"),
    (r"\baap\b", "AAP"),
    (r"\bwho\b", "WHO"),
    (r"\bvygotsky\b", "Vygotsky"),
    (r"\bpiaget\b", "Piaget"),
]

# Compound clause connectors eligible for deterministic query decomposition.
_COMPOUND_CONNECTOR_PATTERN = re.compile(
    r"\s*(?:;\s*|\s+(?:and\s+also|as\s+well\s+as|in\s+addition\s+to|plus)\s+|,\s+and\s+)\s*",
    re.IGNORECASE,
)


# ==============================================================================
# ENTRY POINT CLASS
# ==============================================================================


class EntryPoint:
    """First-point-of-call LangGraph class orchestrating user hydration and query prep.

    What: Encapsulates the four entry preprocessing LangGraph nodes—user profile
        retrieval (`UserState`), query cleaning/formulation, structured context
        entity extraction, and atomic query decomposition—plus `build_graph()`,
        `compile()`, and `run()`.
    Who: Invoked by the top-level RAG orchestrator, API gateway, or LangGraph
        runtime as the entry subgraph before retrieval and synthesis nodes.

    `START -> retrieve_user_profile -> clean_and_formulate_query -> extract_context_entities -> decompose_query -> END`
    """

    # Canonical node names exposed for graph wiring, inspection, and testing.
    NODE_RETRIEVE_USER_PROFILE = "retrieve_user_profile"
    NODE_CLEAN_AND_FORMULATE_QUERY = "clean_and_formulate_query"
    NODE_EXTRACT_CONTEXT_ENTITIES = "extract_context_entities"
    NODE_DECOMPOSE_QUERY = "decompose_query"

    def __init__(
        self,
        *,
        backend_url: Optional[str] = None,
        profile_endpoint: Optional[str] = None,
        evaluation_endpoint: Optional[str] = None,
        http_client: Optional[httpx.Client] = None,
        request_timeout_seconds: float = 10.0,
        strict_profile_fetch: bool = False,
        llm_client: Optional[Any] = None,
        use_llm: bool = True,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        api_key: Optional[str] = None,
        prompt_registry: Optional[PromptConfig] = None,
    ) -> None:
        """Initialize the EntryPoint workflow dependencies and configuration.

        What: Binds backend endpoint settings (`settings.BACKEND_URL`,
            `settings.USER_PROFILE_ENDPOINT`), HTTP client, Gemini LLM settings,
            and the centralized `prompt_config` registry.
        Who: Called by the application bootstrapper, API service, or test suite
            when instantiating an `EntryPoint` flow controller.

        Args:
            backend_url: Base URL of the backend service (defaults to `settings.BACKEND_URL`).
            profile_endpoint: Profile endpoint URL or path template (defaults to
                `settings.USER_PROFILE_ENDPOINT`).
            evaluation_endpoint: Evaluation endpoint URL or path template (defaults to
                `settings.USER_EVALUATIONS_ENDPOINT`).
            http_client: Optional pre-configured `httpx.Client` (useful for pooling or tests).
            request_timeout_seconds: HTTP timeout applied when `EntryPoint` creates its own client.
            strict_profile_fetch: When True, raise on missing endpoint configuration or HTTP/schema
                errors instead of falling back to a guest `UserState`.
            llm_client: Optional Google GenAI client instance for dependency injection.
            use_llm: Whether to invoke Gemini structured generation before heuristic fallbacks.
            model: Primary Gemini model name (defaults to `settings.METADATA_EXTRACTION_MODEL`).
            fallback_model: Fallback Gemini model (defaults to `settings.METADATA_EXTRACTION_FALLBACK_MODEL`).
            api_key: Optional Gemini API key override (defaults to `settings.GEMINI_API_KEY`).
            prompt_registry: Optional `PromptConfig` registry (defaults to global `prompt_config`).
        """
        self.backend_url = (
            backend_url
            if backend_url is not None
            else (getattr(settings, "BACKEND_URL", None) or os.getenv("BACKEND_URL"))
        )
        self.profile_endpoint = (
            profile_endpoint
            if profile_endpoint is not None
            else getattr(settings, "USER_PROFILE_ENDPOINT", "/users/{user_id}/profile")
        )
        self.evaluation_endpoint = (
            evaluation_endpoint
            if evaluation_endpoint is not None
            else getattr(settings, "USER_EVALUATIONS_ENDPOINT", "/users/{user_id}/evaluations")
        )
        self.http_client = http_client
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.strict_profile_fetch = bool(strict_profile_fetch)

        self.llm_client = llm_client
        self.use_llm = bool(use_llm)
        self.model = model or getattr(settings, "METADATA_EXTRACTION_MODEL", "gemini-3.1-flash-lite")
        self.fallback_model = fallback_model or getattr(
            settings, "METADATA_EXTRACTION_FALLBACK_MODEL", "gemini-2.5-flash-lite"
        )
        self.api_key = (
            api_key
            or getattr(settings, "GEMINI_API_KEY", None)
            or os.getenv("GEMINI_API_KEY")
        )
        self.prompt_registry = prompt_registry if prompt_registry is not None else prompt_config

    # ------------------------------------------------------------------
    # Internal Helpers: State Coercion, Config Extraction, HTTP & LLM
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_state(state: Union[EntryPointState, Mapping[str, Any]]) -> EntryPointState:
        """Normalize an incoming state dict or model into a validated `EntryPointState`.

        What: Passes through `EntryPointState` instances unchanged or validates raw
            dictionary payloads via `EntryPointState.model_validate`.
        Who: Called at the start of each `EntryPoint` node function so nodes accept
            both LangGraph Pydantic state objects and plain dicts.
        """
        if isinstance(state, EntryPointState):
            return state
        return EntryPointState.model_validate(dict(state))

    @staticmethod
    def _extract_jwt_token(
        config: Optional[RunnableConfig],
        fallback_token: Optional[str] = None,
    ) -> Optional[str]:
        """Extract the caller's JWT token from LangGraph's `RunnableConfig`.

        What: Reads `configurable['jwt_token']` (or `configurable['token']`),
            falling back to `fallback_token`, and trims empty values to `None`.
        Who: Called by `EntryPoint.retrieve_user_profile` before issuing the
            authenticated HTTP request to the user profile endpoint.
        """
        configurable = (config or {}).get("configurable") or {}
        raw_token = configurable.get("jwt_token") or configurable.get("token") or fallback_token
        return str(raw_token).strip() if raw_token and str(raw_token).strip() else None

    def _resolve_profile_url(self, user_id: Optional[str]) -> Optional[str]:
        """Resolve the user profile endpoint URL from `app.config.settings`.

        What: Delegates to `settings.get_user_profile_url()` combining
            `self.backend_url`, `self.profile_endpoint`, and `user_id`.
        Who: Called by `EntryPoint.retrieve_user_profile` to determine which
            HTTP endpoint to query for the user's profile.
        """
        return settings.get_user_profile_url(
            user_id=user_id,
            backend_url=self.backend_url,
            endpoint=self.profile_endpoint,
        )

    def _resolve_evaluation_url(self, user_id: Optional[str]) -> Optional[str]:
        """Resolve the user evaluations endpoint URL from `app.config.settings`.

        What: Delegates to `settings.get_user_evaluations_url()` combining
            `self.backend_url`, `self.evaluation_endpoint`, and `user_id`.
        Who: Called by `EntryPoint.retrieve_evaluation` when fetching active
            (non-deprecated) evaluation records for a user.
        """
        return settings.get_user_evaluations_url(
            user_id=user_id,
            backend_url=self.backend_url,
            endpoint=self.evaluation_endpoint,
        )

    @staticmethod
    def _unwrap_profile_record(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Unwrap nested JSON response envelopes around the user profile object.

        What: Extracts the inner mapping from `'data'`, `'profile'`, or `'user'`
            keys when present, or returns `payload` directly if already flat.
        Who: Called by `EntryPoint.build_user_state_from_payload` to handle
            varying backend API response shapes uniformly.
        """
        if isinstance(payload.get("data"), Mapping):
            return payload["data"]
        if isinstance(payload.get("profile"), Mapping):
            return payload["profile"]
        if isinstance(payload.get("user"), Mapping):
            return payload["user"]
        return payload

    @staticmethod
    def _normalize_evaluations(raw_evals: Any) -> List[str]:
        """Normalize active evaluation entries into a list of non-empty strings.

        What: Converts a single string, list of strings, or list of evaluation
            dicts (`summary`/`description`/`title`/`name`/`id`) into `list[str]`.
        Who: Called by `EntryPoint.build_user_state_from_payload` to populate
            `UserState.active_evaluations`.
        """
        if isinstance(raw_evals, str):
            return [raw_evals.strip()] if raw_evals.strip() else []
        if not isinstance(raw_evals, Sequence):
            return []

        normalized: List[str] = []
        for item in raw_evals:
            if isinstance(item, str) and item.strip():
                normalized.append(item.strip())
            elif isinstance(item, Mapping):
                text_val = (
                    item.get("summary")
                    or item.get("description")
                    or item.get("title")
                    or item.get("name")
                    or item.get("id")
                )
                if text_val and str(text_val).strip():
                    normalized.append(str(text_val).strip())
        return normalized

    @classmethod
    def build_user_state_from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        fallback_user_id: Optional[str] = None,
    ) -> UserState:
        """Construct and validate a `UserState` from a profile endpoint JSON payload.

        What: Unwraps envelope keys, maps common identity aliases (`full_name`,
            `user_id`, `id`, `email_address`), normalizes `active_evaluations`,
            and validates the resulting `UserState` Pydantic model.
        Who: Called by `EntryPoint.retrieve_user_profile` (and external callers
            hydrating user profiles from API responses).
        """
        record = cls._unwrap_profile_record(payload)

        raw_name = (
            record.get("name")
            or record.get("full_name")
            or record.get("display_name")
            or record.get("username")
        )
        raw_uuid = record.get("uuid") or record.get("user_id") or record.get("id") or fallback_user_id
        raw_email = record.get("email") or record.get("email_address")
        raw_evals = record.get("active_evaluations")
        if raw_evals is None:
            raw_evals = record.get("evaluations", [])

        if not raw_name or not str(raw_name).strip():
            raise ValueError("User profile payload is missing required 'name' field.")
        if not raw_uuid or not str(raw_uuid).strip():
            raise ValueError("User profile payload is missing required 'uuid' field.")
        if raw_email is None or not str(raw_email).strip():
            raise ValueError("User profile payload is missing required 'email' field.")

        return UserState(
            name=str(raw_name).strip(),
            uuid=str(raw_uuid).strip(),
            email=str(raw_email).strip(),
            active_evaluations=cls._normalize_evaluations(raw_evals),
        )

    def _get_llm_client(self) -> Optional[Any]:
        """Lazily initialize and return the Google GenAI client if LLM calls are enabled.

        What: Returns `self.llm_client` when `self.use_llm` is True and either an
            injected client or `GEMINI_API_KEY` + `google.genai` is available.
        Who: Called by `EntryPoint._invoke_structured_llm` prior to running
            query formulation, entity extraction, or query decomposition prompts.
        """
        if not self.use_llm:
            return None
        if self.llm_client is not None:
            return self.llm_client
        if not self.api_key or genai is None:
            return None
        self.llm_client = genai.Client(api_key=self.api_key)
        return self.llm_client

    def _call_single_model(
        self,
        client: Any,
        model_name: str,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[TModel],
    ) -> Optional[TModel]:
        """Execute one structured Gemini request against a specific model name.

        What: Calls `interactions.create` or `models.generate_content` with
            JSON schema enforcement and validates the output into `response_model`.
        Who: Called by `EntryPoint._invoke_structured_llm` for the primary model
            and, if needed, the configured fallback model.
        """
        try:
            if hasattr(client, "interactions") and hasattr(client.interactions, "create"):
                interaction = client.interactions.create(
                    model=model_name,
                    input=f"{system_prompt}\n\n{user_prompt}",
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": response_model.model_json_schema(),
                    },
                )
                if interaction and getattr(interaction, "output_text", None):
                    return response_model.model_validate_json(interaction.output_text)

            if hasattr(client, "models") and hasattr(client.models, "generate_content"):
                config = (
                    genai_types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=response_model,
                        temperature=0.1,
                    )
                    if genai_types is not None
                    else None
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=config,
                )
                if response and getattr(response, "text", None):
                    return response_model.model_validate_json(response.text)
        except Exception as exc:
            logger.warning(
                f"EntryPoint LLM call with '{model_name}' for {response_model.__name__} failed ({exc})."
            )
        return None

    def _invoke_structured_llm(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[TModel],
    ) -> Optional[TModel]:
        """Invoke Gemini structured generation with single-step fallback support.

        What: Attempts structured JSON generation on `self.model` and falls back
            once to `self.fallback_model` if the primary attempt returns `None`.
        Who: Called by `clean_and_formulate_query`, `extract_context_entities`,
            and `decompose_query` when LLM enhancement is enabled.
        """
        client = self._get_llm_client()
        if client is None:
            return None

        primary_result = self._call_single_model(
            client,
            self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
        )
        if primary_result is not None:
            return primary_result

        if self.fallback_model and self.fallback_model != self.model:
            return self._call_single_model(
                client,
                self.fallback_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
            )
        return None

    def _fetch_json(
        self,
        url: str,
        headers: Mapping[str, str],
        *,
        params: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Perform an HTTP GET request and return parsed JSON.

        What: Uses the injected `self.http_client` or a short-lived `httpx.Client`
            to execute a GET request with optional query params and raises on HTTP errors.
        Who: Shared helper called by `EntryPoint._fetch_profile_json` and
            `EntryPoint.retrieve_evaluation`.
        """
        if self.http_client is not None:
            response = self.http_client.get(url, headers=headers, params=params)
            response.raise_for_status()
            return response.json()

        with httpx.Client(timeout=self.request_timeout_seconds) as client:
            response = client.get(url, headers=headers, params=params)
            response.raise_for_status()
            return response.json()

    def _fetch_profile_json(self, url: str, headers: Mapping[str, str]) -> Mapping[str, Any]:
        """Perform an HTTP GET request to fetch the user's JSON profile payload.

        What: Calls `_fetch_json` and validates that the returned payload is a JSON object.
        Who: Called by `EntryPoint.retrieve_user_profile` to communicate with the
            backend profile service.
        """
        payload = self._fetch_json(url, headers)
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"Expected JSON object from user profile endpoint, got {type(payload).__name__}."
            )
        return payload

    @staticmethod
    def _is_record_deprecated(record: Mapping[str, Any]) -> bool:
        """Determine whether a database/API evaluation record is marked deprecated.

        What: Checks common deprecation keys (`is_deprecated`, `_is_deprecated`,
            `is_deprecacted`, `_is_deprecacted`, `deprecated`) and normalizes booleans/strings.
        Who: Called by `EntryPoint.retrieve_evaluation` to retain only records where
            deprecation is False.
        """
        for key in (
            "is_deprecated",
            "_is_deprecated",
            "is_deprecacted",
            "_is_deprecacted",
            "deprecated",
        ):
            if key in record and record[key] is not None:
                val = record[key]
                if isinstance(val, bool):
                    return val
                if isinstance(val, (int, float)):
                    return bool(val)
                return str(val).strip().lower() in {"true", "1", "yes"}
        return False

    @staticmethod
    def _extract_evaluation_records(payload: Any) -> List[Any]:
        """Extract raw evaluation records from an API list or envelope dictionary.

        What: Accepts a top-level list or inspects `'evaluations'`,
            `'active_evaluations'`, `'data'`, `'items'`, `'results'`, and `'records'`.
        Who: Called by `EntryPoint.retrieve_evaluation` before filtering and
            normalizing evaluation strings.
        """
        if isinstance(payload, list):
            return payload
        if isinstance(payload, Mapping):
            for key in (
                "evaluations",
                "active_evaluations",
                "data",
                "items",
                "results",
                "records",
            ):
                candidate = payload.get(key)
                if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
                    return list(candidate)
            if any(
                k in payload
                for k in ("evaluation", "evaluation_text", "content", "summary", "description", "text", "title")
            ):
                return [payload]
        return []

    def retrieve_evaluation(
        self,
        user_id_or_state: Optional[Union[str, EntryPointState, Mapping[str, Any]]] = None,
        config: Optional[RunnableConfig] = None,
        *,
        user_id: Optional[str] = None,
        uuid: Optional[str] = None,
        jwt_token: Optional[str] = None,
        raise_on_error: Optional[bool] = None,
    ) -> List[str]:
        """Retrieve non-deprecated evaluation strings for a user from the configured endpoint.

        What: Resolves `user_id`/`uuid` (from direct arguments or `EntryPointState`),
            extracts `jwt_token` from `RunnableConfig['configurable']`, queries the
            evaluations endpoint configured via `settings.USER_EVALUATIONS_ENDPOINT`,
            filters out deprecated records (`is_deprecated` / `_is_deprecacted` is False),
            and returns a list of clean evaluation strings.
        Who: Called on `EntryPoint` by downstream agents, profile-hydration flows,
            or callers needing active database evaluations for a specific user.
        """
        state_uid: Optional[str] = None
        state_token: Optional[str] = None
        if isinstance(user_id_or_state, str):
            state_uid = user_id_or_state.strip() or None
        elif isinstance(user_id_or_state, (EntryPointState, Mapping)):
            coerced = self._coerce_state(user_id_or_state)
            state_uid = coerced.user_id or (coerced.user_state.uuid if coerced.user_state else None)
            state_token = coerced.auth_token

        target_uid = (user_id or uuid or state_uid or "").strip() or None
        resolved_token = self._extract_jwt_token(config, fallback_token=jwt_token or state_token)
        url = self._resolve_evaluation_url(target_uid)

        strict_mode = self.strict_profile_fetch if raise_on_error is None else bool(raise_on_error)

        with _logfire_span("entry_point.retrieve_evaluation", user_id=target_uid, url=url):
            if not url:
                msg = "Evaluations endpoint not configured (set BACKEND_URL and USER_EVALUATIONS_ENDPOINT)."
                if strict_mode:
                    raise ValueError(msg)
                logger.warning(f"{msg} Returning empty evaluations list.")
                return []

            headers: Dict[str, str] = {"Accept": "application/json"}
            if resolved_token:
                headers["Authorization"] = f"Bearer {resolved_token}"

            # Pass query filters when the endpoint template does not embed {user_id}/{uuid}.
            endpoint_template = (self.evaluation_endpoint or "").strip()
            params: Optional[Dict[str, Any]] = None
            if "{user_id}" not in endpoint_template and "{uuid}" not in endpoint_template:
                params = {"is_deprecated": "false"}
                if target_uid:
                    params["user_id"] = target_uid

            try:
                payload = self._fetch_json(url, headers, params=params)
                records = self._extract_evaluation_records(payload)

                active_records: List[Any] = []
                for item in records:
                    if isinstance(item, Mapping):
                        # Filter by user_id/user_uuid if present on the record, and keep only non-deprecated items.
                        record_uid = item.get("user_id") or item.get("user_uuid")
                        if target_uid and record_uid is not None and str(record_uid).strip() != target_uid:
                            continue
                        if self._is_record_deprecated(item):
                            continue
                        eval_text = (
                            item.get("evaluation")
                            or item.get("evaluation_text")
                            or item.get("content")
                            or item.get("summary")
                            or item.get("description")
                            or item.get("text")
                            or item.get("title")
                            or item.get("name")
                        )
                        if eval_text and str(eval_text).strip():
                            active_records.append(str(eval_text).strip())
                    elif isinstance(item, str) and item.strip():
                        active_records.append(item.strip())

                return _dedup_clean_list(active_records)
            except Exception as exc:
                if strict_mode:
                    raise
                logger.warning(f"Failed to retrieve user evaluations from '{url}': {exc}. Returning [].")
                return []

    # ------------------------------------------------------------------
    # LangGraph Node 1: Retrieve User Profile -> UserState
    # ------------------------------------------------------------------

    def retrieve_user_profile(
        self,
        state: Union[EntryPointState, Mapping[str, Any]],
        config: Optional[RunnableConfig] = None,
        *,
        raise_on_error: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """LangGraph Node 1: Retrieve the user's profile and return a created `UserState`.

        What: Extracts `jwt_token` from LangGraph `RunnableConfig['configurable']`,
            calls the backend endpoint resolved from `app.config.settings`,
            builds a validated `UserState` (from `user_state.py`), and handles
            strict vs. resilient guest fallback behavior.
        Who: Executed first by the compiled `EntryPoint` LangGraph flow right
            after `START`, supplying `user_state` to downstream nodes.
        """
        current = self._coerce_state(state)
        url = self._resolve_profile_url(current.user_id)
        jwt_token = self._extract_jwt_token(config, fallback_token=current.auth_token)

        strict_mode = self.strict_profile_fetch if raise_on_error is None else bool(raise_on_error)

        with _logfire_span("entry_point.retrieve_user_profile", user_id=current.user_id, url=url):
            if not url:
                msg = "Profile endpoint not configured (set BACKEND_URL and USER_PROFILE_ENDPOINT)."
                if strict_mode:
                    raise ValueError(msg)
                logger.warning(f"{msg} Falling back to guest UserState.")
                return {
                    "user_state": UserState(
                        name="Guest User",
                        uuid=(current.user_id or "anonymous").strip() or "anonymous",
                        email="guest@local.invalid",
                        active_evaluations=[],
                    ),
                    "node_errors": [f"retrieve_user_profile: {msg}"],
                }

            headers: Dict[str, str] = {"Accept": "application/json"}
            if jwt_token:
                headers["Authorization"] = f"Bearer {jwt_token}"

            try:
                payload = self._fetch_profile_json(url, headers)
                user_state = self.build_user_state_from_payload(
                    payload,
                    fallback_user_id=current.user_id,
                )
                return {"user_state": user_state}
            except Exception as exc:
                if strict_mode:
                    raise
                logger.warning(f"Failed to retrieve user profile from '{url}': {exc}. Using fallback UserState.")
                return {
                    "user_state": UserState(
                        name="Guest User",
                        uuid=(current.user_id or "anonymous").strip() or "anonymous",
                        email="guest@local.invalid",
                        active_evaluations=[],
                    ),
                    "node_errors": [f"retrieve_user_profile: {exc}"],
                }

    # ------------------------------------------------------------------
    # LangGraph Node 2: Clean and Properly Formulate Query
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_raw_query(raw_query: str) -> str:
        """Deterministically normalize noisy raw query text before formulation.

        What: Strips control/zero-width characters, normalizes typographic quotes
            and dashes, collapses whitespace, removes leading conversational
            filler, tidies punctuation, and capitalizes the leading character.
        Who: Called by `EntryPoint.clean_and_formulate_query` on both incoming
            raw queries and LLM-rewritten query outputs.
        """
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]", " ", raw_query or "")
        text = (
            text.replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2013", "-")
            .replace("\u2014", "-")
        )
        text = re.sub(r"\s+", " ", text).strip().strip('"\' ')
        if not text:
            return ""

        stripped = _LEADING_FILLER_PATTERN.sub("", text).strip()
        if stripped and len(stripped) >= 4:
            text = stripped

        text = re.sub(r"\s+([?.!,;:])", r"\1", text)
        text = re.sub(r"([?.!])\1+", r"\1", text)

        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        return text

    @staticmethod
    def _heuristic_formulate_query(
        cleaned_query: str,
        conversation_history: Sequence[str],
    ) -> str:
        """Produce a standalone query deterministically when no LLM response is used.

        What: Checks for unresolved pronouns (`it`, `they`, `this`, etc.) and
            appends the latest non-empty conversation turn as concise context.
        Who: Called by `EntryPoint.clean_and_formulate_query` as a zero-latency
            fallback when LLM formulation is disabled or unavailable.
        """
        if not cleaned_query:
            return ""

        formulated = cleaned_query
        if conversation_history and _COREFERENCE_PRONOUN_PATTERN.search(cleaned_query):
            latest_context = next(
                (turn.strip() for turn in reversed(conversation_history) if turn and turn.strip()),
                "",
            )
            if latest_context and latest_context.lower() not in formulated.lower():
                trimmed_context = latest_context.rstrip(".?!")
                formulated = f"{formulated} (Context: {trimmed_context})"

        return formulated

    def clean_and_formulate_query(self, state: Union[EntryPointState, Mapping[str, Any]]) -> Dict[str, Any]:
        """LangGraph Node 2: Clean the raw query and formulate a standalone retrieval query.

        What: Runs deterministic cleaning (`_clean_raw_query`), renders the
            `query_formulation_system` / `query_formulation` templates from
            `prompt_config`, invokes structured LLM formulation (with heuristic
            fallback), and returns `cleaned_query` and `formulated_query`.
        Who: Executed by the `EntryPoint` LangGraph flow after `retrieve_user_profile`,
            preparing the canonical query for entity extraction and decomposition.
        """
        current = self._coerce_state(state)
        source_query = current.raw_query or current.cleaned_query or current.formulated_query

        with _logfire_span("entry_point.clean_and_formulate_query"):
            cleaned_query = self._clean_raw_query(source_query)
            if not cleaned_query:
                return {
                    "cleaned_query": "",
                    "formulated_query": "",
                    "node_errors": ["clean_and_formulate_query: Empty query received."],
                }

            history_text = (
                "\n".join(f"- {turn.strip()}" for turn in current.conversation_history if turn and turn.strip())
                or "(none)"
            )
            evals_text = (
                "\n".join(f"- {ev}" for ev in current.user_state.active_evaluations)
                if current.user_state and current.user_state.active_evaluations
                else "(none)"
            )

            pair = self.prompt_registry.render_pair(
                "query_formulation_system",
                "query_formulation",
                user_variables={
                    "query": cleaned_query,
                    "conversation_history": history_text,
                    "active_evaluations": evals_text,
                },
            )
            llm_result = self._invoke_structured_llm(
                system_prompt=pair.system,
                user_prompt=pair.user,
                response_model=QueryFormulationResult,
            )

            if llm_result and llm_result.formulated_query.strip():
                formulated_query = self._clean_raw_query(llm_result.formulated_query)
            else:
                formulated_query = self._heuristic_formulate_query(
                    cleaned_query,
                    current.conversation_history,
                )

            return {
                "cleaned_query": cleaned_query,
                "formulated_query": formulated_query,
            }

    # ------------------------------------------------------------------
    # LangGraph Node 3: Extract Specific Context Entities
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_query_constraints(query: str) -> List[str]:
        """Extract situational and modality constraints present in the query text.

        What: Matches query text against `_CONSTRAINT_PATTERNS` (e.g., `'classroom'`,
            `'home'`, `'transitions'`, `'non-speaking'`).
        Who: Called by `EntryPoint.extract_context_entities` to populate
            `ExtractedContextEntities.constraints`.
        """
        lowered = (query or "").lower()
        found: List[str] = []
        for pattern, label in _CONSTRAINT_PATTERNS:
            if re.search(pattern, lowered) and label not in found:
                found.append(label)
        return found

    @staticmethod
    def _extract_query_named_entities(query: str, base_entities: Sequence[str]) -> List[str]:
        """Extract and deduplicate named entities, theorists, and clinical acronyms.

        What: Merges heuristic Layer 3 entities with canonical acronym/theorist
            matches from `_ENTITY_ACRONYM_PATTERNS` (`IEP`, `NAEYC`, `Vygotsky`, etc.).
        Who: Called by `EntryPoint.extract_context_entities` to enrich
            `ExtractedContextEntities.entities`.
        """
        merged: List[str] = list(base_entities)
        lowered = (query or "").lower()
        for pattern, canonical in _ENTITY_ACRONYM_PATTERNS:
            if re.search(pattern, lowered):
                merged.append(canonical)
        return _dedup_clean_list(merged, limit=12)

    @staticmethod
    def _normalize_age_band(age_band: Optional[str]) -> Optional[str]:
        """Normalize age-range strings to match the ingestion vector-store schema.

        What: Converts phrases such as `'6 to 12'` or `'2–6'` into `'6-12'` / `'2-6'`.
        Who: Called by `EntryPoint.extract_context_entities` when normalizing
            LLM-extracted `age_band` values before building `ExtractedContextEntities`.
        """
        cleaned = _clean_optional_str(age_band)
        if not cleaned:
            return None
        match = re.search(r"(\d{1,2})\s*(?:[-–—]|to)\s*(\d{1,2})", cleaned, re.IGNORECASE)
        if match:
            return f"{int(match.group(1))}-{int(match.group(2))}"
        return cleaned

    def extract_context_entities(self, state: Union[EntryPointState, Mapping[str, Any]]) -> Dict[str, Any]:
        """LangGraph Node 3: Extract structured context entities from the formulated query.

        What: Combines deterministic 3-layer baseline tagging (`_fallback_heuristic_tags`),
            constraint/acronym matching, and LLM extraction via `prompt_config`'s
            `context_entity_extraction_system` / `context_entity_extraction` templates
            into an `ExtractedContextEntities` object.
        Who: Executed by the `EntryPoint` LangGraph flow after `clean_and_formulate_query`,
            producing metadata filters consumed by downstream vector/MySQL retrieval.
        """
        current = self._coerce_state(state)
        query = current.formulated_query or current.cleaned_query or current.raw_query

        with _logfire_span("entry_point.extract_context_entities"):
            if not query or not query.strip():
                return {"extracted_entities": ExtractedContextEntities()}

            heuristic_tags = _fallback_heuristic_tags(query)
            heuristic_constraints = self._extract_query_constraints(query)
            heuristic_entities = self._extract_query_named_entities(query, heuristic_tags.entities)

            pair = self.prompt_registry.render_pair(
                "context_entity_extraction_system",
                "context_entity_extraction",
                user_variables={"query": query},
            )
            llm_entities = self._invoke_structured_llm(
                system_prompt=pair.system,
                user_prompt=pair.user,
                response_model=ExtractedContextEntities,
            )

            if llm_entities is not None:
                merged = ExtractedContextEntities(
                    age_band=self._normalize_age_band(llm_entities.age_band) or heuristic_tags.age_band,
                    neurotypes=_dedup_clean_list([*llm_entities.neurotypes, *heuristic_tags.neurotypes], limit=8),
                    cognitive_domains=_dedup_clean_list(
                        [*llm_entities.cognitive_domains, *heuristic_tags.cognitive_domains],
                        limit=10,
                    ),
                    support_focus=_clean_optional_str(llm_entities.support_focus) or heuristic_tags.support_focus,
                    audience=_clean_optional_str(llm_entities.audience) or heuristic_tags.audience,
                    doc_type=_clean_optional_str(llm_entities.doc_type) or heuristic_tags.doc_type,
                    category=_clean_optional_str(llm_entities.category) or heuristic_tags.category,
                    entities=_dedup_clean_list([*llm_entities.entities, *heuristic_entities], limit=12),
                    evidence_source=(
                        _clean_optional_str(llm_entities.evidence_source) or heuristic_tags.evidence_source
                    ),
                    domain_terminology=_dedup_clean_list(
                        [*llm_entities.domain_terminology, *heuristic_tags.domain_terminology],
                        limit=12,
                    ),
                    constraints=_dedup_clean_list(
                        [*llm_entities.constraints, *heuristic_constraints],
                        limit=8,
                    ),
                )
            else:
                merged = ExtractedContextEntities(
                    age_band=heuristic_tags.age_band,
                    neurotypes=heuristic_tags.neurotypes,
                    cognitive_domains=heuristic_tags.cognitive_domains,
                    support_focus=heuristic_tags.support_focus,
                    audience=heuristic_tags.audience,
                    doc_type=heuristic_tags.doc_type,
                    category=heuristic_tags.category if heuristic_tags.category != "General" else None,
                    entities=heuristic_entities,
                    evidence_source=heuristic_tags.evidence_source,
                    domain_terminology=heuristic_tags.domain_terminology,
                    constraints=heuristic_constraints,
                )

            return {"extracted_entities": merged}

    # ------------------------------------------------------------------
    # LangGraph Node 4: Break One Query Into Unique Queries
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate_queries(queries: Sequence[str]) -> List[str]:
        """Deduplicate and normalize a sequence of candidate sub-queries.

        What: Strips list markers (`1.`, `-`), normalizes whitespace and leading
            capitalization, and removes case/punctuation duplicates in order.
        Who: Called by `EntryPoint.decompose_query` and `_heuristic_decompose_query`
            to guarantee every decomposed query is unique.
        """
        unique: List[str] = []
        seen_normalized = set()
        for candidate in queries:
            cleaned = re.sub(r"\s+", " ", str(candidate or "")).strip()
            cleaned = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", cleaned).strip()
            if not cleaned:
                continue
            key = re.sub(r"[?.!\s]+$", "", cleaned).lower()
            if key and key not in seen_normalized:
                seen_normalized.add(key)
                if cleaned[0].islower():
                    cleaned = cleaned[0].upper() + cleaned[1:]
                unique.append(cleaned)
        return unique

    @staticmethod
    def _split_compound_segment(segment: str) -> List[str]:
        """Split a single sentence or question segment into atomic sub-queries.

        What: Separates numbered items, compound connectors (`;`, `and also`,
            `as well as`, `, and`), or independent interrogative clauses joined by `'and'`.
        Who: Called by `EntryPoint._heuristic_decompose_query` for deterministic
            compound-query breakdown.
        """
        numbered = [
            part.strip()
            for part in re.split(r"(?:^|\s+)(?:\d+[.)])\s+", segment)
            if part.strip()
        ]
        if len(numbered) > 1:
            return numbered

        connector_parts = [p.strip() for p in _COMPOUND_CONNECTOR_PATTERN.split(segment) if p.strip()]
        if len(connector_parts) > 1 and all(len(p.split()) >= 3 for p in connector_parts):
            return connector_parts

        and_split = re.split(
            r"\s+and\s+(?=(?:how|what|why|when|where|which|who|can|could|should|do|does|are|is)\b)",
            segment,
            flags=re.IGNORECASE,
        )
        if len(and_split) > 1 and all(len(p.split()) >= 3 for p in and_split):
            return [p.strip() for p in and_split if p.strip()]

        return [segment]

    @classmethod
    def _heuristic_decompose_query(cls, query: str) -> List[str]:
        """Deterministically break one query into unique atomic sub-queries without an LLM.

        What: Splits multi-question text at `?` boundaries, expands compound
            segments via `_split_compound_segment`, and deduplicates results.
        Who: Called by `EntryPoint.decompose_query` as a deterministic fallback
            when LLM decomposition is disabled or returns no items.
        """
        text = re.sub(r"\s+", " ", (query or "")).strip()
        if not text:
            return []

        segments = [seg.strip() for seg in re.split(r"(?<=[?])\s+", text) if seg.strip()]
        expanded: List[str] = []
        for seg in segments:
            expanded.extend(cls._split_compound_segment(seg))

        unique = cls._deduplicate_queries(expanded)
        return unique if unique else [text]

    def decompose_query(self, state: Union[EntryPointState, Mapping[str, Any]]) -> Dict[str, Any]:
        """LangGraph Node 4: Break the single formulated query into unique sub-queries.

        What: Renders `query_decomposition_system` / `query_decomposition` from
            `prompt_config`, runs structured LLM decomposition (or heuristic
            splitting), deduplicates results, and returns `decomposed_queries`.
        Who: Executed last in the `EntryPoint` LangGraph flow so downstream
            retrieval nodes can fan out cleanly across unique sub-queries.
        """
        current = self._coerce_state(state)
        query = current.formulated_query or current.cleaned_query or current.raw_query

        with _logfire_span("entry_point.decompose_query"):
            if not query or not query.strip():
                return {"decomposed_queries": []}

            pair = self.prompt_registry.render_pair(
                "query_decomposition_system",
                "query_decomposition",
                user_variables={"query": query},
            )
            llm_result = self._invoke_structured_llm(
                system_prompt=pair.system,
                user_prompt=pair.user,
                response_model=QueryDecompositionResult,
            )

            if llm_result and llm_result.unique_queries:
                unique_queries = self._deduplicate_queries(llm_result.unique_queries)
                if not unique_queries:
                    unique_queries = self._heuristic_decompose_query(query)
            else:
                unique_queries = self._heuristic_decompose_query(query)

            return {"decomposed_queries": unique_queries}

    # ------------------------------------------------------------------
    # LangGraph Construction & Execution Helpers
    # ------------------------------------------------------------------

    def build_graph(self) -> StateGraph:
        """Assemble the `EntryPoint` LangGraph state graph.

        What: Registers each node member function (`retrieve_user_profile`,
            `clean_and_formulate_query`, `extract_context_entities`, `decompose_query`)
            on `StateGraph(EntryPointState)` and connects them linearly `START -> END`.
        Who: Called by `EntryPoint.compile()` or parent graph builders embedding
            `EntryPoint` as a subgraph.
        """
        graph = StateGraph(EntryPointState)

        graph.add_node(self.NODE_RETRIEVE_USER_PROFILE, self.retrieve_user_profile)
        graph.add_node(self.NODE_CLEAN_AND_FORMULATE_QUERY, self.clean_and_formulate_query)
        graph.add_node(self.NODE_EXTRACT_CONTEXT_ENTITIES, self.extract_context_entities)
        graph.add_node(self.NODE_DECOMPOSE_QUERY, self.decompose_query)

        graph.add_edge(START, self.NODE_RETRIEVE_USER_PROFILE)
        graph.add_edge(self.NODE_RETRIEVE_USER_PROFILE, self.NODE_CLEAN_AND_FORMULATE_QUERY)
        graph.add_edge(self.NODE_CLEAN_AND_FORMULATE_QUERY, self.NODE_EXTRACT_CONTEXT_ENTITIES)
        graph.add_edge(self.NODE_EXTRACT_CONTEXT_ENTITIES, self.NODE_DECOMPOSE_QUERY)
        graph.add_edge(self.NODE_DECOMPOSE_QUERY, END)

        return graph

    def compile(self, checkpointer: Optional[Any] = None) -> Any:
        """Compile the `EntryPoint` LangGraph workflow into an executable runnable.

        What: Builds the `StateGraph` via `build_graph()` and compiles it with
            an optional LangGraph `checkpointer`.
        Who: Called by `EntryPoint.run()` or external orchestration services that
            invoke/stream (`invoke`, `ainvoke`) the entry graph directly.
        """
        return self.build_graph().compile(checkpointer=checkpointer)

    def run(
        self,
        raw_query: str,
        *,
        user_id: Optional[str] = None,
        jwt_token: Optional[str] = None,
        conversation_history: Optional[Sequence[str]] = None,
        config: Optional[RunnableConfig] = None,
    ) -> EntryPointState:
        """Execute the complete `EntryPoint` LangGraph pipeline synchronously.

        What: Injects `jwt_token` into `RunnableConfig['configurable']`, builds
            the initial `EntryPointState`, runs the compiled graph end-to-end,
            and returns a validated `EntryPointState`.
        Who: Called by API handlers, CLI entry scripts, or integration tests as
            the single entry point for user profile + query preprocessing.
        """
        run_config: Dict[str, Any] = dict(config or {})
        configurable: Dict[str, Any] = dict(run_config.get("configurable") or {})
        if jwt_token:
            configurable["jwt_token"] = jwt_token
        run_config["configurable"] = configurable

        compiled = self.compile()
        initial_state = EntryPointState(
            user_id=user_id,
            raw_query=raw_query,
            conversation_history=list(conversation_history or []),
        )
        result = compiled.invoke(initial_state, config=run_config)
        return EntryPointState.model_validate(result)
