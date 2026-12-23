"""Application services package (retrieval orchestration and LLM gateway services)."""

from app.services.gateway import (
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_ROUTING_STRATEGY,
    FALLBACK_MODEL_GROUP,
    PRIMARY_MODEL_GROUP,
    LiteLLMGateway,
    RAGStructuredResponse,
    get_litellm_gateway,
)

__all__ = [
    "PRIMARY_MODEL_GROUP",
    "FALLBACK_MODEL_GROUP",
    "DEFAULT_PRIMARY_MODEL",
    "DEFAULT_FALLBACK_MODELS",
    "DEFAULT_ROUTING_STRATEGY",
    "RAGStructuredResponse",
    "LiteLLMGateway",
    "get_litellm_gateway",
]
