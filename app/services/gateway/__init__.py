"""LLM Gateway services powered by LiteLLM Router via LangChain (`ChatLiteLLMRouter`)."""

from app.services.gateway.litellm import (
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_ROUTING_STRATEGY,
    FALLBACK_MODEL_GROUP,
    PRIMARY_MODEL_GROUP,
    LiteLLMGateway,
    RAGStructuredResponse,
    StructuredOutputMethod,
    get_litellm_gateway,
    normalize_litellm_model_name,
)

__all__ = [
    "PRIMARY_MODEL_GROUP",
    "FALLBACK_MODEL_GROUP",
    "DEFAULT_PRIMARY_MODEL",
    "DEFAULT_FALLBACK_MODELS",
    "DEFAULT_ROUTING_STRATEGY",
    "StructuredOutputMethod",
    "RAGStructuredResponse",
    "LiteLLMGateway",
    "get_litellm_gateway",
    "normalize_litellm_model_name",
]
