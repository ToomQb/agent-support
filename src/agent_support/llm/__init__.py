"""Interface LLM unique. Les agents importent uniquement depuis ce module.

Ajouter un fournisseur (API distante…) = une classe respectant `LLMClient`
+ une branche dans `create_llm`, sans modifier les agents.
"""

from __future__ import annotations

from typing import Any

from agent_support.llm.base import (
    LLMClient,
    LLMError,
    LLMResponse,
    LLMUsage,
    StructuredResponse,
    parse_structured,
)
from agent_support.llm.fake_client import FakeLLMClient
from agent_support.llm.ollama_client import DEFAULT_MODEL, OllamaClient

PROVIDERS = ("ollama", "fake")


def create_llm(provider: str = "ollama", model: str | None = None, **kwargs: Any) -> LLMClient:
    """Construit le client LLM demandé (point de bascule unique)."""
    if provider == "ollama":
        return OllamaClient(model or DEFAULT_MODEL, **kwargs)
    if provider == "fake":
        return FakeLLMClient(model=model or "fake", **kwargs)
    raise ValueError(f"Fournisseur LLM inconnu : {provider!r} (disponibles : {PROVIDERS})")


__all__ = [
    "PROVIDERS",
    "FakeLLMClient",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "LLMUsage",
    "OllamaClient",
    "StructuredResponse",
    "create_llm",
    "parse_structured",
]
