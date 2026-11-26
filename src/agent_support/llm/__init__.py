"""Interface LLM unique. Les agents importent uniquement depuis ce module.

Ajouter un fournisseur (API distante…) = une classe respectant `LLMClient`
+ une branche dans `create_llm`, sans modifier les agents.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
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

# Modèle des agents de recherche et de rédaction. Le triage garde DEFAULT_MODEL (qwen2.5:3b),
# mesuré et figé (tag triage-v2) : LLM_MODEL ne le concerne pas.
PIPELINE_DEFAULT_MODEL = "qwen2.5:7b"
MODEL_ENV_VAR = "LLM_MODEL"


def resolve_model(explicit: str | None = None, env: Mapping[str, str] = os.environ) -> str:
    """Modèle du pipeline : option du script, sinon LLM_MODEL, sinon qwen2.5:7b."""
    return explicit or env.get(MODEL_ENV_VAR, "").strip() or PIPELINE_DEFAULT_MODEL


def create_llm(provider: str = "ollama", model: str | None = None, **kwargs: Any) -> LLMClient:
    """Construit le client LLM demandé (point de bascule unique)."""
    if provider == "ollama":
        return OllamaClient(model or DEFAULT_MODEL, **kwargs)
    if provider == "fake":
        return FakeLLMClient(model=model or "fake", **kwargs)
    raise ValueError(f"Fournisseur LLM inconnu : {provider!r} (disponibles : {PROVIDERS})")


__all__ = [
    "MODEL_ENV_VAR",
    "PIPELINE_DEFAULT_MODEL",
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
    "resolve_model",
]
