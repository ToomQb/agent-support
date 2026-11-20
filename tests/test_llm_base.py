"""Tests du parsing structuré et de la fabrique de clients."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel

from agent_support.llm import (
    FakeLLMClient,
    LLMClient,
    LLMError,
    OllamaClient,
    create_llm,
    parse_structured,
)


class Verdict(BaseModel):
    label: Literal["bug", "question"]
    confidence: float


def test_parse_valid_json():
    assert parse_structured('{"label": "bug", "confidence": 0.9}', Verdict) == Verdict(
        label="bug", confidence=0.9
    )


def test_parse_accepts_code_fence():
    text = '```json\n{"label": "question", "confidence": 0.5}\n```'
    assert parse_structured(text, Verdict).label == "question"


@pytest.mark.parametrize(
    "text",
    [
        "pas du JSON",
        '{"label": "bug"}',  # champ manquant
        '{"label": "autre", "confidence": 1}',  # valeur hors de l'énumération
    ],
)
def test_parse_invalid_raises_llm_error(text):
    with pytest.raises(LLMError, match="Verdict"):
        parse_structured(text, Verdict)


def test_create_llm_providers():
    ollama_client = create_llm("ollama")
    assert isinstance(ollama_client, OllamaClient)
    assert ollama_client.model == "qwen2.5:3b"
    assert isinstance(create_llm("fake"), FakeLLMClient)
    assert isinstance(create_llm("ollama", model="llama3.2:1b"), LLMClient)


def test_create_llm_unknown_provider():
    with pytest.raises(ValueError, match="inconnu"):
        create_llm("openai")
