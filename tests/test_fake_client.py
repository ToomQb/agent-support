"""Tests du LLM factice utilisé par les tests d'agents."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from agent_support.llm import FakeLLMClient, LLMClient, LLMError


class Answer(BaseModel):
    text: str


def test_returns_responses_in_order_and_records_calls():
    llm = FakeLLMClient(["un", "deux"])

    assert llm.complete("p1", system="s").text == "un"
    assert llm.complete("p2").text == "deux"
    assert [(c.prompt, c.system, c.schema) for c in llm.calls] == [
        ("p1", "s", None),
        ("p2", None, None),
    ]


def test_structured_from_basemodel_response():
    llm = FakeLLMClient([Answer(text="ok")])

    result = llm.complete_structured("question", Answer)

    assert result.value == Answer(text="ok")
    assert result.raw_text == '{"text":"ok"}'
    assert llm.calls[0].schema is Answer


def test_structured_invalid_text_goes_through_real_parsing():
    llm = FakeLLMClient(["pas du JSON"])
    with pytest.raises(LLMError, match="Answer"):
        llm.complete_structured("q", Answer)


def test_scripted_exception_is_raised():
    llm = FakeLLMClient([LLMError("panne simulée")])
    with pytest.raises(LLMError, match="panne simulée"):
        llm.complete("q")


def test_empty_queue_raises():
    llm = FakeLLMClient()
    with pytest.raises(LLMError, match="plus de réponse"):
        llm.complete("q")


def test_usage_is_approximated():
    usage = FakeLLMClient(["trois mots ici"]).complete("deux mots").usage
    assert (usage.input_tokens, usage.output_tokens, usage.latency_s) == (2, 3, 0.0)


def test_satisfies_protocol():
    assert isinstance(FakeLLMClient(), LLMClient)


# --- choix du modèle du pipeline ------------------------------------------------------------


def test_resolve_model_order_and_triage_default_unchanged():
    from agent_support.llm import PIPELINE_DEFAULT_MODEL, resolve_model
    from agent_support.llm.ollama_client import DEFAULT_MODEL

    assert resolve_model(None, env={}) == PIPELINE_DEFAULT_MODEL == "qwen2.5:7b"
    assert resolve_model(None, env={"LLM_MODEL": "mistral:7b"}) == "mistral:7b"
    assert resolve_model(None, env={"LLM_MODEL": "  "}) == "qwen2.5:7b"
    assert resolve_model("llama3:8b", env={"LLM_MODEL": "mistral:7b"}) == "llama3:8b"
    assert DEFAULT_MODEL == "qwen2.5:3b"  # le triage, figé, ne suit pas LLM_MODEL
