"""Tests de OllamaClient : unitaires avec un stub de `chat`, plus un test d'intégration réel."""

from __future__ import annotations

from typing import Any, Literal

import ollama
import pytest
from pydantic import BaseModel

from agent_support.llm import LLMClient, LLMError, OllamaClient


class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative"]


class StubOllama:
    """Remplace ollama.Client : renvoie des sorties scriptées et enregistre les appels."""

    def __init__(self, outputs: list[str | Exception]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> ollama.ChatResponse:
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return ollama.ChatResponse(
            model=kwargs["model"],
            message=ollama.Message(role="assistant", content=output),
            prompt_eval_count=10,
            eval_count=4,
        )


def make_client(outputs: list[str | Exception]) -> tuple[OllamaClient, StubOllama]:
    stub = StubOllama(outputs)
    return OllamaClient(client=stub), stub


def test_complete_sends_messages_and_options():
    client, stub = make_client(["bonjour"])

    response = client.complete("Salut", system="Tu es poli.")

    assert response.text == "bonjour"
    assert response.model == "qwen2.5:3b"
    call = stub.calls[0]
    assert call["messages"] == [
        {"role": "system", "content": "Tu es poli."},
        {"role": "user", "content": "Salut"},
    ]
    assert call["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 8192}
    assert call["format"] is None


def test_num_ctx_is_configurable():
    stub = StubOllama(["ok"])
    OllamaClient(client=stub, num_ctx=4096).complete("Salut")
    assert stub.calls[0]["options"]["num_ctx"] == 4096


def test_complete_without_system_and_usage():
    client, stub = make_client(["ok"])

    usage = client.complete("Salut").usage

    assert stub.calls[0]["messages"] == [{"role": "user", "content": "Salut"}]
    assert (usage.input_tokens, usage.output_tokens) == (10, 4)
    assert usage.latency_s >= 0


def test_structured_sends_json_schema():
    client, stub = make_client(['{"sentiment": "positive"}'])

    result = client.complete_structured("Super !", Sentiment)

    assert result.value == Sentiment(sentiment="positive")
    assert stub.calls[0]["format"] == Sentiment.model_json_schema()


def test_structured_retries_once_with_error_feedback():
    client, stub = make_client(["pas du JSON", '{"sentiment": "negative"}'])

    result = client.complete_structured("Nul.", Sentiment)

    assert result.value.sentiment == "negative"
    assert len(stub.calls) == 2
    retry_messages = stub.calls[1]["messages"]
    assert retry_messages[-2] == {"role": "assistant", "content": "pas du JSON"}
    assert "invalide" in retry_messages[-1]["content"]
    # les tokens des deux tentatives sont additionnés : c'est le vrai coût
    assert (result.usage.input_tokens, result.usage.output_tokens) == (20, 8)


def test_structured_gives_up_after_retry():
    client, stub = make_client(["faux", "toujours faux"])

    with pytest.raises(LLMError, match="Sentiment"):
        client.complete_structured("?", Sentiment)
    assert len(stub.calls) == 2


def test_connection_error_is_translated():
    client, _ = make_client([ConnectionError("refusé")])
    with pytest.raises(LLMError, match="ollama serve"):
        client.complete("?")


def test_missing_model_is_translated():
    client, _ = make_client([ollama.ResponseError("model not found", 404)])
    with pytest.raises(LLMError, match="ollama pull qwen2.5:3b"):
        client.complete("?")


def test_other_response_error_is_translated():
    client, _ = make_client([ollama.ResponseError("boom", 500)])
    with pytest.raises(LLMError, match="HTTP 500"):
        client.complete("?")


def test_satisfies_protocol():
    assert isinstance(OllamaClient(client=StubOllama([])), LLMClient)


@pytest.mark.ollama
def test_real_structured_call():
    """Nécessite `ollama serve` et le modèle qwen2.5:3b (lancer avec `pytest -m ollama`)."""
    result = OllamaClient().complete_structured(
        "Quel est le sentiment de ce message : « Merci, ça marche parfaitement ! »",
        Sentiment,
        system="Tu classes le sentiment d'un message.",
    )
    assert result.value.sentiment == "positive"
    assert result.usage.output_tokens > 0
