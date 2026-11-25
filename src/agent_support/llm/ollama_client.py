"""Client LLM local via Ollama."""

from __future__ import annotations

import time
from typing import Any

import ollama
from pydantic import BaseModel

from agent_support.llm.base import (
    LLMError,
    LLMResponse,
    LLMUsage,
    StructuredResponse,
    parse_structured,
)

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"
# Taille du contexte (tokens) fixée explicitement : sinon Ollama choisit une valeur qui
# dépend de sa version et de la VRAM, et tronque le DÉBUT du prompt (les instructions
# système) sans prévenir quand il déborde. qwen2.5:3b accepte jusqu'à 32k tokens.
DEFAULT_NUM_CTX = 8192


class OllamaClient:
    """Implémentation de `LLMClient` pour un modèle servi par Ollama.

    - température 0 et seed fixe : sorties reproductibles pour l'évaluation ;
    - sorties structurées : le JSON schema pydantic est passé dans `format`, Ollama
      contraint alors la génération ; on valide quand même la réponse et, si elle est
      invalide, on redonne une chance au modèle en lui montrant l'erreur.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        host: str | None = None,
        temperature: float = 0.0,
        seed: int = 42,
        num_ctx: int = DEFAULT_NUM_CTX,
        max_structured_retries: int = 1,
        client: Any | None = None,  # objet exposant .chat(...), injecté par les tests
    ) -> None:
        self.model = model
        self._host = host or DEFAULT_HOST
        self._options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}
        self._max_structured_retries = max_structured_retries
        self._client = client if client is not None else ollama.Client(host=self._host)

    def __repr__(self) -> str:
        return f"OllamaClient(model={self.model!r}, host={self._host!r})"

    # --- API publique ----------------------------------------------------------

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        start = time.perf_counter()
        response = self._chat(_messages(prompt, system))
        text = response.message.content or ""
        return LLMResponse(text, self.model, _usage([response], time.perf_counter() - start))

    def complete_structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, system: str | None = None
    ) -> StructuredResponse[T]:
        start = time.perf_counter()
        messages = _messages(prompt, system)
        json_schema = schema.model_json_schema()
        responses = []

        for attempt in range(self._max_structured_retries + 1):
            response = self._chat(messages, format=json_schema)
            responses.append(response)
            text = response.message.content or ""
            try:
                value = parse_structured(text, schema)
            except LLMError as exc:
                if attempt == self._max_structured_retries:
                    raise
                # On montre au modèle sa réponse et l'erreur, dans la même conversation.
                messages = [
                    *messages,
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": _correction_prompt(exc)},
                ]
                continue
            usage = _usage(responses, time.perf_counter() - start)
            return StructuredResponse(value, text, self.model, usage)

        raise AssertionError("inatteignable")  # pour le vérificateur de types

    # --- interne ---------------------------------------------------------------

    def _chat(self, messages: list[dict[str, str]], format: dict | None = None) -> Any:
        try:
            return self._client.chat(
                model=self.model, messages=messages, format=format, options=self._options
            )
        except ConnectionError:
            raise LLMError(
                f"Ollama injoignable sur {self._host} : lance-le avec `ollama serve`"
            ) from None
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise LLMError(
                    f"Modèle '{self.model}' absent : lance `ollama pull {self.model}`"
                ) from None
            raise LLMError(f"Erreur Ollama (HTTP {exc.status_code}) : {exc.error}") from None


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return messages


def _usage(responses: list[Any], latency_s: float) -> LLMUsage:
    """Additionne les tokens de toutes les tentatives : c'est le vrai coût de l'appel."""
    return LLMUsage(
        input_tokens=sum(r.prompt_eval_count or 0 for r in responses),
        output_tokens=sum(r.eval_count or 0 for r in responses),
        latency_s=latency_s,
    )


def _correction_prompt(error: LLMError) -> str:
    return (
        f"Ta réponse précédente est invalide ({error}). "
        "Réponds uniquement avec un objet JSON conforme au schéma demandé."
    )


__all__ = ["DEFAULT_MODEL", "OllamaClient"]
