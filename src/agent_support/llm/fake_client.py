"""LLM factice et déterministe, pour tester agents et graphe sans modèle."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import BaseModel

from agent_support.llm.base import (
    LLMError,
    LLMResponse,
    LLMUsage,
    StructuredResponse,
    parse_structured,
)

ScriptedResponse = str | BaseModel | Exception


@dataclass(frozen=True)
class FakeCall:
    """Trace d'un appel : permet aux tests de vérifier les prompts envoyés."""

    prompt: str
    system: str | None
    schema: type[BaseModel] | None


class FakeLLMClient:
    """Renvoie les réponses scriptées dans l'ordre.

    - `str` : renvoyée telle quelle ;
    - `BaseModel` : convertie en JSON (pratique pour les sorties structurées) ;
    - `Exception` : levée, pour simuler une panne.
    `complete_structured` passe par le même `parse_structured` que les vrais clients.
    """

    def __init__(self, responses: Iterable[ScriptedResponse] = (), model: str = "fake") -> None:
        self.model = model
        self.calls: list[FakeCall] = []
        self._responses: deque[ScriptedResponse] = deque(responses)

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        text = self._next(FakeCall(prompt, system, None))
        return LLMResponse(text, self.model, _usage(prompt, text))

    def complete_structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, system: str | None = None
    ) -> StructuredResponse[T]:
        text = self._next(FakeCall(prompt, system, schema))
        value = parse_structured(text, schema)
        return StructuredResponse(value, text, self.model, _usage(prompt, text))

    def _next(self, call: FakeCall) -> str:
        self.calls.append(call)
        if not self._responses:
            raise LLMError(f"FakeLLMClient : plus de réponse scriptée (appel n°{len(self.calls)})")
        response = self._responses.popleft()
        if isinstance(response, Exception):
            raise response
        if isinstance(response, BaseModel):
            return response.model_dump_json()
        return response


def _usage(prompt: str, text: str) -> LLMUsage:
    """Approximation : un token par mot, latence nulle."""
    return LLMUsage(len(prompt.split()), len(text.split()), 0.0)
