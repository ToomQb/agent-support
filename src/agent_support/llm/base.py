"""Contrat commun à tous les clients LLM.

Les agents ne dépendent que de `LLMClient` : changer de modèle (local ou API)
revient à fournir un autre objet respectant ce Protocol, sans toucher aux agents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError


class LLMError(Exception):
    """Seule erreur que les agents ont à gérer (modèle injoignable, sortie invalide…)."""


@dataclass(frozen=True)
class LLMUsage:
    """Consommation d'un appel : sert aux métriques temps et coût par ticket."""

    input_tokens: int
    output_tokens: int
    latency_s: float


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    usage: LLMUsage


@dataclass(frozen=True)
class StructuredResponse[T: BaseModel]:
    value: T
    raw_text: str
    model: str
    usage: LLMUsage


@runtime_checkable
class LLMClient(Protocol):
    """Interface unique d'appel au LLM.

    Protocol (typage structurel) plutôt que classe abstraite : une implémentation
    n'a pas besoin d'hériter de quoi que ce soit, il lui suffit de respecter cette forme.
    """

    model: str

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse: ...

    def complete_structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, system: str | None = None
    ) -> StructuredResponse[T]: ...


_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_structured[T: BaseModel](text: str, schema: type[T]) -> T:
    """Valide la sortie texte du LLM contre un schéma pydantic.

    Tolère les balises ```json ... ``` que les petits modèles ajoutent souvent.
    """
    match = _CODE_FENCE.match(text)
    payload = match.group(1) if match else text.strip()
    try:
        return schema.model_validate_json(payload)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(map(str, err['loc'])) or '<racine>'}: {err['msg']}" for err in exc.errors()
        )
        raise LLMError(f"Sortie invalide pour {schema.__name__} : {details}") from None
