"""Agent de suffisance : les sources contiennent-elles ce qu'il faut pour répondre ?

Choix principaux :
- Appel LLM distinct, AVANT toute rédaction : il ne voit que le ticket (même troncature
  que le triage) et les sources numérotées, jamais la réponse. On juge les sources, pas
  un brouillon qui pourrait sembler convaincant.
- Sortie structurée SufficiencyResult : l'analyse (missing_information) AVANT le verdict
  (sufficient, reason) ; le décodage contraint suit l'ordre du schéma.
- Normalisation en code : une information manquante non vide rend le ticket non
  suffisant, même si le modèle a répondu sufficient=true (« partiellement » = non
  suffisant). La valeur brute reste disponible (raw_sufficient) pour la mesure.
- Une LLMError n'est pas interceptée ici : la politique d'escalade décide.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agent_support.agents.answer import format_sources
from agent_support.agents.prompts import load_prompt, render_prompt
from agent_support.agents.research import NumberedSource
from agent_support.agents.triage import MAX_TITLE_CHARS, Ticket, prepare_body
from agent_support.llm import LLMClient, LLMUsage

MAX_MISSING = 5

MissingItem = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class SufficiencyResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missing_information: list[MissingItem] = Field(
        max_length=MAX_MISSING,
        description="What one would need to know to answer and the sources do not state.")
    sufficient: bool = Field(
        description="True only if the sources contain everything needed to answer.")
    reason: str = Field(min_length=1, max_length=300)


@dataclass(frozen=True)
class SufficiencyOutcome:
    result: SufficiencyResult
    usage: LLMUsage
    truncated: bool

    @property
    def raw_sufficient(self) -> bool:
        return self.result.sufficient

    @property
    def sufficient(self) -> bool:
        """Verdict normalisé : suffisant seulement si rien ne manque."""
        return self.result.sufficient and not self.result.missing_information


def build_sufficiency_prompt(
    ticket: Ticket, sources: Sequence[NumberedSource]
) -> tuple[str, str, bool]:
    body, truncated = prepare_body(ticket.body)
    user = render_prompt(
        "sufficiency_user",
        title=ticket.title[:MAX_TITLE_CHARS].strip() or "(no title)",
        body=body.strip() or "(empty)",
        sources=format_sources(sources),
    )
    return load_prompt("sufficiency_system"), user, truncated


class SufficiencyAgent:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def assess(self, ticket: Ticket, sources: Sequence[NumberedSource]) -> SufficiencyOutcome:
        system, prompt, truncated = build_sufficiency_prompt(ticket, sources)
        response = self._llm.complete_structured(prompt, SufficiencyResult, system=system)
        return SufficiencyOutcome(response.value, response.usage, truncated)
