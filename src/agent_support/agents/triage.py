"""Agent de triage : type (bug / question / feature) et priorité (P0 à P3) d'un ticket.

Choix principaux :
- Entrée : titre + corps uniquement (Ticket.from_issue ne prend rien d'autre) ;
  labels, commentaires et state_reason ne peuvent donc pas fuiter dans le prompt.
- Tickets longs : logs et blocs de code tronqués (début + fin, même règle que le
  chunking), puis corps plafonné à MAX_BODY_CHARS (début + fin, avec un marqueur).
- Sortie structurée : `justification` est le PREMIER champ du schéma. Le décodage
  contraint génère les champs dans l'ordre du schéma : le modèle explique avant de
  décider (raisonner avant de répondre, presque sans coût).
- Une LLMError n'est pas interceptée ici : c'est le graphe qui décidera (escalade).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_support.agents.prompts import load_prompt, render_prompt
from agent_support.ingestion.chunking import truncate_code_blocks
from agent_support.llm import LLMClient, LLMUsage

MAX_TITLE_CHARS = 300
# ~1500 tokens : laisse largement la place au prompt système et à la réponse dans num_ctx.
MAX_BODY_CHARS = 6000
BODY_HEAD_CHARS = 4000  # le début porte le problème et la configuration…
BODY_TAIL_CHARS = 1500  # …la fin porte souvent l'erreur finale ou la question


@dataclass(frozen=True)
class Ticket:
    """Ce que voit l'agent de triage : rien d'autre que le titre et le corps."""

    number: int | None
    title: str
    body: str

    @classmethod
    def from_issue(cls, issue: dict[str, Any]) -> Ticket:
        return cls(issue.get("number"), issue.get("title") or "", issue.get("body") or "")


class TriageResult(BaseModel):
    """Sortie du triage. L'ordre des champs est l'ordre de génération (voir docstring)."""

    model_config = ConfigDict(extra="forbid")

    justification: str = Field(
        min_length=1, max_length=400, description="One or two short sentences."
    )
    type: Literal["bug", "question", "feature"]
    priority: Literal["P0", "P1", "P2", "P3"]

    @property
    def priority_level(self) -> int:
        """Priorité en entier (0 à 3), comme dans les annotations."""
        return int(self.priority[1])


@dataclass(frozen=True)
class TriageOutcome:
    result: TriageResult
    usage: LLMUsage
    truncated: bool


def prepare_body(body: str) -> tuple[str, bool]:
    """Raccourcit un corps trop long. Renvoie (texte, tronqué ?)."""
    text, n_blocks = truncate_code_blocks(body)
    truncated = n_blocks > 0
    if len(text) > MAX_BODY_CHARS:
        omitted = len(text) - BODY_HEAD_CHARS - BODY_TAIL_CHARS
        head, tail = text[:BODY_HEAD_CHARS], text[-BODY_TAIL_CHARS:]
        text = f"{head}\n[… {omitted} characters omitted …]\n{tail}"
        truncated = True
    return text, truncated


def build_prompt(ticket: Ticket) -> tuple[str, str, bool]:
    """Renvoie (prompt système, prompt utilisateur, corps tronqué ?)."""
    body, truncated = prepare_body(ticket.body)
    user = render_prompt(
        "triage_user",
        title=ticket.title[:MAX_TITLE_CHARS].strip() or "(no title)",
        body=body.strip() or "(empty)",
    )
    return load_prompt("triage_system"), user, truncated


class TriageAgent:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def triage(self, ticket: Ticket) -> TriageOutcome:
        system, prompt, truncated = build_prompt(ticket)
        response = self._llm.complete_structured(prompt, TriageResult, system=system)
        return TriageOutcome(response.value, response.usage, truncated)
