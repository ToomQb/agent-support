"""Agent de vérification : la réponse est-elle appuyée par les sources fournies ?

Choix principaux :
- Appel LLM distinct de la rédaction (même interface, modèle du pipeline).
- Entrée : le ticket (même troncature que le triage), les sources numérotées et le
  texte de la réponse. Le texte du ticket n'est pas une source pour le vérificateur.
- Sortie structurée VerifierResult : l'analyse (claims) AVANT le verdict (sufficient,
  reason) ; le décodage contraint suit l'ordre du schéma.
- Normalisation en code : supported=True sans source, ou avec une source absente,
  compte comme non soutenu ; une liste vide alors que la réponse est technique ou
  citée donne « verifier_no_claims » (pas de validation par défaut).
- Une LLMError n'est pas interceptée ici : la politique d'escalade décide.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from agent_support.agents.answer import DraftAnswer, SourceId, cited_in_text, format_sources
from agent_support.agents.checks import Problem, has_technical_marker
from agent_support.agents.prompts import load_prompt, render_prompt
from agent_support.agents.research import NumberedSource
from agent_support.agents.triage import MAX_TITLE_CHARS, Ticket, prepare_body
from agent_support.llm import LLMClient, LLMUsage

MAX_CLAIMS = 12
VERIFIER_REASONS = ("unsupported_claim", "verifier_no_claims")


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1, max_length=300,
                       description="One factual statement made by the answer.")
    source_id: SourceId | None = Field(
        description="Identifier of the source that states it, or null if no source does.")
    supported: bool = Field(description="True only if that source states it.")


class VerifierResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[Claim] = Field(max_length=MAX_CLAIMS)
    sufficient: bool = Field(
        description="Do the sources contain what is needed to answer this issue?")
    reason: str = Field(min_length=1, max_length=300)


@dataclass(frozen=True)
class VerifierOutcome:
    result: VerifierResult
    problems: tuple[Problem, ...]  # unsupported_claim, verifier_no_claims
    usage: LLMUsage
    truncated: bool

    @property
    def sufficient(self) -> bool:
        return self.result.sufficient


def assess(
    result: VerifierResult, draft: DraftAnswer, sources: Sequence[NumberedSource]
) -> tuple[Problem, ...]:
    """Problèmes tirés de la sortie du vérificateur, après normalisation en code."""
    provided = {s.sid for s in sources}
    problems = [
        Problem("unsupported_claim", c.claim)
        for c in result.claims
        if not c.supported or c.source_id is None or c.source_id not in provided
    ]
    if not result.claims and (cited_in_text(draft.answer) or has_technical_marker(draft.answer)):
        problems.append(Problem("verifier_no_claims"))
    return tuple(problems)


def build_verifier_prompt(
    ticket: Ticket, sources: Sequence[NumberedSource], answer: str
) -> tuple[str, str, bool]:
    body, truncated = prepare_body(ticket.body)
    user = render_prompt(
        "verifier_user",
        title=ticket.title[:MAX_TITLE_CHARS].strip() or "(no title)",
        body=body.strip() or "(empty)",
        sources=format_sources(sources),
        answer=answer.strip() or "(empty)",
    )
    return load_prompt("verifier_system"), user, truncated


class VerifierAgent:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def verify(
        self, ticket: Ticket, sources: Sequence[NumberedSource], draft: DraftAnswer
    ) -> VerifierOutcome:
        system, prompt, truncated = build_verifier_prompt(ticket, sources, draft.answer)
        response = self._llm.complete_structured(prompt, VerifierResult, system=system)
        result = response.value
        return VerifierOutcome(result, assess(result, draft, sources), response.usage, truncated)
