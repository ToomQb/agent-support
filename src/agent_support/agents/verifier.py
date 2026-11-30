"""Agent de vérification : les affirmations de la réponse sont-elles dans les sources ?

Choix principaux :
- Appel LLM distinct de la rédaction (même interface, modèle du pipeline).
- Il ne juge que les affirmations. La question « les sources suffisent-elles ? » est
  posée avant la rédaction, par l'agent de suffisance (agents/sufficiency.py).
- Entrée : le ticket (même troncature que le triage), les sources numérotées et le
  texte de la réponse SANS les demandes d'informations, écartées en code par
  split_requests (une question à l'utilisateur n'est pas une affirmation). Si rien ne
  reste, le vérificateur n'est pas appelé. Le texte du ticket n'est pas une source.
- Sortie structurée VerifierResult : l'analyse (claims) AVANT la raison ; le décodage
  contraint suit l'ordre du schéma.
- Normalisation en code : supported=True sans source, ou avec une source absente,
  compte comme non soutenu ; une liste vide alors que la réponse est technique ou
  citée donne « verifier_no_claims » (pas de validation par défaut).
- Une LLMError n'est pas interceptée ici : la politique d'escalade décide.
"""

from __future__ import annotations

import re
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
REQUEST_PREFIXES = ("could you", "can you", "please share", "please provide", "please send")
NOT_CALLED_REASON = "not called: the answer only asks the user for information"

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")  # « 0.3.1 » n'est pas coupé (pas d'espace)
_LIST_MARKER = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_LEADING_CITATIONS = re.compile(r"^\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]")
_TRAILING_CITATIONS = re.compile(r"(?:\s*\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\])+\s*$")


def _sentences(line: str) -> list[str]:
    """Phrases d'une ligne, sans puce ni numéro de liste en tête (« 1. » n'est pas une
    phrase) ; une citation qui suit la ponctuation reste dans sa phrase."""
    out: list[str] = []
    for piece in _SENTENCE_BREAK.split(_LIST_MARKER.sub("", line.strip())):
        cite = _LEADING_CITATIONS.match(piece)
        if out and cite:
            out[-1] += " " + cite.group(0)
            piece = piece[cite.end():].strip()
        if piece:
            out.append(piece)
    return out


def is_request(sentence: str) -> bool:
    """Demande d'informations : finit par « ? » ou commence par une formule de demande."""
    core = _LIST_MARKER.sub("", sentence.strip())
    core = _TRAILING_CITATIONS.sub("", core).rstrip().rstrip("*_`\"')")  # **…?** compris
    return core.endswith("?") or core.lower().startswith(REQUEST_PREFIXES)


def split_requests(answer: str) -> tuple[str, tuple[str, ...]]:
    """Renvoie (texte sans les demandes d'informations, demandes écartées)."""
    kept_lines: list[str] = []
    requests: list[str] = []
    for line in answer.splitlines():
        kept = []
        for sentence in _sentences(line):
            (requests if is_request(sentence) else kept).append(sentence)
        if kept:
            kept_lines.append(" ".join(kept))
    return "\n".join(kept_lines), tuple(requests)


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
    reason: str = Field(min_length=1, max_length=300)


@dataclass(frozen=True)
class VerifierOutcome:
    result: VerifierResult
    problems: tuple[Problem, ...]  # unsupported_claim, verifier_no_claims
    usage: LLMUsage
    truncated: bool
    excluded: tuple[str, ...] = ()  # demandes d'informations écartées avant l'appel
    called: bool = True  # False : la réponse n'était faite que de demandes


def assess(
    result: VerifierResult, checked_text: str, sources: Sequence[NumberedSource]
) -> tuple[Problem, ...]:
    """Problèmes tirés de la sortie du vérificateur, après normalisation en code.

    checked_text : le texte envoyé au vérificateur (sans les demandes d'informations).
    """
    provided = {s.sid for s in sources}
    problems = [
        Problem("unsupported_claim", c.claim)
        for c in result.claims
        if not c.supported or c.source_id is None or c.source_id not in provided
    ]
    if not result.claims and (cited_in_text(checked_text) or has_technical_marker(checked_text)):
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
        checked, excluded = split_requests(draft.answer)
        if not checked.strip():  # rien à vérifier : pas d'appel, aucun problème
            empty = VerifierResult(claims=[], reason=NOT_CALLED_REASON)
            return VerifierOutcome(empty, (), LLMUsage(0, 0, 0.0), False, excluded, called=False)
        system, prompt, truncated = build_verifier_prompt(ticket, sources, checked)
        response = self._llm.complete_structured(prompt, VerifierResult, system=system)
        result = response.value
        return VerifierOutcome(result, assess(result, checked, sources), response.usage,
                               truncated, excluded)
