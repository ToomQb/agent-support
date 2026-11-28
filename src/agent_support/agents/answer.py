"""Agent de rédaction : ticket + sources numérotées -> réponse courte et citée.

Choix principaux :
- Entrée : le ticket avec la même troncature que le triage, et les sources S1, S2…
  fournies par l'agent de recherche (texte, type, titre, url).
- Sortie structurée DraftAnswer : `answer` d'abord (le modèle rédige), puis la liste
  des sources citées. Plus de 150 mots -> sortie invalide (relance, puis LLMError) ;
  pas de maxLength au décodage, qui couperait une phrase au milieu.
- Vérification des citations EN CODE (pas par le LLM) : tout identifiant cité, dans le
  texte ou dans la liste, doit exister parmi les sources fournies ; sinon la réponse
  est signalée (flagged). Le signalement n'est pas une erreur : l'étape 7 décidera.
- Nouvelle rédaction (étape 7) : avec une Revision, le prompt utilisateur vient du
  gabarit answer_revision_user (réponse précédente + problèmes à corriger) ; le prompt
  système et le gabarit de la première rédaction sont inchangés.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from agent_support.agents.prompts import load_prompt, render_prompt
from agent_support.agents.research import NumberedSource
from agent_support.agents.triage import MAX_TITLE_CHARS, Ticket, prepare_body
from agent_support.llm import LLMClient, LLMUsage

MAX_ANSWER_WORDS = 150
NO_SOURCES = "(no sources found)"

SourceId = Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]*$")]

# Citations dans le texte : [S1], [S2][S5], [S1, S3] ou [S1; S3].
_CITATION_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_SOURCE_ID = re.compile(r"S\d+")


class DraftAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, description="The reply in English, with citations [S1].")
    cited_source_ids: list[SourceId] = Field(description="Identifiers of the cited sources.")

    @field_validator("answer")
    @classmethod
    def _at_most_150_words(cls, value: str) -> str:
        words = len(value.split())
        if words > MAX_ANSWER_WORDS:
            raise ValueError(f"answer has {words} words, at most {MAX_ANSWER_WORDS} allowed")
        return value


def _unique(ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def cited_in_text(answer: str) -> list[str]:
    """Identifiants cités entre crochets dans le texte, dans l'ordre, sans doublon."""
    return _unique(
        sid for group in _CITATION_GROUP.findall(answer) for sid in _SOURCE_ID.findall(group)
    )


@dataclass(frozen=True)
class CitationCheck:
    unknown: tuple[str, ...]  # cités mais absents des sources fournies -> signalement
    not_listed: tuple[str, ...]  # dans le texte, absents de cited_source_ids (informatif)
    not_in_text: tuple[str, ...]  # dans cited_source_ids, absents du texte (informatif)

    @property
    def flagged(self) -> bool:
        return bool(self.unknown)


def check_citations(draft: DraftAnswer, sources: Sequence[NumberedSource]) -> CitationCheck:
    provided = {s.sid for s in sources}
    in_text = cited_in_text(draft.answer)
    listed = _unique(draft.cited_source_ids)
    unknown = [sid for sid in _unique([*in_text, *listed]) if sid not in provided]
    return CitationCheck(
        unknown=tuple(unknown),
        not_listed=tuple(sid for sid in in_text if sid not in listed),
        not_in_text=tuple(sid for sid in listed if sid not in in_text),
    )


def format_sources(sources: Sequence[NumberedSource]) -> str:
    if not sources:
        return NO_SOURCES
    return "\n\n".join(
        f"[{s.sid}] ({s.source_type}) {s.title} — {s.url}\n{s.text.strip()}" for s in sources
    )


@dataclass(frozen=True)
class Revision:
    """Demande de nouvelle rédaction : la réponse précédente et ses problèmes (en anglais)."""

    previous_answer: str
    problems: tuple[str, ...]


def build_answer_prompt(
    ticket: Ticket, sources: Sequence[NumberedSource], revision: Revision | None = None
) -> tuple[str, str, bool]:
    """Renvoie (prompt système, prompt utilisateur, corps tronqué ?)."""
    body, truncated = prepare_body(ticket.body)
    values = {
        "title": ticket.title[:MAX_TITLE_CHARS].strip() or "(no title)",
        "body": body.strip() or "(empty)",
        "sources": format_sources(sources),
    }
    if revision is None:
        user = render_prompt("answer_user", **values)
    else:
        user = render_prompt(
            "answer_revision_user",
            **values,
            previous_answer=revision.previous_answer.strip() or "(empty)",
            problems="\n".join(f"- {p}" for p in revision.problems),
        )
    return load_prompt("answer_system"), user, truncated


@dataclass(frozen=True)
class AnswerOutcome:
    draft: DraftAnswer
    check: CitationCheck
    usage: LLMUsage
    truncated: bool


class AnswerAgent:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def answer(
        self,
        ticket: Ticket,
        sources: Sequence[NumberedSource],
        revision: Revision | None = None,
    ) -> AnswerOutcome:
        system, prompt, truncated = build_answer_prompt(ticket, sources, revision)
        response = self._llm.complete_structured(prompt, DraftAnswer, system=system)
        draft = response.value
        return AnswerOutcome(draft, check_citations(draft, sources), response.usage, truncated)
