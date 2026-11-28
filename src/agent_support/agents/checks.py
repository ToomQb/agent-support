"""Contrôles en code (sans LLM) d'une réponse rédigée, avant le vérificateur.

Chaque problème porte une raison nommée (liste fermée CHECK_REASONS) et le détail fautif.
- ungrounded_code / ungrounded_env_var : un passage entre accents graves, ou un nom de
  variable en majuscules, qui n'apparaît mot pour mot ni dans les sources fournies, ni
  dans le ticket (reprendre la commande tapée par l'utilisateur n'est pas inventer).
  Comparaison par inclusion, après normalisation des espaces, sensible à la casse.
- unknown_ticket_number : un « #123 » qui n'est le numéro d'aucune issue des sources.
- uncited_technical_claim : aucune citation [S…] dans une réponse qui contient un
  marqueur technique (accents graves, variable, URL, numéro de version, sous-commande
  ollama). Une réponse qui se contente de demander des informations passe.
- empty_answer, invalid_citation (identifiant [S…] absent des sources).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from agent_support.agents.answer import DraftAnswer, check_citations, cited_in_text
from agent_support.agents.research import NumberedSource
from agent_support.agents.triage import Ticket

CheckReason = Literal[
    "empty_answer",
    "invalid_citation",
    "ungrounded_code",
    "ungrounded_env_var",
    "unknown_ticket_number",
    "uncited_technical_claim",
]
CHECK_REASONS: tuple[str, ...] = get_args(CheckReason)

FENCED_CODE = re.compile(r"```[^\n]*\n?(.*?)```", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
# Au moins un « _ » : OLLAMA_HOST, CUDA_VISIBLE_DEVICES ; pas GPU, API ni JSON.
ENV_VAR = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
TICKET_NUMBER = re.compile(r"(?<![\w&/])#(\d+)\b")
URL = re.compile(r"https?://\S+")
VERSION = re.compile(r"\b\d+\.\d+")
OLLAMA_SUBCOMMAND = re.compile(
    r"\bollama\s+(?:run|pull|push|serve|list|ls|ps|show|create|rm|cp|stop|launch|signin)\b"
)

_MESSAGES = {
    "empty_answer": "The answer is empty: write an answer based on the sources.",
    "invalid_citation": "{d} is not one of the provided sources: cite only existing sources.",
    "ungrounded_code": "`{d}` does not appear in the sources: remove it or use only what the "
                       "sources state.",
    "ungrounded_env_var": "{d} does not appear in the sources: remove it or use only what "
                          "the sources state.",
    "unknown_ticket_number": "#{d} is not one of the provided sources: cite sources as [S1], "
                             "not by issue number.",
    "uncited_technical_claim": "The answer makes technical statements without any citation: "
                               "cite the source of each statement as [S1], or remove it.",
    # Raisons du vérificateur (agents/verifier.py)
    "unsupported_claim": 'This statement is not supported by the sources: "{d}". Remove it or '
                         "state only what the sources say.",
    "verifier_no_claims": "The answer could not be checked against the sources: make each "
                          "statement explicit and cite its source as [S1].",
}


@dataclass(frozen=True)
class Problem:
    reason: str  # une valeur de CHECK_REASONS (ou une raison du vérificateur)
    detail: str = ""

    def describe(self) -> str:
        """Phrase en anglais, transmise à la nouvelle rédaction."""
        template = _MESSAGES.get(self.reason)
        return template.format(d=self.detail) if template else f"{self.reason}: {self.detail}"


def normalize(text: str) -> str:
    return " ".join(text.split())


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def code_spans(text: str) -> list[str]:
    """Contenu des blocs ``` et des passages `…`, dans l'ordre, sans doublon."""
    spans = [normalize(block) for block in FENCED_CODE.findall(text)]
    without_blocks = FENCED_CODE.sub(" ", text)
    spans += [normalize(span) for span in INLINE_CODE.findall(without_blocks)]
    return _unique([s for s in spans if s])


def has_technical_marker(text: str) -> bool:
    return bool(
        code_spans(text) or ENV_VAR.search(text) or URL.search(text)
        or VERSION.search(text) or OLLAMA_SUBCOMMAND.search(text)
    )


def issue_number(source: NumberedSource) -> int | None:
    """« issue:123#0 » -> 123 ; None pour une doc."""
    if source.source_type != "issue":
        return None
    try:
        return int(source.source.id.removeprefix("issue:").split("#", 1)[0])
    except ValueError:
        return None


def run_checks(
    draft: DraftAnswer, sources: Sequence[NumberedSource], ticket: Ticket
) -> list[Problem]:
    answer = draft.answer
    if not answer.strip():
        return [Problem("empty_answer")]

    problems = [Problem("invalid_citation", sid)
                for sid in check_citations(draft, sources).unknown]

    allowed = [normalize(f"{s.title}\n{s.text}") for s in sources]
    allowed.append(normalize(f"{ticket.title}\n{ticket.body}"))  # contrôles 1 et 2 seulement

    def grounded(fragment: str) -> bool:
        return any(fragment in text for text in allowed)

    env_vars = _unique(ENV_VAR.findall(answer))
    for span in code_spans(answer):
        if span in env_vars:
            continue  # une variable seule entre accents graves : contrôlée comme variable
        if not grounded(span):
            problems.append(Problem("ungrounded_code", span))
    problems += [Problem("ungrounded_env_var", v) for v in env_vars if not grounded(v)]

    known = {n for n in (issue_number(s) for s in sources) if n is not None}
    problems += [Problem("unknown_ticket_number", n)
                 for n in _unique(TICKET_NUMBER.findall(answer)) if int(n) not in known]

    if not cited_in_text(answer) and has_technical_marker(answer):
        problems.append(Problem("uncited_technical_claim"))
    return problems
