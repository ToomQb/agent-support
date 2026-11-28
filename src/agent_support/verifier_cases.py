"""Chargement des cas du test de fumée du vérificateur (eval/verifier_cases.jsonl).

Chaque cas est inventé à la main : un ticket, des sources numérotées, une réponse, et
les attentes (affirmation non soutenue ?, sufficient, raisons des contrôles en code).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_support.agents.answer import DraftAnswer
from agent_support.agents.research import NumberedSource
from agent_support.agents.triage import Ticket
from agent_support.retrieval import Source


@dataclass(frozen=True)
class VerifierCase:
    id: str
    description: str
    ticket: Ticket
    sources: tuple[NumberedSource, ...]
    draft: DraftAnswer
    expected: dict[str, Any]  # unsupported (bool), sufficient (bool), checks (list[str])


def _source(index: int, data: dict[str, Any]) -> NumberedSource:
    if data["type"] == "issue":  # titre « #101 … » -> id « issue:101#0 », comme dans l'index
        chunk_id = f"issue:{data['title'].split()[0].removeprefix('#')}#0"
    else:
        chunk_id = f"doc:case#{index}"
    url = f"https://example.invalid/{data['sid']}"
    return NumberedSource(data["sid"], Source(chunk_id, url, data["text"], 0.0, data["type"],
                                              data["title"]))


def load_cases(path: Path) -> list[VerifierCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        cases.append(VerifierCase(
            id=d["id"],
            description=d["description"],
            ticket=Ticket(None, d["ticket"]["title"], d["ticket"]["body"]),
            sources=tuple(_source(i, s) for i, s in enumerate(d["sources"])),
            draft=DraftAnswer(answer=d["answer"], cited_source_ids=d["cited"]),
            expected=d["expected"],
        ))
    return cases
