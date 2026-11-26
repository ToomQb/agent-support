"""Agents du pipeline de support (triage, recherche, rédaction, vérification)."""

from agent_support.agents.answer import (
    AnswerAgent,
    AnswerOutcome,
    CitationCheck,
    DraftAnswer,
    check_citations,
)
from agent_support.agents.research import (
    NumberedSource,
    ResearchAgent,
    ResearchResult,
    SearchQueries,
)
from agent_support.agents.triage import (
    Ticket,
    TriageAgent,
    TriageOutcome,
    TriageResult,
    build_prompt,
)

__all__ = [
    "AnswerAgent",
    "AnswerOutcome",
    "CitationCheck",
    "DraftAnswer",
    "NumberedSource",
    "ResearchAgent",
    "ResearchResult",
    "SearchQueries",
    "Ticket",
    "TriageAgent",
    "TriageOutcome",
    "TriageResult",
    "build_prompt",
    "check_citations",
]
