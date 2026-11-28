"""Politique d'escalade : fonctions pures, raisons nommées dans des listes fermées.

Règles (dans l'ordre d'application par le pipeline) :
1. une LLMError à n'importe quelle étape -> escalade « llm_error » ;
2. triage P0 -> escalade « p0_priority », sans rédiger ;
3. triage feature -> escalade « feature_request », sans rédiger (décision de produit) ;
4. erreur de la base de recherche (ChromaDB) -> escalade « retrieval_error » ;
5. vérificateur sufficient=False -> escalade « insufficient_sources » (une nouvelle
   rédaction n'ajouterait pas de source) ;
6. problème (contrôles en code ou affirmation non soutenue) : UNE nouvelle rédaction
   avec la liste des problèmes ; s'il persiste -> escalade « unresolved_problems » ;
7. sinon -> réponse (« verified » ou « verified_after_revision »).
Le score de recherche n'est pas un paramètre : il n'intervient jamais dans la décision.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from agent_support.agents.checks import Problem
from agent_support.agents.triage import TriageResult

Decision = Literal["answer", "escalate"]
EscalationReason = Literal[
    "p0_priority",
    "feature_request",
    "insufficient_sources",
    "unresolved_problems",
    "llm_error",
    "retrieval_error",
]
AnswerReason = Literal["verified", "verified_after_revision"]
ESCALATION_REASONS: tuple[str, ...] = get_args(EscalationReason)
ANSWER_REASONS: tuple[str, ...] = get_args(AnswerReason)
MAX_REVISIONS = 1  # une seule nouvelle rédaction


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reason: str  # dans ESCALATION_REASONS ou ANSWER_REASONS

    def __post_init__(self) -> None:
        allowed = ESCALATION_REASONS if self.decision == "escalate" else ANSWER_REASONS
        if self.reason not in allowed:
            raise ValueError(f"raison {self.reason!r} invalide pour {self.decision!r}")


def escalate(reason: EscalationReason) -> Verdict:
    return Verdict("escalate", reason)


def before_drafting(triage: TriageResult) -> Verdict | None:
    """Escalade sans rédiger (P0, feature), ou None pour continuer."""
    if triage.priority == "P0":
        return escalate("p0_priority")
    if triage.type == "feature":
        return escalate("feature_request")
    return None


def after_verification(
    problems: Sequence[Problem], sufficient: bool, attempt: int
) -> Verdict | Literal["revise"]:
    """Décision après contrôles et vérification d'une rédaction (attempt = 1, 2…)."""
    if attempt < 1:
        raise ValueError(f"attempt doit valoir au moins 1 (reçu {attempt})")
    if not sufficient:
        return escalate("insufficient_sources")
    if problems:
        return "revise" if attempt <= MAX_REVISIONS else escalate("unresolved_problems")
    return Verdict("answer", "verified" if attempt == 1 else "verified_after_revision")
