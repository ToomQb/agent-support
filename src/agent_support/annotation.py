"""Annotation manuelle des tickets d'évaluation (logique de l'outil scripts/annotate.py).

Principes (eval/GUIDELINES.md) :
- phase 1 : type et priorité jugés sur le titre et le corps seulement (ce que verra
  l'agent de triage) ; phase 2 : la résolution (commentaires, state_reason) n'est
  montrée qu'ensuite, pour décider de l'escalade ;
- sauvegarde atomique après chaque ticket, reprise automatique au premier ticket non annoté ;
- le fichier d'annotations ne contient que des numéros et des étiquettes (versionné).

Les entrées/sorties sont injectées (`ask`, `show`) : la boucle se teste avec des
réponses scriptées, sans console.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from agent_support.ingestion.chunking import MAINTAINER_ASSOCIATIONS
from agent_support.ingestion.corpus import write_jsonl

TYPE_KEYS = {"b": "bug", "q": "question", "f": "feature"}
TYPES = tuple(TYPE_KEYS.values())
PRIORITIES = (0, 1, 2, 3)
BODY_PREVIEW_CHARS = 2000
COMMENT_PREVIEW_CHARS = 1500

# Commandes de navigation. « q » est aussi la touche du type « question » : à l'invite
# du type, « q » veut dire question ; aux autres invites, il veut dire quitter.
# « quit » et Ctrl+C quittent partout. Sans risque : rien n'est enregistré avant la
# fin du ticket.
SKIP, BACK, QUIT, VIEW = "s", "u", "q", "v"
QUIT_WORD = "quit"

# Décisions « difficiles » : elles s'écartent des cas typiques de GUIDELINES.md.
# Sans note, l'outil le signale et redemande une note (une seule fois).
HARD_DECISION_RULES: tuple[tuple[str, Callable[[Annotation, str | None], bool]], ...] = (
    (
        "bug sans escalade : un bug demande en général un correctif",
        lambda a, reason: a.type == "bug" and not a.escalate,
    ),
    (
        "question avec escalade : une question d'usage trouve normalement sa réponse dans la doc",
        lambda a, reason: a.type == "question" and a.escalate,
    ),
    (
        "feature sans escalade : accepter ou refuser une feature est une décision de produit",
        lambda a, reason: a.type == "feature" and not a.escalate,
    ),
    (
        "priorité 0 : rare et grave (perte de données, plantage sans contournement, sécurité)",
        lambda a, reason: a.priority == 0,
    ),
    (
        "bug fermé en duplicate ou not_planned : la résolution contredit peut-être le type",
        lambda a, reason: a.type == "bug" and reason in {"duplicate", "not_planned"},
    ),
)
REVISITED_REASON = "ticket revu avec « u » : signe d'hésitation"


# --- modèle et fichier ------------------------------------------------------------------


class AnnotationFileError(Exception):
    """Fichier d'annotations illisible : on s'arrête sans rien réécrire."""


@dataclass(frozen=True)
class Annotation:
    number: int
    type: str
    priority: int
    escalate: bool
    note: str = ""

    def __post_init__(self) -> None:
        if self.type not in TYPES:
            raise ValueError(f"type invalide : {self.type!r} (attendu : {TYPES})")
        if self.priority not in PRIORITIES or isinstance(self.priority, bool):
            raise ValueError(f"priorité invalide : {self.priority!r} (attendu : 0 à 3)")
        if not isinstance(self.escalate, bool):
            raise ValueError(f"escalate doit être un booléen : {self.escalate!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Annotation:
        return cls(
            number=int(data["number"]),
            type=data["type"],
            priority=data["priority"],
            escalate=data["escalate"],
            note=data.get("note", ""),
        )

    def describe(self) -> str:
        escalate = "oui" if self.escalate else "non"
        note = f", note : {self.note}" if self.note else ""
        return f"{self.type}, P{self.priority}, escalade {escalate}{note}"


def load_annotations(path: Path) -> dict[int, Annotation]:
    if not path.exists():
        return {}
    annotations: dict[int, Annotation] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            annotation = Annotation.from_dict(json.loads(line))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise AnnotationFileError(f"{path}, ligne {lineno} invalide : {exc}") from None
        if annotation.number in annotations:
            raise AnnotationFileError(
                f"{path}, ligne {lineno} : ticket #{annotation.number} en double"
            )
        annotations[annotation.number] = annotation
    return annotations


def save_annotations(path: Path, annotations: dict[int, Annotation]) -> None:
    """Réécrit tout le fichier, trié par numéro (diffs Git stables), de façon atomique."""
    write_jsonl(path, [asdict(annotations[n]) for n in sorted(annotations)], overwrite=True)


def hard_decision_reasons(
    annotation: Annotation, state_reason: str | None, revisited: bool = False
) -> list[str]:
    reasons = [text for text, applies in HARD_DECISION_RULES if applies(annotation, state_reason)]
    if revisited:
        reasons.append(REVISITED_REASON)
    return reasons


# --- session ----------------------------------------------------------------------------


@dataclass
class AnnotationSession:
    """Position dans la liste des candidats, sans aucune entrée/sortie.

    L'ordre de travail est celui du fichier de candidats (mélangé à graine fixe).
    """

    candidates: list[dict[str, Any]]
    annotations: dict[int, Annotation]
    out_path: Path
    skipped: set[int] = field(default_factory=set)  # passés pendant cette session
    revisited: set[int] = field(default_factory=set)
    recorded: int = 0  # annotations saisies pendant cette session
    index: int = field(init=False)

    def __post_init__(self) -> None:
        self.index = self._next_pending(0)  # reprise : premier ticket non annoté

    def _number(self, index: int) -> int:
        return self.candidates[index]["number"]

    def _next_pending(self, start: int) -> int:
        for i in range(start, len(self.candidates)):
            number = self._number(i)
            if number not in self.annotations and number not in self.skipped:
                return i
        return len(self.candidates)

    def current(self) -> dict[str, Any] | None:
        return self.candidates[self.index] if self.index < len(self.candidates) else None

    def record(self, annotation: Annotation) -> None:
        """Enregistre l'annotation du ticket courant, sauvegarde, puis avance."""
        number = self._number(self.index)
        if annotation.number != number:
            raise ValueError(f"annotation #{annotation.number} pour le ticket courant #{number}")
        self.annotations[number] = annotation
        self.skipped.discard(number)
        save_annotations(self.out_path, self.annotations)
        self.recorded += 1
        self.index = self._next_pending(self.index + 1)

    def skip(self) -> None:
        number = self._number(self.index)
        if number not in self.annotations:  # passer un ticket revu garde son annotation
            self.skipped.add(number)
        self.index = self._next_pending(self.index + 1)

    def back(self) -> bool:
        """Revient au ticket précédent dans l'ordre des candidats. False si déjà au début."""
        if self.index == 0:
            return False
        self.index -= 1
        self.revisited.add(self._number(self.index))
        return True

    def progress(self) -> tuple[int, int]:
        numbers = {c["number"] for c in self.candidates}
        return len(numbers & self.annotations.keys()), len(self.candidates)

    def orphans(self) -> list[int]:
        """Annotations dont le ticket n'est pas dans les candidats (fichier régénéré ?)."""
        return sorted(self.annotations.keys() - {c["number"] for c in self.candidates})


# --- interaction ------------------------------------------------------------------------

Ask = Callable[[str], str]
Show = Callable[[str], None]

HELP = (
    "Commandes : v = tout voir, s = passer, u = précédent, "
    "quit ou Ctrl+C = quitter (q aussi, sauf à l'invite du type où q = question)"
)


class _Navigate(Exception):
    def __init__(self, action: str) -> None:
        self.action = action


def truncate(text: str, limit: int) -> tuple[str, int]:
    """Renvoie (texte tronqué, nombre de caractères masqués)."""
    return (text, 0) if len(text) <= limit else (text[:limit], len(text) - limit)


def _ask_choice(
    ask: Ask, show: Show, prompt: str, choices: dict[str, Any], view: Callable[[], None],
    quit_with_q: bool = True,
) -> Any:
    while True:
        answer = ask(prompt).strip().lower()
        if answer in choices:
            return choices[answer]
        if answer == QUIT_WORD or (quit_with_q and answer == QUIT):
            raise _Navigate("quit")
        if answer == SKIP:
            raise _Navigate("skip")
        if answer == BACK:
            raise _Navigate("back")
        if answer == VIEW:
            view()
            continue
        show(f"  Réponse invalide : {answer!r}. Choix : {'/'.join(choices)} ({HELP})")


def _format_body(candidate: dict[str, Any], full: bool) -> str:
    body = candidate.get("body") or "(corps vide)"
    shown, hidden = (body, 0) if full else truncate(body, BODY_PREVIEW_CHARS)
    suffix = f"\n… ({hidden} caractères masqués, « v » pour tout voir)" if hidden else ""
    return f"{shown}{suffix}"


def _format_comments(candidate: dict[str, Any], full: bool) -> str:
    comments = candidate.get("comments") or []
    if not comments:
        return "(aucun commentaire)"
    blocks = []
    for i, c in enumerate(comments, 1):
        is_maintainer = c.get("author_association") in MAINTAINER_ASSOCIATIONS
        role = "mainteneur" if is_maintainer else "utilisateur"
        body = c.get("body") or ""
        shown, hidden = (body, 0) if full else truncate(body, COMMENT_PREVIEW_CHARS)
        suffix = f"\n… ({hidden} caractères masqués, « v » pour tout voir)" if hidden else ""
        header = f"[{i}/{len(comments)}] {c.get('author')} ({role}), {c.get('created_at') or '?'}"
        blocks.append(f"{header}\n{shown}{suffix}")
    return "\n\n".join(blocks)


def annotate_ticket(session: AnnotationSession, ask: Ask, show: Show) -> str:
    """Annote le ticket courant. Renvoie "done", "skip", "back" ou "quit"."""
    candidate = session.current()
    assert candidate is not None
    number = candidate["number"]
    done, total = session.progress()

    show(f"\n{'=' * 72}\n[{done}/{total} annotés] Ticket #{number}")
    existing = session.annotations.get(number)
    if existing:
        show(f"Annotation actuelle : {existing.describe()} (une nouvelle saisie la remplace)")
    show(f"Titre : {candidate.get('title')}\n")
    show(_format_body(candidate, full=False))
    show(f"\n{HELP}")

    def view_body() -> None:
        show(_format_body(candidate, full=True))

    def view_comments() -> None:
        show(_format_comments(candidate, full=True))

    try:
        # Phase 1 : titre et corps seulement.
        type_ = _ask_choice(ask, show, "Type [b]ug [q]uestion [f]eature : ", TYPE_KEYS,
                            view_body, quit_with_q=False)
        priority = _ask_choice(ask, show, "Priorité [0-3] : ",
                               {str(p): p for p in PRIORITIES}, view_body)
        # Phase 2 : la résolution, montrée seulement après la phase 1.
        show(f"\n--- Résolution : state_reason = {candidate.get('state_reason')} ---\n")
        show(_format_comments(candidate, full=False))
        escalate = _ask_choice(ask, show, "\nEscalade [o/n] : ", {"o": True, "n": False},
                               view_comments)
    except _Navigate as nav:
        return nav.action

    # Aux invites de note, le texte est libre ; seul « quit » quitte (sans enregistrer).
    note = ask("Note (facultative, Entrée pour aucune) : ").strip()
    if note.lower() == QUIT_WORD:
        return "quit"
    annotation = Annotation(number, type_, priority, escalate, note)
    reasons = hard_decision_reasons(
        annotation, candidate.get("state_reason"), revisited=number in session.revisited
    )
    if reasons and not note:
        show("  Décision difficile sans note :\n" + "\n".join(f"   - {r}" for r in reasons))
        note = ask("Note (Entrée pour confirmer sans note) : ").strip()
        if note.lower() == QUIT_WORD:
            return "quit"
        annotation = replace(annotation, note=note)

    session.record(annotation)
    show(f"  Enregistré : #{number} -> {annotation.describe()}")
    return "done"


def run(session: AnnotationSession, ask: Ask, show: Show) -> None:
    """Boucle principale : jusqu'au dernier ticket ou jusqu'à « quitter »."""
    for number in session.orphans():
        show(f"Attention : l'annotation du ticket #{number} ne correspond à aucun candidat "
             f"(conservée).")
    while session.current() is not None:
        try:
            action = annotate_ticket(session, ask, show)
        except (KeyboardInterrupt, EOFError):
            action = "quit"
        if action == "skip":
            session.skip()
        elif action == "back" and not session.back():
            show("  Déjà au premier ticket.")
        elif action == "quit":
            break

    done, total = session.progress()
    notes = sum(1 for a in session.annotations.values() if a.note)
    show(f"\n{done}/{total} tickets annotés ({session.recorded} pendant cette session), "
         f"{len(session.skipped)} passés, {notes} notes.")
    if done < total:
        show("Relance le script pour reprendre au premier ticket non annoté.")
    else:
        show("Tous les tickets sont annotés.")
    if notes:
        show("Pense à reporter les cas limites notés dans eval/GUIDELINES.md.")
