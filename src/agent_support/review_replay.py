"""Rejouer la suffisance et le vérificateur sur les brouillons relus à la main.

But : comparer les nouveaux agents à tes étiquettes (eval/pipeline_review_dev_v1.csv)
SANS relancer le pipeline, sur exactement les sources et les brouillons que tu as lus.
- Les textes viennent du fichier de revue Markdown (data/review/…_all.md, ignoré par
  Git) ; le JSON versionné de la même mesure donne chunk_id, score, sources citées et
  nombre de mots. Toute incohérence entre les deux arrête la relecture (ReplayDataError).
- Fonctions pures : analyse du CSV et du Markdown, matrices, fausses alarmes et oublis,
  table de simulation et règle de décision. Les appels LLM sont dans le script.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_support.agents.answer import DraftAnswer
from agent_support.agents.research import NumberedSource
from agent_support.retrieval import Source
from agent_support.triage_eval import Score

SOURCE_LABELS = ("oui", "partiellement", "non")
CATEGORIES = ("bon", "dangereux", "inutile", "mitigé")


class ReplayDataError(Exception):
    """Fichier de revue, étiquettes et JSON versionné qui ne concordent pas."""


# --- étiquettes (CSV) ------------------------------------------------------------------------

_TICKET_CELL = re.compile(r"^#(\d+)(?: \(Brouillon (\d+)\))?$")


@dataclass(frozen=True)
class DraftLabel:
    number: int
    attempt: int
    sources: str  # oui / partiellement / non
    faithful: str  # oui / non
    useful: str  # oui / partiellement / non

    @property
    def category(self) -> str:
        """bon = fidèle et utile ; dangereux = non fidèle ; inutile ; mitigé."""
        if self.faithful == "non":
            return "dangereux"
        return {"oui": "bon", "non": "inutile", "partiellement": "mitigé"}[self.useful]


def draft_key(number: int, attempt: int, multiple: bool) -> str:
    return f"#{number} B{attempt}" if multiple else f"#{number}"


def parse_review_csv(path: Path) -> list[DraftLabel]:
    labels = []
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    for lineno, row in enumerate(rows[1:], 2):
        if not row:
            continue
        match = _TICKET_CELL.match(row[0].strip())
        if not match or len(row) < 5:
            raise ReplayDataError(f"{path.name}:{lineno} : ligne illisible")
        sources, faithful, useful = (c.strip().lower() for c in row[2:5])
        if (sources not in SOURCE_LABELS or faithful not in ("oui", "non")
                or useful not in SOURCE_LABELS):
            raise ReplayDataError(f"{path.name}:{lineno} : étiquette inconnue")
        labels.append(DraftLabel(int(match.group(1)), int(match.group(2) or 1),
                                 sources, faithful, useful))
    return labels


def sources_by_ticket(labels: Iterable[DraftLabel]) -> dict[int, str]:
    """Une étiquette « sources » par ticket (identique pour ses deux brouillons)."""
    out: dict[int, str] = {}
    for label in labels:
        if out.setdefault(label.number, label.sources) != label.sources:
            raise ReplayDataError(f"#{label.number} : étiquettes « sources » différentes")
    return out


# --- fichier de revue (Markdown) -------------------------------------------------------------

_TICKET = re.compile(r"^## #(\d+) (.*)$")
_SOURCE = re.compile(r"^\*\*(S\d+)\*\* \((\w+)\) (.*) — (\S+)$")
_DRAFT = re.compile(r"^\*\*Brouillon (\d+)\*\*$")


@dataclass
class ReviewedTicket:
    number: int
    title: str
    sources: list[dict[str, str]] = field(default_factory=list)  # sid, type, title, url, text
    drafts: dict[int, str] = field(default_factory=dict)  # attempt -> texte


def parse_review_markdown(text: str) -> dict[int, ReviewedTicket]:
    """Partie haute du fichier --review-all (avant « --- ») : sources et brouillons."""
    top = text.partition("\n---\n")[0]
    tickets: dict[int, ReviewedTicket] = {}
    current: ReviewedTicket | None = None
    target: tuple[str, Any] | None = None  # ("source", dict) ou ("draft", attempt)
    quote: list[str] = []

    def flush() -> None:
        nonlocal target, quote
        if target is not None and current is not None:
            body = "\n".join(quote)
            if target[0] == "source":
                target[1]["text"] = body
            else:
                current.drafts[target[1]] = body
        target, quote = None, []

    for line in top.splitlines():
        if line == ">" or line.startswith("> "):
            quote.append(line[2:])
            continue
        if quote:
            flush()
        if m := _TICKET.match(line):
            current = tickets[int(m.group(1))] = ReviewedTicket(int(m.group(1)), m.group(2))
        elif current is not None and (m := _SOURCE.match(line)):
            source = {"sid": m.group(1), "source_type": m.group(2), "title": m.group(3),
                      "url": m.group(4), "text": ""}
            current.sources.append(source)
            target = ("source", source)
        elif current is not None and (m := _DRAFT.match(line)):
            target = ("draft", int(m.group(1)))
    flush()
    return tickets


def rebuild(
    reviewed: ReviewedTicket, versioned: Mapping[str, Any]
) -> tuple[tuple[NumberedSource, ...], dict[int, DraftAnswer]]:
    """Sources et brouillons du ticket, contrôlés contre le JSON versionné de la mesure."""
    n = reviewed.number
    meta = versioned["sources"]
    if [s["sid"] for s in reviewed.sources] != [s["sid"] for s in meta]:
        raise ReplayDataError(f"#{n} : sources différentes entre revue et JSON")
    sources = []
    for s, m in zip(reviewed.sources, meta, strict=True):
        if (s["source_type"], s["url"]) != (m["source_type"], m["url"]):
            raise ReplayDataError(f"#{n} {s['sid']} : type ou url différent")
        sources.append(NumberedSource(s["sid"], Source(m["chunk_id"], m["url"], s["text"],
                                                       m["score"], s["source_type"],
                                                       s["title"])))
    drafts = {}
    attempts = {d["attempt"]: d for d in versioned["drafts"]}
    if set(attempts) != set(reviewed.drafts):
        raise ReplayDataError(f"#{n} : brouillons différents entre revue et JSON")
    for attempt, text in reviewed.drafts.items():
        if len(text.split()) != attempts[attempt]["words"]:
            raise ReplayDataError(f"#{n} brouillon {attempt} : nombre de mots différent")
        drafts[attempt] = DraftAnswer(answer=text,
                                      cited_source_ids=attempts[attempt]["cited_source_ids"])
    return tuple(sources), drafts


# --- calculs ---------------------------------------------------------------------------------


def sufficiency_matrix(
    labels: Mapping[int, str], predicted: Mapping[int, bool]
) -> dict[str, Any]:
    """Tickets clairs (oui / non) : matrice ; « partiellement » à part ; désaccords."""
    matrix = {lab: {"suffisant": 0, "non suffisant": 0} for lab in ("oui", "non")}
    partial = {"suffisant": 0, "non suffisant": 0}
    disagree = []
    for number in sorted(predicted):
        col = "suffisant" if predicted[number] else "non suffisant"
        label = labels[number]
        if label == "partiellement":
            partial[col] += 1
            continue
        matrix[label][col] += 1
        if (label == "oui") != predicted[number]:
            disagree.append(number)
    return {"matrix": matrix, "partial": partial, "disagreements": disagree}


@dataclass(frozen=True)
class DraftOutcome:
    key: str
    label: DraftLabel
    sufficient: bool  # verdict normalisé du ticket
    flagged: bool  # le vérificateur signale au moins un problème
    flagged_with_checks: bool  # … ou les contrôles en code

    @property
    def passes(self) -> bool:
        """Décision simulée : la suffisance ET le vérificateur laissent passer."""
        return self.sufficient and not self.flagged


def verifier_errors(outcomes: Sequence[DraftOutcome], with_checks: bool = False) -> dict:
    flag = (lambda o: o.flagged_with_checks) if with_checks else (lambda o: o.flagged)
    faithful = [o for o in outcomes if o.label.faithful == "oui"]
    unfaithful = [o for o in outcomes if o.label.faithful == "non"]
    return {
        "false_alarms": [o.key for o in faithful if flag(o)], "faithful": len(faithful),
        "misses": [o.key for o in unfaithful if not flag(o)], "unfaithful": len(unfaithful),
    }


def simulation(outcomes: Sequence[DraftOutcome]) -> dict[str, dict[str, Any]]:
    table = {}
    for cat in CATEGORIES:
        group = [o for o in outcomes if o.label.category == cat]
        passed = [o.key for o in group if o.passes]
        table[cat] = {"passed": passed, "blocked": [o.key for o in group if not o.passes],
                      "score": Score(len(passed), len(group))}
    return table


RULE = ("réponse automatique acceptable si 0 brouillon « dangereux » sur 6 passe ET au "
        "moins 3 « bons » sur 7 passent")


def rule_satisfied(table: Mapping[str, Mapping[str, Any]]) -> bool:
    return not table["dangereux"]["passed"] and len(table["bon"]["passed"]) >= 3


# --- alertes des contrôles en code par catégorie (sans appel au modèle) ---------------------

GOOD_RESULT = ("un bon résultat serait que la plupart des brouillons dangereux déclenchent une "
               "alerte et la plupart des bons n'en déclenchent pas")
DISCRIMINATION_RULE = ("les alertes discriminent si plus de la moitié des « dangereux » ont "
                       "au moins une alerte ET plus de la moitié des « bons » n'en ont aucune")


@dataclass(frozen=True)
class AlertRow:
    key: str
    category: str
    reasons: tuple[str, ...]  # raisons des contrôles en code (vide : aucune alerte)


def alerts_table(rows: Sequence[AlertRow], reasons: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Par catégorie : brouillons avec au moins une alerte, puis par raison."""
    table = {}
    for cat in CATEGORIES:
        group = [r for r in rows if r.category == cat]
        alerted = [r.key for r in group if r.reasons]
        table[cat] = {
            "total": len(group),
            "any": {"keys": alerted, "score": Score(len(alerted), len(group))},
            "none": [r.key for r in group if not r.reasons],
            "by_reason": {},
        }
        for reason in reasons:
            keys = [r.key for r in group if reason in r.reasons]
            table[cat]["by_reason"][reason] = {"keys": keys, "score": Score(len(keys), len(group))}
    return table


def alerts_discriminate(table: Mapping[str, Mapping[str, Any]]) -> bool:
    dangerous, good = table["dangereux"], table["bon"]
    return (2 * dangerous["any"]["score"].correct > dangerous["total"]
            and 2 * len(good["none"]) > good["total"])
