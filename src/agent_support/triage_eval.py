"""Mesure de l'agent de triage sur un jeu annoté (voir scripts/eval_triage.py).

Choix principaux :
- Entrée : seuls le titre et le corps des candidats sont conservés (Ticket) ; les
  commentaires et state_reason servent à l'annotation, jamais au triage.
- Jeu d'évaluation protégé deux fois : par le chemin (avant toute ouverture) et par le
  contenu (numéros présents dans split.json), sauf `final=True` (étape 9).
- Plusieurs passages par ticket (le modèle n'est pas parfaitement déterministe) :
  type = vote majoritaire (égalité -> premier passage), priorité = médiane basse des
  niveaux (ordinale). On mesure aussi chaque passage seul et la stabilité.
- Chaque exactitude est donnée en entiers (17/24), avec un intervalle de confiance de
  Wilson à 95 % et une référence triviale (toujours la classe majoritaire annotée).
- Le résumé JSON ne contient que des étiquettes : ni texte d'issue, ni justification
  (elle peut citer le ticket), ni message d'erreur du LLM.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agent_support.agents import Ticket, TriageOutcome
from agent_support.agents.prompts import load_prompt
from agent_support.annotation import PRIORITIES, TYPES, Annotation
from agent_support.llm import LLMError

EVAL_FILES = ("candidates.jsonl", "annotations.jsonl")  # le jeu d'évaluation (étape 9)
PROMPT_NAMES = ("triage_system", "triage_user")
ERROR = "erreur"  # prédiction d'un ticket dont tous les passages ont échoué
Z_95 = 1.959963984540054  # quantile 97,5 % de la loi normale : IC bilatéral à 95 %


class EvalGuardError(Exception):
    """Tentative de mesure sur le jeu d'évaluation sans --final."""


class EvalDataError(Exception):
    """Fichiers d'entrée illisibles ou incohérents."""


class Triager(Protocol):
    def triage(self, ticket: Ticket) -> TriageOutcome: ...


# --- garde du jeu d'évaluation ----------------------------------------------------------


def _same_file(a: Path, b: Path) -> bool:
    return os.path.normcase(a.resolve()) == os.path.normcase(b.resolve())


def check_paths(paths: Iterable[Path], eval_dir: Path, final: bool) -> None:
    """Verrou 1 : refuse les fichiers du jeu d'évaluation AVANT de les ouvrir."""
    if final:
        return
    for path in paths:
        for name in EVAL_FILES:
            if _same_file(path, eval_dir / name):
                raise EvalGuardError(
                    f"Refusé : {path} appartient au jeu d'évaluation (étape 9).\n"
                    f"Pour développer : --candidates eval/dev_candidates.jsonl "
                    f"--annotations eval/dev_annotations.jsonl.\n"
                    f"Pour la mesure finale uniquement : --final."
                )


def dataset_kind(numbers: Iterable[int], eval_numbers: Iterable[int], final: bool) -> str:
    """Verrou 2 (contre une copie renommée) : 'eval' si un ticket d'évaluation est présent."""
    leaked = set(numbers) & set(eval_numbers)
    if leaked and not final:
        raise EvalGuardError(
            f"Refusé : {len(leaked)} ticket(s) du jeu d'évaluation dans ces fichiers "
            f"(voir split.json). Mesure finale uniquement, avec --final."
        )
    return "eval" if leaked else "dev"


# --- chargement --------------------------------------------------------------------------


def load_tickets(path: Path) -> dict[int, Ticket]:
    """Candidats -> Ticket (numéro, titre, corps). Le reste de chaque ligne est oublié."""
    tickets: dict[int, Ticket] = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                title, body = data.get("title") or "", data.get("body") or ""
                ticket = Ticket(int(data["number"]), title, body)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise EvalDataError(f"{path.name}, ligne {lineno} invalide : {exc}") from None
            tickets[ticket.number] = ticket
    return tickets


def select_annotated(
    tickets: dict[int, Ticket], annotations: dict[int, Annotation]
) -> tuple[list[tuple[Ticket, Annotation]], int]:
    """Couples (ticket, annotation) triés par numéro, et nombre de candidats non annotés."""
    missing = sorted(set(annotations) - set(tickets))
    if missing:
        raise EvalDataError(
            f"{len(missing)} annotation(s) sans ticket dans les candidats "
            f"(fichiers incohérents) : {missing[:10]}"
        )
    pairs = [(tickets[n], annotations[n]) for n in sorted(annotations)]
    return pairs, len(tickets) - len(pairs)


# --- passages et agrégation ----------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """Un passage du triage sur un ticket ; type None = passage en erreur."""

    type: str | None
    priority: int | None
    justification: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.type is not None

    @property
    def label(self) -> str:
        return f"{self.type} P{self.priority}" if self.ok else ERROR


@dataclass(frozen=True)
class TicketResult:
    number: int
    expected: Annotation
    runs: tuple[Run, ...]

    @property
    def successful(self) -> list[Run]:
        return [r for r in self.runs if r.ok]

    @property
    def predicted_type(self) -> str:
        """Vote majoritaire ; en cas d'égalité, le premier passage l'emporte."""
        ok = self.successful
        if not ok:
            return ERROR
        counts = Counter(r.type for r in ok)
        best = max(counts.values())
        return next(r.type for r in ok if counts[r.type] == best)

    @property
    def predicted_priority(self) -> int | None:
        """Médiane basse des niveaux : toujours une valeur réellement prédite."""
        ok = self.successful
        if not ok:
            return None
        return statistics.median_low(r.priority for r in ok)

    @property
    def predicted_label(self) -> str:
        if self.predicted_priority is None:
            return ERROR
        return f"{self.predicted_type} P{self.predicted_priority}"

    @property
    def type_correct(self) -> bool:
        return self.predicted_type == self.expected.type

    @property
    def priority_correct(self) -> bool:
        return self.predicted_priority == self.expected.priority

    @property
    def priority_within_one(self) -> bool:
        p = self.predicted_priority
        return p is not None and abs(p - self.expected.priority) <= 1

    @property
    def stable(self) -> bool:
        """Tous les passages donnent le même (type, priorité) ; erreur + succès = instable."""
        return len({r.label for r in self.runs}) == 1

    @property
    def type_stable(self) -> bool:
        return len({r.type if r.ok else ERROR for r in self.runs}) == 1

    def representative(self) -> Run | None:
        """Un passage qui donne la prédiction retenue (pour montrer sa justification)."""
        ok = self.successful
        for run in ok:
            if run.type == self.predicted_type and run.priority == self.predicted_priority:
                return run
        return next((r for r in ok if r.type == self.predicted_type), None)


def run_triage(
    agent: Triager,
    pairs: Sequence[tuple[Ticket, Annotation]],
    repeats: int,
    progress: Callable[[int, int, TicketResult], None] | None = None,
) -> list[TicketResult]:
    if repeats < 1:
        raise ValueError(f"repeats doit valoir au moins 1 (reçu : {repeats})")
    results = []
    for i, (ticket, expected) in enumerate(pairs, 1):
        runs = []
        for _ in range(repeats):
            try:
                outcome = agent.triage(ticket)
            except LLMError:
                runs.append(Run(None, None))  # le message n'est pas gardé (il peut citer le ticket)
                continue
            r, u = outcome.result, outcome.usage
            runs.append(
                Run(r.type, r.priority_level, r.justification,
                    u.input_tokens, u.output_tokens, u.latency_s)
            )
        result = TicketResult(int(ticket.number or 0), expected, tuple(runs))
        results.append(result)
        if progress:
            progress(i, len(pairs), result)
    return results


# --- métriques -----------------------------------------------------------------------------


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Intervalle de confiance de Wilson pour une proportion k/n.

    Préféré à l'intervalle « p ± z·√(p(1-p)/n) » : reste dans [0, 1] et ne s'écrase
    pas à une largeur nulle quand k = 0 ou k = n, ce qui compte sur 24 tickets.
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"proportion invalide : {k}/{n}")
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class Score:
    correct: int
    total: int

    @property
    def rate(self) -> float:
        return self.correct / self.total

    @property
    def ci95(self) -> tuple[float, float]:
        return wilson_interval(self.correct, self.total)

    def to_dict(self) -> dict[str, Any]:
        lo, hi = self.ci95
        return {"correct": self.correct, "total": self.total,
                "rate": round(self.rate, 4), "ci95": [round(lo, 4), round(hi, 4)]}


@dataclass(frozen=True)
class Accuracy:
    score: Score
    baseline: Score  # toujours prédire la classe majoritaire de l'annotation
    baseline_class: str
    per_run: tuple[Score, ...]  # chaque passage seul : ce que donne un appel en production

    def to_dict(self) -> dict[str, Any]:
        return {**self.score.to_dict(),
                "baseline": {"predicts": self.baseline_class, **self.baseline.to_dict()},
                "per_run": [s.to_dict() for s in self.per_run]}


def majority_class[T](values: Iterable[T], order: Sequence[T]) -> T:
    """Classe la plus fréquente ; égalité -> la première dans `order` (reproductible)."""
    counts = Counter(values)
    best = max(counts.values())
    return next(v for v in order if counts[v] == best)


Matrix = dict[str, dict[str, int]]


def confusion(rows: Sequence[str], cols: Sequence[str], pairs: Iterable[tuple[str, str]]) -> Matrix:
    """Lignes = annotation, colonnes = prédiction."""
    matrix = {r: dict.fromkeys(cols, 0) for r in rows}
    for expected, predicted in pairs:
        matrix[expected][predicted] += 1
    return matrix


def _p(level: int | None) -> str:
    return ERROR if level is None else f"P{level}"


Recalls = dict[str, Score | None]


def recalls(matrix: Matrix) -> Recalls:
    """Rappel de chaque classe annotée (ligne) : bien classés / annotés dans cette classe.

    None si la classe n'a aucun ticket annoté (rappel indéfini, pas 0).
    Calculé depuis la matrice : marche aussi sur les résumés JSON plus anciens.
    """
    result: Recalls = {}
    for cls, row in matrix.items():
        total = sum(row.values())
        result[cls] = Score(row.get(cls, 0), total) if total else None
    return result


def balanced_accuracy(rec: Recalls) -> float:
    """Moyenne des rappels des classes présentes : chaque classe pèse autant."""
    present = [s.rate for s in rec.values() if s is not None]
    if not present:
        raise ValueError("aucune classe annotée")
    return sum(present) / len(present)


def balanced_baseline(rec: Recalls) -> float:
    """Toujours prédire une même classe : rappel 1 sur elle, 0 ailleurs -> 1/K."""
    return 1 / sum(1 for s in rec.values() if s is not None)


def _recalls_to_dict(rec: Recalls) -> dict[str, Any]:
    return {cls: s.to_dict() if s else None for cls, s in rec.items()}


def _balanced_to_dict(rec: Recalls) -> dict[str, float]:
    return {"rate": round(balanced_accuracy(rec), 4),
            "baseline": round(balanced_baseline(rec), 4)}


@dataclass(frozen=True)
class Metrics:
    n: int
    repeats: int
    type_accuracy: Accuracy
    priority_exact: Accuracy
    priority_within_one: Accuracy
    type_confusion: Matrix
    priority_confusion: Matrix
    stable: Score
    type_stable: Score
    failed_runs: int
    total_runs: int
    median_latency_s: float
    mean_input_tokens: float
    mean_output_tokens: float

    @property
    def type_recalls(self) -> Recalls:
        return recalls(self.type_confusion)

    @property
    def priority_recalls(self) -> Recalls:
        return recalls(self.priority_confusion)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "repeats": self.repeats,
            "type_accuracy": self.type_accuracy.to_dict(),
            "priority_exact": self.priority_exact.to_dict(),
            "priority_within_one": self.priority_within_one.to_dict(),
            "type_recalls": _recalls_to_dict(self.type_recalls),
            "type_balanced": _balanced_to_dict(self.type_recalls),
            "priority_recalls": _recalls_to_dict(self.priority_recalls),
            "priority_balanced": _balanced_to_dict(self.priority_recalls),
            "type_confusion": self.type_confusion,
            "priority_confusion": self.priority_confusion,
            "stability": {"type_and_priority": self.stable.to_dict(),
                          "type_only": self.type_stable.to_dict()},
            "cost": {"failed_runs": self.failed_runs, "total_runs": self.total_runs,
                     "median_latency_s": round(self.median_latency_s, 3),
                     "mean_input_tokens": round(self.mean_input_tokens, 1),
                     "mean_output_tokens": round(self.mean_output_tokens, 1)},
        }


def compute_metrics(results: Sequence[TicketResult]) -> Metrics:
    if not results:
        raise ValueError("aucun ticket à mesurer")
    n = len(results)
    repeats = len(results[0].runs)
    expected_types = [r.expected.type for r in results]
    expected_levels = [r.expected.priority for r in results]
    base_type = majority_class(expected_types, TYPES)
    base_level = majority_class(expected_levels, PRIORITIES)

    def count(predicate: Callable[[TicketResult], bool]) -> Score:
        return Score(sum(1 for r in results if predicate(r)), n)

    def run_at(r: TicketResult, j: int) -> Run:
        return r.runs[j] if j < len(r.runs) else Run(None, None)

    type_acc = Accuracy(
        count(lambda r: r.type_correct),
        Score(sum(1 for t in expected_types if t == base_type), n),
        base_type,
        tuple(count(lambda r, j=j: run_at(r, j).type == r.expected.type)
              for j in range(repeats)),
    )
    exact = Accuracy(
        count(lambda r: r.priority_correct),
        Score(sum(1 for p in expected_levels if p == base_level), n),
        f"P{base_level}",
        tuple(count(lambda r, j=j: run_at(r, j).priority == r.expected.priority)
              for j in range(repeats)),
    )
    within = Accuracy(
        count(lambda r: r.priority_within_one),
        Score(sum(1 for p in expected_levels if abs(p - base_level) <= 1), n),
        f"P{base_level}",
        tuple(count(lambda r, j=j: run_at(r, j).ok
                    and abs(run_at(r, j).priority - r.expected.priority) <= 1)
              for j in range(repeats)),
    )

    levels = [f"P{p}" for p in PRIORITIES]
    ok_runs = [run for r in results for run in r.successful]
    total_runs = sum(len(r.runs) for r in results)
    return Metrics(
        n=n,
        repeats=repeats,
        type_accuracy=type_acc,
        priority_exact=exact,
        priority_within_one=within,
        type_confusion=confusion(TYPES, (*TYPES, ERROR),
                                 ((r.expected.type, r.predicted_type) for r in results)),
        priority_confusion=confusion(levels, (*levels, ERROR),
                                     ((_p(r.expected.priority), _p(r.predicted_priority))
                                      for r in results)),
        stable=count(lambda r: r.stable),
        type_stable=count(lambda r: r.type_stable),
        failed_runs=total_runs - len(ok_runs),
        total_runs=total_runs,
        median_latency_s=statistics.median(r.latency_s for r in ok_runs) if ok_runs else 0.0,
        mean_input_tokens=statistics.mean(r.input_tokens for r in ok_runs) if ok_runs else 0.0,
        mean_output_tokens=statistics.mean(r.output_tokens for r in ok_runs) if ok_runs else 0.0,
    )


def disagreements(results: Iterable[TicketResult]) -> list[TicketResult]:
    """Tickets à relire : type faux d'abord, puis priorité fausse, par numéro."""
    wrong = [r for r in results if not (r.type_correct and r.priority_correct)]
    return sorted(wrong, key=lambda r: (r.type_correct, r.number))


# --- résumé JSON ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hashes(texts: dict[str, str] | None = None) -> dict[str, str]:
    """Hash de chaque fichier de prompt et un hash combiné (identifiant de version).

    Le texte vient de load_prompt (lecture en mode texte : fins de ligne normalisées),
    donc le hash est le même sous Windows (CRLF) et ailleurs.
    """
    texts = texts if texts is not None else {name: load_prompt(name) for name in PROMPT_NAMES}
    hashes = {name: sha256_text(texts[name]) for name in sorted(texts)}
    hashes["combined"] = sha256_text("\n".join(f"{k}:{v}" for k, v in hashes.items()))
    return hashes


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_summary(
    results: Sequence[TicketResult], metrics: Metrics, **context: Any
) -> dict[str, Any]:
    """Résumé versionnable : contexte (modèle, prompt, date…), métriques, étiquettes."""
    return {
        **context,
        "metrics": metrics.to_dict(),
        "tickets": [
            {
                "number": r.number,
                "expected": {"type": r.expected.type, "priority": r.expected.priority},
                "predicted": {"type": r.predicted_type, "priority": r.predicted_priority},
                "runs": [{"type": run.type, "priority": run.priority} if run.ok
                         else {"error": True} for run in r.runs],
            }
            for r in results
        ],
    }


# --- comparaison de deux résumés ------------------------------------------------------------


@dataclass(frozen=True)
class SummaryScores:
    """Scores relus d'un résumé JSON (rappels recalculés depuis les matrices)."""

    type_accuracy: Score
    priority_exact: Score
    priority_within_one: Score
    type_recalls: Recalls
    priority_recalls: Recalls
    stable: Score
    type_stable: Score


def _score(d: dict[str, Any]) -> Score:
    return Score(d["correct"], d["total"])


def scores_from_summary(summary: dict[str, Any]) -> SummaryScores:
    m = summary["metrics"]
    return SummaryScores(
        type_accuracy=_score(m["type_accuracy"]),
        priority_exact=_score(m["priority_exact"]),
        priority_within_one=_score(m["priority_within_one"]),
        type_recalls=recalls(m["type_confusion"]),
        priority_recalls=recalls(m["priority_confusion"]),
        stable=_score(m["stability"]["type_and_priority"]),
        type_stable=_score(m["stability"]["type_only"]),
    )


def _summary_label(predicted: dict[str, Any]) -> str:
    if predicted["priority"] is None:
        return ERROR
    return f"{predicted['type']} P{predicted['priority']}"


def changed_tickets(
    old: dict[str, Any], new: dict[str, Any]
) -> list[tuple[int, str, str, str]]:
    """(numéro, annotation, prédiction avant, prédiction après) des tickets qui ont changé."""
    before = {t["number"]: t for t in old["tickets"]}
    changed = []
    for t in new["tickets"]:
        prev = before.get(t["number"])
        if prev is None:
            continue
        a, b = _summary_label(prev["predicted"]), _summary_label(t["predicted"])
        if a != b:
            e = t["expected"]
            changed.append((t["number"], f"{e['type']} P{e['priority']}", a, b))
    return sorted(changed)
