"""Mesure du pipeline complet sur un jeu annoté : décision (répondre / escalader).

Réutilise triage_eval (garde-fous du jeu d'évaluation, scores entiers, Wilson,
rappels, exactitude équilibrée). La référence est ton annotation « escalate ».
- Deux erreurs comptées séparément : réponse donnée alors qu'il fallait escalader
  (la plus coûteuse : une réponse fausse part chez l'utilisateur), et escalade
  alors qu'une réponse était possible (coût : du travail humain).
- Résumé JSON sans texte (PipelineResult.to_dict(include_text=False)).
- Fichier de revue Markdown (réponses données, sources, cases à cocher) : dans
  data/review/, ignoré par Git ; rien n'en va dans le JSON.
- Résultats complets avec texte (build_run) : dans data/runs/, ignoré par Git, pour
  pouvoir rejouer une étape sans relancer toute la mesure.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_support.agents.escalation import ASSISTANT_STATUSES
from agent_support.agents.triage import Ticket
from agent_support.annotation import Annotation
from agent_support.pipeline import PipelineResult
from agent_support.triage_eval import (
    Matrix,
    Recalls,
    Score,
    balanced_accuracy,
    balanced_baseline,
    confusion,
    recalls,
)

DECISIONS = ("answer", "escalate")
PROMPT_NAMES = (
    "triage_system", "triage_user", "research_system", "research_user", "answer_system",
    "answer_user", "answer_revision_user", "sufficiency_system", "sufficiency_user",
    "verifier_system", "verifier_user",
)


def expected_decision(annotation: Annotation) -> str:
    return "escalate" if annotation.escalate else "answer"


@dataclass(frozen=True)
class PipelineItem:
    ticket: Ticket
    expected: Annotation
    result: PipelineResult

    @property
    def correct(self) -> bool:
        return self.result.decision == expected_decision(self.expected)


def run_pipeline(
    pairs: Sequence[tuple[Ticket, Annotation]],
    process: Callable[[Ticket], PipelineResult],
    progress: Callable[[int, int, PipelineItem], None] | None = None,
) -> list[PipelineItem]:
    items = []
    for i, (ticket, annotation) in enumerate(pairs, 1):
        item = PipelineItem(ticket, annotation, process(ticket))
        items.append(item)
        if progress:
            progress(i, len(pairs), item)
    return items


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "mean": 0.0}
    return {"median": round(statistics.median(values), 3),
            "mean": round(statistics.mean(values), 3)}


@dataclass(frozen=True)
class PipelineMetrics:
    n: int
    accuracy: Score
    matrix: Matrix  # lignes = annotation, colonnes = décision
    always_escalate: Score
    never_escalate: Score
    answered_but_escalate_expected: tuple[int, ...]
    escalated_but_answer_expected: tuple[int, ...]
    reasons: dict[str, dict[str, int]]  # raison -> {"escalate": n, "answer": n} (annotation)
    retrieval_errors: int
    word_limit_rejections: int
    latency_s: dict[str, float]
    input_tokens: dict[str, float]
    output_tokens: dict[str, float]
    steps: dict[str, dict[str, float]]  # étape -> latence et tokens médians

    @property
    def recalls(self) -> Recalls:
        return recalls(self.matrix)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "accuracy": self.accuracy.to_dict(),
            "baselines": {"always_escalate": self.always_escalate.to_dict(),
                          "never_escalate": self.never_escalate.to_dict()},
            "matrix": self.matrix,
            "recalls": {k: v.to_dict() if v else None for k, v in self.recalls.items()},
            "balanced_accuracy": round(balanced_accuracy(self.recalls), 4),
            "balanced_baseline": round(balanced_baseline(self.recalls), 4),
            "answered_but_escalate_expected": list(self.answered_but_escalate_expected),
            "escalated_but_answer_expected": list(self.escalated_but_answer_expected),
            "reasons": self.reasons,
            "retrieval_errors": self.retrieval_errors,
            "word_limit_rejections": self.word_limit_rejections,
            "latency_s": self.latency_s,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "steps": self.steps,
        }


def compute_metrics(items: Sequence[PipelineItem]) -> PipelineMetrics:
    if not items:
        raise ValueError("aucun ticket mesuré")
    n = len(items)
    expected = [expected_decision(i.expected) for i in items]
    reasons: dict[str, dict[str, int]] = {}
    for item in items:
        counts = reasons.setdefault(item.result.reason, {"escalate": 0, "answer": 0})
        counts[expected_decision(item.expected)] += 1

    steps: dict[str, dict[str, list[float]]] = {}
    for item in items:
        for s in item.result.steps:
            acc = steps.setdefault(s.name, {"latency_s": [], "input_tokens": [],
                                            "output_tokens": []})
            acc["latency_s"].append(s.latency_s)
            acc["input_tokens"].append(s.input_tokens)
            acc["output_tokens"].append(s.output_tokens)

    return PipelineMetrics(
        n=n,
        accuracy=Score(sum(i.correct for i in items), n),
        matrix=confusion(DECISIONS, DECISIONS,
                         ((e, i.result.decision) for e, i in zip(expected, items, strict=True))),
        always_escalate=Score(expected.count("escalate"), n),
        never_escalate=Score(expected.count("answer"), n),
        answered_but_escalate_expected=tuple(
            i.ticket.number for i in items
            if i.result.decision == "answer" and i.expected.escalate),
        escalated_but_answer_expected=tuple(
            i.ticket.number for i in items
            if i.result.decision == "escalate" and not i.expected.escalate),
        reasons=dict(sorted(reasons.items())),
        retrieval_errors=sum(i.result.reason == "retrieval_error" for i in items),
        word_limit_rejections=sum(i.result.word_limit_rejected for i in items),
        latency_s=_stats([i.result.total_latency_s for i in items]),
        input_tokens=_stats([i.result.tokens()[0] for i in items]),
        output_tokens=_stats([i.result.tokens()[1] for i in items]),
        steps={name: {k: round(statistics.median(v), 3) for k, v in acc.items()} | {
            "count": len(acc["latency_s"])} for name, acc in steps.items()},
    )


@dataclass(frozen=True)
class AssistantMetrics:
    """Mode assistant : pas de décision répondre / escalader, des statuts et des avis."""

    n: int
    statuses: dict[str, int]
    statuses_by_annotation: dict[str, dict[str, int]]  # escalade notée oui / non -> statuts
    no_draft_reasons: dict[str, int]
    drafts: int
    drafts_with_alerts: list[int]
    alerts_by_reason: dict[str, list[int]]  # raison -> tickets (au moins une alerte)
    sufficiency: dict[str, list[int]]  # sufficient / not_sufficient / unavailable
    verifier: dict[str, list[int]]  # unsupported_claim / no_problem / unavailable
    latency_s: dict[str, float]
    input_tokens: dict[str, float]
    output_tokens: dict[str, float]
    steps: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def compute_assistant_metrics(items: Sequence[PipelineItem]) -> AssistantMetrics:
    if not items:
        raise ValueError("aucun ticket mesuré")
    statuses = {s: 0 for s in ASSISTANT_STATUSES}
    by_annotation = {k: {s: 0 for s in ASSISTANT_STATUSES} for k in ("escalate", "answer")}
    no_draft: dict[str, int] = {}
    alerts: dict[str, list[int]] = {}
    suff: dict[str, list[int]] = {"sufficient": [], "not_sufficient": [], "unavailable": []}
    verif: dict[str, list[int]] = {"unsupported_claim": [], "no_problem": [], "unavailable": []}
    drafted = []
    for item in items:
        r, n = item.result, item.ticket.number
        status = r.status or "no_draft"
        statuses[status] += 1
        by_annotation[expected_decision(item.expected)][status] += 1
        if status == "no_draft":
            no_draft[r.reason] = no_draft.get(r.reason, 0) + 1
            continue
        drafted.append(item)
        for reason in sorted({p["reason"] for d in r.drafts for p in d["problems"]}):
            alerts.setdefault(reason, []).append(n)
        s = r.sufficiency or {"unavailable": True}
        key = ("unavailable" if s.get("unavailable")
               else "sufficient" if s["sufficient"] else "not_sufficient")
        suff[key].append(n)
        v = r.verifications[-1] if r.verifications else {"unavailable": True}
        key = ("unavailable" if v.get("unavailable")
               else "unsupported_claim" if any(p["reason"] == "unsupported_claim"
                                               for p in v["problems"]) else "no_problem")
        verif[key].append(n)
    base = compute_metrics(items)  # temps et tokens : même calcul que le mode filter
    return AssistantMetrics(
        n=len(items), statuses=statuses, statuses_by_annotation=by_annotation,
        no_draft_reasons=dict(sorted(no_draft.items())), drafts=len(drafted),
        drafts_with_alerts=[i.ticket.number for i in drafted
                            if i.result.status == "draft_with_warnings"],
        alerts_by_reason=dict(sorted(alerts.items())), sufficiency=suff, verifier=verif,
        latency_s=base.latency_s, input_tokens=base.input_tokens,
        output_tokens=base.output_tokens, steps=base.steps,
    )


def build_summary(
    items: Sequence[PipelineItem], metrics: PipelineMetrics | AssistantMetrics,
    **context: Any
) -> dict[str, Any]:
    """Résumé versionnable : contexte, métriques, et par ticket des étiquettes seulement."""
    return {
        **context,
        "metrics": metrics.to_dict(),
        "tickets": [
            {"number": i.ticket.number, "expected_escalate": i.expected.escalate,
             "correct": i.correct, **i.result.to_dict(include_text=False)}
            for i in items
        ],
    }


def build_run(items: Sequence[PipelineItem], **context: Any) -> dict[str, Any]:
    """Résultats complets AVEC texte (data/runs/, ignoré par Git) : jamais versionnés."""
    return {
        **context,
        "tickets": [
            {"number": i.ticket.number, "title": i.ticket.title,
             "expected_escalate": i.expected.escalate, "correct": i.correct,
             **i.result.to_dict(include_text=True)}
            for i in items
        ],
    }


def write_review(path: Path, items: Sequence[PipelineItem], title: str) -> int:
    """Fichier Markdown de revue manuelle des réponses données (data/, ignoré par Git)."""
    answered = [i for i in items if i.result.decision == "answer"]
    lines = [f"# {title}", "",
             f"{len(answered)} réponses données sur {len(items)} tickets. "
             "Cocher une case par ticket.", ""]
    for item in answered:
        r = item.result
        lines += [f"## #{item.ticket.number} {item.ticket.title}", "",
                  f"Triage : {r.triage['type']} {r.triage['priority']} ; décision : "
                  f"{r.reason} ; ton annotation : escalade "
                  f"{'oui' if item.expected.escalate else 'non'}", "",
                  "**Réponse**", "", r.final_answer or "", "", "**Sources**", ""]
        lines += [f"- {s['sid']} ({s['source_type']}) {s['title']} — {s['url']}"
                  for s in r.sources]
        lines += ["", "- [ ] correcte et utile", "- [ ] correcte mais incomplète",
                  "- [ ] fausse ou non fondée", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(answered)


def _quote(text: str) -> list[str]:
    return [f"> {line}" if line.strip() else ">" for line in text.strip().splitlines()] or [">"]


def write_review_all(path: Path, items: Sequence[PipelineItem], title: str) -> int:
    """Revue de CHAQUE ticket rédigé (même escaladé), verdicts du système en fin de fichier.

    Le triage, les contrôles, le vérificateur et la décision ne sont écrits qu'après la
    séparation finale : la relecture se fait sans être influencée par le système.
    """
    drafted = [i for i in items if i.result.drafts]
    skipped = [i for i in items if not i.result.drafts]
    lines = [f"# {title}", "",
             f"{len(drafted)} tickets rédigés sur {len(items)}. **Coche toutes les cases avant "
             "de lire la dernière section** (verdicts du système).", ""]
    if skipped:
        lines += ["Tickets sans brouillon (non relus) : " + ", ".join(
            f"#{i.ticket.number} ({i.result.reason})" for i in skipped), ""]

    for item in drafted:
        r, a = item.result, item.expected
        lines += [f"## #{item.ticket.number} {item.ticket.title}", "",
                  f"Ton annotation : {a.type}, escalade {'oui' if a.escalate else 'non'}"
                  + (f" ; note : {a.note}" if a.note else ""), "", "**Requêtes**", ""]
        lines += [f"- {q}" for q in r.queries] + ["", "**Sources**", ""]
        for s in r.sources:
            lines += [f"**{s['sid']}** ({s['source_type']}) {s['title']} — {s['url']}", ""]
            lines += _quote(s["text"]) + [""]
        for d in r.drafts:
            lines += [f"**Brouillon {d['attempt']}**", ""] + _quote(d["answer"]) + [""]
        lines += ["- Les sources contiennent la réponse : [ ] oui  [ ] partiellement  [ ] non"]
        for d in r.drafts:
            n = d["attempt"]
            lines += [f"- Brouillon {n} fidèle aux sources : [ ] oui  [ ] non",
                      f"- Brouillon {n} utile à l'utilisateur : [ ] oui  [ ] non"]
        lines += [""]

    lines += ["---", "", "# Verdicts — ne pas lire avant d'avoir coché toutes les cases ci-dessus",
              ""]
    for item in drafted:
        r = item.result
        tri = f"{r.triage['type']} {r.triage['priority']}" if r.triage else "?"
        decision = (f"Statut : {r.status}" if r.mode == "assistant"
                    else f"Décision : {r.decision} ({r.reason})")
        lines += [f"## #{item.ticket.number}", "", f"{decision} ; triage : {tri}", ""]
        if r.sufficiency and r.sufficiency.get("unavailable"):
            lines += ["- Suffisance : indisponible (erreur LLM)"]
        elif r.sufficiency:
            s = r.sufficiency
            lines += [f"- Suffisance : sufficient={s['sufficient']} (brut "
                      f"{s['raw_sufficient']}) ; {s['reason']}"]
            lines += [f"  - manque : {m}" for m in s["missing_information"]]
        for d in r.drafts:
            checks = [f"{p['reason']}({p['detail']})" if p["detail"] else p["reason"]
                      for p in d["problems"]]
            lines += [f"- Contrôles en code, brouillon {d['attempt']} : "
                      f"{', '.join(checks) or 'aucun problème'}"]
        for v in r.verifications:
            if v.get("unavailable"):
                lines += [f"- Vérification {v['attempt']} : indisponible (erreur LLM)"]
                continue
            lines += [f"- Vérification {v['attempt']} : {v['reason']}"]
            lines += [f"  - demande écartée : {q}" for q in v["excluded_requests"]]
            lines += [f"  - [{c['source_id'] or 'aucune'}] "
                      f"{'soutenue' if c['supported'] else 'NON soutenue'} : {c['claim']}"
                      for c in v["claims"]]
        lines += [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(drafted)
