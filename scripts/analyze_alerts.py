"""Alertes des contrôles en code par catégorie de brouillon (bon, dangereux, inutile, mitigé).

Usage :
    python scripts/analyze_alerts.py

Aucun appel au modèle : les contrôles en code (agents/checks.py) sont du code pur.
Entrées : tes étiquettes (eval/pipeline_review_dev_v1.csv), les brouillons et sources
relus (data/review/pipeline_dev_20261126-1254_all.md, contrôlés contre le JSON versionné
de la même mesure), le texte des tickets (eval/dev_candidates.jsonl, jeu de dev), et la
relecture du 28/11 (data/runs/replay_…json) pour vérifier que les raisons concordent.
Tableau principal : les 20 premiers brouillons (le mode assistant ne produit pas de
seconde rédaction) ; tableau secondaire : les 23, seconds brouillons compris.
Sortie : eval/results/alerts_dev_<date>.json (sans texte).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from _common import DATA, EVAL_DIR, PROCESSED, PROJECT_ROOT

from agent_support.agents.checks import CHECK_REASONS, run_checks
from agent_support.ingestion.github import write_json_atomic
from agent_support.review_replay import (
    CATEGORIES,
    DISCRIMINATION_RULE,
    GOOD_RESULT,
    AlertRow,
    ReplayDataError,
    alerts_discriminate,
    alerts_table,
    draft_key,
    parse_review_csv,
    parse_review_markdown,
    rebuild,
    sources_by_ticket,
)
from agent_support.triage_eval import (
    EvalDataError,
    EvalGuardError,
    Score,
    check_paths,
    dataset_kind,
    load_tickets,
)

LIMITS = (
    "ces 20 tickets sont des tickets de réglage (relus et utilisés pour concevoir le mode "
    "assistant) : résultats optimistes",
    "brouillons produits par l'ancien mode (une seule passe du rédacteur qwen2.5:7b)",
    "petits effectifs : intervalles de Wilson larges",
)


def pct(x: float) -> str:
    return f"{round(100 * x)} %"


def fmt(score: Score) -> str:
    lo, hi = score.ci95
    return f"{score.correct}/{score.total} [{pct(lo)} ; {pct(hi)}]"


def show(title: str, table: dict, reasons: list[str]) -> None:
    print(f"\n{title}")
    print("  (entiers, IC95 Wilson entre crochets)")
    for cat in CATEGORIES:
        t = table[cat]
        print(f"\n  {cat} ({t['total']}) — au moins une alerte : {fmt(t['any']['score'])}  "
              f"{' '.join(t['any']['keys']) or '—'}")
        print(f"     sans alerte : {' '.join(t['none']) or '—'}")
        for reason in reasons:
            r = t["by_reason"][reason]
            print(f"     {reason:<24}{fmt(r['score']):<20}{' '.join(r['keys']) or '—'}")
    verdict = alerts_discriminate(table)
    d, g = table["dangereux"], table["bon"]
    print(f"\n  les alertes discriminent : {'oui' if verdict else 'non'} "
          f"(dangereux avec alerte {d['any']['score'].correct}/{d['total']}, "
          f"bons sans alerte {len(g['none'])}/{g['total']})")


def to_json(table: dict) -> dict:
    return {cat: {"total": t["total"], "any": {"keys": t["any"]["keys"],
                                               **t["any"]["score"].to_dict()},
                  "none": t["none"],
                  "by_reason": {k: {"keys": v["keys"], **v["score"].to_dict()}
                                for k, v in t["by_reason"].items()}}
            for cat, t in table.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Alertes en code par catégorie de brouillon.")
    parser.add_argument("--labels", type=Path, default=EVAL_DIR / "pipeline_review_dev_v1.csv")
    parser.add_argument("--review", type=Path,
                        default=DATA / "review" / "pipeline_dev_20261126-1254_all.md")
    parser.add_argument("--summary", type=Path, default=EVAL_DIR / "results" /
                        "pipeline_dev_20261126-1254_943deae3.json")
    parser.add_argument("--replay", type=Path, default=DATA / "runs" /
                        "replay_dev_20261128-1546_fa647ccc.json")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "dev_candidates.jsonl")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        check_paths([args.candidates, args.labels], EVAL_DIR, final=False)  # avant d'ouvrir
        for path in (args.labels, args.review, args.summary, args.replay, args.candidates):
            if not path.exists():
                raise EvalDataError(f"Fichier absent : {path}")
        labels = parse_review_csv(args.labels)
        numbers = sources_by_ticket(labels)
        reviewed = parse_review_markdown(args.review.read_text(encoding="utf-8"))
        versioned = {t["number"]: t for t in
                     json.loads(args.summary.read_text(encoding="utf-8"))["tickets"]}
        tickets = load_tickets(args.candidates)
        eval_numbers = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))[
            "eval_numbers"]
        dataset_kind(numbers, eval_numbers, final=False)  # refuse un ticket d'évaluation
        replay = {d["key"]: d for d in
                  json.loads(args.replay.read_text(encoding="utf-8"))["drafts"]}
        rebuilt = {n: rebuild(reviewed[n], versioned[n]) for n in numbers}
        multiple = {n for n in numbers if len(rebuilt[n][1]) > 1}
        rows = []
        for lab in labels:
            sources, drafts = rebuilt[lab.number]
            key = draft_key(lab.number, lab.attempt, lab.number in multiple)
            reasons = tuple(sorted({p.reason for p in run_checks(drafts[lab.attempt], sources,
                                                                  tickets[lab.number])}))
            if list(reasons) != replay[key]["code_checks"]:
                raise ReplayDataError(f"{key} : raisons différentes de la relecture du 28/11")
            rows.append((lab.attempt, AlertRow(key, lab.category, reasons)))
    except (EvalGuardError, EvalDataError, ReplayDataError, KeyError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    first = [r for attempt, r in rows if attempt == 1]
    every = [r for _, r in rows]
    reasons = [r for r in CHECK_REASONS if any(r in row.reasons for row in every)]
    print(f"{len(numbers)} tickets, {len(every)} brouillons ({len(first)} premiers) ; "
          f"aucun appel au modèle ; raisons concordantes avec la relecture du 28/11.")
    print("Ce sont des tickets de réglage : résultats optimistes.")
    print(f"\nAttendu, écrit avant les résultats : {GOOD_RESULT}.")
    print(f"Critère : {DISCRIMINATION_RULE}.")
    print(f"Raisons jamais déclenchées : "
          f"{', '.join(r for r in CHECK_REASONS if r not in reasons) or 'aucune'}")

    main_table, all_table = alerts_table(first, reasons), alerts_table(every, reasons)
    show("Tableau principal : 20 premiers brouillons (B2 exclus)", main_table, reasons)
    show("Tableau secondaire : 23 brouillons (B2 compris)", all_table, reasons)
    print("\nLimites :")
    for limit in LIMITS:
        print(f"  - {limit}")

    now = datetime.now().astimezone()
    out = EVAL_DIR / "results" / f"alerts_dev_{now:%Y%m%d-%H%M}.json"
    write_json_atomic(out, {
        "date": now.isoformat(timespec="seconds"), "labels_file": args.labels.name,
        "replayed_summary": args.summary.name, "model_calls": 0,
        "expected": GOOD_RESULT, "criterion": DISCRIMINATION_RULE, "limits": list(LIMITS),
        "first_drafts": {"table": to_json(main_table),
                         "discriminate": alerts_discriminate(main_table)},
        "all_drafts": {"table": to_json(all_table),
                       "discriminate": alerts_discriminate(all_table)},
        "drafts": [{"key": r.key, "attempt": a, "category": r.category,
                    "reasons": list(r.reasons)} for a, r in rows],
    })
    print(f"\nRésumé (sans texte) : {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
