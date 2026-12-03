"""Applique la règle de décision à un changement de recherche, contre la référence.

Usage :
    python scripts/compare_retrieval.py --candidate nomic [--reference minilm]

Lit, pour chaque configuration, le dernier résumé de check_retrieval_set.py
(retrieval_set_<config>_*.json) et de check_retrieval.py
(retrieval_questions_<config>_*.json) dans eval/results/. La règle porte sur la
variante SANS réécriture et sur hit@5 (5 premiers chunks). Écrit
eval/results/retrieval_rule_<config>_<date>.json (sans texte).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from _common import EVAL_DIR, PROJECT_ROOT

from agent_support.ingestion.github import write_json_atomic
from agent_support.retrieval_set import RULE, RULE_CAVEAT, apply_rule

CEILING_NOTE = ("effet plafond : si la référence trouve déjà toutes les questions dans le top 5, "
                "les questions ne peuvent que perdre, et le gain de 3 éléments doit venir des "
                "tickets ; hit@1 et hit@3 des questions sont donnés à titre d'information, "
                "hors règle")


def latest(results: Path, prefix: str) -> Path:
    files = sorted(results.glob(f"{prefix}_*.json"))
    if not files:
        raise FileNotFoundError(f"aucun fichier {prefix}_*.json dans {results}")
    return files[-1]


def load(results: Path, config: str) -> dict:
    ticket_file = latest(results, f"retrieval_set_{config}")
    question_file = latest(results, f"retrieval_questions_{config}")
    t = json.loads(ticket_file.read_text(encoding="utf-8"))
    q = json.loads(question_file.read_text(encoding="utf-8"))
    return {
        "config": config, "files": [ticket_file.name, question_file.name],
        "tickets": t["hits"]["all_pages"]["direct"],
        "tickets_complete": t["hits"]["complete_only"]["direct"],
        "n_tickets": t["with_page"], "n_tickets_complete": t["with_complete_page"],
        "ticket_misses": [r["number"] for r in t["tickets"] if r["direct_any"] is None],
        "questions": q["hits"]["docs_direct"], "n_questions": q["n"],
        "question_misses": [r["id"] for r in q["questions"] if r["docs_direct"] is None],
    }


def show(m: dict) -> None:
    def line(hits: dict, n: int) -> str:
        return "  ".join(f"{k} {v}/{n}" for k, v in hits.items())

    pooled = m["tickets"]["hit@5"] + m["questions"]["hit@5"]
    print(f"\n{m['config']}  ({', '.join(m['files'])})")
    print(f"  tickets (au moins une page)  {line(m['tickets'], m['n_tickets'])}")
    print(f"  tickets (page complète)      {line(m['tickets_complete'], m['n_tickets_complete'])}")
    print(f"  questions                    {line(m['questions'], m['n_questions'])}")
    print(f"  regroupé hit@5               {pooled}/{m['n_tickets'] + m['n_questions']}")
    print(f"  tickets manqués (top 5)      "
          f"{' '.join(f'#{n}' for n in m['ticket_misses']) or 'aucun'}")
    print(f"  questions manquées (top 5)   {' '.join(m['question_misses']) or 'aucune'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Règle de décision d'un changement de recherche.")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", default="minilm")
    parser.add_argument("--results", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        ref, cand = load(args.results, args.reference), load(args.results, args.candidate)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print(f"Règle (fixée avant les résultats) : {RULE}.")
    print(f"Réserve : {RULE_CAVEAT}.")
    print(f"Limite : {CEILING_NOTE}.")
    print("Unité : hit@k compte les k premiers chunks (pas les pages distinctes), "
          "comme check_retrieval.py.")
    show(ref)
    show(cand)
    def hit5(m: dict) -> dict[str, int]:
        return {"tickets": m["tickets"]["hit@5"], "questions": m["questions"]["hit@5"]}

    verdict = apply_rule(hit5(ref), hit5(cand))
    print(f"\nÉcarts hit@5 ({args.candidate} − {args.reference}) : tickets "
          f"{verdict['deltas']['tickets']:+d}, questions {verdict['deltas']['questions']:+d}, "
          f"regroupé {verdict['pooled_delta']:+d}")
    print(f"Règle satisfaite : {'oui' if verdict['kept'] else 'non'}")

    now = datetime.now().astimezone()
    out = args.results / f"retrieval_rule_{args.candidate}_{now:%Y%m%d-%H%M}.json"
    write_json_atomic(out, {"date": now.isoformat(timespec="seconds"), "rule": RULE,
                            "caveat": RULE_CAVEAT, "ceiling_note": CEILING_NOTE,
                            "reference": ref, "candidate": cand, **verdict})
    shown = out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out
    print(f"Résumé (sans texte) : {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
