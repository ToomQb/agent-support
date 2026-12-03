"""Mesure la recherche dans la documentation sur le jeu annoté par page.

Usage :
    python scripts/check_retrieval_set.py                 # avec et sans réécriture
    python scripts/check_retrieval_set.py --no-rewrite    # sans modèle
    python scripts/check_retrieval_set.py --retriever minilm

- Plafond : tickets annotés avec au moins une page complète, et avec au moins une page,
  sur le total annoté.
- hit@1, hit@3, hit@5 en entiers, sur les DOCS SEULES (jamais les issues), pour deux
  ensembles : tous les tickets avec au moins une page, et ceux avec une page complète.
  Sans réécriture, la requête est le titre (comme le pipeline) ; avec réécriture,
  l'agent de recherche génère 1 à 3 requêtes (modèle du pipeline).
- Le jeu d'évaluation est refusé sans --final.
- Résumé sans texte : eval/results/retrieval_set_<config>_<date>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from _common import EVAL_DIR, PROCESSED, PROJECT_ROOT
from _retrievers import RETRIEVERS
from dotenv import load_dotenv

from agent_support.agents import ResearchAgent
from agent_support.agents.prompts import load_prompt
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import LLMClient, OllamaClient, resolve_model
from agent_support.retrieval_set import (
    REPORT_CAVEATS,
    K,
    RetrievalAnnotationError,
    load_retrieval_annotations,
    measure,
)
from agent_support.triage_eval import (
    EvalDataError,
    EvalGuardError,
    Score,
    check_paths,
    dataset_kind,
    file_sha256,
    load_tickets,
    prompt_hashes,
)

# Configurations du retriever : registre partagé avec check_retrieval.py (_retrievers.py).


def pct(score: Score) -> str:
    lo, hi = score.ci95
    return (f"{score.correct}/{score.total} ({round(100 * score.rate)} %)  "
            f"IC95 [{round(100 * lo)} % ; {round(100 * hi)} %]")


def main(argv: list[str] | None = None, llm: LLMClient | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mesure de la recherche dans la doc.")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "retrieval_candidates.jsonl")
    parser.add_argument("--annotations", type=Path,
                        default=EVAL_DIR / "retrieval_annotations.jsonl")
    parser.add_argument("--retriever", choices=sorted(RETRIEVERS), default="minilm")
    parser.add_argument("--no-rewrite", action="store_true", help="sans réécriture (sans modèle)")
    parser.add_argument("--model", default=None, help="réécriture : LLM_MODEL, sinon qwen2.5:7b")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "results")
    parser.add_argument("--split", type=Path, default=PROCESSED / "split.json")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR, help=argparse.SUPPRESS)
    parser.add_argument("--final", action="store_true",
                        help="autorise le jeu d'évaluation : mesure finale uniquement")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        check_paths([args.candidates, args.annotations], args.eval_dir, args.final)
        for path in (args.candidates, args.annotations):
            if not path.exists():
                raise EvalDataError(f"Fichier absent : {path}")
        tickets = load_tickets(args.candidates)
        annotations = load_retrieval_annotations(args.annotations)
        eval_numbers = (json.loads(args.split.read_text(encoding="utf-8"))["eval_numbers"]
                        if args.split.exists() else [])
        dataset = dataset_kind({*tickets, *annotations}, eval_numbers, args.final)
    except (EvalGuardError, EvalDataError, RetrievalAnnotationError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    load_dotenv(PROJECT_ROOT / ".env")
    config = RETRIEVERS[args.retriever]
    retriever = config.factory()
    rewrite = not args.no_rewrite
    model = resolve_model(args.model) if rewrite else None
    # Le client n'est appelé que pour la réécriture ; sans elle, aucun modèle n'est sollicité.
    client = llm or OllamaClient(model=model or resolve_model(None))
    direct = ResearchAgent(client, retriever, n_docs=K, n_issues=0, rewrite=False)
    rewriter = (ResearchAgent(client, retriever, n_docs=K, n_issues=0, rewrite=True)
                if rewrite else None)

    print(f"Jeu {dataset} : {len(tickets)} tickets, retriever {config.name} "
          f"({config.embedding_model}), docs seules, top {K}, réécriture "
          f"{'oui (' + model + ')' if rewrite else 'non'}\n")
    print("À lire avant les résultats :")
    for caveat in REPORT_CAVEATS:
        print(f"  - {caveat}")

    m = measure(tickets, annotations, direct, rewriter)
    ceiling = m.ceiling()
    print(f"\nAnnotés : {m.annotated} (non annotés : {m.not_annotated}) ; "
          f"« aucune page de la doc » : {m.none}")
    print("Plafond (ce que la doc peut résoudre, sur les tickets annotés) :")
    print(f"  au moins une page complète : {pct(ceiling['complete_page'])}")
    print(f"  au moins une page          : {pct(ceiling['any_page'])}")
    print(f"  sans page                  : {pct(ceiling['no_page'])}")
    print("Score du premier résultat dans les docs (recherche directe, sans modèle) :")
    for group, stats in m.top_score_stats().items():
        label = "tickets avec page" if group == "with_page" else "tickets sans page"
        print(f"  {label:<18} " + (f"n={stats['n']}  médiane {stats['median']:.3f}  "
                                   f"min {stats['min']:.3f}  max {stats['max']:.3f}"
                                   if stats else "—"))

    labels = {"all_pages": f"tickets avec au moins une page ({m.with_page})",
              "complete_only": f"tickets avec une page complète ({m.with_complete})"}
    for name, variants in m.hits().items():
        print(f"\nRang de la première page attendue — {labels[name]}")
        total = m.with_page if name == "all_pages" else m.with_complete
        for variant, counts in variants.items():
            label = "sans réécriture" if variant == "direct" else "avec réécriture"
            print(f"  {label:<16} " + "  ".join(f"hit@{k} {n}/{total}" for k, n in counts.items()))
    print(f"\nTickets sans page attendue dans le top {K} (sans réécriture) : "
          f"{' '.join(f'#{n}' for n in m.misses('direct')) or 'aucun'}")
    if rewrite:
        print(f"Tickets sans page attendue dans le top {K} (avec réécriture) : "
              f"{' '.join(f'#{n}' for n in m.misses('rewrite')) or 'aucun'}")

    now = datetime.now().astimezone()
    out = args.out_dir / f"retrieval_set_{config.name}_{now:%Y%m%d-%H%M}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, {
        "date": now.isoformat(timespec="seconds"), "dataset": dataset,
        "config": {"retriever": config.name, "embedding_model": config.embedding_model,
                   "k": K, "sources": "docs seules", "rewrite": rewrite,
                   "rewrite_model": model,
                   "prompt_sha256": prompt_hashes({n: load_prompt(n) for n in
                                                   ("research_system", "research_user")})},
        "candidates_file": args.candidates.name, "annotations_file": args.annotations.name,
        "annotations_sha256": file_sha256(args.annotations),
        "caveats": list(REPORT_CAVEATS), **m.to_dict(),
    })
    shown = out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out
    print(f"\nRésumé (sans texte) : {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
