"""Prépare eval/candidates.jsonl : les tickets d'évaluation à annoter, sans annotation.

Usage :
    python scripts/make_eval_candidates.py [--n-eval 100] [--seed 42] [--force]

Ordre aléatoire à graine fixe (pas chronologique) : annoter les premières lignes
donne un échantillon sans biais temporel. Pas de labels GitHub (annotation à l'aveugle).
Le fichier contient du texte d'issues : il est ignoré par Git.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent_support.ingestion.corpus import (
    build_eval_candidates,
    load_issues,
    split_index_eval,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ISSUES = PROJECT_ROOT / "data" / "raw" / "issues"
DEFAULT_OUT = PROJECT_ROOT / "eval" / "candidates.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prépare les tickets d'évaluation à annoter.")
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="écraser un fichier existant")
    args = parser.parse_args(argv)

    split = split_index_eval(load_issues(RAW_ISSUES), n_eval=args.n_eval)
    candidates = build_eval_candidates(split.eval, seed=args.seed)
    try:
        count = write_jsonl(args.out, candidates, overwrite=args.force)
    except FileExistsError:
        print(f"Erreur : {args.out} existe déjà (annotations en cours ?). "
              f"Utilise --force pour l'écraser.", file=sys.stderr)
        return 1

    print(f"{count} tickets écrits dans {args.out} (graine {args.seed}, "
          f"created_at >= {split.cutoff})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
