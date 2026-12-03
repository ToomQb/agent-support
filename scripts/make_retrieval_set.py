"""Prépare eval/retrieval_candidates.jsonl : le jeu de mesure de la recherche dans la doc.

Usage :
    python scripts/make_retrieval_set.py [--n 40] [--seed 11] [--force]
Puis :
    python scripts/annotate_retrieval.py

40 issues tirées au hasard (graine fixe) parmi les issues INDEXÉES, hors jeu de
développement (numéros de eval/dev_annotations.jsonl) : jamais d'issue d'évaluation.
Même format que dev_candidates.jsonl. Le fichier contient du texte d'issues : il est
ignoré par Git. Aucun texte n'est affiché, seulement des comptes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import EVAL_DIR, PROJECT_ROOT

from agent_support.annotation import AnnotationFileError, load_annotations
from agent_support.ingestion.corpus import (
    build_eval_candidates,
    load_issues,
    split_index_eval,
    write_jsonl,
)
from agent_support.retrieval_set import sample_retrieval_issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prépare le jeu de mesure de la recherche.")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--issues-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "issues")
    parser.add_argument("--dev-annotations", type=Path, default=EVAL_DIR / "dev_annotations.jsonl")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "retrieval_candidates.jsonl")
    parser.add_argument("--force", action="store_true", help="écraser un fichier existant")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        print(f"Erreur : {args.out} existe déjà (annotation en cours ?). "
              f"Utilise --force pour l'écraser.", file=sys.stderr)
        return 1
    try:
        dev_numbers = set(load_annotations(args.dev_annotations))
    except AnnotationFileError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    if not dev_numbers:
        print(f"Erreur : aucun numéro de développement lu dans {args.dev_annotations}.",
              file=sys.stderr)
        return 1

    split = split_index_eval(load_issues(args.issues_dir), args.n_eval)
    sample = sample_retrieval_issues(split, args.n, args.seed, exclude=dev_numbers)
    count = write_jsonl(args.out, build_eval_candidates(sample, args.seed), overwrite=args.force)
    print(f"{count} tickets indexés écrits dans {args.out.name} (graine {args.seed}) ; "
          f"{len(dev_numbers)} tickets de développement exclus ; "
          f"{len(split.index) - len(dev_numbers)} disponibles.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
