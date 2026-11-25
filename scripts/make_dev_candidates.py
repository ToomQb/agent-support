"""Prépare eval/dev_candidates.jsonl : le jeu de développement du triage, à annoter.

Usage :
    python scripts/make_dev_candidates.py [--n 24] [--seed 7] [--force]
Puis :
    python scripts/annotate.py --candidates eval/dev_candidates.jsonl \
        --out eval/dev_annotations.jsonl

24 issues tirées au hasard (graine fixe, sans équilibrage) parmi les 400 INDEXÉES :
jamais d'issue d'évaluation. Même format que candidates.jsonl (sans labels GitHub).
Le fichier contient du texte d'issues : il est ignoré par Git.
Ces issues sont dans l'index : exclure le ticket traité des résultats de recherche
pendant le développement (règle du CLAUDE.md, à partir de l'étape 6).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import EVAL_DIR, PROJECT_ROOT

from agent_support.ingestion.corpus import (
    build_eval_candidates,
    load_issues,
    sample_dev_issues,
    split_index_eval,
    write_jsonl,
)

TYPE_LABELS = {"bug", "feature request", "question"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prépare le jeu de développement du triage.")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "dev_candidates.jsonl")
    parser.add_argument("--force", action="store_true", help="écraser un fichier existant")
    args = parser.parse_args(argv)

    split = split_index_eval(load_issues(PROJECT_ROOT / "data" / "raw" / "issues"), args.n_eval)
    sample = sample_dev_issues(split, args.n, args.seed)
    candidates = build_eval_candidates(sample, args.seed)
    try:
        count = write_jsonl(args.out, candidates, overwrite=args.force)
    except FileExistsError:
        print(f"Erreur : {args.out} existe déjà (annotation en cours ?). "
              f"Utilise --force pour l'écraser.", file=sys.stderr)
        return 1

    # Comptes agrégés seulement : pas de label par ticket, pour annoter sans biais.
    with_type_label = sum(1 for i in sample if TYPE_LABELS & set(i["labels"]))
    print(f"{count} tickets indexés écrits dans {args.out} (graine {args.seed}) : "
          f"{with_type_label} avec un label de type, {count - with_type_label} sans.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
