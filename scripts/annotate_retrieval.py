"""Annoter les pages de documentation qui contiennent la réponse à chaque ticket.

Usage :
    python scripts/annotate_retrieval.py
    python scripts/annotate_retrieval.py --candidates eval/autre.jsonl --out eval/autre_ann.jsonl

Pour chaque ticket : numéro, titre, corps (2000 caractères, « v » pour tout voir) ;
« r » montre la raison de clôture et les commentaires. Saisie : numéros de la liste
des pages avec un niveau, ex. « 3c 17p » (c = toute la réponse, p = partielle), ou
« n » pour « aucune page de la doc ». « g mot » cherche en TEXTE BRUT dans data/raw/docs
(jamais le retriever : aucun résultat du système n'est montré). « s » passer,
« u » précédent, « quit » quitter. Sauvegarde atomique après chaque ticket ; relancer
reprend au premier ticket non annoté. Le fichier de sortie ne contient aucun texte
d'issue (numéro, pages, niveau, « aucune », note courte).
Les fichiers et tickets du jeu d'évaluation sont refusés sans --final.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import EVAL_DIR, PROCESSED, PROJECT_ROOT

from agent_support.retrieval_set import (
    RetrievalAnnotationError,
    RetrievalSession,
    doc_catalog,
    load_retrieval_annotations,
    run_annotation,
)
from agent_support.triage_eval import EvalGuardError, check_paths, dataset_kind


def main(argv: list[str] | None = None, ask=input, show=print) -> int:
    parser = argparse.ArgumentParser(description="Annoter les pages de doc par ticket.")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "retrieval_candidates.jsonl")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "retrieval_annotations.jsonl")
    parser.add_argument("--docs", type=Path, default=PROJECT_ROOT / "data" / "raw" / "docs")
    parser.add_argument("--split", type=Path, default=PROCESSED / "split.json")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR, help=argparse.SUPPRESS)
    parser.add_argument("--final", action="store_true",
                        help="autorise les fichiers et tickets du jeu d'évaluation")
    args = parser.parse_args(argv)
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # même réglage qu'annotate.py
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    try:
        check_paths([args.candidates, args.out], args.eval_dir, args.final)  # avant d'ouvrir
        if not args.candidates.exists():
            raise FileNotFoundError(f"Fichier absent : {args.candidates} (lance d'abord "
                                    f"`python scripts/make_retrieval_set.py`)")
        candidates = [json.loads(line) for line in
                      args.candidates.read_text(encoding="utf-8").splitlines() if line.strip()]
        eval_numbers = (json.loads(args.split.read_text(encoding="utf-8"))["eval_numbers"]
                        if args.split.exists() else [])
        dataset_kind({c["number"] for c in candidates}, eval_numbers, args.final)
        annotations = load_retrieval_annotations(args.out)
    except (EvalGuardError, FileNotFoundError, RetrievalAnnotationError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    catalog = doc_catalog(args.docs)
    if not catalog:
        print(f"Erreur : aucune page de doc dans {args.docs}.", file=sys.stderr)
        return 1
    session = RetrievalSession(candidates, annotations, args.out)
    run_annotation(session, catalog, ask, show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
