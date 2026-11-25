"""Outil d'annotation des tickets d'évaluation (voir eval/GUIDELINES.md).

Usage :
    python scripts/annotate.py
    python scripts/annotate.py --candidates eval/candidates.jsonl --out eval/annotations.jsonl

Phase 1 : titre + corps -> type (b/q/f) et priorité (0-3).
Phase 2 : commentaires + state_reason -> escalade (o/n) et note facultative.
Commandes : v = tout voir, s = passer, u = précédent, quit ou Ctrl+C = quitter.
Sauvegarde après chaque ticket ; relancer reprend au premier ticket non annoté.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import EVAL_DIR

from agent_support.annotation import (
    AnnotationFileError,
    AnnotationSession,
    load_annotations,
    run,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annoter les tickets d'évaluation.")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "candidates.jsonl")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "annotations.jsonl")
    args = parser.parse_args(argv)

    # Encodage sous Windows :
    # - console interactive : Python passe déjà par l'API Unicode de la console ;
    # - entrée ou sortie redirigée (pipe, fichier) : Python utiliserait cp1252 et
    #   corromprait les accents des notes (« régression » -> « rÃ©gression ») : on force UTF-8.
    # Un caractère non affichable est remplacé au lieu de faire planter l'outil.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    if not args.candidates.exists():
        print(f"Fichier absent : {args.candidates}\n"
              f"Lance d'abord `python scripts/make_eval_candidates.py`.", file=sys.stderr)
        return 1
    lines = args.candidates.read_text(encoding="utf-8").splitlines()
    candidates = [json.loads(line) for line in lines if line.strip()]

    try:
        annotations = load_annotations(args.out)
    except AnnotationFileError as exc:
        print(f"Erreur : {exc}\nRien n'a été modifié.", file=sys.stderr)
        return 1

    session = AnnotationSession(candidates, annotations, args.out)
    run(session, input, print)
    return 0


if __name__ == "__main__":
    sys.exit(main())
