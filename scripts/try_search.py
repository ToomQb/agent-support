"""Interroge l'index pour juger la qualité de la recherche à la main.

Usage :
    python scripts/try_search.py "How do I change where models are stored?"
    python scripts/try_search.py "..." --k 10 --type issue
    python scripts/try_search.py "..." --compare   # top 5 de chaque collection côte à côte

Les questions doivent être en anglais : le modèle d'embedding (MiniLM) est anglais.
Score = similarité cosinus (1 - distance cosinus) : plus haut = plus proche.
"""

from __future__ import annotations

import argparse
import statistics
import sys

from _common import open_retriever

from agent_support.retrieval import Source

PREVIEW_CHARS = 200


def preview(source: Source) -> str:
    body = source.text.split("\n\n", 1)[-1]  # sans l'en-tête / le chemin de titres
    return " ".join(body.split())[:PREVIEW_CHARS]


def show_results(results: list[Source]) -> None:
    for rank, s in enumerate(results, 1):
        print(f"{rank:>2}. {s.score:.3f}  [{s.source_type}]  {s.title}")
        print(f"    {s.url}")
        print(f"    {preview(s)}\n")


def show_comparison(docs: list[Source], issues: list[Source]) -> None:
    print(f"{'rang':<5}{'docs':>7}  {'titre':<45}{'issues':>8}  titre")
    for rank in range(max(len(docs), len(issues))):
        d = docs[rank] if rank < len(docs) else None
        i = issues[rank] if rank < len(issues) else None
        print(
            f"{rank + 1:<5}"
            f"{(f'{d.score:.3f}' if d else '-'):>7}  {(d.title[:43] if d else ''):<45}"
            f"{(f'{i.score:.3f}' if i else '-'):>8}  {i.title[:45] if i else ''}"
        )
    if docs and issues:
        mean_d = statistics.mean(s.score for s in docs)
        mean_i = statistics.mean(s.score for s in issues)
        print(f"\nmoyenne : docs {mean_d:.3f} | issues {mean_i:.3f} | écart {mean_d - mean_i:+.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recherche dans l'index docs + issues.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--type", choices=["doc", "issue"], default=None)
    parser.add_argument("--compare", action="store_true",
                        help="top 5 de chaque collection côte à côte")
    args = parser.parse_args(argv)

    retriever = open_retriever()
    if args.compare:
        show_comparison(
            retriever.search(args.question, k=5, source_type="doc"),
            retriever.search(args.question, k=5, source_type="issue"),
        )
    else:
        show_results(retriever.search(args.question, k=args.k, source_type=args.type))
    return 0


if __name__ == "__main__":
    sys.exit(main())
