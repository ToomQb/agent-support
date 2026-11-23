"""Mesure la qualité de la recherche sur eval/retrieval_questions.jsonl.

Usage :
    python scripts/check_retrieval.py

Pour chaque question : rang de la première doc attendue (top 5), dans les docs seules
puis dans les résultats fusionnés docs + issues (ce que verra l'agent).
Puis taux de réussite top 1 / top 3 / top 5, au total et par style de question.
"""

from __future__ import annotations

import json
import sys

from _common import EVAL_DIR, open_retriever

from agent_support.retrieval.metrics import first_relevant_rank, hit_rates

K = 5


def fmt_rank(rank: int | None) -> str:
    return str(rank) if rank is not None else "-"


def fmt_rates(ranks: list[int | None]) -> str:
    rates = hit_rates(ranks)
    return "  ".join(f"top{k} {v:>4.0%}" for k, v in rates.items())


def main() -> int:
    lines = (EVAL_DIR / "retrieval_questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    retriever = open_retriever()

    rows = []
    print(f"{'id':<5}{'style':<9}{'docs':>5}{'fusion':>8}  meilleur résultat (fusion)")
    for q in questions:
        docs_only = retriever.search(q["question"], k=K, source_type="doc")
        merged = retriever.search(q["question"], k=K)
        rank_docs = first_relevant_rank(docs_only, q["expected_paths"])
        rank_merged = first_relevant_rank(merged, q["expected_paths"])
        rows.append((q["style"], rank_docs, rank_merged))
        best = merged[0]
        print(f"{q['id']:<5}{q['style']:<9}{fmt_rank(rank_docs):>5}{fmt_rank(rank_merged):>8}  "
              f"{best.score:.3f} [{best.source_type}] {best.title[:60]}")

    print(f"\nRésultats ({len(rows)} questions, rang de la 1re doc attendue dans le top {K}) :")
    for style in (None, "précise", "floue"):
        subset = [r for r in rows if style is None or r[0] == style]
        label = f"{style or 'toutes'} ({len(subset)})"
        print(f"  {label:<14} docs seules : {fmt_rates([r[1] for r in subset])}")
        print(f"  {'':<14} fusion      : {fmt_rates([r[2] for r in subset])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
