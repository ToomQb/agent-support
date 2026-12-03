"""Mesure la qualité de la recherche sur eval/retrieval_questions.jsonl.

Usage :
    python scripts/check_retrieval.py
    python scripts/check_retrieval.py --rewrite [--model qwen2.5:7b]

Pour chaque question : rang de la première doc attendue (top 5), dans les docs seules
puis dans les résultats fusionnés docs + issues (ce que verra l'agent).
Puis taux de réussite top 1 / top 3 / top 5, au total et par style de question.

--rewrite : compare, sur les docs seules, la recherche directe et la recherche après
réécriture de la question par l'agent de recherche (1 à 3 requêtes, entrelacées par rang).
Résultats en entiers. Une seule itération : le prompt de réécriture n'est pas réglé
sur ces 12 questions.

--retriever : configuration mesurée (registre de _retrievers.py ; défaut : minilm).
Résumé sans texte (identifiants des questions et rangs) dans
eval/results/retrieval_questions_<config>_<date>.json. hit@k compte les k premiers chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from _common import EVAL_DIR, PROJECT_ROOT
from _retrievers import RETRIEVERS
from dotenv import load_dotenv

from agent_support.agents import ResearchAgent, Ticket
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import OllamaClient, resolve_model
from agent_support.retrieval import Retriever
from agent_support.retrieval.metrics import first_relevant_rank, hit_counts, hit_rates

K = 5


def fmt_rank(rank: int | None) -> str:
    return str(rank) if rank is not None else "-"


def fmt_rates(ranks: list[int | None]) -> str:
    rates = hit_rates(ranks)
    return "  ".join(f"top{k} {v:>4.0%}" for k, v in rates.items())


def fmt_counts(ranks: list[int | None]) -> str:
    return "  ".join(f"top{k} {v}/{len(ranks)}" for k, v in hit_counts(ranks).items())


def write_summary(out_dir, config, rows: list[dict], rewrite_model: str | None) -> None:
    """Résumé sans texte : identifiants, style et rangs (docs seules, top K)."""
    now = datetime.now().astimezone()
    out = out_dir / f"retrieval_questions_{config.name}_{now:%Y%m%d-%H%M}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v for v in ("docs_direct", "merged", "docs_rewrite") if v in rows[0]]
    write_json_atomic(out, {
        "date": now.isoformat(timespec="seconds"), "file": "retrieval_questions.jsonl",
        "config": {"retriever": config.name, "embedding_model": config.embedding_model,
                   "k": K, "unit": "chunks", "rewrite_model": rewrite_model},
        "n": len(rows),
        "hits": {v: {f"hit@{k}": n for k, n in hit_counts([r[v] for r in rows]).items()}
                 for v in variants},
        "questions": rows,
    })
    shown = out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out
    print(f"\nRésumé (sans texte) : {shown}")


def compare_rewrite(questions: list[dict], retriever: Retriever, model: str) -> list[dict]:
    agent = ResearchAgent(OllamaClient(model=model), retriever, n_docs=K, n_issues=0)
    print(f"Docs seules, recherche directe contre réécriture ({model}), "
          f"rang dans le top {K}\n")
    print(f"{'id':<5}{'style':<9}{'direct':>7}{'réécrit':>9}  requêtes générées")
    rows = []
    summary: list[dict] = []
    for q in questions:
        direct = retriever.search(q["question"], k=K, source_type="doc")
        result = agent.research(Ticket(None, q["question"], ""))
        rewritten = [s.source for s in result.sources]
        rank_direct = first_relevant_rank(direct, q["expected_paths"])
        rank_rewritten = first_relevant_rank(rewritten, q["expected_paths"])
        rows.append((q["style"], rank_direct, rank_rewritten))
        summary.append({"id": q["id"], "style": q["style"], "docs_direct": rank_direct,
                        "docs_rewrite": rank_rewritten})
        print(f"{q['id']:<5}{q['style']:<9}{fmt_rank(rank_direct):>7}"
              f"{fmt_rank(rank_rewritten):>9}  {' | '.join(result.queries)}")

    print(f"\nRésultats en entiers ({len(rows)} questions) :")
    for style in (None, "précise", "floue"):
        subset = [r for r in rows if style is None or r[0] == style]
        label = f"{style or 'toutes'} ({len(subset)})"
        print(f"  {label:<14} directe   : {fmt_counts([r[1] for r in subset])}")
        print(f"  {'':<14} réécriture: {fmt_counts([r[2] for r in subset])}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mesure de la recherche.")
    parser.add_argument("--rewrite", action="store_true",
                        help="comparer recherche directe et recherche avec réécriture")
    parser.add_argument("--model", default=None, help="modèle (défaut : LLM_MODEL ou 7b)")
    parser.add_argument("--retriever", choices=sorted(RETRIEVERS), default="minilm")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    lines = (EVAL_DIR / "retrieval_questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    config = RETRIEVERS[args.retriever]
    retriever = config.factory()
    print(f"Retriever : {config.name} ({config.embedding_model}) ; hit@k sur les {K} premiers "
          f"chunks\n")
    if args.rewrite:
        load_dotenv(PROJECT_ROOT / ".env")
        model = resolve_model(args.model)
        write_summary(args.out_dir, config, compare_rewrite(questions, retriever, model), model)
        return 0

    rows = []
    summary = []
    print(f"{'id':<5}{'style':<9}{'docs':>5}{'fusion':>8}  meilleur résultat (fusion)")
    for q in questions:
        docs_only = retriever.search(q["question"], k=K, source_type="doc")
        merged = retriever.search(q["question"], k=K)
        rank_docs = first_relevant_rank(docs_only, q["expected_paths"])
        rank_merged = first_relevant_rank(merged, q["expected_paths"])
        rows.append((q["style"], rank_docs, rank_merged))
        summary.append({"id": q["id"], "style": q["style"], "docs_direct": rank_docs,
                        "merged": rank_merged})
        best = merged[0]
        print(f"{q['id']:<5}{q['style']:<9}{fmt_rank(rank_docs):>5}{fmt_rank(rank_merged):>8}  "
              f"{best.score:.3f} [{best.source_type}] {best.title[:60]}")

    print(f"\nRésultats ({len(rows)} questions, rang de la 1re doc attendue dans le top {K}) :")
    for style in (None, "précise", "floue"):
        subset = [r for r in rows if style is None or r[0] == style]
        label = f"{style or 'toutes'} ({len(subset)})"
        print(f"  {label:<14} docs seules : {fmt_rates([r[1] for r in subset])}")
        print(f"  {'':<14} fusion      : {fmt_rates([r[2] for r in subset])}")
        print(f"  {'':<14} docs seules (entiers) : {fmt_counts([r[1] for r in subset])}")
    write_summary(args.out_dir, config, summary, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
