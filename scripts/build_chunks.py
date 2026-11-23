"""Découpe les docs et les issues d'index en chunks (data/processed/).

Usage :
    python scripts/build_chunks.py [--n-eval 100]

Écrit chunks_docs.jsonl, chunks_issues.jsonl et split.json, puis affiche des statistiques.
Les fichiers de sortie sont régénérables : ils sont écrasés à chaque exécution.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

from agent_support.ingestion.chunking import (
    LOG_HEAVY_THRESHOLD,
    MAX_CHUNK_CHARS,
    Chunk,
    chunk_doc,
    chunk_issue,
    issue_chunk_quality,
)
from agent_support.ingestion.corpus import (
    load_commit_sha,
    load_docs,
    load_issues,
    split_index_eval,
    write_jsonl,
)
from agent_support.ingestion.github import write_json_atomic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"


def size_report(chunks: list[Chunk]) -> str:
    sizes = sorted(len(c.text) for c in chunks)
    deciles = statistics.quantiles(sizes, n=10)
    buckets = [(0, 250), (250, 500), (500, 750), (750, MAX_CHUNK_CHARS + 1)]
    histogram = "  ".join(
        f"[{lo}-{min(hi, MAX_CHUNK_CHARS)}] {sum(lo <= s < hi for s in sizes)}"
        for lo, hi in buckets
    )
    return (
        f"min={sizes[0]} médiane={statistics.median(sizes):.0f} p90={deciles[-1]:.0f} "
        f"max={sizes[-1]}\n    {histogram}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Découpe docs et issues en chunks.")
    parser.add_argument("--n-eval", type=int, default=100)
    args = parser.parse_args(argv)

    commit_sha = load_commit_sha(RAW / "manifest.json")
    split = split_index_eval(load_issues(RAW / "issues"), n_eval=args.n_eval)

    doc_chunks = [
        c for doc in load_docs(RAW / "docs") for c in chunk_doc(doc.text, doc.path, commit_sha)
    ]
    per_issue = {issue["number"]: (issue, chunk_issue(issue)) for issue in split.index}
    issue_chunks = [c for _, chunks in per_issue.values() for c in chunks]

    # Garde-fou : aucune issue d'évaluation ne doit atteindre l'index.
    eval_numbers = {i["number"] for i in split.eval}
    leaked = {c.metadata["issue_number"] for c in issue_chunks} & eval_numbers
    if leaked:
        print(f"Erreur : issues d'évaluation dans les chunks : {sorted(leaked)}", file=sys.stderr)
        return 1

    write_jsonl(PROCESSED / "chunks_docs.jsonl", map(asdict, doc_chunks), overwrite=True)
    write_jsonl(PROCESSED / "chunks_issues.jsonl", map(asdict, issue_chunks), overwrite=True)
    write_json_atomic(PROCESSED / "split.json", split.summary())

    all_chunks = doc_chunks + issue_chunks
    print(f"Séparation : {len(split.index)} issues indexées, {len(split.eval)} réservées "
          f"à l'évaluation (coupure : created_at >= {split.cutoff})")
    print(f"\nChunks : {len(all_chunks)} au total "
          f"({len(doc_chunks)} docs, {len(issue_chunks)} issues)")
    print(f"  Tailles (caractères), tous : {size_report(all_chunks)}")
    print(f"  Docs   : {size_report(doc_chunks)}")
    print(f"  Issues : {size_report(issue_chunks)}")

    capped = sum(1 for _, chunks in per_issue.values() if chunks[0].metadata["dropped_chunks"])
    truncated = sum(chunks[0].metadata["truncated_code_blocks"] for _, chunks in per_issue.values())
    print(f"\n  Issues plafonnées : {capped} ; blocs de code/logs tronqués : {truncated}")

    quality = issue_chunk_quality(issue_chunks)
    print(f"  Chunks d'issues dominés par les logs (> {LOG_HEAVY_THRESHOLD:.0%} des lignes) : "
          f"{quality['log_heavy']:.1%}")
    print(f"  Chunks d'issues contenant un commentaire de mainteneur : "
          f"{quality['with_maintainer']:.1%}")

    print("\nTop 5 des issues par nombre de chunks :")
    top = sorted(
        per_issue.values(),
        key=lambda ic: (len(ic[1]), ic[1][0].metadata["dropped_chunks"]),
        reverse=True,
    )[:5]
    for issue, chunks in top:
        meta = chunks[0].metadata
        raw_chars = len(issue["body"] or "") + sum(len(c["body"]) for c in issue["comments"])
        print(
            f"  #{issue['number']:>6} : {len(chunks)} chunks "
            f"(+{meta['dropped_chunks']} retirés), {raw_chars} car. bruts, "
            f"{meta['truncated_code_blocks']} blocs tronqués - {issue['title'][:60]}"
        )

    print(f"\nÉcrit dans {PROCESSED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
