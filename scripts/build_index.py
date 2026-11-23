"""Indexe les chunks de data/processed/ dans ChromaDB (data/chroma/).

Usage :
    python scripts/build_index.py

Garde-fou : s'arrête avant toute écriture si une issue d'évaluation figure dans
split.json côté index ou dans les chunks. Réindexer est idempotent (pas de doublons).
Premier lancement : téléchargement du modèle d'embedding (83 Mo) dans data/models/.
"""

from __future__ import annotations

import json
import sys
import time

from _common import CHROMA_DIR, MODELS_DIR, PROCESSED, dir_size_mb, embedding_function

from agent_support.retrieval import (
    EvalLeakError,
    check_no_eval_leak,
    eval_ids_in_collection,
    get_collection,
    index_chunks,
    open_client,
    read_chunks,
)


def main() -> int:
    split = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))
    chunks = {
        "doc": read_chunks(PROCESSED / "chunks_docs.jsonl"),
        "issue": read_chunks(PROCESSED / "chunks_issues.jsonl"),
    }

    try:
        check_no_eval_leak(split, chunks["issue"])
    except EvalLeakError as exc:
        print(f"Arrêt, rien n'a été indexé : {exc}", file=sys.stderr)
        return 1
    print(f"Garde-fou OK : {len(split['eval_numbers'])} issues d'évaluation absentes des chunks.")

    ef = embedding_function()
    if not ef.is_downloaded():
        print(f"Premier lancement : téléchargement du modèle d'embedding (83 Mo) dans {MODELS_DIR}")
        start = time.perf_counter()
        ef(["warm-up"])  # déclenche le téléchargement et le chargement
        print(f"  modèle prêt en {time.perf_counter() - start:.1f} s")

    client = open_client(CHROMA_DIR)
    start_all = time.perf_counter()
    for source_type, items in chunks.items():
        start = time.perf_counter()
        collection = get_collection(client, source_type, ef)
        stats = index_chunks(collection, items)
        print(
            f"Collection {collection.name:<7}: {stats.total} chunks indexés "
            f"({stats.upserted} ajoutés ou remplacés, {stats.deleted} supprimés) "
            f"en {time.perf_counter() - start:.1f} s"
        )
        if source_type == "issue":
            leaked = eval_ids_in_collection(collection, split["eval_numbers"])
            if leaked:
                print(f"ERREUR : issues d'évaluation dans l'index : {leaked[:10]}", file=sys.stderr)
                return 1
            print("  contrôle après indexation : aucune issue d'évaluation dans la collection")

    print(f"\nIndexation totale : {time.perf_counter() - start_all:.1f} s")
    print(f"Taille data/models : {dir_size_mb(MODELS_DIR):.1f} Mo ; "
          f"data/chroma : {dir_size_mb(CHROMA_DIR):.1f} Mo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
