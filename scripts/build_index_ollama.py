"""Construit un index de docs séparé avec un modèle d'embedding servi par Ollama.

Usage :
    ollama pull nomic-embed-text
    python scripts/build_index_ollama.py [--model nomic-embed-text] [--out data/chroma_nomic]

- Mêmes chunks que l'index actuel (data/processed/chunks_docs.jsonl), sans redécoupage ;
  docs seulement (la mesure de la recherche porte sur les docs).
- Préfixes de tâche de nomic-embed-text v1.5 : « search_document: » pour les chunks,
  « search_query: » pour les requêtes (fonction d'embedding de la collection).
- Métrique cosinus (get_collection). Fiche index_info.json : modèle, préfixes, nombre
  de chunks, hash du fichier de chunks.
- L'index actuel (data/chroma) n'est jamais ouvert ; ce dossier est refusé en sortie.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import CHROMA_DIR, DATA, PROCESSED

from agent_support.retrieval import open_client, read_chunks
from agent_support.retrieval.ollama_embedding import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    OllamaEmbedding,
    index_docs,
    write_index_info,
)
from agent_support.triage_eval import file_sha256


def main(argv: list[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="Index de docs avec un embedding Ollama.")
    parser.add_argument("--model", default="nomic-embed-text")
    parser.add_argument("--out", type=Path, default=DATA / "chroma_nomic")
    parser.add_argument("--chunks", type=Path, default=PROCESSED / "chunks_docs.jsonl")
    parser.add_argument("--protected", type=Path, default=CHROMA_DIR, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.out.resolve() == args.protected.resolve():
        print(f"Erreur : {args.out} est l'index actuel ; choisis un autre dossier.",
              file=sys.stderr)
        return 1
    if not args.chunks.exists():
        print(f"Erreur : {args.chunks} absent (lance build_chunks.py).", file=sys.stderr)
        return 1
    chunks = read_chunks(args.chunks)
    documents = OllamaEmbedding(args.model, DOCUMENT_PREFIX, client=client)
    queries = OllamaEmbedding(args.model, QUERY_PREFIX, client=client)
    count = index_docs(open_client(args.out), chunks, documents, queries)
    write_index_info(args.out, {
        "embedding_model": args.model, "document_prefix": DOCUMENT_PREFIX,
        "query_prefix": QUERY_PREFIX, "metric": "cosine", "n_chunks": count,
        "chunks_file": args.chunks.name, "chunks_sha256": file_sha256(args.chunks)})
    print(f"{count} chunks de docs indexés dans {args.out} avec {args.model}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
