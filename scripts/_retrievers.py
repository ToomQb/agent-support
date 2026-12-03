"""Configurations du retriever mesurées par check_retrieval_set.py et check_retrieval.py.

- minilm : index actuel (data/chroma), all-MiniLM-L6-v2 ; la valeur par défaut partout.
- nomic  : index séparé (data/chroma_nomic), nomic-embed-text via Ollama, préfixes de
           tâche ; la fiche d'index est vérifiée à l'ouverture.
- hybrid : docs par fusion des rangs (RRF) de MiniLM et de BM25 sur les mêmes chunks.
Aucune de ces variantes n'est branchée dans le pipeline ni dans la démo.
"""

from __future__ import annotations

from _common import CHROMA_DIR, DATA, PROCESSED, open_retriever

from agent_support.retrieval import Retriever, open_client, read_chunks
from agent_support.retrieval.bm25 import HybridRetriever
from agent_support.retrieval.ollama_embedding import (
    QUERY_PREFIX,
    OllamaEmbedding,
    check_index_info,
)
from agent_support.retrieval_set import RetrieverConfig

NOMIC_MODEL = "nomic-embed-text"
NOMIC_DIR = DATA / "chroma_nomic"
DOC_CHUNKS = PROCESSED / "chunks_docs.jsonl"


def open_nomic() -> Retriever:
    if not NOMIC_DIR.exists():
        raise SystemExit("Index nomic absent : lance `python scripts/build_index_ollama.py`.")
    check_index_info(NOMIC_DIR, NOMIC_MODEL)
    return Retriever(open_client(NOMIC_DIR), OllamaEmbedding(NOMIC_MODEL, QUERY_PREFIX))


def open_hybrid() -> HybridRetriever:
    return HybridRetriever(open_retriever(), read_chunks(DOC_CHUNKS))


RETRIEVERS = {
    "minilm": RetrieverConfig("minilm", "all-MiniLM-L6-v2", open_retriever),
    "nomic": RetrieverConfig("nomic", NOMIC_MODEL, open_nomic),
    "hybrid": RetrieverConfig("hybrid", "all-MiniLM-L6-v2 + BM25 (RRF)", open_hybrid),
}
assert CHROMA_DIR != NOMIC_DIR  # l'index actuel n'est jamais celui de nomic
