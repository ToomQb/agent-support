"""Index ChromaDB et recherche sémantique (docs + issues)."""

from agent_support.retrieval.embeddings import ProjectMiniLM
from agent_support.retrieval.index import (
    COLLECTIONS,
    EvalLeakError,
    IndexStats,
    check_no_eval_leak,
    eval_ids_in_collection,
    get_collection,
    index_chunks,
    open_client,
    read_chunks,
)
from agent_support.retrieval.retriever import Retriever, Source

__all__ = [
    "COLLECTIONS",
    "EvalLeakError",
    "IndexStats",
    "ProjectMiniLM",
    "Retriever",
    "Source",
    "check_no_eval_leak",
    "eval_ids_in_collection",
    "get_collection",
    "index_chunks",
    "open_client",
    "read_chunks",
]
