"""Chemins du projet et ouverture de l'index, partagés par les scripts.

Les chemins restent ici, dans les scripts : la librairie (src/) n'en fige aucun.
"""

from __future__ import annotations

from pathlib import Path

from agent_support.retrieval import ProjectMiniLM, Retriever, open_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data"
PROCESSED = DATA / "processed"
CHROMA_DIR = DATA / "chroma"
MODELS_DIR = DATA / "models"
EVAL_DIR = PROJECT_ROOT / "eval"


def embedding_function() -> ProjectMiniLM:
    return ProjectMiniLM(MODELS_DIR)


def open_retriever() -> Retriever:
    if not CHROMA_DIR.exists():
        raise SystemExit("Index absent : lance d'abord `python scripts/build_index.py`.")
    return Retriever(open_client(CHROMA_DIR), embedding_function())


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6
