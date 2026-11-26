"""Fixtures partagées : embedding factice, faux ChromaDB (logique), vrai ChromaDB.

Le vrai ChromaDB n'est utilisé qu'avec une collection interrogée par client.
"""

from __future__ import annotations

import re
import zlib
from typing import Any

import numpy as np
import pytest
from chromadb.api import ClientAPI
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fake_chroma import FakeChromaClient

from agent_support.ingestion.chunking import Chunk
from agent_support.retrieval import open_client

DIMENSIONS = 64


class HashEmbedding(EmbeddingFunction[Documents]):
    """Sac de mots haché (CRC32, stable d'une exécution à l'autre), normalisé.

    Deux textes partageant des mots ont un cosinus élevé : suffisant pour tester le
    classement sans télécharger de modèle.
    """

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = np.zeros(DIMENSIONS, dtype=np.float32)
            for token in re.findall(r"\w+", text.lower()):
                vec[zlib.crc32(token.encode()) % DIMENSIONS] += 1.0
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm else vec + 1e-6)
        return vectors

    @staticmethod
    def name() -> str:
        return "hash_test"

    def get_config(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> HashEmbedding:
        return HashEmbedding()


@pytest.fixture
def embedding() -> HashEmbedding:
    return HashEmbedding()


@pytest.fixture
def client(tmp_path) -> ClientAPI:
    """Vrai client ChromaDB (celui de la production), dans un dossier propre au test.

    À n'utiliser qu'avec UNE collection interrogée par client : au-delà, ChromaDB 1.5.9
    échoue au hasard (voir retrieval/index.py). Pour la logique, utiliser fake_client.
    """
    return open_client(tmp_path / "chroma")


@pytest.fixture
def fake_client() -> FakeChromaClient:
    """Faux ChromaDB exact et déterministe, pour les tests de logique (voir fake_chroma.py)."""
    return FakeChromaClient()


def doc_chunk(i: int, text: str, path: str = "docs/faq.mdx") -> Chunk:
    return Chunk(
        id=f"doc:{path}#{i}",
        text=text,
        metadata={
            "source_type": "doc",
            "path": path,
            "heading_path": f"FAQ > Section {i}",
            "url": f"https://github.com/ollama/ollama/blob/sha/{path}?plain=1#L{i}",
            "chunk_index": i,
        },
    )


def issue_chunk(number: int, i: int, text: str) -> Chunk:
    return Chunk(
        id=f"issue:{number}#{i}",
        text=text,
        metadata={
            "source_type": "issue",
            "issue_number": number,
            "title": f"Issue {number}",
            "url": f"https://github.com/ollama/ollama/issues/{number}",
            "chunk_index": i,
        },
    )
