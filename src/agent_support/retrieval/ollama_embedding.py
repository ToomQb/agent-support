"""Embeddings servis par Ollama (ex. nomic-embed-text), pour un index séparé.

- Préfixes de tâche : la fiche de nomic-embed-text v1.5 exige un préfixe (« the text
  prompt must include a task instruction prefix ») : « search_document: » pour les
  chunks indexés, « search_query: » pour les requêtes.
- La collection reçoit la fonction « requête » : le Retriever existant l'utilise sans
  modification (query_texts). Les chunks, eux, sont indexés avec des embeddings
  calculés à part, avec le préfixe « document » (index_docs).
- Fiche d'index (index_info.json) : modèle, préfixes, nombre de chunks et hash du
  fichier de chunks, écrits à la construction et vérifiés à l'ouverture, pour qu'un
  index ne soit jamais interrogé avec un autre modèle que le sien.
- Métrique cosinus : fixée par get_collection (index.py), comme l'index MiniLM.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from agent_support.ingestion.chunking import Chunk
from agent_support.retrieval.index import get_collection

QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "
INFO_FILE = "index_info.json"


class OllamaEmbedding(EmbeddingFunction[Documents]):
    def __init__(self, model: str, prefix: str = "", host: str | None = None,
                 client: Any = None) -> None:
        self.model, self.prefix, self.host = model, prefix, host
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self.host)
        return self._client

    def __call__(self, input: Documents) -> Embeddings:
        response = self._get_client().embed(model=self.model,
                                            input=[self.prefix + text for text in input])
        return [list(map(float, v)) for v in response["embeddings"]]

    @staticmethod
    def name() -> str:
        return "ollama_prefixed"

    def get_config(self) -> dict[str, Any]:
        return {"model": self.model, "prefix": self.prefix, "host": self.host}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> OllamaEmbedding:
        return OllamaEmbedding(config["model"], config.get("prefix", ""), config.get("host"))


class IndexMismatchError(Exception):
    """Index ouvert avec un autre modèle que le sien, ou fiche d'index absente."""


def write_index_info(index_dir: Path, info: dict[str, Any]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / INFO_FILE).write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                       encoding="utf-8")


def check_index_info(index_dir: Path, model: str) -> dict[str, Any]:
    path = index_dir / INFO_FILE
    if not path.exists():
        raise IndexMismatchError(f"Fiche d'index absente : {path} (index construit autrement ?)")
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("embedding_model") != model:
        raise IndexMismatchError(f"Index construit avec {info.get('embedding_model')!r}, "
                                 f"interrogé avec {model!r}")
    return info


def index_docs(client: Any, chunks: Sequence[Chunk], embedder: OllamaEmbedding,
               query_embedder: OllamaEmbedding, batch_size: int = 32) -> int:
    """Indexe les chunks de doc avec des embeddings « document » explicites."""
    collection = get_collection(client, "doc", query_embedder)
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        collection.upsert(ids=[c.id for c in batch], documents=[c.text for c in batch],
                          metadatas=[c.metadata for c in batch],
                          embeddings=embedder([c.text for c in batch]))
    get_collection(client, "issue", query_embedder)  # vide : la mesure porte sur les docs
    return collection.count()
