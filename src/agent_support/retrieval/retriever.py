"""Recherche sémantique dans les collections docs et issues.

Score : les collections utilisent la distance cosinus, d = 1 - cos(q, c), dans [0, 2].
On renvoie score = 1 - d = similarité cosinus, dans [-1, 1] (en pratique [0, 1] avec
MiniLM) : plus c'est haut, plus le chunk est proche de la question. Ce n'est pas une
probabilité ; le seuil « source pertinente » sera calibré sur des exemples réels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from chromadb.api import ClientAPI

from agent_support.retrieval.index import COLLECTIONS, get_collection

SourceType = Literal["doc", "issue"]


@dataclass(frozen=True)
class Source:
    id: str
    url: str
    text: str
    score: float  # similarité cosinus = 1 - distance cosinus
    source_type: str  # "doc" | "issue"
    title: str  # chemin de titres (doc) ou « #numéro titre » (issue)


def _title(source_type: str, metadata: dict[str, Any]) -> str:
    if source_type == "doc":
        return str(metadata.get("heading_path", ""))
    return f"#{metadata.get('issue_number')} {metadata.get('title', '')}"


class Retriever:
    def __init__(self, client: ClientAPI, embedding_function: Any) -> None:
        self._collections = {
            source_type: get_collection(client, source_type, embedding_function)
            for source_type in COLLECTIONS
        }

    def count(self) -> dict[str, int]:
        return {t: c.count() for t, c in self._collections.items()}

    def search(
        self, query: str, k: int = 5, source_type: SourceType | None = None
    ) -> list[Source]:
        """Les k chunks les plus proches, par score décroissant.

        Sans `source_type`, interroge les deux collections et fusionne par score :
        c'est possible parce que les scores viennent du même modèle et de la même métrique.
        """
        if not query.strip():
            raise ValueError("Requête vide")
        if k <= 0:
            raise ValueError(f"k doit être positif (reçu {k})")
        if source_type is not None and source_type not in COLLECTIONS:
            raise ValueError(f"Type de source inconnu : {source_type!r}")

        types = [source_type] if source_type else list(COLLECTIONS)
        results = [s for t in types for s in self._search_one(t, query, k)]
        return sorted(results, key=lambda s: s.score, reverse=True)[:k]

    def _search_one(self, source_type: str, query: str, k: int) -> list[Source]:
        collection = self._collections[source_type]
        n = min(k, collection.count())
        if n == 0:
            return []
        res = collection.query(
            query_texts=[query], n_results=n, include=["documents", "metadatas", "distances"]
        )
        return [
            Source(
                id=chunk_id,
                url=str(meta.get("url", "")),
                text=text,
                score=1.0 - distance,
                source_type=source_type,
                title=_title(source_type, meta),
            )
            for chunk_id, text, meta, distance in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0],
                strict=True,
            )
        ]
