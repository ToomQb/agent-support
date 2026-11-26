"""Recherche sémantique dans les collections docs et issues.

Score : les collections utilisent la distance cosinus, d = 1 - cos(q, c), dans [0, 2].
On renvoie score = 1 - d = similarité cosinus, dans [-1, 1] (en pratique [0, 1] avec
MiniLM) : plus c'est haut, plus le chunk est proche de la question. Ce n'est pas une
probabilité ; le seuil « source pertinente » sera calibré sur des exemples réels.
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal

from chromadb.api import ClientAPI
from chromadb.errors import InternalError

from agent_support.retrieval.index import COLLECTIONS, get_collection

SourceType = Literal["doc", "issue"]

logger = logging.getLogger(__name__)

# Défaut connu de ChromaDB 1.5.9 (voir la note de retrieval/index.py). On le journalise
# pour savoir s'il survient sur l'index réel (évaluation, étape 9), sans le masquer.
HNSW_READER_ERROR = "hnsw segment reader"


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
        self,
        query: str,
        k: int = 5,
        source_type: SourceType | None = None,
        exclude_issues: Collection[int] = (),
    ) -> list[Source]:
        """Les k chunks les plus proches, par score décroissant.

        Sans `source_type`, interroge les deux collections et fusionne par score :
        c'est possible parce que les scores viennent du même modèle et de la même métrique.
        `exclude_issues` : numéros d'issue à ne jamais renvoyer (le ticket traité). Filtre
        appliqué DANS ChromaDB, sur la collection issues seulement : on obtient quand même
        k résultats, au lieu de trous laissés par un filtrage après coup.
        """
        if not query.strip():
            raise ValueError("Requête vide")
        if k <= 0:
            raise ValueError(f"k doit être positif (reçu {k})")
        if source_type is not None and source_type not in COLLECTIONS:
            raise ValueError(f"Type de source inconnu : {source_type!r}")

        types = [source_type] if source_type else list(COLLECTIONS)
        excluded = sorted({int(n) for n in exclude_issues})
        results = [s for t in types for s in self._search_one(t, query, k, excluded)]
        return sorted(results, key=lambda s: s.score, reverse=True)[:k]

    def _search_one(
        self, source_type: str, query: str, k: int, excluded: list[int]
    ) -> list[Source]:
        collection = self._collections[source_type]
        n = min(k, collection.count())
        if n == 0:
            return []
        where = (
            {"issue_number": {"$nin": excluded}} if source_type == "issue" and excluded else None
        )
        try:
            res = collection.query(
                query_texts=[query],
                n_results=n,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except InternalError as exc:
            if HNSW_READER_ERROR in str(exc):
                # Pas de texte de requête dans le log : il peut citer le ticket.
                logger.warning(
                    "ChromaDB : erreur « %s » sur la collection %s (k=%d, %d issue(s) exclue(s)) ;"
                    " défaut connu, voir retrieval/index.py. Exception relancée.",
                    HNSW_READER_ERROR, source_type, n, len(excluded),
                )
            raise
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
