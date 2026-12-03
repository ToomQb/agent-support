"""Faux client ChromaDB, exact et déterministe, pour les tests de LOGIQUE.

Pourquoi : ChromaDB 1.5.9 échoue au hasard (environ 1,5 %) quand un même client
accède à deux collections puis revient à la première (voir retrieval/index.py). Les
tests de logique (classement, quotas, exclusion, fusion docs / issues) ne doivent pas
dépendre de ce défaut. Le vrai ChromaDB reste testé avec une seule collection
interrogée par client (test_fake_chroma.py vérifie que ce faux s'y conforme).

Ne couvre que ce que le projet utilise :
- upsert(ids, documents, metadatas), get(include, where), delete(ids), count() ;
- query(query_texts, n_results, where, include), distance cosinus EXACTE (1 - cos),
  comme la configuration de l'index ; recherche exhaustive, sans l'approximation HNSW ;
- where : {"champ": {"$in" | "$nin": [...]}} ; tout autre filtre lève
  NotImplementedError, pour qu'un test ne réussisse jamais sur un filtre ignoré.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_OPERATORS = {"$in": True, "$nin": False}


def _matches(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    if len(where) != 1:
        raise NotImplementedError(f"filtre non pris en charge par le faux : {where}")
    (field, condition), = where.items()
    if not isinstance(condition, dict) or len(condition) != 1:
        raise NotImplementedError(f"filtre non pris en charge par le faux : {where}")
    (operator, values), = condition.items()
    if operator not in _OPERATORS:
        raise NotImplementedError(f"opérateur non pris en charge par le faux : {operator}")
    return (metadata.get(field) in values) == _OPERATORS[operator]


class FakeCollection:
    def __init__(self, name: str, embedding_function: Any) -> None:
        self.name = name
        self._embed = embedding_function
        # id -> (document, métadonnées, vecteur normalisé) ; l'ordre d'insertion est gardé
        self._items: dict[str, tuple[str, dict[str, Any], np.ndarray]] = {}

    def _vectors(self, texts: list[str], given: list | None = None) -> list[np.ndarray]:
        result = []
        for v in (given if given is not None else self._embed(texts)):
            v = np.asarray(v, dtype=np.float64)
            norm = np.linalg.norm(v)
            result.append(v / norm if norm else v)
        return result

    def upsert(self, ids: list[str], documents: list[str], metadatas: list[dict],
               embeddings: list | None = None) -> None:
        """Comme ChromaDB : des embeddings explicites remplacent la fonction d'embedding."""
        for chunk_id, doc, meta, vec in zip(
            ids, documents, metadatas, self._vectors(documents, embeddings), strict=True
        ):
            self._items[chunk_id] = (doc, dict(meta), vec)

    def get(self, include: list[str] | None = None, where: dict | None = None) -> dict:
        return {"ids": [i for i, (_, meta, _) in self._items.items() if _matches(meta, where)]}

    def delete(self, ids: list[str]) -> None:
        for chunk_id in ids:
            self._items.pop(chunk_id, None)

    def count(self) -> int:
        return len(self._items)

    def query(
        self,
        query_texts: list[str],
        n_results: int,
        where: dict | None = None,
        include: list[str] | None = None,
    ) -> dict:
        if n_results <= 0:
            raise ValueError("n_results doit être positif")
        result: dict[str, list] = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        for q in self._vectors(query_texts):
            candidates = [
                (1.0 - float(vec @ q), chunk_id, doc, meta)
                for chunk_id, (doc, meta, vec) in self._items.items()
                if _matches(meta, where)
            ]
            best = sorted(candidates, key=lambda c: c[0])[:n_results]  # tri stable
            result["distances"].append([c[0] for c in best])
            result["ids"].append([c[1] for c in best])
            result["documents"].append([c[2] for c in best])
            result["metadatas"].append([c[3] for c in best])
        return result


class FakeChromaClient:
    def __init__(self) -> None:
        self._collections: dict[str, FakeCollection] = {}

    def get_or_create_collection(
        self, name: str, embedding_function: Any = None, configuration: dict | None = None
    ) -> FakeCollection:
        if configuration and configuration.get("hnsw", {}).get("space", "cosine") != "cosine":
            raise NotImplementedError("le faux ne calcule que la distance cosinus")
        if name not in self._collections:
            self._collections[name] = FakeCollection(name, embedding_function)
        return self._collections[name]
