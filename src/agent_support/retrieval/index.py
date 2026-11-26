"""Index ChromaDB : client persistant, collections, indexation idempotente, garde-fou.

Choix principaux :
- Métrique cosinus fixée explicitement (ChromaDB utilise l2 par défaut) : la distance
  renvoyée vaut 1 - similarité cosinus, d'où un score lisible et comparable entre
  les deux collections (même modèle, même métrique).
- Réindexation idempotente : upsert par identifiant déterministe, puis suppression des
  identifiants qui ne correspondent plus à aucun chunk (une issue passée de 9 à 8
  chunks ne laisse pas traîner son ancien #8).
- Télémétrie désactivée explicitement, quelle que soit la version de ChromaDB.

Défaut connu de ChromaDB 1.5.9 (« Error creating hnsw segment reader: Nothing found
on disk »), mesuré sous Windows avec des collections de quelques chunks :
- établi : l'échec est aléatoire, de 0,7 % à 2,8 % des essais selon les séries
  (3/400 à 11/400) ; il se reproduit hors
  de pytest et dans un processus neuf avec un seul client (1 sur 150) ;
- établi : dans tous les cas observés, le même client a accédé à « docs », puis à
  « issues », puis de nouveau à « docs » ; c'est ce dernier accès qui échoue, que le
  premier accès soit une écriture ou une lecture ; aucun échec observé avec une
  seule collection (0 sur 300) ;
- établi : une fois en échec, le client le reste ; un nouveau client relit les données
  sans erreur ; un délai avant la requête ou le vidage du cache des clients ne change
  rien ; en mémoire (EphemeralClient), le même scénario renvoie zéro résultat sans
  erreur ;
- établi : sur l'index réel (816 docs, 1 814 issues), 656 requêtes alternées docs /
  issues dans 41 processus neufs n'ont donné aucun échec ;
- hypothèse NON vérifiée : la cause serait dans la gestion en mémoire des index HNSW
  du client quand il passe d'une collection à l'autre, et toucherait surtout les très
  petites collections. Le risque pour la production n'est ni prouvé ni exclu.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings

from agent_support.ingestion.chunking import Chunk

COLLECTIONS = {"doc": "docs", "issue": "issues"}
DISTANCE_SPACE = "cosine"


class EvalLeakError(Exception):
    """Une issue réservée à l'évaluation risque d'entrer dans l'index."""


@dataclass(frozen=True)
class IndexStats:
    upserted: int
    deleted: int
    total: int


def open_client(persist_dir: Path) -> ClientAPI:
    return chromadb.PersistentClient(
        path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
    )


def get_collection(client: ClientAPI, source_type: str, embedding_function: Any) -> Collection:
    if source_type not in COLLECTIONS:
        raise ValueError(f"Type de source inconnu : {source_type!r} ({list(COLLECTIONS)})")
    return client.get_or_create_collection(
        name=COLLECTIONS[source_type],
        embedding_function=embedding_function,
        configuration={"hnsw": {"space": DISTANCE_SPACE}},
    )


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def index_chunks(collection: Collection, chunks: list[Chunk], batch_size: int = 256) -> IndexStats:
    """Rend la collection identique à `chunks` : ajoute/remplace, puis supprime l'obsolète."""
    ids = [c.id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("Identifiants de chunks en double")

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[c.metadata for c in batch],
        )

    stale = sorted(set(collection.get(include=[])["ids"]) - set(ids))
    for start in range(0, len(stale), batch_size):
        collection.delete(ids=stale[start : start + batch_size])

    return IndexStats(upserted=len(chunks), deleted=len(stale), total=collection.count())


# --- garde-fou évaluation --------------------------------------------------------------


def check_no_eval_leak(split_summary: dict[str, Any], issue_chunks: Iterable[Chunk]) -> None:
    """Vérifie, avant toute écriture, qu'aucune issue d'évaluation n'atteint l'index."""
    index_numbers = set(split_summary["index_numbers"])
    eval_numbers = set(split_summary["eval_numbers"])

    overlap = index_numbers & eval_numbers
    if overlap:
        raise EvalLeakError(
            f"split.json : issues à la fois index et évaluation : {sorted(overlap)}"
        )

    chunk_numbers = {c.metadata["issue_number"] for c in issue_chunks}
    leaked = chunk_numbers & eval_numbers
    if leaked:
        raise EvalLeakError(f"Chunks d'issues d'évaluation : {sorted(leaked)}")

    unknown = chunk_numbers - index_numbers
    if unknown:
        raise EvalLeakError(
            f"Chunks d'issues absentes de split.json (chunks et split désynchronisés ?) : "
            f"{sorted(unknown)[:10]}"
        )


def eval_ids_in_collection(collection: Collection, eval_numbers: Iterable[int]) -> list[str]:
    """Contrôle après indexation, directement dans ChromaDB. Doit renvoyer []."""
    numbers = sorted(eval_numbers)
    if not numbers:
        return []
    found = collection.get(where={"issue_number": {"$in": numbers}}, include=[])
    return found["ids"]
