"""Conformité du faux ChromaDB au vrai, sur ce que le projet utilise (une collection)."""

from __future__ import annotations

import pytest
from conftest import issue_chunk

from agent_support.retrieval import get_collection, index_chunks, open_client

ISSUES = [
    issue_chunk(20, 0, "GPU memory leak after update"),
    issue_chunk(20, 1, "GPU memory grows after update on Linux"),
    issue_chunk(21, 0, "memory leak with GPU offload"),
    issue_chunk(22, 0, "models directory on another drive"),
    issue_chunk(23, 0, "connection refused from another machine"),
]
QUERIES = ["GPU memory leak", "move models directory", "connection refused"]


def assert_same_results(real, fake, query, where):
    """Mêmes distances ; mêmes ids là où la distance est unique.

    À distance égale, ChromaDB ne garantit ni l'ordre ni le choix à la coupure du top k :
    on exige alors seulement un id pris parmi les ex aequo.
    """
    every = real.query(query_texts=[query], n_results=real.count(), where=where,
                       include=["distances"])
    by_distance: dict[float, set[str]] = {}
    for chunk_id, d in zip(every["ids"][0], every["distances"][0], strict=True):
        by_distance.setdefault(round(d, 5), set()).add(chunk_id)

    kwargs = {"query_texts": [query], "n_results": 3, "where": where,
              "include": ["documents", "metadatas", "distances"]}
    r, f = real.query(**kwargs), fake.query(**kwargs)
    assert f["distances"][0] == pytest.approx(r["distances"][0], abs=1e-5), query
    for chunk_id, d in zip(f["ids"][0], f["distances"][0], strict=True):
        assert chunk_id in by_distance[round(d, 5)], (query, chunk_id)
    for chunk_id, rid, d in zip(f["ids"][0], r["ids"][0], r["distances"][0], strict=True):
        if len(by_distance[round(d, 5)]) == 1:
            assert chunk_id == rid, query
    texts = dict(zip(r["ids"][0], r["documents"][0], strict=True))
    metas = dict(zip(r["ids"][0], r["metadatas"][0], strict=True))
    for chunk_id, doc, meta in zip(f["ids"][0], f["documents"][0], f["metadatas"][0],
                                   strict=True):
        if chunk_id in texts:
            assert (doc, meta) == (texts[chunk_id], metas[chunk_id])


@pytest.mark.parametrize("where", [None, {"issue_number": {"$nin": [20]}}])
def test_fake_query_matches_real_chromadb(tmp_path, fake_client, embedding, where):
    real = get_collection(open_client(tmp_path / "chroma"), "issue", embedding)
    fake = get_collection(fake_client, "issue", embedding)
    index_chunks(real, ISSUES)
    index_chunks(fake, ISSUES)

    for query in QUERIES:
        assert_same_results(real, fake, query, where)


def test_fake_get_delete_count_match_real_chromadb(tmp_path, fake_client, embedding):
    real = get_collection(open_client(tmp_path / "chroma"), "issue", embedding)
    fake = get_collection(fake_client, "issue", embedding)
    for col in (real, fake):
        index_chunks(col, ISSUES)
        index_chunks(col, ISSUES[:3])  # réindexation : supprime les chunks obsolètes

    assert fake.count() == real.count() == 3
    assert sorted(fake.get(include=[])["ids"]) == sorted(real.get(include=[])["ids"])
    where = {"issue_number": {"$in": [21, 99]}}
    assert fake.get(where=where, include=[])["ids"] == real.get(where=where, include=[])["ids"]


@pytest.mark.parametrize(
    "where",
    [
        {"issue_number": {"$gt": 3}},
        {"issue_number": 3},
        {"a": {"$in": [1]}, "b": {"$in": [2]}},
    ],
)
def test_fake_refuses_unsupported_filters(fake_client, embedding, where):
    fake = get_collection(fake_client, "issue", embedding)
    index_chunks(fake, ISSUES)
    with pytest.raises(NotImplementedError):
        fake.query(query_texts=["GPU"], n_results=2, where=where)
