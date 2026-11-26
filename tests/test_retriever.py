"""Tests du retriever : logique sur un faux ChromaDB exact, et quelques tests sur le vrai.

Les tests sur le vrai ChromaDB n'interrogent qu'UNE collection par client : au-delà,
ChromaDB 1.5.9 échoue au hasard (voir retrieval/index.py et tests/fake_chroma.py).
"""

from __future__ import annotations

import logging

import pytest
from chromadb.errors import InternalError
from conftest import doc_chunk, issue_chunk

from agent_support.retrieval import Retriever, get_collection, index_chunks

DOCS = [
    doc_chunk(0, "Where are models stored? Set OLLAMA_MODELS to change the models directory."),
    doc_chunk(1, "Expose Ollama on your network by setting OLLAMA_HOST to 0.0.0.0."),
    doc_chunk(2, "Use CUDA_VISIBLE_DEVICES to select which NVIDIA GPU Ollama uses."),
]
ISSUES = [
    issue_chunk(10, 0, "Issue #10 : NVIDIA GPU not detected, select GPU with CUDA_VISIBLE_DEVICES"),
    issue_chunk(11, 0, "Issue #11 : models directory full, how to move the models directory"),
]


@pytest.fixture
def retriever(fake_client, embedding):
    index_chunks(get_collection(fake_client, "doc", embedding), DOCS)
    index_chunks(get_collection(fake_client, "issue", embedding), ISSUES)
    return Retriever(fake_client, embedding)


def test_best_match_comes_first(retriever):
    results = retriever.search("change the models directory", k=3, source_type="doc")

    assert results[0].id == "doc:docs/faq.mdx#0"
    assert results[0].source_type == "doc"
    assert results[0].title == "FAQ > Section 0"
    assert results[0].url.endswith("faq.mdx?plain=1#L0")


def test_k_and_descending_scores(retriever):
    results = retriever.search("NVIDIA GPU", k=4)

    assert len(results) == 4
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_source_type_filter(retriever):
    assert {r.source_type for r in retriever.search("GPU", k=5, source_type="issue")} == {"issue"}
    assert len(retriever.search("GPU", k=5, source_type="issue")) == 2  # k > taille


def test_merges_both_collections(retriever):
    results = retriever.search("select NVIDIA GPU CUDA_VISIBLE_DEVICES", k=2)

    assert {r.id for r in results} == {"doc:docs/faq.mdx#2", "issue:10#0"}
    assert {r.title for r in results} == {"FAQ > Section 2", "#10 Issue 10"}


def test_score_is_one_minus_cosine_distance_real_chromadb(client, embedding):
    # Vrai ChromaDB, une seule collection interrogée (docs).
    docs = get_collection(client, "doc", embedding)
    index_chunks(docs, DOCS)
    retriever = Retriever(client, embedding)
    query = "network OLLAMA_HOST"
    raw = docs.query(
        query_texts=[query], n_results=1, include=["distances"]
    )

    best = retriever.search(query, k=1, source_type="doc")[0]

    assert best.id == raw["ids"][0][0]
    assert best.score == pytest.approx(1 - raw["distances"][0][0])
    assert 0 < best.score <= 1


def test_empty_index_returns_nothing(client, embedding):
    assert Retriever(client, embedding).search("anything", k=3) == []


@pytest.mark.parametrize(
    ("query", "k", "source_type"),
    [("", 3, None), ("   ", 3, None), ("gpu", 0, None), ("gpu", 3, "wiki")],
)
def test_invalid_arguments(retriever, query, k, source_type):
    with pytest.raises(ValueError):
        retriever.search(query, k=k, source_type=source_type)


def test_count(retriever):
    assert retriever.count() == {"doc": 3, "issue": 2}


# --- exclusion du ticket traité (règle CLAUDE.md) -------------------------------------------


@pytest.fixture
def crowded(fake_client, embedding):
    """L'issue 20 a 3 chunks très proches de la requête : elle occuperait tout le top 3."""
    text = "GPU memory leak after update, GPU memory grows"
    issues = [issue_chunk(20, i, text) for i in range(3)]
    issues += [
        issue_chunk(21, 0, "GPU memory grows after update on Linux"),
        issue_chunk(22, 0, "memory leak with GPU offload"),
        issue_chunk(23, 0, "unrelated question about templates"),
    ]
    index_chunks(get_collection(fake_client, "doc", embedding), DOCS)
    index_chunks(get_collection(fake_client, "issue", embedding), issues)
    return Retriever(fake_client, embedding)


def issue_numbers(sources):
    return [int(s.id.removeprefix("issue:").split("#")[0]) for s in sources]


def test_excluded_issue_never_returned_and_top_k_stays_full(crowded):
    query = "GPU memory leak after update"
    assert set(issue_numbers(crowded.search(query, k=3, source_type="issue"))) == {20}

    results = crowded.search(query, k=3, source_type="issue", exclude_issues={20})

    assert len(results) == 3  # filtre dans ChromaDB : pas de trou dans le top k
    assert 20 not in issue_numbers(results)


def test_exclusion_applies_to_merged_search_and_not_to_docs(crowded):
    query = "GPU memory leak after update models directory"
    merged = crowded.search(query, k=6, exclude_issues=[20])
    assert 20 not in issue_numbers(s for s in merged if s.source_type == "issue")

    docs = crowded.search(query, k=3, source_type="doc")
    assert crowded.search(query, k=3, source_type="doc", exclude_issues=[20, 21]) == docs


def test_empty_exclusion_is_no_filter(crowded):
    query = "GPU memory leak"
    assert crowded.search(query, k=4, exclude_issues=()) == crowded.search(query, k=4)


def test_excluding_everything_returns_no_issue(crowded):
    results = crowded.search("GPU", k=3, source_type="issue", exclude_issues=[20, 21, 22, 23])
    assert results == []


def test_exclusion_filter_is_understood_by_real_chromadb(client, embedding):
    # Le faux ne peut pas garantir la syntaxe du filtre : on la vérifie sur le vrai
    # ChromaDB, avec une seule collection interrogée (issues).
    text = "GPU memory leak after update, GPU memory grows"
    issues = [issue_chunk(20, i, text) for i in range(3)]
    issues += [issue_chunk(21, 0, "GPU memory grows after update"), issue_chunk(22, 0, "GPU leak")]
    index_chunks(get_collection(client, "issue", embedding), issues)
    retriever = Retriever(client, embedding)

    results = retriever.search("GPU memory leak", k=3, source_type="issue", exclude_issues={20})

    assert len(results) == 2  # seules les issues 21 et 22 restent
    assert 20 not in issue_numbers(results)


# --- défaut connu de ChromaDB : journalisé puis relancé, jamais masqué ------------------------


class FailingCollection:
    """Collection dont la requête lève l'erreur donnée (le reste vient du faux)."""

    def __init__(self, inner, error):
        self._inner, self._error = inner, error

    def count(self):
        return self._inner.count()

    def query(self, **kwargs):
        raise self._error


def retriever_failing_on_docs(fake_client, embedding, error):
    index_chunks(get_collection(fake_client, "doc", embedding), DOCS)
    retriever = Retriever(fake_client, embedding)
    retriever._collections["doc"] = FailingCollection(retriever._collections["doc"], error)
    return retriever


def test_hnsw_reader_error_is_logged_and_reraised(fake_client, embedding, caplog):
    error = InternalError("Error executing plan: Internal error: Error creating hnsw segment"
                          " reader: Nothing found on disk")
    retriever = retriever_failing_on_docs(fake_client, embedding, error)

    with caplog.at_level(logging.WARNING, logger="agent_support.retrieval.retriever"):
        with pytest.raises(InternalError) as raised:
            retriever.search("SECRET-QUERY models", k=2, source_type="doc")

    assert raised.value is error  # la même exception, pas masquée ni remplacée
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "hnsw segment reader" in warnings[0].getMessage()
    assert "doc" in warnings[0].getMessage()
    assert "SECRET-QUERY" not in caplog.text  # pas de texte de requête dans le log


def test_other_internal_errors_are_reraised_without_warning(fake_client, embedding, caplog):
    error = InternalError("some other internal failure")
    retriever = retriever_failing_on_docs(fake_client, embedding, error)

    with caplog.at_level(logging.WARNING, logger="agent_support.retrieval.retriever"):
        with pytest.raises(InternalError) as raised:
            retriever.search("models", k=2, source_type="doc")

    assert raised.value is error
    assert caplog.records == []
