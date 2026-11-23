"""Tests du retriever sur un mini-corpus (embedding factice, dossier temporaire)."""

from __future__ import annotations

import pytest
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
def retriever(client, embedding):
    index_chunks(get_collection(client, "doc", embedding), DOCS)
    index_chunks(get_collection(client, "issue", embedding), ISSUES)
    return Retriever(client, embedding)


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


def test_score_is_one_minus_cosine_distance(retriever, client, embedding):
    query = "network OLLAMA_HOST"
    raw = get_collection(client, "doc", embedding).query(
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
