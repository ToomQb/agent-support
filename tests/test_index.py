"""Tests de l'indexation ChromaDB, sur un mini-corpus dans un dossier temporaire."""

from __future__ import annotations

import pytest
from conftest import doc_chunk, issue_chunk

from agent_support.retrieval import (
    EvalLeakError,
    ProjectMiniLM,
    check_no_eval_leak,
    eval_ids_in_collection,
    get_collection,
    index_chunks,
    open_client,
)

DOCS = [
    doc_chunk(0, "Where are models stored? Set OLLAMA_MODELS to change the models directory."),
    doc_chunk(1, "Expose Ollama on your network by setting OLLAMA_HOST to 0.0.0.0."),
    doc_chunk(2, "Use CUDA_VISIBLE_DEVICES to select which NVIDIA GPU Ollama uses."),
]


def test_index_counts_and_metadata(client, embedding):
    collection = get_collection(client, "doc", embedding)

    stats = index_chunks(collection, DOCS)

    assert (stats.upserted, stats.deleted, stats.total) == (3, 0, 3)
    stored = collection.get(ids=["doc:docs/faq.mdx#1"], include=["metadatas", "documents"])
    assert stored["metadatas"][0]["heading_path"] == "FAQ > Section 1"
    assert stored["documents"][0].startswith("Expose Ollama")


def test_reindexing_twice_creates_no_duplicates(client, embedding):
    collection = get_collection(client, "doc", embedding)
    index_chunks(collection, DOCS)

    stats = index_chunks(collection, DOCS)

    assert stats.total == 3
    assert stats.deleted == 0


def test_reindexing_removes_stale_chunks(client, embedding):
    collection = get_collection(client, "doc", embedding)
    index_chunks(collection, DOCS)

    stats = index_chunks(collection, DOCS[:2])

    assert (stats.deleted, stats.total) == (1, 2)
    assert collection.get(ids=["doc:docs/faq.mdx#2"])["ids"] == []


def test_reindexing_replaces_changed_text(client, embedding):
    collection = get_collection(client, "doc", embedding)
    index_chunks(collection, DOCS)

    index_chunks(collection, [doc_chunk(0, "Texte mis à jour"), *DOCS[1:]])

    assert collection.get(ids=["doc:docs/faq.mdx#0"])["documents"] == ["Texte mis à jour"]


def test_duplicate_ids_are_rejected(client, embedding):
    collection = get_collection(client, "doc", embedding)
    with pytest.raises(ValueError, match="double"):
        index_chunks(collection, [DOCS[0], DOCS[0]])


def test_collections_use_cosine_space(client, embedding):
    collection = get_collection(client, "issue", embedding)
    assert collection.name == "issues"
    assert collection.configuration["hnsw"]["space"] == "cosine"


def test_unknown_source_type(client, embedding):
    with pytest.raises(ValueError, match="inconnu"):
        get_collection(client, "wiki", embedding)


def test_telemetry_is_disabled(tmp_path):
    # Le client de production, pas la fixture (en mémoire).
    assert open_client(tmp_path / "db").get_settings().anonymized_telemetry is False


def test_index_persists_on_disk(tmp_path, embedding):
    index_chunks(get_collection(open_client(tmp_path / "db"), "doc", embedding), DOCS)

    reopened = get_collection(open_client(tmp_path / "db"), "doc", embedding)

    assert reopened.count() == 3


# --- garde-fou évaluation ----------------------------------------------------------------

SPLIT = {"index_numbers": [1, 2, 3], "eval_numbers": [8, 9]}


def test_clean_corpus_passes_guard():
    check_no_eval_leak(SPLIT, [issue_chunk(1, 0, "a"), issue_chunk(3, 0, "b")])


def test_guard_detects_overlapping_split():
    with pytest.raises(EvalLeakError, match="split.json"):
        check_no_eval_leak({"index_numbers": [1, 8], "eval_numbers": [8]}, [])


def test_guard_detects_eval_issue_in_chunks():
    with pytest.raises(EvalLeakError, match=r"\[9\]"):
        check_no_eval_leak(SPLIT, [issue_chunk(1, 0, "a"), issue_chunk(9, 0, "fuite")])


def test_guard_detects_chunks_unknown_to_split():
    with pytest.raises(EvalLeakError, match="désynchronisés"):
        check_no_eval_leak(SPLIT, [issue_chunk(42, 0, "a")])


def test_eval_ids_in_collection(client, embedding):
    collection = get_collection(client, "issue", embedding)
    index_chunks(collection, [issue_chunk(1, 0, "ok"), issue_chunk(9, 0, "fuite"),
                              issue_chunk(9, 1, "fuite")])

    assert sorted(eval_ids_in_collection(collection, [8, 9])) == ["issue:9#0", "issue:9#1"]
    assert eval_ids_in_collection(collection, [8]) == []
    assert eval_ids_in_collection(collection, []) == []


# --- modèle d'embedding -----------------------------------------------------------------


def test_project_minilm_is_stored_in_given_dir_without_download(tmp_path):
    model = ProjectMiniLM(tmp_path / "models")

    assert model.DOWNLOAD_PATH == tmp_path / "models" / "all-MiniLM-L6-v2"
    assert not model.is_downloaded()
    assert not (tmp_path / "models").exists()  # rien n'est téléchargé à la création
