"""Tests des variantes de recherche (BM25 + RRF, embedding Ollama) et de la règle (sans réseau)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
from conftest import HashEmbedding, doc_chunk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_index_ollama  # noqa: E402
import check_retrieval  # noqa: E402
import compare_retrieval  # noqa: E402

from agent_support.retrieval import Retriever, Source, open_client  # noqa: E402
from agent_support.retrieval.bm25 import BM25Index, HybridRetriever, rrf, tokenize  # noqa: E402
from agent_support.retrieval.ollama_embedding import (  # noqa: E402
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    IndexMismatchError,
    OllamaEmbedding,
    check_index_info,
    index_docs,
    write_index_info,
)

# --- BM25 et RRF --------------------------------------------------------------------------------


def test_tokens_keep_variable_names_whole():
    assert tokenize("Set OLLAMA_HOST=0.0.0.0, then num_ctx.") == [
        "set", "ollama_host", "0", "0", "0", "0", "then", "num_ctx"]


def test_bm25_on_hand_computed_case():
    docs = [("d1", "OLLAMA_HOST bind"), ("d2", "gpu cuda"), ("d3", "OLLAMA_HOST OLLAMA_HOST port")]
    index = BM25Index(docs)
    results = index.search("what is OLLAMA_HOST?", k=5)
    assert [doc_id for doc_id, _ in results] == ["d3", "d1"]  # d2 : aucun jeton commun

    # calcul à la main pour d1 : N = 3, df = 2, longueurs 2, 2, 3 (moyenne 7/3), tf = 1
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 2 / (7 / 3))
    assert dict(results)["d1"] == pytest.approx(idf * 1 * 2.5 / (1 + norm))
    assert index.search("nothing known", k=5) == []


def test_rrf_on_hand_computed_case():
    fused = rrf([["a", "b", "c"], ["c", "a"]], k_rrf=60)
    assert [doc_id for doc_id, _ in fused] == ["a", "c", "b"]
    assert dict(fused)["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert dict(fused)["b"] == pytest.approx(1 / 62)


@pytest.fixture
def chunks():
    return [doc_chunk(1, "configure the network address and port binding", "docs/faq.mdx"),
            doc_chunk(2, "set OLLAMA_ORIGINS for browser extensions", "docs/faq.mdx"),
            doc_chunk(3, "gpu drivers and cuda", "docs/gpu.mdx")]


class FixedVector:
    """Retriever vectoriel simulé : toujours le même chunk de doc ; enregistre les appels."""

    def __init__(self, source) -> None:
        self.source, self.calls = source, []

    def search(self, query, k=5, source_type=None, exclude_issues=()):
        self.calls.append((query, k, source_type, tuple(exclude_issues)))
        return [self.source] if source_type == "doc" else ["ISSUE-RESULT"]


def test_hybrid_brings_exact_variable_match_and_delegates_issues(chunks):
    first = Source(chunks[0].id, "https://u/1", chunks[0].text, 0.9, "doc", "FAQ > Section 1")
    vector = FixedVector(first)
    hybrid = HybridRetriever(vector, chunks, depth=20)

    results = hybrid.search("OLLAMA_ORIGINS", k=3, source_type="doc")
    ids = [s.id for s in results]
    assert sorted(ids) == ["doc:docs/faq.mdx#1", "doc:docs/faq.mdx#2"]  # #2 : BM25 seulement
    from_bm25 = next(s for s in results if s.id == "doc:docs/faq.mdx#2")
    assert from_bm25.url.startswith("https://") and from_bm25.title.startswith("FAQ >")
    assert all(s.source_type == "doc" for s in results)
    assert vector.calls[0] == ("OLLAMA_ORIGINS", 20, "doc", ())  # profondeur fusionnée

    assert hybrid.search("x", k=1, source_type="issue", exclude_issues={9}) == ["ISSUE-RESULT"]
    assert vector.calls[-1] == ("x", 1, "issue", (9,))  # délégué tel quel
    assert hybrid.search("x", k=2) == ["ISSUE-RESULT"]  # recherche fusionnée : déléguée


# --- embedding Ollama, index séparé -------------------------------------------------------------


class FakeOllama:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.hash = HashEmbedding()

    def embed(self, model: str, input: list[str]) -> dict:
        self.calls.append((model, list(input)))
        return {"embeddings": [list(v) for v in self.hash(input)]}


def test_ollama_embedding_adds_prefix_and_round_trips():
    client = FakeOllama()
    emb = OllamaEmbedding("nomic-embed-text", QUERY_PREFIX, client=client)
    vectors = emb(["where are models stored"])
    assert client.calls == [("nomic-embed-text", ["search_query: where are models stored"])]
    assert len(vectors) == 1 and len(vectors[0]) == 64
    rebuilt = OllamaEmbedding.build_from_config(emb.get_config())
    assert (rebuilt.model, rebuilt.prefix) == ("nomic-embed-text", QUERY_PREFIX)


def test_index_docs_uses_document_prefix_and_queries_with_query_prefix(fake_client, chunks):
    client = FakeOllama()
    docs_emb = OllamaEmbedding("m", DOCUMENT_PREFIX, client=client)
    query_emb = OllamaEmbedding("m", QUERY_PREFIX, client=client)
    assert index_docs(fake_client, chunks, docs_emb, query_emb, batch_size=2) == 3
    assert all(text.startswith("search_document: ") for _, batch in client.calls
               for text in batch)
    results = Retriever(fake_client, query_emb).search("gpu drivers", k=1, source_type="doc")
    assert results[0].id == "doc:docs/gpu.mdx#3"
    assert client.calls[-1][1] == ["search_query: gpu drivers"]


def test_index_info_detects_model_mismatch(tmp_path):
    with pytest.raises(IndexMismatchError):
        check_index_info(tmp_path, "nomic-embed-text")  # fiche absente
    write_index_info(tmp_path, {"embedding_model": "other-model"})
    with pytest.raises(IndexMismatchError):
        check_index_info(tmp_path, "nomic-embed-text")
    write_index_info(tmp_path, {"embedding_model": "nomic-embed-text"})
    assert check_index_info(tmp_path, "nomic-embed-text")["embedding_model"] == "nomic-embed-text"


def test_build_index_script(tmp_path, chunks):
    chunk_file = tmp_path / "chunks_docs.jsonl"
    chunk_file.write_text("\n".join(json.dumps({"id": c.id, "text": c.text,
                                                "metadata": c.metadata}) for c in chunks),
                          encoding="utf-8")
    protected = tmp_path / "chroma"
    assert build_index_ollama.main(["--out", str(protected), "--chunks", str(chunk_file),
                                    "--protected", str(protected)], client=FakeOllama()) == 1
    assert not protected.exists()  # l'index actuel n'est jamais ouvert

    out = tmp_path / "chroma_test"
    assert build_index_ollama.main(["--model", "nomic-embed-text", "--out", str(out),
                                    "--chunks", str(chunk_file), "--protected",
                                    str(protected)], client=FakeOllama()) == 0
    info = check_index_info(out, "nomic-embed-text")
    assert (info["n_chunks"], info["metric"], info["query_prefix"]) == (3, "cosine",
                                                                        "search_query: ")
    fresh = open_client(out)  # nouveau client, une seule collection lue
    assert fresh.get_collection("docs").count() == 3


# --- résumés des scripts de mesure --------------------------------------------------------------


class NoHits:
    def search(self, query, k=5, source_type=None, exclude_issues=()):
        return []


def test_check_retrieval_summary_has_ids_but_no_question_text(tmp_path, monkeypatch):
    from agent_support.retrieval_set import RetrieverConfig

    monkeypatch.setitem(check_retrieval.RETRIEVERS, "minilm",
                        RetrieverConfig("minilm", "test", lambda: NoHits()))
    # write_summary est testée directement (l'affichage complet lit un vrai index).
    rows = [{"id": "q01", "style": "précise", "docs_direct": 2, "merged": None},
            {"id": "q02", "style": "floue", "docs_direct": None, "merged": 4}]
    config = check_retrieval.RETRIEVERS["minilm"]
    check_retrieval.write_summary(tmp_path, config, rows, None)
    (out,) = tmp_path.glob("retrieval_questions_minilm_*.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["hits"]["docs_direct"] == {"hit@1": 0, "hit@3": 1, "hit@5": 1}
    assert data["config"]["unit"] == "chunks"
    questions = (Path(__file__).resolve().parent.parent / "eval" / "retrieval_questions.jsonl")
    for line in questions.read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["question"] not in out.read_text(encoding="utf-8")


def write_results(results: Path, config: str, tickets_hit5: int, questions_hit5: int) -> None:
    results.mkdir(exist_ok=True)
    (results / f"retrieval_set_{config}_20261202-1000.json").write_text(json.dumps({
        "with_page": 12, "with_complete_page": 5,
        "hits": {"all_pages": {"direct": {"hit@1": 1, "hit@3": 2, "hit@5": tickets_hit5}},
                 "complete_only": {"direct": {"hit@1": 1, "hit@3": 1, "hit@5": 2}}},
        "tickets": [{"number": n, "direct_any": None if n <= 12 - tickets_hit5 else 1}
                    for n in range(1, 13)]}), encoding="utf-8")
    (results / f"retrieval_questions_{config}_20261202-1000.json").write_text(json.dumps({
        "n": 12, "hits": {"docs_direct": {"hit@1": 8, "hit@3": 11, "hit@5": questions_hit5}},
        "questions": [{"id": f"q{i:02d}", "docs_direct": None if i <= 12 - questions_hit5
                       else 1} for i in range(1, 13)]}), encoding="utf-8")


@pytest.mark.parametrize(("tickets", "questions", "kept"),
                         [(9, 11, True), (7, 12, False), (10, 10, False)])
def test_compare_retrieval_applies_rule(tmp_path, capsys, tickets, questions, kept):
    results = tmp_path / "results"
    write_results(results, "minilm", 5, 12)
    write_results(results, "cand", tickets, questions)
    assert compare_retrieval.main(["--candidate", "cand", "--results", str(results)]) == 0
    printed = capsys.readouterr().out
    assert printed.index("Règle (fixée avant les résultats)") < printed.index("minilm  (")
    assert "effet plafond" in printed
    assert f"Règle satisfaite : {'oui' if kept else 'non'}" in printed
    (out,) = results.glob("retrieval_rule_cand_*.json")
    assert json.loads(out.read_text(encoding="utf-8"))["kept"] is kept
