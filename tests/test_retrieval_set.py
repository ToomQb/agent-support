"""Tests du jeu de mesure de la recherche dans la doc (sans réseau)."""

from __future__ import annotations

import json

import pytest
from conftest import doc_chunk, issue_chunk

from agent_support.agents import NumberedSource, ResearchAgent, Ticket
from agent_support.agents.research import ResearchResult, SearchQueries
from agent_support.ingestion.corpus import split_index_eval
from agent_support.llm import FakeLLMClient, LLMUsage
from agent_support.retrieval import Retriever, Source, get_collection, index_chunks
from agent_support.retrieval_set import (
    PageRef,
    RetrievalAnnotation,
    RetrievalAnnotationError,
    apply_rule,
    doc_catalog,
    grep_docs,
    load_retrieval_annotations,
    measure,
    parse_pages,
    sample_retrieval_issues,
    save_retrieval_annotations,
)


def issues(n: int) -> list[dict]:
    return [{"number": i, "created_at": f"2026-01-{i:02d}T00:00:00Z", "title": f"T{i}",
             "body": "B"} for i in range(1, n + 1)]


def test_sample_excludes_dev_and_eval_and_is_deterministic():
    split = split_index_eval(issues(30), n_eval=5)  # 26 à 30 : évaluation
    dev = {1, 2, 3, 4}
    first = sample_retrieval_issues(split, 10, seed=11, exclude=dev)
    again = sample_retrieval_issues(split, 10, seed=11, exclude=dev)
    numbers = {i["number"] for i in first}
    assert [i["number"] for i in first] == [i["number"] for i in again]
    assert len(numbers) == 10 and numbers.isdisjoint(dev) and numbers.isdisjoint(range(26, 31))
    with pytest.raises(ValueError):
        sample_retrieval_issues(split, 22, seed=11, exclude=dev)  # 25 - 4 = 21 disponibles


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs_raw"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "faq.mdx").write_text(
        "---\ntitle: Local FAQ\n---\n\n## Where are models stored?\nSet OLLAMA_MODELS.\n",
        encoding="utf-8")
    (root / "docs" / "gpu.md").write_text("# GPU support\nUse CUDA drivers.\n", encoding="utf-8")
    (root / "docs" / "plain.md").write_text("no heading, ollama_models lower case\n",
                                            encoding="utf-8")
    return doc_catalog(root)


def test_catalog_titles_and_paths(docs):
    assert [(e.index, e.path, e.title) for e in docs] == [
        (1, "docs/faq.mdx", "Local FAQ"), (2, "docs/gpu.md", "GPU support"),
        (3, "docs/plain.md", "plain")]


def test_grep_is_plain_text_and_case_insensitive(docs):
    hits = grep_docs(docs, "OLLAMA_MODELS")
    assert [(h.index, h.path, h.line) for h in hits] == [(1, "docs/faq.mdx", 6),
                                                       (3, "docs/plain.md", 1)]
    assert grep_docs(docs, "nothing-here") == [] and grep_docs(docs, "  ") == []
    assert len(grep_docs(docs, "o", limit=2)) == 2


def test_parse_pages_with_levels(docs):
    assert parse_pages("1c 2p", docs) == (PageRef("docs/faq.mdx", "c"),
                                          PageRef("docs/gpu.md", "p"))
    assert parse_pages("1C,3p", docs)[1] == PageRef("docs/plain.md", "p")
    for bad, words in (("1", "niveau manquant"), ("9c", "inconnue"), ("1c 1p", "deux fois"),
                       ("1x", "niveau manquant"), ("abc", "illisible"), ("", "aucune page")):
        with pytest.raises(ValueError, match=words):
            parse_pages(bad, docs)


def test_annotation_validation_and_round_trip(tmp_path):
    with pytest.raises(ValueError):
        RetrievalAnnotation(1)  # ni pages ni « aucune »
    with pytest.raises(ValueError):
        RetrievalAnnotation(1, (PageRef("docs/a.md", "c"),), none=True)
    with pytest.raises(ValueError):
        RetrievalAnnotation(1, (PageRef("docs/a.md", "x"),))
    with pytest.raises(ValueError):
        RetrievalAnnotation(1, (PageRef("docs/a.md", "c"), PageRef("docs/a.md", "p")))
    with pytest.raises(ValueError):
        RetrievalAnnotation(1, none=True, note="x" * 201)

    path = tmp_path / "ann.jsonl"
    annotations = {
        2: RetrievalAnnotation(2, none=True, note="dans une ancienne issue"),
        1: RetrievalAnnotation(1, (PageRef("docs/a.md", "c"), PageRef("docs/b.md", "p"))),
    }
    save_retrieval_annotations(path, annotations)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"number": 1, "pages": [
        {"page": "docs/a.md", "level": "c"}, {"page": "docs/b.md", "level": "p"}],
        "none": False, "note": ""}
    assert load_retrieval_annotations(path) == annotations
    assert annotations[1].has_complete and annotations[1].paths(complete_only=True) == ["docs/a.md"]

    path.write_text('{"number": 1, "pages": [], "none": false}\n', encoding="utf-8")
    with pytest.raises(RetrievalAnnotationError):
        load_retrieval_annotations(path)


class StubAgent:
    """Agent de recherche simulé : ordre des pages renvoyées fixé par ticket."""

    def __init__(self, results: dict[int, list[str]]) -> None:
        self.results = results

    def research(self, ticket, exclude_issues=()):
        sources = tuple(
            NumberedSource(f"S{i}", Source(f"doc:{p}#0", "u", "t", 1.0 - i / 10, "doc", p))
            for i, p in enumerate(self.results[ticket.number], 1))
        return ResearchResult((), sources, LLMUsage(0, 0, 0.0), False)


def test_measure_on_hand_computed_case():
    tickets = {n: Ticket(n, f"T{n}", "B") for n in range(1, 7)}
    a = PageRef("docs/a.md", "c")
    p = PageRef("docs/p.md", "p")
    annotations = {
        1: RetrievalAnnotation(1, (a,)),  # page complète au rang 1
        2: RetrievalAnnotation(2, (p,)),  # page partielle seulement, rang 3
        3: RetrievalAnnotation(3, (a, p)),  # partielle rang 2, complète rang 4
        4: RetrievalAnnotation(4, (a,)),  # absente du top 5
        5: RetrievalAnnotation(5, none=True),
        # 6 : non annoté
    }
    direct = StubAgent({1: ["docs/a.md"], 2: ["x", "y", "docs/p.md"],
                        3: ["x", "docs/p.md", "y", "docs/a.md"], 4: ["x", "y"], 5: ["z"]})
    rewrite = StubAgent({1: ["x", "docs/a.md"], 2: ["docs/p.md"],
                         3: ["docs/a.md"], 4: ["docs/a.md"]})
    m = measure(tickets, annotations, direct, rewrite)

    assert (m.annotated, m.with_page, m.with_complete, m.none, m.not_annotated) == (5, 4, 3, 1, 1)
    ceiling = m.ceiling()
    assert (ceiling["complete_page"].correct, ceiling["complete_page"].total) == (3, 5)
    assert (ceiling["any_page"].correct, ceiling["any_page"].total) == (4, 5)
    assert (ceiling["no_page"].correct, ceiling["no_page"].total) == (1, 5)
    # score du premier résultat, recherche directe : 0,9 pour chaque ticket du cas simulé
    assert m.top_score_stats() == {"with_page": {"n": 4, "median": 0.9, "min": 0.9, "max": 0.9},
                                   "none": {"n": 1, "median": 0.9, "min": 0.9, "max": 0.9}}
    hits = m.hits()
    assert hits["all_pages"]["direct"] == {1: 1, 3: 3, 5: 3}  # rangs 1, 3, 2, absent
    assert hits["complete_only"]["direct"] == {1: 1, 3: 1, 5: 2}  # rangs 1, 4, absent
    assert hits["all_pages"]["rewrite"] == {1: 3, 3: 4, 5: 4}
    assert hits["complete_only"]["rewrite"] == {1: 2, 3: 3, 5: 3}
    assert m.misses("direct") == [4] and m.misses("rewrite") == []
    assert "rewrite" not in measure(tickets, annotations, direct).hits()["all_pages"]


def test_measure_with_real_agent_queries_docs_only(fake_client, embedding):
    index_chunks(get_collection(fake_client, "doc", embedding),
                 [doc_chunk(1, "Set OLLAMA_MODELS to move models", path="docs/faq.mdx"),
                  doc_chunk(2, "CUDA drivers for the GPU", path="docs/gpu.mdx")])
    index_chunks(get_collection(fake_client, "issue", embedding),
                 [issue_chunk(7, 0, "Set OLLAMA_MODELS to move models")])
    retriever = Retriever(fake_client, embedding)
    calls = []
    original = retriever.search

    def spy(query, k=5, source_type=None, exclude_issues=()):
        calls.append(source_type)
        return original(query, k=k, source_type=source_type, exclude_issues=exclude_issues)

    retriever.search = spy
    llm = FakeLLMClient([SearchQueries(queries=["models directory", "move models"])])
    direct = ResearchAgent(llm, retriever, n_docs=5, n_issues=0, rewrite=False)
    rewriter = ResearchAgent(llm, retriever, n_docs=5, n_issues=0, rewrite=True)
    tickets = {7: Ticket(7, "Move models", "where are models stored")}
    annotations = {7: RetrievalAnnotation(7, (PageRef("docs/faq.mdx", "c"),))}

    m = measure(tickets, annotations, direct, rewriter)
    assert set(calls) == {"doc"}  # jamais les issues
    assert m.tickets[0].direct_any is not None and m.tickets[0].rewrite_any is not None
    assert len(llm.calls) == 1  # une seule réécriture, pour le ticket mesuré


def test_apply_rule():
    ref = {"tickets": 6, "questions": 12}
    kept = apply_rule(ref, {"tickets": 10, "questions": 11})  # +4, -1 : +3 regroupé
    assert kept["kept"] and kept["pooled_delta"] == 3 and kept["deltas"]["questions"] == -1
    assert kept["pooled"] == {"reference": 18, "candidate": 21}
    assert not apply_rule(ref, {"tickets": 8, "questions": 12})["kept"]  # +2 seulement
    assert not apply_rule(ref, {"tickets": 12, "questions": 10})["kept"]  # +4 mais -2
    with pytest.raises(ValueError):
        apply_rule(ref, {"tickets": 6})
