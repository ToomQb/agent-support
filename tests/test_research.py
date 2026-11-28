"""Tests de l'agent de recherche (FakeLLMClient, faux retriever ou index temporaire)."""

from __future__ import annotations

import pytest
from conftest import issue_chunk

from agent_support.agents import ResearchAgent, SearchQueries, Ticket
from agent_support.agents.research import interleave, issue_key, unique_queries
from agent_support.llm import FakeLLMClient, LLMError
from agent_support.retrieval import Retriever, Source, get_collection, index_chunks

ISSUE = {
    "number": 42,
    "title": "Models fill my system drive",
    "body": "Where are models stored and can I move them?",
    "labels": ["LABEL-SECRET"],
    "comments": [{"author": "x", "body": "COMMENT-SECRET"}],
    "state_reason": "STATE-SECRET",
}


def doc(i: int, score: float = 0.5) -> Source:
    return Source(f"doc:docs/faq.mdx#{i}", f"u{i}", f"doc text {i}", score, "doc", f"FAQ {i}")


def issue(number: int, i: int = 0, score: float = 0.5) -> Source:
    return Source(f"issue:{number}#{i}", f"u{number}", f"issue text {number}", score, "issue",
                  f"#{number} title")


class FakeRetriever:
    """Renvoie des résultats prévus par (requête, type) et enregistre chaque appel."""

    def __init__(self, results: dict[tuple[str, str], list[Source]]) -> None:
        self.results = results
        self.calls: list[tuple[str, int, str | None, tuple[int, ...]]] = []

    def search(self, query, k=5, source_type=None, exclude_issues=()):
        self.calls.append((query, k, source_type, tuple(exclude_issues)))
        return self.results.get((query, source_type), [])[:k]


def queries(*q: str) -> SearchQueries:
    return SearchQueries(queries=list(q))


# --- réécriture ----------------------------------------------------------------------------


def test_prompt_has_title_and_body_only():
    llm = FakeLLMClient([queries("move models directory")])
    agent = ResearchAgent(llm, FakeRetriever({}))

    agent.research(Ticket.from_issue(ISSUE))

    call = llm.calls[0]
    assert call.schema is SearchQueries
    assert "Title: Models fill my system drive" in call.prompt
    assert "can I move them?" in call.prompt
    sent = call.prompt + (call.system or "")
    for secret in ("LABEL-SECRET", "COMMENT-SECRET", "STATE-SECRET"):
        assert secret not in sent


def test_generated_queries_are_used_and_deduplicated():
    llm = FakeLLMClient([queries("models directory", "  Models   Directory ", "disk full")])
    retriever = FakeRetriever({})

    result = ResearchAgent(llm, retriever).research(Ticket.from_issue(ISSUE))

    assert result.queries == ("models directory", "disk full")
    assert {c[0] for c in retriever.calls} == {"models directory", "disk full"}


def test_unique_queries_normalizes_spaces_and_case():
    assert unique_queries(["A  b", "a B", "c"]) == ["A b", "c"]


@pytest.mark.parametrize(
    "output",
    [
        '{"queries": []}',
        '{"queries": ["one query", "two query", "three query", "four query"]}',
        '{"queries": ["ok query", ""]}',
        '{"queries": ["ok query"], "extra": 1}',
        "not json",
    ],
)
def test_invalid_rewrite_raises_llm_error(output):
    agent = ResearchAgent(FakeLLMClient([output]), FakeRetriever({}))
    with pytest.raises(LLMError):
        agent.research(Ticket.from_issue(ISSUE))


# --- recherche -----------------------------------------------------------------------------


def test_docs_and_issues_are_searched_separately_with_quotas():
    results = {
        ("qqq", "doc"): [doc(i) for i in range(10)],
        ("qqq", "issue"): [issue(n) for n in range(100, 120)],
    }
    retriever = FakeRetriever(results)
    agent = ResearchAgent(FakeLLMClient([queries("qqq")]), retriever, n_docs=4, n_issues=3)

    result = agent.research(Ticket.from_issue(ISSUE), exclude_issues={42})

    assert {c[2] for c in retriever.calls} == {"doc", "issue"}  # jamais de recherche fusionnée
    assert [s.source_type for s in result.sources] == ["doc"] * 4 + ["issue"] * 3
    assert [s.sid for s in result.sources] == [f"S{i}" for i in range(1, 8)]
    issue_calls = [c for c in retriever.calls if c[2] == "issue"]
    assert all(c[3] == (42,) for c in issue_calls)  # le ticket traité est exclu
    assert all(c[3] == () for c in retriever.calls if c[2] == "doc")


def test_low_scoring_docs_are_kept_no_threshold():
    retriever = FakeRetriever({("qqq", "doc"): [doc(1, score=0.01)]})
    agent = ResearchAgent(FakeLLMClient([queries("qqq")]), retriever, n_docs=4, n_issues=0)
    result = agent.research(Ticket.from_issue(ISSUE))
    assert [s.score for s in result.sources] == [0.01]  # l'agent ne juge pas la suffisance


def test_interleave_by_rank_without_comparing_scores():
    a = [doc(1, 0.9), doc(2, 0.8), doc(3, 0.7)]
    b = [doc(2, 0.2), doc(4, 0.1)]  # scores bas, mais son 1er résultat passe avant doc 2 de a
    assert [s.id[-1] for s in interleave([a, b], limit=4)] == ["1", "2", "4", "3"]


def test_one_chunk_per_issue():
    a = [issue(7, 0), issue(7, 1), issue(8, 0)]
    b = [issue(7, 2), issue(9, 0)]
    picked = interleave([a, b], limit=3, key=issue_key)
    # rang 1 : 7#0 (gardé), 7#2 (même issue) ; rang 2 : 7#1 (même issue), 9#0 ; rang 3 : 8#0
    assert [s.id for s in picked] == ["issue:7#0", "issue:9#0", "issue:8#0"]


def test_duplicate_chunks_across_queries_appear_once():
    results = {("aaa", "doc"): [doc(1), doc(2)], ("bbb", "doc"): [doc(1), doc(3)]}
    agent = ResearchAgent(FakeLLMClient([queries("aaa", "bbb")]), FakeRetriever(results),
                          n_docs=4, n_issues=0)
    result = agent.research(Ticket.from_issue(ISSUE))
    assert [s.source.id for s in result.sources] == [
        "doc:docs/faq.mdx#1", "doc:docs/faq.mdx#2", "doc:docs/faq.mdx#3"
    ]


@pytest.mark.parametrize(("n_docs", "n_issues"), [(0, 0), (-1, 3), (4, -1)])
def test_invalid_quotas(n_docs, n_issues):
    with pytest.raises(ValueError):
        ResearchAgent(FakeLLMClient(), FakeRetriever({}), n_docs=n_docs, n_issues=n_issues)


def test_processed_ticket_excluded_with_real_index(client, embedding):
    # Vrai ChromaDB, une seule collection interrogée (issues ; n_docs=0).
    index_chunks(get_collection(client, "issue", embedding), [
        issue_chunk(42, 0, "models directory full move models"),  # le ticket traité
        issue_chunk(42, 1, "move models directory to another drive"),
        issue_chunk(43, 0, "moved models directory with OLLAMA_MODELS"),
    ])
    agent = ResearchAgent(FakeLLMClient([queries("move models directory")]),
                          Retriever(client, embedding), n_docs=0, n_issues=3)

    result = agent.research(Ticket.from_issue(ISSUE), exclude_issues={42})

    issue_ids = [s.source.id for s in result.sources if s.source_type == "issue"]
    assert issue_ids == ["issue:43#0"]
    assert [s.sid for s in result.sources] == ["S1"]


# --- sans réécriture (comparaison à l'étape 9) ----------------------------------------------


def test_without_rewrite_the_title_is_the_query_and_llm_is_not_called():
    llm = FakeLLMClient()  # aucune réponse scriptée : un appel lèverait LLMError
    retriever = FakeRetriever({("Models fill my system drive", "doc"): [doc(1)]})
    agent = ResearchAgent(llm, retriever, n_docs=4, n_issues=3, rewrite=False)

    result = agent.research(Ticket.from_issue(ISSUE), exclude_issues={42})

    assert llm.calls == []
    assert result.queries == ("Models fill my system drive",)
    assert {c[0] for c in retriever.calls} == {"Models fill my system drive"}
    assert result.usage.input_tokens == 0 and result.usage.latency_s == 0.0
    assert all(c[3] == (42,) for c in retriever.calls if c[2] == "issue")


def test_without_rewrite_empty_title_uses_start_of_body():
    agent = ResearchAgent(FakeLLMClient(), FakeRetriever({}), rewrite=False)
    result = agent.research(Ticket(1, "  ", "Where are   models stored? " + "x" * 300))
    assert result.queries[0].startswith("Where are models stored?")
    assert len(result.queries[0]) == 150


def test_rewrite_is_the_default():
    assert ResearchAgent(FakeLLMClient(), FakeRetriever({})).rewrite_enabled
