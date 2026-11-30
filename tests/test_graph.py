"""Le graphe LangGraph donne exactement le même résultat que l'orchestration séquentielle.

Sans réseau : FakeLLMClient et faux ChromaDB derrière le vrai Retriever. Seules les
durées mesurées à l'horloge (latence totale, latence de l'étape « search ») peuvent
différer : elles sont mises à zéro avant la comparaison.
"""

from __future__ import annotations

import json
import logging

import pytest
from chromadb.errors import InternalError
from conftest import doc_chunk, issue_chunk

from agent_support.agents import AnswerAgent, ResearchAgent, Ticket, TriageAgent, TriageResult
from agent_support.agents.research import SearchQueries
from agent_support.agents.sufficiency import SufficiencyAgent
from agent_support.agents.verifier import VerifierAgent
from agent_support.graph import NODES, build_graph, run_graph
from agent_support.llm import FakeLLMClient
from agent_support.pipeline import process_ticket, process_ticket_sequential
from agent_support.retrieval import Retriever, get_collection, index_chunks

TICKET = Ticket(42, "TICKET-TITLE models fill my drive", "TICKET-BODY where are models stored?")
DOCS = [doc_chunk(1, "SOURCE-TEXT Set OLLAMA_MODELS to change the models directory.")]
ISSUES = [issue_chunk(100, 0, "SOURCE-TEXT moved models with OLLAMA_MODELS"),
          issue_chunk(42, 0, "SOURCE-TEXT the ticket itself")]

QUERIES = SearchQueries(queries=["QUERY-TEXT models directory"])
GOOD = json.dumps({"answer": "ANSWER-TEXT Set OLLAMA_MODELS [S1].", "cited_source_ids": ["S1"]})
BAD = json.dumps({"answer": "ANSWER-TEXT Set OLLAMA_LOG_PATH [S1].", "cited_source_ids": ["S1"]})
ASK = json.dumps({"answer": "ANSWER-TEXT Set OLLAMA_MODELS [S1]. Which OS do you use?",
                  "cited_source_ids": ["S1"]})
LONG = json.dumps({"answer": "word " * 151, "cited_source_ids": []})


def verdict(supported=True) -> str:
    return json.dumps({"claims": [{"claim": "CLAIM-TEXT", "source_id": "S1",
                                   "supported": supported}], "reason": "VERIFIER-REASON"})


def enough(sufficient=True) -> str:
    return json.dumps({"missing_information": [] if sufficient else ["MISSING-TEXT"],
                       "sufficient": sufficient, "reason": "SUFFICIENCY-REASON"})


def triage(type_="question", priority="P3") -> TriageResult:
    return TriageResult(justification="TRIAGE-JUSTIFICATION", type=type_, priority=priority)


T = [triage()]
SCENARIOS = {
    # mode filter (étape 7)
    "p0": ("filter", [triage("bug", "P0")], []),
    "feature": ("filter", [triage("feature", "P3")], []),
    "llm_error_triage": ("filter", ["not json"], []),
    "llm_error_research": ("filter", T, ["not json"]),
    "llm_error_sufficiency": ("filter", T, [QUERIES, "not json"]),
    "insufficient": ("filter", T, [QUERIES, enough(False)]),
    "llm_error_draft_1": ("filter", T, [QUERIES, enough(), "not json"]),
    "llm_error_verify_1": ("filter", T, [QUERIES, enough(), GOOD, "not json"]),
    "llm_error_draft_2": ("filter", T, [QUERIES, enough(), BAD, verdict(), "not json"]),
    "llm_error_verify_2": ("filter", T, [QUERIES, enough(), BAD, verdict(), GOOD, "not json"]),
    "word_limit": ("filter", T, [QUERIES, enough(), LONG]),
    "verified": ("filter", T, [QUERIES, enough(), GOOD, verdict()]),
    "verified_requests_excluded": ("filter", T, [QUERIES, enough(), ASK, verdict()]),
    "verified_after_revision": ("filter", T, [QUERIES, enough(), BAD, verdict(), GOOD,
                                              verdict()]),
    "unresolved_problems": ("filter", T, [QUERIES, enough(), GOOD, verdict(False), GOOD,
                                          verdict(False)]),
    # mode assistant
    "assist_p0": ("assistant", [triage("bug", "P0")], []),
    "assist_feature": ("assistant", [triage("feature", "P3")], []),
    "assist_llm_error_triage": ("assistant", ["not json"], []),
    "assist_llm_error_research": ("assistant", T, ["not json"]),
    "assist_llm_error_draft": ("assistant", T, [QUERIES, enough(), "not json"]),
    "assist_draft_ready": ("assistant", T, [QUERIES, enough(False), GOOD, verdict(False)]),
    "assist_warnings": ("assistant", T, [QUERIES, enough(), BAD, verdict()]),
    "assist_opinions_unavailable": ("assistant", T, [QUERIES, "not json", BAD, "not json"]),
    "assist_word_limit": ("assistant", T, [QUERIES, enough(), LONG]),
}


@pytest.fixture
def retriever(fake_client, embedding):
    index_chunks(get_collection(fake_client, "doc", embedding), DOCS)
    index_chunks(get_collection(fake_client, "issue", embedding), ISSUES)
    return Retriever(fake_client, embedding)


def agents(retriever, triage_out, pipeline_out, rewrite=True):
    tri = FakeLLMClient(triage_out, model="tri-3b")
    llm = FakeLLMClient(pipeline_out, model="pipe-7b")
    return {"triage_agent": TriageAgent(tri),
            "research_agent": ResearchAgent(llm, retriever, n_docs=1, n_issues=1,
                                            rewrite=rewrite),
            "answer_agent": AnswerAgent(llm), "sufficiency_agent": SufficiencyAgent(llm),
            "verifier": VerifierAgent(llm)}, (tri, llm)


def comparable(result) -> dict:
    data = result.to_dict(include_text=True)
    data["total_latency_s"] = 0.0
    for step in data["steps"]:
        if step["name"] == "search":
            step["latency_s"] = 0.0
    return data


def calls(llms) -> list:
    return [(c.prompt, c.system, c.schema) for llm in llms for c in llm.calls]


def both(retriever, mode, triage_out, pipeline_out, rewrite=True):
    seq_agents, seq_llms = agents(retriever, triage_out, pipeline_out, rewrite)
    graph_agents, graph_llms = agents(retriever, triage_out, pipeline_out, rewrite)
    sequential = process_ticket_sequential(TICKET, exclude_issues={42}, mode=mode,
                                           **seq_agents)
    graph = run_graph(build_graph(**graph_agents), TICKET, exclude_issues={42}, mode=mode)
    return sequential, graph, calls(seq_llms), calls(graph_llms)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_graph_equals_sequential(retriever, name):
    mode, triage_out, pipeline_out = SCENARIOS[name]
    sequential, graph, seq_calls, graph_calls = both(retriever, mode, triage_out, pipeline_out)
    assert comparable(graph) == comparable(sequential)
    assert graph_calls == seq_calls


@pytest.mark.parametrize("mode", ["filter", "assistant"])
def test_graph_equals_sequential_without_rewrite(retriever, mode):
    sequential, graph, seq_calls, graph_calls = both(
        retriever, mode, T, [enough(), GOOD, verdict()], rewrite=False)
    assert comparable(graph) == comparable(sequential)
    assert graph_calls == seq_calls and "rewrite" not in [s.name for s in graph.steps]


def test_expected_outcomes_of_a_few_branches(retriever):
    """Garde-fou : l'équivalence ne doit pas cacher deux résultats faux identiques."""
    expected = {
        "p0": ("escalate", "p0_priority", None),
        "insufficient": ("escalate", "insufficient_sources", None),
        "verified_after_revision": ("answer", "verified_after_revision", None),
        "unresolved_problems": ("escalate", "unresolved_problems", None),
        "assist_warnings": ("escalate", "draft_with_warnings", "draft_with_warnings"),
        "assist_llm_error_draft": ("escalate", "llm_error", "no_draft"),
    }
    for name, outcome in expected.items():
        mode, triage_out, pipeline_out = SCENARIOS[name]
        _, graph, _, _ = both(retriever, mode, triage_out, pipeline_out)
        assert (graph.decision, graph.reason, graph.status) == outcome, name
    _, graph, _, _ = both(retriever, "filter", *SCENARIOS["verified"][1:])
    assert all("issues/42" not in s["url"] for s in graph.sources)  # ticket exclu


@pytest.mark.parametrize("mode", ["filter", "assistant"])
def test_chromadb_error_through_the_graph_is_logged_and_equivalent(retriever, caplog, mode,
                                                                   monkeypatch):
    def broken(*args, **kwargs):
        raise InternalError("Error creating hnsw segment reader: Nothing found on disk")

    monkeypatch.setattr(retriever._collections["issue"], "query", broken)
    with caplog.at_level(logging.WARNING, logger="agent_support.retrieval.retriever"):
        sequential, graph, _, _ = both(retriever, mode, T, [QUERIES])
    warnings = [r for r in caplog.records if "hnsw segment reader" in r.getMessage()]
    assert len(warnings) == 2  # un par orchestration : aucun nœud ne l'avale
    assert (graph.reason, graph.error["type"]) == ("retrieval_error", "InternalError")
    assert comparable(graph) == comparable(sequential)


def test_programming_errors_propagate_through_the_graph(retriever):
    class Broken:
        rewrite_enabled = True

        def research(self, *args):
            raise TypeError("bug")

    graph_agents, _ = agents(retriever, T, [])
    graph_agents["research_agent"] = Broken()
    with pytest.raises(TypeError, match="bug"):
        run_graph(build_graph(**graph_agents), TICKET)


def test_process_ticket_uses_the_graph(retriever, monkeypatch):
    import agent_support.graph as graph_module

    seen = []
    original = graph_module.run_graph
    monkeypatch.setattr(graph_module, "run_graph",
                        lambda *a, **k: seen.append(k["mode"]) or original(*a, **k))
    graph_agents, _ = agents(retriever, T, [QUERIES, enough(), GOOD, verdict()])
    result = process_ticket(TICKET, mode="assistant", **graph_agents)
    assert seen == ["assistant"] and result.status == "draft_ready"


def test_no_issue_text_in_versioned_dict(retriever):
    for name in ("verified_after_revision", "assist_opinions_unavailable", "llm_error_draft_1"):
        mode, triage_out, pipeline_out = SCENARIOS[name]
        _, graph, _, _ = both(retriever, mode, triage_out, pipeline_out)
        text = json.dumps(graph.to_dict(include_text=False), ensure_ascii=False)
        for secret in ("TICKET-TITLE", "TICKET-BODY", "SOURCE-TEXT", "Issue 100",
                       "ANSWER-TEXT", "CLAIM-TEXT", "VERIFIER-REASON", "SUFFICIENCY-REASON",
                       "TRIAGE-JUSTIFICATION", "QUERY-TEXT", "OLLAMA_LOG_PATH", "not json"):
            assert secret not in text, (name, secret)


def test_graph_structure():
    graph = build_graph(triage_agent=None, research_agent=None, answer_agent=None,
                        sufficiency_agent=None, verifier=None)
    nodes = set(graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == set(NODES)


def test_unknown_mode_is_refused():
    graph = build_graph(triage_agent=None, research_agent=None, answer_agent=None,
                        sufficiency_agent=None, verifier=None)
    with pytest.raises(ValueError):
        run_graph(graph, TICKET, mode="auto")
