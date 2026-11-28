"""Tests de l'orchestrateur : une branche de la politique d'escalade par test (sans réseau)."""

from __future__ import annotations

import json

import pytest
from chromadb.errors import InternalError

from agent_support.agents import AnswerAgent, ResearchAgent, Ticket, TriageAgent, TriageResult
from agent_support.agents.research import SearchQueries
from agent_support.agents.verifier import VerifierAgent
from agent_support.llm import FakeLLMClient
from agent_support.pipeline import process_ticket
from agent_support.retrieval import Source

TICKET = Ticket(42, "TICKET-TITLE models fill my drive", "TICKET-BODY where are models stored?")
DOC = Source("doc:docs/faq.mdx#3", "https://doc/faq", "SOURCE-TEXT Set OLLAMA_MODELS to change "
             "the models directory.", 0.71, "doc", "FAQ > Where are models stored?")
ISSUE = Source("issue:100#0", "https://github.com/ollama/ollama/issues/100",
               "SOURCE-TEXT moved models with OLLAMA_MODELS", 0.55, "issue", "#100 ISSUE-TITLE")

GOOD = json.dumps({"answer": "ANSWER-TEXT Set OLLAMA_MODELS [S1].", "cited_source_ids": ["S1"]})
BAD = json.dumps({"answer": "ANSWER-TEXT Set OLLAMA_LOG_PATH [S1].", "cited_source_ids": ["S1"]})
LONG = json.dumps({"answer": "word " * 151, "cited_source_ids": []})


def verdict(supported=True, sufficient=True) -> str:
    claim = {"claim": "CLAIM-TEXT", "source_id": "S1", "supported": supported}
    return json.dumps({"claims": [claim], "sufficient": sufficient, "reason": "VERIFIER-REASON"})


def triage(type_="question", priority="P3") -> TriageResult:
    return TriageResult(justification="TRIAGE-JUSTIFICATION", type=type_, priority=priority)


class Retriever:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple] = []

    def search(self, query, k=5, source_type=None, exclude_issues=()):
        self.calls.append((query, source_type, tuple(exclude_issues)))
        if self.error:
            raise self.error
        return [DOC] if source_type == "doc" else [ISSUE]


def run(triage_out, pipeline_out, retriever=None, rewrite=True):
    """pipeline_out : réponses scriptées dans l'ordre (réécriture, rédaction, vérification…)."""
    tri_llm = FakeLLMClient(triage_out, model="tri-3b")
    llm = FakeLLMClient(pipeline_out, model="pipe-7b")
    retriever = retriever or Retriever()
    result = process_ticket(
        TICKET,
        triage_agent=TriageAgent(tri_llm),
        research_agent=ResearchAgent(llm, retriever, n_docs=1, n_issues=1, rewrite=rewrite),
        answer_agent=AnswerAgent(llm),
        verifier=VerifierAgent(llm),
        exclude_issues={42},
    )
    return result, llm, retriever


QUERIES = SearchQueries(queries=["models directory"])


@pytest.mark.parametrize(
    ("type_", "priority", "reason"),
    [("bug", "P0", "p0_priority"), ("feature", "P3", "feature_request")],
)
def test_p0_and_feature_escalate_without_drafting(type_, priority, reason):
    result, llm, retriever = run([triage(type_, priority)], [])
    assert (result.decision, result.reason) == ("escalate", reason)
    assert llm.calls == [] and retriever.calls == []
    assert [s.name for s in result.steps] == ["triage"]


def test_verified_on_first_draft():
    result, llm, retriever = run([triage()], [QUERIES, GOOD, verdict()])

    assert (result.decision, result.reason) == ("answer", "verified")
    assert result.final_answer.startswith("ANSWER-TEXT")
    assert [s["sid"] for s in result.sources] == ["S1", "S2"]
    assert all(c[2] == (42,) for c in retriever.calls if c[1] == "issue")  # ticket exclu
    names = [(s.name, s.model) for s in result.steps]
    assert names == [("triage", "tri-3b"), ("rewrite", "pipe-7b"), ("search", ""),
                     ("draft_1", "pipe-7b"), ("verify_1", "pipe-7b")]


def test_problem_fixed_by_one_revision():
    result, llm, _ = run([triage()], [QUERIES, BAD, verdict(), GOOD, verdict()])

    assert (result.decision, result.reason) == ("answer", "verified_after_revision")
    assert [d["problems"][0]["reason"] for d in result.drafts[:1]] == ["ungrounded_env_var"]
    revision_prompt = llm.calls[3].prompt
    assert "OLLAMA_LOG_PATH does not appear in the sources" in revision_prompt


def test_unsupported_claim_triggers_revision_then_escalation_if_it_persists():
    result, llm, _ = run([triage()], [QUERIES, GOOD, verdict(supported=False),
                                      GOOD, verdict(supported=False)])
    assert (result.decision, result.reason) == ("escalate", "unresolved_problems")
    assert len(result.drafts) == 2 and len(llm.calls) == 5  # une seule nouvelle rédaction


def test_insufficient_sources_escalates_without_revision():
    result, llm, _ = run([triage()], [QUERIES, GOOD, verdict(sufficient=False)])
    assert (result.decision, result.reason) == ("escalate", "insufficient_sources")
    assert len(result.drafts) == 1


@pytest.mark.parametrize(
    ("triage_out", "pipeline_out", "step"),
    [
        (["not json"], [], "triage"),
        ([triage()], ["not json"], "research"),
        ([triage()], [QUERIES, "not json"], "draft_1"),
        ([triage()], [QUERIES, GOOD, "not json"], "verify_1"),
        ([triage()], [QUERIES, BAD, verdict(), "not json"], "draft_2"),
        ([triage()], [QUERIES, BAD, verdict(), GOOD, "not json"], "verify_2"),
    ],
)
def test_llm_error_at_any_step_escalates(triage_out, pipeline_out, step):
    result, _, _ = run(triage_out, pipeline_out)
    assert (result.decision, result.reason) == ("escalate", "llm_error")
    assert result.error["step"] == step and result.error["type"] == "LLMError"


def test_word_limit_rejection_is_detected():
    result, _, _ = run([triage()], [QUERIES, LONG])
    assert result.reason == "llm_error" and result.word_limit_rejected


def test_chromadb_error_escalates_as_retrieval_error():
    error = InternalError("Error creating hnsw segment reader: Nothing found on disk")
    result, _, _ = run([triage()], [QUERIES], Retriever(error))
    assert (result.decision, result.reason) == ("escalate", "retrieval_error")
    assert result.error == {"step": "research", "type": "InternalError",
                            "message": str(error)}


def test_programming_errors_are_not_turned_into_escalations():
    with pytest.raises(TypeError):
        run([triage()], [QUERIES], Retriever(TypeError("bug")))


def test_without_rewrite_no_rewrite_step():
    result, llm, retriever = run([triage()], [GOOD, verdict()], rewrite=False)
    assert result.decision == "answer"
    assert "rewrite" not in [s.name for s in result.steps]
    assert retriever.calls[0][0] == "TICKET-TITLE models fill my drive"


def test_serialized_result_without_text():
    result, _, _ = run([triage()], [QUERIES, BAD, verdict(supported=False), GOOD, verdict()])

    data = result.to_dict(include_text=False)
    text = json.dumps(data, ensure_ascii=False)

    for secret in ("TICKET-TITLE", "TICKET-BODY", "SOURCE-TEXT", "ISSUE-TITLE", "ANSWER-TEXT",
                   "CLAIM-TEXT", "VERIFIER-REASON", "TRIAGE-JUSTIFICATION", "OLLAMA_LOG_PATH",
                   "models directory"):
        assert secret not in text, secret
    assert data["decision"] == "answer" and data["triage"] == {"type": "question",
                                                               "priority": "P3"}
    assert data["drafts"][0]["problems"] == ["ungrounded_env_var"]
    assert data["verifications"][0]["problems"] == ["unsupported_claim"]
    assert data["sources"][0] == {"sid": "S1", "source_type": "doc", "url": "https://doc/faq",
                                  "score": 0.71, "chunk_id": "doc:docs/faq.mdx#3"}
    assert json.loads(json.dumps(result.to_dict(include_text=True)))["drafts"][0]["answer"]


def test_failed_result_serializes_without_message():
    result, _, _ = run([triage()], [QUERIES, LONG])
    data = result.to_dict(include_text=False)
    assert data["error"] == {"step": "draft_1", "type": "LLMError"}
    assert data["word_limit_rejected"] is True
