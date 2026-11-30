"""Tests de l'orchestrateur : une branche de la politique d'escalade par test (sans réseau)."""

from __future__ import annotations

import json

import pytest
from chromadb.errors import InternalError

from agent_support.agents import AnswerAgent, ResearchAgent, Ticket, TriageAgent, TriageResult
from agent_support.agents.research import SearchQueries
from agent_support.agents.sufficiency import SufficiencyAgent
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


ASK = json.dumps({"answer": "ANSWER-TEXT Set OLLAMA_MODELS [S1]. Which OS do you use?",
                  "cited_source_ids": ["S1"]})


def verdict(supported=True) -> str:
    claim = {"claim": "CLAIM-TEXT", "source_id": "S1", "supported": supported}
    return json.dumps({"claims": [claim], "reason": "VERIFIER-REASON"})


def enough(sufficient=True, missing=()) -> str:
    """Sortie de l'agent de suffisance."""
    return json.dumps({"missing_information": list(missing), "sufficient": sufficient,
                       "reason": "SUFFICIENCY-REASON"})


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


def run(triage_out, pipeline_out, retriever=None, rewrite=True, mode="filter"):
    """pipeline_out : réponses scriptées dans l'ordre (réécriture, suffisance, rédaction…)."""
    tri_llm = FakeLLMClient(triage_out, model="tri-3b")
    llm = FakeLLMClient(pipeline_out, model="pipe-7b")
    retriever = retriever or Retriever()
    result = process_ticket(
        TICKET,
        triage_agent=TriageAgent(tri_llm),
        research_agent=ResearchAgent(llm, retriever, n_docs=1, n_issues=1, rewrite=rewrite),
        answer_agent=AnswerAgent(llm),
        sufficiency_agent=SufficiencyAgent(llm),
        verifier=VerifierAgent(llm),
        exclude_issues={42},
        mode=mode,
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
    result, llm, retriever = run([triage()], [QUERIES, enough(), GOOD, verdict()])

    assert (result.decision, result.reason) == ("answer", "verified")
    assert "ANSWER-TEXT" not in llm.calls[1].prompt  # la suffisance ne voit pas de réponse
    assert result.final_answer.startswith("ANSWER-TEXT")
    assert [s["sid"] for s in result.sources] == ["S1", "S2"]
    assert all(c[2] == (42,) for c in retriever.calls if c[1] == "issue")  # ticket exclu
    names = [(s.name, s.model) for s in result.steps]
    assert names == [("triage", "tri-3b"), ("rewrite", "pipe-7b"), ("search", ""),
                     ("sufficiency", "pipe-7b"), ("draft_1", "pipe-7b"),
                     ("verify_1", "pipe-7b")]
    assert result.sufficiency["sufficient"] is True


def test_problem_fixed_by_one_revision():
    result, llm, _ = run([triage()], [QUERIES, enough(), BAD, verdict(), GOOD, verdict()])

    assert (result.decision, result.reason) == ("answer", "verified_after_revision")
    assert [d["problems"][0]["reason"] for d in result.drafts[:1]] == ["ungrounded_env_var"]
    revision_prompt = llm.calls[4].prompt
    assert "OLLAMA_LOG_PATH does not appear in the sources" in revision_prompt


def test_unsupported_claim_triggers_revision_then_escalation_if_it_persists():
    result, llm, _ = run([triage()], [QUERIES, enough(), GOOD, verdict(supported=False),
                                      GOOD, verdict(supported=False)])
    assert (result.decision, result.reason) == ("escalate", "unresolved_problems")
    assert len(result.drafts) == 2 and len(llm.calls) == 6  # une seule nouvelle rédaction


@pytest.mark.parametrize("out", [enough(sufficient=False, missing=["MISSING-TEXT"]),
                                 enough(sufficient=True, missing=["MISSING-TEXT"])])
def test_insufficient_sources_escalates_without_drafting(out):
    result, llm, _ = run([triage()], [QUERIES, out])
    assert (result.decision, result.reason) == ("escalate", "insufficient_sources")
    assert result.drafts == [] and result.verifications == [] and len(llm.calls) == 2
    assert [s.name for s in result.steps][-1] == "sufficiency"


def test_requests_for_information_are_not_sent_to_the_verifier():
    result, llm, _ = run([triage()], [QUERIES, enough(), ASK, verdict()])
    assert result.decision == "answer"
    assert "Which OS" not in llm.calls[3].prompt
    assert result.verifications[0]["excluded_requests"] == ["Which OS do you use?"]


@pytest.mark.parametrize(
    ("triage_out", "pipeline_out", "step"),
    [
        (["not json"], [], "triage"),
        ([triage()], ["not json"], "research"),
        ([triage()], [QUERIES, "not json"], "sufficiency"),
        ([triage()], [QUERIES, enough(), "not json"], "draft_1"),
        ([triage()], [QUERIES, enough(), GOOD, "not json"], "verify_1"),
        ([triage()], [QUERIES, enough(), BAD, verdict(), "not json"], "draft_2"),
        ([triage()], [QUERIES, enough(), BAD, verdict(), GOOD, "not json"], "verify_2"),
    ],
)
def test_llm_error_at_any_step_escalates(triage_out, pipeline_out, step):
    result, _, _ = run(triage_out, pipeline_out)
    assert (result.decision, result.reason) == ("escalate", "llm_error")
    assert result.error["step"] == step and result.error["type"] == "LLMError"


def test_word_limit_rejection_is_detected():
    result, _, _ = run([triage()], [QUERIES, enough(), LONG])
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
    result, llm, retriever = run([triage()], [enough(), GOOD, verdict()], rewrite=False)
    assert result.decision == "answer"
    assert "rewrite" not in [s.name for s in result.steps]
    assert retriever.calls[0][0] == "TICKET-TITLE models fill my drive"


def test_serialized_result_without_text():
    result, _, _ = run([triage()], [QUERIES, enough(), BAD, verdict(supported=False),
                                    ASK, verdict()])

    data = result.to_dict(include_text=False)
    text = json.dumps(data, ensure_ascii=False)

    for secret in ("TICKET-TITLE", "TICKET-BODY", "SOURCE-TEXT", "ISSUE-TITLE", "ANSWER-TEXT",
                   "CLAIM-TEXT", "VERIFIER-REASON", "TRIAGE-JUSTIFICATION", "OLLAMA_LOG_PATH",
                   "models directory", "SUFFICIENCY-REASON", "Which OS"):
        assert secret not in text, secret
    assert data["sufficiency"] == {"sufficient": True, "raw_sufficient": True,
                                   "missing_information": 0}
    assert data["verifications"][1]["excluded_requests"] == 1
    assert data["decision"] == "answer" and data["triage"] == {"type": "question",
                                                               "priority": "P3"}
    assert data["drafts"][0]["problems"] == ["ungrounded_env_var"]
    assert data["verifications"][0]["problems"] == ["unsupported_claim"]
    assert data["sources"][0] == {"sid": "S1", "source_type": "doc", "url": "https://doc/faq",
                                  "score": 0.71, "chunk_id": "doc:docs/faq.mdx#3"}
    assert json.loads(json.dumps(result.to_dict(include_text=True)))["drafts"][0]["answer"]


def test_failed_result_serializes_without_message():
    result, _, _ = run([triage()], [QUERIES, enough(), LONG])
    data = result.to_dict(include_text=False)
    assert data["error"] == {"step": "draft_1", "type": "LLMError"}
    assert data["word_limit_rejected"] is True


# --- mode assistant : le brouillon n'est bloqué par aucun filtre LLM --------------------------


def assist(triage_out, pipeline_out, retriever=None):
    return run(triage_out, pipeline_out, retriever, mode="assistant")


@pytest.mark.parametrize(
    ("type_", "priority", "reason"),
    [("bug", "P0", "p0_priority"), ("feature", "P3", "feature_request")],
)
def test_assistant_p0_and_feature_give_no_draft(type_, priority, reason):
    result, llm, _ = assist([triage(type_, priority)], [])
    assert (result.status, result.reason, result.mode) == ("no_draft", reason, "assistant")
    assert llm.calls == [] and result.drafts == []


@pytest.mark.parametrize(
    ("triage_out", "pipeline_out", "retriever", "step", "reason"),
    [
        (["not json"], [], None, "triage", "llm_error"),
        ([triage()], ["not json"], None, "research", "llm_error"),
        ([triage()], [QUERIES], Retriever(InternalError("hnsw")), "research", "retrieval_error"),
        ([triage()], [QUERIES, enough(), "not json"], None, "draft_1", "llm_error"),
    ],
)
def test_assistant_technical_errors_before_or_during_drafting_give_no_draft(
        triage_out, pipeline_out, retriever, step, reason):
    result, _, _ = assist(triage_out, pipeline_out, retriever)
    assert (result.status, result.reason, result.decision) == ("no_draft", reason, "escalate")
    assert result.error["step"] == step and result.drafts == []


def test_assistant_drafts_even_if_sources_are_judged_insufficient():
    result, llm, _ = assist([triage()], [QUERIES, enough(False, ["MISSING-TEXT"]), GOOD,
                                         verdict()])
    assert result.status == "draft_ready" and result.decision == "escalate"
    assert result.sufficiency["sufficient"] is False  # avis conservé, sans bloquer
    assert len(result.drafts) == 1


def test_assistant_unsupported_claim_is_an_opinion_not_a_block_and_no_revision():
    result, llm, _ = assist([triage()], [QUERIES, enough(), GOOD, verdict(supported=False)])
    assert result.status == "draft_ready"
    assert result.verifications[0]["problems"][0]["reason"] == "unsupported_claim"
    assert len(result.drafts) == 1 and len(llm.calls) == 4


def test_assistant_code_alert_gives_warnings_with_reason_and_detail_without_revision():
    result, llm, _ = assist([triage()], [QUERIES, enough(), BAD, verdict()])
    assert (result.status, result.reason) == ("draft_with_warnings", "draft_with_warnings")
    assert result.drafts[0]["problems"] == [{"reason": "ungrounded_env_var",
                                             "detail": "OLLAMA_LOG_PATH"}]
    assert len(result.drafts) == 1 and len(llm.calls) == 4  # aucune nouvelle rédaction


def test_assistant_sufficiency_error_keeps_the_draft():
    result, _, _ = assist([triage()], [QUERIES, "not json", BAD, verdict()])
    assert result.status == "draft_with_warnings" and result.error is None
    assert result.sufficiency["unavailable"] is True
    assert "sufficiency" not in [s.name for s in result.steps]


def test_assistant_verifier_error_keeps_the_draft():
    result, _, _ = assist([triage()], [QUERIES, enough(), GOOD, "not json"])
    assert result.status == "draft_ready" and result.error is None
    assert result.verifications == [result.verifications[0]]
    assert result.verifications[0]["unavailable"] is True


def test_assistant_serialized_without_text():
    result, _, _ = assist([triage()], [QUERIES, "not json", BAD, "not json"])
    data = result.to_dict(include_text=False)
    text = json.dumps(data, ensure_ascii=False)
    for secret in ("TICKET-TITLE", "ANSWER-TEXT", "OLLAMA_LOG_PATH", "SOURCE-TEXT",
                   "not json", "Invalid", "message"):
        assert secret not in text, secret
    assert (data["mode"], data["status"]) == ("assistant", "draft_with_warnings")
    assert data["sufficiency"] == {"unavailable": True, "error_type": "LLMError"}
    assert data["verifications"] == [{"attempt": 1, "unavailable": True,
                                      "error_type": "LLMError"}]
    assert data["drafts"][0]["problems"] == ["ungrounded_env_var"]


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        run([triage()], [], mode="auto")
