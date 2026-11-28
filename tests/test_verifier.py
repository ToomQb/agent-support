"""Tests de l'agent de vérification (FakeLLMClient, sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import DraftAnswer, NumberedSource, Ticket
from agent_support.agents.checks import Problem
from agent_support.agents.triage import MAX_BODY_CHARS
from agent_support.agents.verifier import VerifierAgent, VerifierResult, assess
from agent_support.llm import FakeLLMClient, LLMError
from agent_support.retrieval import Source

SOURCES = (
    NumberedSource("S1", Source("doc:docs/faq.mdx#3", "https://doc/faq",
                                "Set OLLAMA_MODELS to change the models directory.", 0.7,
                                "doc", "FAQ > Where are models stored?")),
)
TICKET = Ticket(42, "Models fill my drive", "TICKET-BODY my disk is full.")
DRAFT = DraftAnswer(answer="Set OLLAMA_MODELS to move them [S1].", cited_source_ids=["S1"])


def verdict(claims, sufficient=True, reason="ok") -> str:
    return json.dumps({"claims": claims, "sufficient": sufficient, "reason": reason})


def claim(text="Set OLLAMA_MODELS.", source_id="S1", supported=True) -> dict:
    return {"claim": text, "source_id": source_id, "supported": supported}


def run(output: str, draft: DraftAnswer = DRAFT, ticket: Ticket = TICKET):
    llm = FakeLLMClient([output])
    return llm, VerifierAgent(llm).verify(ticket, SOURCES, draft)


def test_prompt_contains_ticket_sources_and_answer():
    llm, outcome = run(verdict([claim()]))

    call = llm.calls[0]
    assert call.schema is VerifierResult
    assert "Issue title: Models fill my drive" in call.prompt
    assert "TICKET-BODY" in call.prompt
    assert "[S1] (doc) FAQ > Where are models stored?" in call.prompt
    assert "Answer to check:\n\nSet OLLAMA_MODELS to move them [S1]." in call.prompt
    assert "Never use your own knowledge" in call.system
    assert outcome.problems == () and outcome.sufficient


def test_long_ticket_is_truncated_like_triage():
    long = Ticket(1, "t", "x" * (MAX_BODY_CHARS * 2))
    llm, outcome = run(verdict([claim()]), ticket=long)
    assert outcome.truncated and "characters omitted" in llm.calls[0].prompt


def test_schema_puts_analysis_before_verdict():
    assert list(VerifierResult.model_fields) == ["claims", "sufficient", "reason"]


@pytest.mark.parametrize(
    "bad",
    [
        claim(supported=False),
        claim(source_id=None, supported=True),  # « soutenue » sans source
        claim(source_id="S7", supported=True),  # source inexistante
    ],
)
def test_unsupported_claims_after_normalization(bad):
    _, outcome = run(verdict([claim(), {**bad, "claim": "BAD CLAIM"}]))
    assert outcome.problems == (Problem("unsupported_claim", "BAD CLAIM"),)


def test_empty_claims_on_a_technical_answer_is_a_problem():
    _, outcome = run(verdict([]))
    assert outcome.problems == (Problem("verifier_no_claims"),)


def test_empty_claims_on_a_request_for_information_is_fine():
    ask = DraftAnswer(answer="Which version do you use? Please share the logs.",
                      cited_source_ids=[])
    assert assess(VerifierResult(claims=[], sufficient=False, reason="r"), ask, SOURCES) == ()


def test_insufficient_sources_is_reported_not_a_problem():
    _, outcome = run(verdict([claim()], sufficient=False))
    assert not outcome.sufficient and outcome.problems == ()


@pytest.mark.parametrize(
    "output",
    [
        json.dumps({"claims": [], "sufficient": True}),  # raison manquante
        verdict([claim(source_id="source 1")]),  # identifiant mal formé
        verdict([claim()] * 13),  # trop d'affirmations
        verdict([claim()], reason=""),
        "not json",
    ],
)
def test_invalid_output_raises_llm_error(output):
    with pytest.raises(LLMError):
        run(output)
