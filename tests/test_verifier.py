"""Tests de l'agent de vérification (FakeLLMClient, sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import DraftAnswer, NumberedSource, Ticket
from agent_support.agents.checks import Problem
from agent_support.agents.triage import MAX_BODY_CHARS
from agent_support.agents.verifier import (
    VerifierAgent,
    VerifierResult,
    assess,
    is_request,
    split_requests,
)
from agent_support.llm import FakeLLMClient, LLMError
from agent_support.retrieval import Source

SOURCES = (
    NumberedSource("S1", Source("doc:docs/faq.mdx#3", "https://doc/faq",
                                "Set OLLAMA_MODELS to change the models directory.", 0.7,
                                "doc", "FAQ > Where are models stored?")),
)
TICKET = Ticket(42, "Models fill my drive", "TICKET-BODY my disk is full.")
DRAFT = DraftAnswer(answer="Set OLLAMA_MODELS to move them [S1].", cited_source_ids=["S1"])


def verdict(claims, reason="ok") -> str:
    return json.dumps({"claims": claims, "reason": reason})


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
    assert outcome.problems == () and outcome.called and outcome.excluded == ()


def test_long_ticket_is_truncated_like_triage():
    long = Ticket(1, "t", "x" * (MAX_BODY_CHARS * 2))
    llm, outcome = run(verdict([claim()]), ticket=long)
    assert outcome.truncated and "characters omitted" in llm.calls[0].prompt


def test_schema_puts_analysis_before_verdict():
    assert list(VerifierResult.model_fields) == ["claims", "reason"]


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
    assert assess(VerifierResult(claims=[], reason="r"), ask.answer, SOURCES) == ()


def test_verifier_prompt_no_longer_asks_for_sufficiency():
    llm, _ = run(verdict([claim()]))
    assert "sufficient" not in llm.calls[0].system


# --- demandes d'informations écartées avant le vérificateur ----------------------------------


@pytest.mark.parametrize(
    "sentence",
    ["Which version do you use?", "Which version? [S1]", "Could you share the logs.",
     "can you run ollama -v.", "PLEASE SHARE the output.", "Please provide your OS.",
     "Please send the server log.", "- Which GPU is it?", "**Which GPU is it?**"],
)
def test_requests_for_information(sentence):
    assert is_request(sentence)


@pytest.mark.parametrize(
    "sentence",
    ["Set OLLAMA_MODELS [S1].", "Please restart the server.", "You can set it [S1].",
     "Version 0.3.1 fixed it."],
)
def test_statements_are_not_requests(sentence):
    assert not is_request(sentence)


def test_split_requests_keeps_statements_and_line_structure():
    answer = ("Set OLLAMA_MODELS to move them [S1]. Which OS do you use? [S1]\n"
              "1. Could you share the logs?\n"
              "2. Version 0.3.1 fixed it [S1].")
    kept, requests = split_requests(answer)
    assert kept == "Set OLLAMA_MODELS to move them [S1].\nVersion 0.3.1 fixed it [S1]."
    assert requests == ("Which OS do you use? [S1]", "Could you share the logs?")


def test_verifier_receives_text_without_requests():
    draft = DraftAnswer(answer="Set OLLAMA_MODELS [S1]. Which OS do you use?",
                        cited_source_ids=["S1"])
    llm, outcome = run(verdict([claim()]), draft=draft)
    assert "Which OS" not in llm.calls[0].prompt
    assert outcome.excluded == ("Which OS do you use?",)


def test_only_requests_means_no_llm_call_and_no_problem():
    draft = DraftAnswer(answer="Which version do you use? Please share the logs.",
                        cited_source_ids=[])
    llm = FakeLLMClient([])
    outcome = VerifierAgent(llm).verify(TICKET, SOURCES, draft)
    assert llm.calls == [] and not outcome.called and outcome.problems == ()
    assert len(outcome.excluded) == 2 and outcome.usage.input_tokens == 0


def test_no_claims_check_uses_the_checked_text():
    draft = DraftAnswer(answer="Which version? Could you share the `ollama -v` output?",
                        cited_source_ids=[])
    llm = FakeLLMClient([])
    assert VerifierAgent(llm).verify(TICKET, SOURCES, draft).problems == ()


@pytest.mark.parametrize(
    "output",
    [
        json.dumps({"claims": []}),  # raison manquante
        json.dumps({"claims": [], "sufficient": True, "reason": "r"}),  # champ retiré
        verdict([claim(source_id="source 1")]),  # identifiant mal formé
        verdict([claim()] * 13),  # trop d'affirmations
        verdict([claim()], reason=""),
        "not json",
    ],
)
def test_invalid_output_raises_llm_error(output):
    with pytest.raises(LLMError):
        run(output)
