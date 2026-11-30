"""Tests de l'agent de suffisance (FakeLLMClient, sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import NumberedSource, Ticket
from agent_support.agents.prompts import load_prompt
from agent_support.agents.sufficiency import SufficiencyAgent, SufficiencyResult
from agent_support.agents.triage import MAX_BODY_CHARS
from agent_support.llm import FakeLLMClient, LLMError
from agent_support.retrieval import Source

SOURCES = (
    NumberedSource("S1", Source("doc:docs/faq.mdx#3", "https://doc/faq",
                                "SOURCE-TEXT Set OLLAMA_MODELS to change the models directory.",
                                0.7, "doc", "FAQ > Where are models stored?")),
)
TICKET = Ticket(98765, "TICKET-TITLE models fill my drive", "TICKET-BODY my disk is full.")


def output(missing=(), sufficient=True, reason="REASON") -> str:
    return json.dumps({"missing_information": list(missing), "sufficient": sufficient,
                       "reason": reason})


def run(out: str, ticket: Ticket = TICKET):
    llm = FakeLLMClient([out])
    return llm, SufficiencyAgent(llm).assess(ticket, SOURCES)


def test_prompt_contains_ticket_and_sources_but_no_answer_nor_number():
    llm, outcome = run(output())

    call = llm.calls[0]
    assert call.schema is SufficiencyResult
    assert "Issue title: TICKET-TITLE models fill my drive" in call.prompt
    assert "TICKET-BODY" in call.prompt and "SOURCE-TEXT" in call.prompt
    assert "[S1] (doc) FAQ > Where are models stored?" in call.prompt
    assert "Answer" not in call.prompt and "answer to check" not in call.prompt.lower()
    assert "98765" not in call.prompt + call.system
    assert "Never use your own knowledge" in call.system
    assert outcome.sufficient and outcome.raw_sufficient


def test_system_prompt_has_no_example_and_no_ticket_number():
    system = load_prompt("sufficiency_system")
    assert "for example" not in system.lower() and "#1" not in system


def test_long_ticket_is_truncated_like_triage():
    llm, outcome = run(output(), ticket=Ticket(1, "t", "x" * (MAX_BODY_CHARS * 2)))
    assert outcome.truncated and "characters omitted" in llm.calls[0].prompt


def test_schema_puts_analysis_before_verdict():
    assert list(SufficiencyResult.model_fields) == ["missing_information", "sufficient",
                                                    "reason"]


def test_missing_information_makes_it_insufficient_even_if_model_says_true():
    _, outcome = run(output(missing=["the version"], sufficient=True))
    assert outcome.raw_sufficient and not outcome.sufficient


def test_insufficient():
    _, outcome = run(output(missing=["logs"], sufficient=False))
    assert not outcome.raw_sufficient and not outcome.sufficient


@pytest.mark.parametrize(
    "out",
    [
        json.dumps({"missing_information": [], "sufficient": True}),  # raison manquante
        output(missing=["m"] * 6),  # trop d'éléments
        output(missing=[""]),
        output(reason=""),
        "not json",
    ],
)
def test_invalid_output_raises_llm_error(out):
    with pytest.raises(LLMError):
        run(out)
