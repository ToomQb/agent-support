"""Tests de l'agent de rédaction et de la vérification des citations (sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import (
    AnswerAgent,
    DraftAnswer,
    NumberedSource,
    Ticket,
    check_citations,
)
from agent_support.agents.answer import NO_SOURCES, cited_in_text
from agent_support.agents.triage import MAX_BODY_CHARS
from agent_support.llm import FakeLLMClient, LLMError
from agent_support.retrieval import Source

TICKET = Ticket(42, "Models fill my system drive", "Where are models stored?")
SOURCES = (
    NumberedSource("S1", Source("doc:docs/faq.mdx#3", "https://doc/faq#L10",
                                "Set OLLAMA_MODELS to change the models directory.", 0.71,
                                "doc", "FAQ > Where are models stored?")),
    NumberedSource("S2", Source("issue:100#0", "https://github.com/ollama/ollama/issues/100",
                                "Moved my models with OLLAMA_MODELS, works.", 0.55,
                                "issue", "#100 models on another drive")),
)


def draft(answer: str, cited: list[str]) -> str:
    return json.dumps({"answer": answer, "cited_source_ids": cited})


def run(output: str, sources=SOURCES, ticket=TICKET):
    llm = FakeLLMClient([output])
    return llm, AnswerAgent(llm).answer(ticket, sources)


def test_prompt_contains_ticket_and_numbered_sources():
    llm, _ = run(draft("Set OLLAMA_MODELS [S1].", ["S1"]))

    call = llm.calls[0]
    assert call.schema is DraftAnswer
    assert "Title: Models fill my system drive" in call.prompt
    assert "[S1] (doc) FAQ > Where are models stored? — https://doc/faq#L10" in call.prompt
    assert "Set OLLAMA_MODELS to change the models directory." in call.prompt
    assert "[S2] (issue) #100 models on another drive" in call.prompt
    assert "Use only information that is present in the sources" in call.system


def test_long_ticket_is_truncated_like_triage():
    long = Ticket(1, "t", "START " + "x" * (MAX_BODY_CHARS * 2) + " END-OF-BODY")
    llm, outcome = run(draft("No answer in the sources.", []), ticket=long)
    assert outcome.truncated
    assert "characters omitted" in llm.calls[0].prompt


def test_valid_citations_are_not_flagged():
    _, outcome = run(draft("Set OLLAMA_MODELS [S1]; another user did the same [S2].",
                           ["S1", "S2"]))
    assert not outcome.check.flagged
    assert outcome.check.unknown == ()
    assert outcome.draft.cited_source_ids == ["S1", "S2"]


@pytest.mark.parametrize(
    ("answer", "cited", "unknown"),
    [
        ("Set OLLAMA_MODELS [S1] or use a flag [S9].", ["S1"], ("S9",)),  # dans le texte
        ("Set OLLAMA_MODELS [S1].", ["S1", "S7"], ("S7",)),  # dans la liste
    ],
)
def test_unknown_citation_is_flagged(answer, cited, unknown):
    _, outcome = run(draft(answer, cited))
    assert outcome.check.flagged
    assert outcome.check.unknown == unknown


def test_list_and_text_mismatch_is_informative_only():
    d = DraftAnswer(answer="See [S1] and [S2].", cited_source_ids=["S1"])
    check = check_citations(d, SOURCES)
    assert not check.flagged
    assert check.not_listed == ("S2",)

    d = DraftAnswer(answer="See [S1].", cited_source_ids=["S1", "S2"])
    assert check_citations(d, SOURCES).not_in_text == ("S2",)


def test_citation_formats_in_text():
    assert cited_in_text("a [S1][S5] b [S2, S3] c [S4; S1] d S6 e [see S7]") == [
        "S1", "S5", "S2", "S3", "S4"
    ]


def test_no_sources_case():
    llm, outcome = run(draft("The sources do not cover this. Which Ollama version?", []),
                       sources=())
    assert NO_SOURCES in llm.calls[0].prompt
    assert not outcome.check.flagged


def test_any_citation_without_sources_is_flagged():
    _, outcome = run(draft("Use OLLAMA_MODELS [S1].", ["S1"]), sources=())
    assert outcome.check.unknown == ("S1",)


@pytest.mark.parametrize(
    "output",
    [
        draft("word " * 151, []),  # plus de 150 mots
        draft("Fine [S1].", ["source 1"]),  # identifiant mal formé
        draft("Fine [S1].", ["S0"]),
        draft("", []),
        json.dumps({"answer": "Fine."}),  # champ manquant
        "not json",
    ],
)
def test_invalid_output_raises_llm_error(output):
    with pytest.raises(LLMError):
        run(output)


def test_150_words_is_accepted():
    _, outcome = run(draft("word " * 150, []))
    assert len(outcome.draft.answer.split()) == 150


# --- nouvelle rédaction (étape 7) -----------------------------------------------------------


def test_revision_prompt_contains_previous_answer_and_problems():
    from agent_support.agents.answer import Revision

    llm = FakeLLMClient([draft("Set OLLAMA_MODELS [S1].", ["S1"])])
    revision = Revision("Set OLLAMA_LOG_PATH [S1].", ("OLLAMA_LOG_PATH does not appear.",))

    AnswerAgent(llm).answer(TICKET, SOURCES, revision=revision)

    call = llm.calls[0]
    assert "Your previous answer was:\n\nSet OLLAMA_LOG_PATH [S1]." in call.prompt
    assert "- OLLAMA_LOG_PATH does not appear." in call.prompt
    assert "[S1] (doc) FAQ > Where are models stored?" in call.prompt
    assert "Use only information that is present in the sources" in call.system


def test_first_draft_prompt_is_unchanged_without_revision():
    llm, _ = run(draft("Fine [S1].", ["S1"]))
    assert "previous answer" not in llm.calls[0].prompt
