"""Tests des contrôles en code de la réponse rédigée (cas construits, sans réseau)."""

from __future__ import annotations

import pytest

from agent_support.agents import DraftAnswer, NumberedSource, Ticket
from agent_support.agents.checks import CHECK_REASONS, Problem, has_technical_marker, run_checks
from agent_support.retrieval import Source

SOURCES = (
    NumberedSource("S1", Source("doc:docs/faq.mdx#3", "https://doc/faq", "Set OLLAMA_MODELS to "
                                "change the models directory, then run `ollama serve`.", 0.7,
                                "doc", "FAQ > Where are models stored?")),
    NumberedSource("S2", Source("issue:100#0", "https://github.com/ollama/ollama/issues/100",
                                "Moving models with OLLAMA_MODELS worked for me.", 0.5,
                                "issue", "#100 models on another drive")),
)
TICKET = Ticket(42, "Models fill my drive", "I ran `ollama pull llama3` and my disk is full.")


def check(answer: str, cited: list[str] | None = None, ticket: Ticket = TICKET) -> list[Problem]:
    return run_checks(DraftAnswer(answer=answer, cited_source_ids=cited or []), SOURCES, ticket)


def reasons(problems: list[Problem]) -> list[str]:
    return [p.reason for p in problems]


def test_faithful_answer_has_no_problem():
    answer = "Set OLLAMA_MODELS to change the models directory [S1], then run `ollama serve` [S1]."
    assert check(answer, ["S1"]) == []


def test_invented_env_var_is_flagged():
    problems = check("Set OLLAMA_LOG_PATH to find the logs [S1].", ["S1"])
    assert problems == [Problem("ungrounded_env_var", "OLLAMA_LOG_PATH")]


def test_env_var_alone_in_backticks_is_reported_once():
    assert reasons(check("Set `OLLAMA_FOO_PATH` [S1].", ["S1"])) == ["ungrounded_env_var"]


def test_invented_command_is_flagged():
    problems = check("Run `ollama doctor --fix` [S1].", ["S1"])
    assert problems == [Problem("ungrounded_code", "ollama doctor --fix")]


def test_command_from_the_ticket_is_allowed():
    assert check("You ran `ollama pull llama3`; set OLLAMA_MODELS [S1].", ["S1"]) == []


def test_comparison_is_case_sensitive():
    assert reasons(check("Set `ollama_models` [S1].", ["S1"])) == ["ungrounded_code"]


def test_spaces_are_normalized():
    assert check("Run `ollama   serve` [S1].", ["S1"]) == []


def test_fenced_code_block_is_checked():
    answer = "Try this [S1]:\n```\nollama serve --debug\n```"
    assert check(answer, ["S1"]) == [Problem("ungrounded_code", "ollama serve --debug")]


def test_invented_ticket_number_is_flagged_and_source_issue_is_allowed():
    problems = check("A similar report exists in #100 [S2] and in #99999.", ["S2"])
    assert problems == [Problem("unknown_ticket_number", "99999")]


def test_ticket_number_of_the_ticket_itself_is_not_a_source():
    assert reasons(check("As described in #42, see [S1].", ["S1"])) == ["unknown_ticket_number"]


def test_ticket_text_does_not_ground_ticket_numbers():
    ticket = Ticket(42, "Same as #555", "See #555.")
    assert reasons(check("See #555 [S1].", ["S1"], ticket)) == ["unknown_ticket_number"]


def test_empty_answer():
    assert check("   ") == [Problem("empty_answer")]


def test_uncited_technical_answer_is_flagged():
    assert reasons(check("Set OLLAMA_MODELS to move the models.")) == ["uncited_technical_claim"]
    assert reasons(check("Upgrade to 0.5.1 to fix it.")) == ["uncited_technical_claim"]


def test_request_for_information_without_citation_is_accepted():
    answer = ("The sources do not cover this problem. Which operating system and GPU do you "
              "use? Please share the server logs.")
    assert check(answer) == []


def test_common_uppercase_words_are_not_env_vars():
    assert check("The GPU is not used by the API [S1].", ["S1"]) == []


def test_unknown_source_id_is_flagged():
    assert reasons(check("See [S1] and [S9].", ["S1"])) == ["invalid_citation"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Run `ollama ps`.", True),
        ("Set CUDA_VISIBLE_DEVICES.", True),
        ("See https://ollama.com.", True),
        ("Since 0.5 it works.", True),
        ("Use ollama run llama3.", True),
        ("Please send your logs.", False),
        ("ollama is great.", False),
    ],
)
def test_technical_markers(text, expected):
    assert has_technical_marker(text) is expected


def test_every_problem_describes_itself_in_english():
    for reason in CHECK_REASONS:
        assert Problem(reason, "X").describe()
    assert "OLLAMA_FOO" in Problem("ungrounded_env_var", "OLLAMA_FOO").describe()
