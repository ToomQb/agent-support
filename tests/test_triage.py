"""Tests de l'agent de triage (FakeLLMClient), plus une intégration réelle marquée `ollama`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import ollama
import pytest

from agent_support.agents import Ticket, TriageAgent, TriageResult, build_prompt
from agent_support.agents.prompts import load_prompt
from agent_support.agents.triage import BODY_HEAD_CHARS, MAX_BODY_CHARS, prepare_body
from agent_support.llm import FakeLLMClient, LLMError, OllamaClient

VALID = TriageResult(justification="The app crashes at startup.", type="bug", priority="P1")

ISSUE = {
    "number": 7,
    "title": "Crash when loading llama3",
    "body": "Ollama crashes with a segfault when I run `ollama run llama3`.",
    "labels": ["LABEL-SECRET"],
    "state_reason": "STATE-SECRET",
    "comments": [{"author": "rick", "body": "COMMENT-SECRET"}],
}


def triage(issue: dict, responses: list) -> tuple[FakeLLMClient, Any]:
    llm = FakeLLMClient(responses)
    outcome = TriageAgent(llm).triage(Ticket.from_issue(issue))
    return llm, outcome


# --- prompt --------------------------------------------------------------------------------


def test_prompt_contains_title_and_body_and_definitions():
    llm, _ = triage(ISSUE, [VALID])

    call = llm.calls[0]
    assert "Title: Crash when loading llama3" in call.prompt
    assert "segfault when I run `ollama run llama3`" in call.prompt
    assert call.schema is TriageResult
    for definition in ("bug:", "question:", "feature:", "P0:", "P3:", "main problem"):
        assert definition in call.system


PROMPT_NAMES = sorted(
    p.stem for p in (Path(__file__).parents[1] / "src/agent_support/agents/prompts").glob("*.md")
)


def test_all_prompt_files_are_checked():
    assert {"triage_system", "research_system", "answer_system", "answer_user"} <= set(
        PROMPT_NAMES
    )


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_prompts_cite_no_ticket_number(name):
    # Règles générales seulement : un numéro trahirait une règle taillée pour un ticket du jeu.
    assert not re.search(r"#\d+", load_prompt(name))


def test_prompt_examples_follow_schema_and_rules():
    # Les exemples sont facultatifs (v2 : aucun ; v3 : un par type, tag prompt-v3).
    system = load_prompt("triage_system")
    answers = re.findall(r"^Answer: (\{.*\})$", system, re.MULTILINE)
    if "## Examples" not in system:
        assert not answers
        return
    assert answers, "section Examples sans ligne « Answer: {...} » lisible"
    examples = [TriageResult.model_validate_json(a) for a in answers]

    assert sorted(e.type for e in examples) == ["bug", "feature", "question"]
    for e in examples:
        if e.type in ("question", "feature"):
            assert e.priority == "P3"  # règle « question ou feature -> P3 »
    for a in answers:  # justification en premier, comme le schéma
        assert a.startswith('{"justification"')


def test_only_title_and_body_reach_the_llm():
    llm, _ = triage(ISSUE, [VALID])
    sent = llm.calls[0].prompt + llm.calls[0].system
    for secret in ("LABEL-SECRET", "STATE-SECRET", "COMMENT-SECRET"):
        assert secret not in sent


def test_braces_and_dollars_in_body_do_not_break_template():
    issue = {**ISSUE, "body": 'Config: {"num_ctx": 4096} costs $5 and $title stays literal'}
    llm, _ = triage(issue, [VALID])
    assert '{"num_ctx": 4096} costs $5 and $title stays literal' in llm.calls[0].prompt


def test_empty_body_is_explicit():
    llm, _ = triage({"number": 1, "title": "Help", "body": None}, [VALID])
    assert "Body:\n(empty)" in llm.calls[0].prompt


# --- sortie --------------------------------------------------------------------------------


def test_valid_output_is_parsed():
    _, outcome = triage(ISSUE, [VALID])

    assert outcome.result == VALID
    assert outcome.result.priority_level == 1
    assert outcome.truncated is False
    assert outcome.usage.output_tokens > 0


@pytest.mark.parametrize(
    "bad_output",
    [
        "not json",
        '{"justification": "x", "type": "incident", "priority": "P1"}',
        '{"justification": "x", "type": "bug", "priority": "P4"}',
        '{"justification": "x", "type": "bug", "priority": 1}',
        '{"justification": "", "type": "bug", "priority": "P1"}',
        '{"justification": "x", "type": "bug", "priority": "P1", "labels": ["bug"]}',
    ],
)
def test_invalid_output_raises_llm_error(bad_output):
    with pytest.raises(LLMError):
        triage(ISSUE, [bad_output])


# --- tickets longs -------------------------------------------------------------------------


def test_long_ticket_is_truncated_keeping_start_and_end():
    body = "START " + "word " * 3000 + " END-OF-BODY"
    llm, outcome = triage({**ISSUE, "body": body}, [VALID])

    prompt = llm.calls[0].prompt
    assert outcome.truncated is True
    assert "START" in prompt and "END-OF-BODY" in prompt
    assert "characters omitted" in prompt
    assert len(prompt) < MAX_BODY_CHARS + 500


def test_long_logs_are_truncated_before_the_body_limit():
    log = "\n".join(f"time=2026-10-01T12:00:{i:02d}Z level=INFO msg=step{i}" for i in range(200))
    text, truncated = prepare_body(f"It crashes:\n```\n{log}\n```\nAny idea?")

    assert truncated is True
    assert len(text) < 1500  # le bloc de logs est réduit, pas besoin du plafond global
    assert "characters omitted" not in text
    assert "Any idea?" in text


def test_short_body_is_untouched():
    assert prepare_body("Just a question.") == ("Just a question.", False)


def test_head_is_kept_up_to_its_budget():
    text, _ = prepare_body("a" * BODY_HEAD_CHARS + "b" * 10_000)
    assert text.startswith("a" * BODY_HEAD_CHARS)


# --- ordre des champs du schéma ----------------------------------------------------------


def test_schema_puts_justification_first():
    assert list(TriageResult.model_json_schema()["properties"]) == [
        "justification", "type", "priority",
    ]


def test_field_order_is_preserved_in_format_sent_to_ollama():
    calls: list[dict[str, Any]] = []

    class Stub:
        def chat(self, **kwargs: Any) -> ollama.ChatResponse:
            calls.append(kwargs)
            return ollama.ChatResponse(
                model="qwen2.5:3b",
                message=ollama.Message(role="assistant", content=VALID.model_dump_json()),
                prompt_eval_count=1,
                eval_count=1,
            )

    TriageAgent(OllamaClient(client=Stub())).triage(Ticket.from_issue(ISSUE))

    sent_format = calls[0]["format"]
    assert list(sent_format["properties"]) == ["justification", "type", "priority"]
    serialized = json.dumps(sent_format)  # ce qui part réellement dans la requête HTTP
    assert serialized.index('"justification"') < serialized.index('"type"') < serialized.index(
        '"priority"'
    )


def test_build_prompt_is_deterministic():
    assert build_prompt(Ticket.from_issue(ISSUE)) == build_prompt(Ticket.from_issue(ISSUE))


# --- intégration réelle (qwen2.5:3b) ------------------------------------------------------

RAW_ISSUES = Path(__file__).resolve().parent.parent / "data" / "raw" / "issues"

# Issues INDEXÉES (jamais d'évaluation), de nature nette. Le texte reste dans data/raw
# (non versionné) : seul le numéro figure ici. On vérifie le type, pas la priorité
# (trop subjective pour un test automatique).
KNOWN_ISSUES = {
    16885: "bug",  # « ollama launch <cloud-model> panics … »
    # #16800 (« Make truncation configurable ») a été écarté : il décrit aussi un
    # changement de comportement après une mise à jour, donc « bug » se défend.
    16714: "feature",  # « Ollama Cloud - Prompt Cache Support » : demande explicite
    18091: "question",  # « Does Ollama Qwen3.8-27B use reasoning xhigh? … how to set it? »
}


@pytest.mark.ollama
@pytest.mark.parametrize(("number", "expected_type"), KNOWN_ISSUES.items())
def test_real_triage_on_known_issues(number, expected_type):
    path = RAW_ISSUES / f"{number}.json"
    if not path.exists():
        pytest.skip("data/raw absent : lancer scripts/download_data.py")
    issue = json.loads(path.read_text(encoding="utf-8"))

    outcome = TriageAgent(OllamaClient()).triage(Ticket.from_issue(issue))

    assert outcome.result.type == expected_type, outcome.result.justification
    assert outcome.result.priority in {"P0", "P1", "P2", "P3"}
