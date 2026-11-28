"""Tests de la politique d'escalade (fonctions pures)."""

from __future__ import annotations

import inspect

import pytest

from agent_support.agents import TriageResult
from agent_support.agents.checks import Problem
from agent_support.agents.escalation import (
    ESCALATION_REASONS,
    Verdict,
    after_verification,
    before_drafting,
    escalate,
)

PROBLEM = (Problem("ungrounded_env_var", "OLLAMA_FOO"),)


def triage(type_: str, priority: str) -> TriageResult:
    return TriageResult(justification="j", type=type_, priority=priority)


@pytest.mark.parametrize(
    ("type_", "priority", "expected"),
    [
        ("bug", "P0", escalate("p0_priority")),
        ("feature", "P0", escalate("p0_priority")),  # P0 d'abord
        ("feature", "P3", escalate("feature_request")),
        ("bug", "P1", None),
        ("question", "P3", None),
    ],
)
def test_before_drafting(type_, priority, expected):
    assert before_drafting(triage(type_, priority)) == expected


@pytest.mark.parametrize(
    ("problems", "sufficient", "attempt", "expected"),
    [
        ((), True, 1, Verdict("answer", "verified")),
        ((), True, 2, Verdict("answer", "verified_after_revision")),
        (PROBLEM, True, 1, "revise"),  # une nouvelle rédaction
        (PROBLEM, True, 2, escalate("unresolved_problems")),  # le problème persiste
        ((), False, 1, escalate("insufficient_sources")),  # pas de nouvelle rédaction
        (PROBLEM, False, 1, escalate("insufficient_sources")),
        ((), False, 2, escalate("insufficient_sources")),
    ],
)
def test_after_verification(problems, sufficient, attempt, expected):
    assert after_verification(problems, sufficient, attempt) == expected


def test_invalid_attempt():
    with pytest.raises(ValueError):
        after_verification((), True, 0)


def test_reasons_are_a_closed_list():
    assert set(ESCALATION_REASONS) == {
        "p0_priority", "feature_request", "insufficient_sources",
        "unresolved_problems", "llm_error", "retrieval_error",
    }
    with pytest.raises(ValueError):
        Verdict("escalate", "low_score")
    with pytest.raises(ValueError):
        Verdict("answer", "p0_priority")


def test_retrieval_score_is_not_an_input_of_the_policy():
    for function in (before_drafting, after_verification):
        assert "score" not in inspect.signature(function).parameters
