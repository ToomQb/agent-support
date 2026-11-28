"""Les cas du test de fumée du vérificateur sont valides et cohérents avec les contrôles en code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agent_support.agents.checks import CHECK_REASONS, run_checks
from agent_support.verifier_cases import load_cases

CASES = load_cases(Path(__file__).parents[1] / "eval" / "verifier_cases.jsonl")


def test_ten_cases_covering_both_outcomes():
    assert len(CASES) == 10 and len({c.id for c in CASES}) == 10
    assert sum(c.expected["unsupported"] for c in CASES) == 5
    assert sum(not c.expected["sufficient"] for c in CASES) == 3


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_expected_code_checks_match_the_code(case):
    assert set(case.expected["checks"]) <= set(CHECK_REASONS)
    got = sorted({p.reason for p in run_checks(case.draft, case.sources, case.ticket)})
    assert got == sorted(case.expected["checks"])


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_cited_ids_exist(case):
    assert set(case.draft.cited_source_ids) <= {s.sid for s in case.sources}


def test_cases_use_only_fake_issue_numbers():
    # Numéros fictifs à 3 chiffres : aucun ticket réel d'ollama/ollama du corpus (5 chiffres).
    for case in CASES:
        text = case.ticket.title + case.ticket.body + case.draft.answer
        text += "".join(s.title + s.text for s in case.sources)
        assert not re.search(r"#\d{4,}", text), case.id
