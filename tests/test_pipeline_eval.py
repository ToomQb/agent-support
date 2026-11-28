"""Tests de la mesure du pipeline (résultats construits à la main, sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import Ticket
from agent_support.annotation import Annotation
from agent_support.pipeline import PipelineResult, StepUsage
from agent_support.pipeline_eval import (
    PipelineItem,
    build_summary,
    compute_metrics,
    run_pipeline,
    write_review,
    write_review_all,
)


def result(number, decision, reason, answer="ANSWER-TEXT", error=None) -> PipelineResult:
    r = PipelineResult(number, decision, reason,
                       triage={"type": "question", "priority": "P3",
                               "justification": "JUSTIFICATION-TEXT"},
                       queries=["QUERY-TEXT"],
                       sources=[{"sid": "S1", "source_type": "issue", "title": "#7 SOURCE-TITLE",
                                 "url": "https://github.com/ollama/ollama/issues/7", "score": 0.5,
                                 "chunk_id": "issue:7#0", "text": "SOURCE-TEXT"}],
                       error=error,
                       steps=[StepUsage("triage", "3b", 100, 10, 1.0),
                              StepUsage("draft_1", "7b", 1000, 50, 5.0)],
                       total_latency_s=6.0)
    if decision == "answer":
        r.drafts = [{"attempt": 1, "answer": answer, "cited_source_ids": ["S1"],
                     "problems": []}]
    return r


def item(number, escalate_expected, decision, reason, **kw) -> PipelineItem:
    ticket = Ticket(number, f"TICKET-TITLE-{number}", "TICKET-BODY")
    annotation = Annotation(number, "bug", 2, escalate=escalate_expected, note="NOTE-TEXT")
    return PipelineItem(ticket, annotation, result(number, decision, reason, **kw))


def make_items() -> list[PipelineItem]:
    """5 tickets : 2 justes, 1 réponse à tort, 2 escalades à tort."""
    return [
        item(1, False, "answer", "verified"),  # juste
        item(2, True, "escalate", "insufficient_sources"),  # juste
        item(3, True, "answer", "verified_after_revision"),  # réponse alors qu'escalade notée
        item(4, False, "escalate", "retrieval_error"),  # escalade à tort
        item(5, False, "escalate", "llm_error",
             error={"step": "draft_1", "type": "LLMError",
                    "message": "answer has 160 words, at most 150 allowed"}),
    ]


def test_metrics_on_hand_computed_case():
    m = compute_metrics(make_items())

    assert (m.accuracy.correct, m.accuracy.total) == (2, 5)
    assert m.matrix == {"answer": {"answer": 1, "escalate": 2},
                        "escalate": {"answer": 1, "escalate": 1}}
    assert (m.always_escalate.correct, m.never_escalate.correct) == (2, 3)
    assert m.answered_but_escalate_expected == (3,)
    assert m.escalated_but_answer_expected == (4, 5)
    assert m.reasons["retrieval_error"] == {"escalate": 0, "answer": 1}
    assert m.retrieval_errors == 1 and m.word_limit_rejections == 1
    rec = {k: (v.correct, v.total) for k, v in m.recalls.items()}
    assert rec == {"answer": (1, 3), "escalate": (1, 2)}
    assert m.to_dict()["balanced_accuracy"] == pytest.approx((1 / 3 + 1 / 2) / 2, abs=1e-4)
    assert m.input_tokens == {"median": 1100, "mean": 1100}
    assert m.steps["draft_1"]["latency_s"] == 5.0 and m.steps["triage"]["count"] == 5


def test_metrics_need_items():
    with pytest.raises(ValueError):
        compute_metrics([])


def test_run_pipeline_calls_process_for_each_ticket():
    pairs = [(Ticket(n, "t", "b"), Annotation(n, "bug", 2, escalate=False)) for n in (1, 2)]
    seen = []
    items = run_pipeline(pairs, lambda t: result(t.number, "answer", "verified"),
                         progress=lambda i, total, it: seen.append((i, total)))
    assert [i.ticket.number for i in items] == [1, 2] and seen == [(1, 2), (2, 2)]


def test_summary_contains_no_text():
    items = make_items()
    text = json.dumps(build_summary(items, compute_metrics(items), model="m"),
                      ensure_ascii=False)
    for secret in ("TICKET-TITLE", "TICKET-BODY", "ANSWER-TEXT", "SOURCE-TEXT",
                   "SOURCE-TITLE", "QUERY-TEXT", "JUSTIFICATION-TEXT", "NOTE-TEXT",
                   "160 words"):
        assert secret not in text, secret
    assert '"expected_escalate": true' in text


def test_review_file_lists_only_answered_tickets(tmp_path):
    path = tmp_path / "review" / "pipeline_dev.md"

    count = write_review(path, make_items(), "Revue")

    text = path.read_text(encoding="utf-8")
    assert count == 2
    assert "## #1 TICKET-TITLE-1" in text and "## #3 TICKET-TITLE-3" in text
    assert "#2 TICKET-TITLE" not in text and "#4 TICKET-TITLE" not in text
    assert "ANSWER-TEXT" in text
    assert "- S1 (issue) #7 SOURCE-TITLE — https://github.com/ollama/ollama/issues/7" in text
    for box in ("correcte et utile", "correcte mais incomplète", "fausse ou non fondée"):
        assert text.count(f"- [ ] {box}") == 2


# --- revue de tous les brouillons (--review-all) --------------------------------------------


def review_items() -> list[PipelineItem]:
    revised = item(10, False, "escalate", "unresolved_problems")
    revised.result.triage["type"] = "TRIAGE-TYPE"
    revised.result.drafts = [
        {"attempt": 1, "answer": "DRAFT-ONE", "cited_source_ids": ["S1"],
         "problems": [{"reason": "ungrounded_env_var", "detail": "CHECK-DETAIL"}]},
        {"attempt": 2, "answer": "DRAFT-TWO", "cited_source_ids": ["S1"], "problems": []},
    ]
    revised.result.verifications = [
        {"attempt": n, "sufficient": True, "reason": f"VERIFIER-REASON-{n}",
         "claims": [{"claim": f"CLAIM-{n}", "source_id": "S1", "supported": False}],
         "problems": [{"reason": "unsupported_claim", "detail": f"CLAIM-{n}"}]}
        for n in (1, 2)
    ]
    answered = item(11, True, "answer", "verified")
    answered.result.verifications = [{"attempt": 1, "sufficient": True, "reason": "OK-REASON",
                                      "claims": [], "problems": []}]
    p0 = item(12, True, "escalate", "p0_priority")  # aucun brouillon
    return [revised, answered, p0]


def test_review_all_lists_every_drafted_ticket(tmp_path):
    path = tmp_path / "review" / "pipeline_dev_all.md"

    count = write_review_all(path, review_items(), "Revue")

    text = path.read_text(encoding="utf-8")
    top, _, bottom = text.partition("\n---\n")
    assert count == 2
    assert "## #10 TICKET-TITLE-10" in top and "## #11 TICKET-TITLE-11" in top
    assert "## #12" not in text and "#12 (p0_priority)" in top  # listé en tête seulement
    assert "Ton annotation : bug, escalade non ; note : NOTE-TEXT" in top
    assert "- QUERY-TEXT" in top
    assert "**S1** (issue) #7 SOURCE-TITLE — https://github.com/ollama/ollama/issues/7" in top
    assert "> SOURCE-TEXT" in top
    assert "**Brouillon 1**" in top and "> DRAFT-ONE" in top and "> DRAFT-TWO" in top
    sources_box = "Les sources contiennent la réponse : [ ] oui  [ ] partiellement  [ ] non"
    assert top.count(sources_box) == 2
    assert "Brouillon 2 fidèle aux sources : [ ] oui  [ ] non" in top
    assert top.count("[ ] oui  [ ] non") == 6  # 4 pour #10 (2 brouillons), 2 pour #11
    assert "ne pas lire avant d'avoir coché" in bottom


def test_review_all_puts_system_verdicts_only_after_separator(tmp_path):
    path = tmp_path / "all.md"
    write_review_all(path, review_items(), "Revue")
    top, sep, bottom = path.read_text(encoding="utf-8").partition("\n---\n")

    assert sep
    for verdict in ("VERIFIER-REASON-1", "VERIFIER-REASON-2", "CLAIM-1", "OK-REASON",
                    "unresolved_problems", "verified", "TRIAGE-TYPE", "CHECK-DETAIL",
                    "sufficient=", "NON soutenue", "Décision"):
        assert verdict not in top, verdict
        assert verdict in bottom, verdict
