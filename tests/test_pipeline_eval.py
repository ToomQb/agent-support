"""Tests de la mesure du pipeline (résultats construits à la main, sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import Ticket
from agent_support.annotation import Annotation
from agent_support.pipeline import PipelineResult, StepUsage
from agent_support.pipeline_eval import (
    PipelineItem,
    build_run,
    build_summary,
    compute_assistant_metrics,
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
        {"attempt": n, "called": True, "excluded_requests": [f"REQUEST-{n}?"],
         "reason": f"VERIFIER-REASON-{n}",
         "claims": [{"claim": f"CLAIM-{n}", "source_id": "S1", "supported": False}],
         "problems": [{"reason": "unsupported_claim", "detail": f"CLAIM-{n}"}]}
        for n in (1, 2)
    ]
    answered = item(11, True, "answer", "verified")
    revised.result.sufficiency = {"missing_information": ["MISSING-INFO"], "sufficient": True,
                                  "raw_sufficient": True, "reason": "SUFF-REASON"}
    answered.result.verifications = [{"attempt": 1, "called": True, "excluded_requests": [],
                                      "reason": "OK-REASON", "claims": [], "problems": []}]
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
                    "sufficient=", "NON soutenue", "Décision", "SUFF-REASON", "MISSING-INFO",
                    "REQUEST-1?"):
        assert verdict not in top, verdict
        assert verdict in bottom, verdict


def test_full_run_keeps_text_but_summary_does_not():
    items = make_items()
    run = json.dumps(build_run(items, model="m"), ensure_ascii=False)
    assert "TICKET-TITLE-1" in run and "ANSWER-TEXT" in run and "SOURCE-TEXT" in run
    summary = json.dumps(build_summary(items, compute_metrics(items)), ensure_ascii=False)
    assert "TICKET-TITLE" not in summary and "ANSWER-TEXT" not in summary


# --- mode assistant ---------------------------------------------------------------------------


def assisted(number, escalate_expected, status, reason=None, alerts=(), sufficiency=True,
             verifier="ok") -> PipelineItem:
    r = result(number, "escalate", reason or status)
    r.mode, r.status = "assistant", status
    if status != "no_draft":
        r.drafts = [{"attempt": 1, "answer": "ANSWER-TEXT", "cited_source_ids": ["S1"],
                     "problems": [{"reason": a, "detail": "DETAIL-TEXT"} for a in alerts]}]
        r.sufficiency = ({"unavailable": True, "error_type": "LLMError", "message": "MSG"}
                         if sufficiency is None else
                         {"missing_information": [], "sufficient": sufficiency,
                          "raw_sufficient": sufficiency, "reason": "SUFF-REASON"})
        r.verifications = [
            {"attempt": 1, "unavailable": True, "error_type": "LLMError", "message": "MSG"}
            if verifier is None else
            {"attempt": 1, "called": True, "excluded_requests": [], "reason": "V-REASON",
             "claims": [], "problems": [{"reason": "unsupported_claim", "detail": "C"}]
             if verifier == "bad" else []}]
    ticket = Ticket(number, f"TICKET-TITLE-{number}", "TICKET-BODY")
    return PipelineItem(ticket, Annotation(number, "bug", 2, escalate=escalate_expected), r)


def assistant_items() -> list[PipelineItem]:
    return [
        assisted(1, False, "draft_ready"),
        assisted(2, False, "draft_with_warnings", alerts=["ungrounded_env_var",
                                                          "ungrounded_code"], verifier="bad"),
        assisted(3, True, "draft_with_warnings", alerts=["ungrounded_env_var"],
                 sufficiency=False),
        assisted(4, True, "draft_ready", sufficiency=None, verifier=None),
        assisted(5, True, "no_draft", reason="p0_priority"),
    ]


def test_assistant_metrics_on_hand_computed_case():
    m = compute_assistant_metrics(assistant_items())
    assert m.statuses == {"no_draft": 1, "draft_ready": 2, "draft_with_warnings": 2}
    assert m.statuses_by_annotation == {
        "escalate": {"no_draft": 1, "draft_ready": 1, "draft_with_warnings": 1},
        "answer": {"no_draft": 0, "draft_ready": 1, "draft_with_warnings": 1}}
    assert m.no_draft_reasons == {"p0_priority": 1} and m.drafts == 4
    assert m.drafts_with_alerts == [2, 3]
    assert m.alerts_by_reason == {"ungrounded_code": [2], "ungrounded_env_var": [2, 3]}
    assert m.sufficiency == {"sufficient": [1, 2], "not_sufficient": [3], "unavailable": [4]}
    assert m.verifier == {"unsupported_claim": [2], "no_problem": [1, 3], "unavailable": [4]}


def test_assistant_summary_has_no_text():
    items = assistant_items()
    text = json.dumps(build_summary(items, compute_assistant_metrics(items)),
                      ensure_ascii=False)
    for secret in ("TICKET-TITLE", "ANSWER-TEXT", "DETAIL-TEXT", "SUFF-REASON", "V-REASON",
                   "MSG"):
        assert secret not in text, secret


def test_assistant_review_file_shows_status_only_after_separator(tmp_path):
    path = tmp_path / "assistant.md"
    assert write_review_all(path, assistant_items(), "Revue") == 4
    text = path.read_text(encoding="utf-8")
    top, sep, bottom = text.partition("\n---\n")
    assert sep and "#5 (p0_priority)" in top and "## #5" not in text
    for verdict in ("draft_with_warnings", "DETAIL-TEXT", "SUFF-REASON", "indisponible"):
        assert verdict not in top and verdict in bottom, verdict
