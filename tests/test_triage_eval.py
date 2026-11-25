"""Tests de la mesure du triage (FakeLLMClient, tickets fabriqués, sans réseau)."""

from __future__ import annotations

import json

import pytest

from agent_support.agents import TriageAgent, TriageResult
from agent_support.annotation import Annotation, save_annotations
from agent_support.llm import FakeLLMClient, LLMError
from agent_support.triage_eval import (
    ERROR,
    EvalDataError,
    EvalGuardError,
    Run,
    TicketResult,
    balanced_accuracy,
    balanced_baseline,
    build_summary,
    changed_tickets,
    check_paths,
    compute_metrics,
    dataset_kind,
    disagreements,
    load_tickets,
    majority_class,
    prompt_hashes,
    recalls,
    run_triage,
    scores_from_summary,
    select_annotated,
    wilson_interval,
)


def out(type_: str, priority: int, why: str = "JUSTIFICATION-SECRET") -> TriageResult:
    return TriageResult(justification=why, type=type_, priority=f"P{priority}")


def ann(number: int, type_: str = "bug", priority: int = 2, note: str = "") -> Annotation:
    return Annotation(number, type_, priority, escalate=False, note=note)


def result(number: int, expected: Annotation, *labels: tuple[str, int] | None) -> TicketResult:
    runs = tuple(Run(*lab, justification=f"why {number}") if lab else Run(None, None)
                 for lab in labels)
    return TicketResult(number, expected, runs)


def write_candidates(path, numbers):
    lines = [
        json.dumps({
            "number": n,
            "title": f"TITLE-{n}",
            "body": f"BODY-{n}",
            "labels": ["LABEL-SECRET"],
            "comments": [{"author": "x", "body": "COMMENT-SECRET"}],
            "state_reason": "STATE-SECRET",
        })
        for n in numbers
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- garde --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["candidates.jsonl", "annotations.jsonl"])
def test_eval_paths_are_refused_without_final(tmp_path, name):
    eval_dir = tmp_path / "eval"
    forbidden = eval_dir / name  # n'existe même pas : le refus précède toute ouverture
    with pytest.raises(EvalGuardError, match="--final"):
        check_paths([eval_dir / "dev_candidates.jsonl", forbidden], eval_dir, final=False)
    check_paths([forbidden], eval_dir, final=True)


def test_dev_paths_are_accepted(tmp_path):
    eval_dir = tmp_path / "eval"
    check_paths([eval_dir / "dev_candidates.jsonl", eval_dir / "dev_annotations.jsonl"],
                eval_dir, final=False)


def test_eval_content_is_refused_even_under_another_name():
    with pytest.raises(EvalGuardError, match="--final"):
        dataset_kind({1, 2, 99}, eval_numbers=[99, 100], final=False)
    assert dataset_kind({1, 2, 99}, eval_numbers=[99, 100], final=True) == "eval"
    assert dataset_kind({1, 2}, eval_numbers=[99, 100], final=False) == "dev"


# --- entrée et sélection ------------------------------------------------------------------


def test_only_title_and_body_reach_the_model(tmp_path):
    path = tmp_path / "dev.jsonl"
    write_candidates(path, [1, 2])
    pairs, _ = select_annotated(load_tickets(path), {1: ann(1), 2: ann(2)})
    llm = FakeLLMClient([out("bug", 2)] * 6)

    run_triage(TriageAgent(llm), pairs, repeats=3)

    assert len(llm.calls) == 6  # 2 tickets × 3 passages
    sent = "\n".join(f"{c.system}\n{c.prompt}" for c in llm.calls)
    assert "TITLE-1" in sent and "BODY-2" in sent
    for secret in ("LABEL-SECRET", "COMMENT-SECRET", "STATE-SECRET"):
        assert secret not in sent


def test_unannotated_candidates_are_skipped_and_counted(tmp_path):
    path = tmp_path / "dev.jsonl"
    write_candidates(path, [1, 2, 3])
    pairs, ignored = select_annotated(load_tickets(path), {3: ann(3), 1: ann(1)})
    assert [t.number for t, _ in pairs] == [1, 3]
    assert ignored == 1


def test_annotation_without_candidate_is_an_error(tmp_path):
    path = tmp_path / "dev.jsonl"
    write_candidates(path, [1])
    with pytest.raises(EvalDataError, match="incohérents"):
        select_annotated(load_tickets(path), {1: ann(1), 5: ann(5)})


def test_invalid_candidate_line_is_reported(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text('{"number": 1}\n{oops\n', encoding="utf-8")
    with pytest.raises(EvalDataError, match="ligne 2"):
        load_tickets(path)


def test_llm_error_is_recorded_as_failed_run(tmp_path):
    path = tmp_path / "dev.jsonl"
    write_candidates(path, [1])
    pairs, _ = select_annotated(load_tickets(path), {1: ann(1)})
    llm = FakeLLMClient([LLMError("boom"), out("bug", 2), out("bug", 2)])

    [r] = run_triage(TriageAgent(llm), pairs, repeats=3)

    assert [run.label for run in r.runs] == [ERROR, "bug P2", "bug P2"]
    assert r.predicted_label == "bug P2"
    assert not r.stable


def test_repeats_must_be_positive():
    with pytest.raises(ValueError):
        run_triage(TriageAgent(FakeLLMClient()), [], repeats=0)


# --- agrégation ---------------------------------------------------------------------------


def test_majority_vote_and_median_priority():
    r = result(1, ann(1), ("question", 3), ("bug", 1), ("bug", 2))
    assert r.predicted_type == "bug"
    assert r.predicted_priority == 2  # médiane de 3, 1, 2


def test_type_tie_goes_to_first_run_and_even_median_is_low():
    r = result(1, ann(1), ("feature", 3), ("bug", 0))
    assert r.predicted_type == "feature"
    assert r.predicted_priority == 0  # médiane basse : une valeur réellement prédite


def test_all_runs_failed_gives_error_prediction():
    r = result(1, ann(1), None, None, None)
    assert r.predicted_type == ERROR and r.predicted_priority is None
    assert not r.type_correct and not r.priority_within_one
    assert r.representative() is None


def test_representative_run_matches_retained_prediction():
    r = TicketResult(1, ann(1), (Run("question", 3, "a"), Run("bug", 2, "b"), Run("bug", 2, "c")))
    assert r.representative().justification == "b"


# --- métriques ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "n", "expected"),
    [
        (0, 10, (0.0, 0.2775)),
        (5, 10, (0.2366, 0.7634)),
        (10, 10, (0.7225, 1.0)),
        (1, 1, (0.2065, 1.0)),
    ],
)
def test_wilson_interval_known_values(k, n, expected):
    lo, hi = wilson_interval(k, n)
    assert lo == pytest.approx(expected[0], abs=1e-4)
    assert hi == pytest.approx(expected[1], abs=1e-4)


@pytest.mark.parametrize(("k", "n"), [(0, 0), (3, 2), (-1, 5)])
def test_wilson_interval_rejects_invalid(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


def test_majority_class_breaks_ties_in_canonical_order():
    order = ("bug", "question", "feature")
    assert majority_class(["feature", "bug", "feature", "bug"], order) == "bug"
    assert majority_class([3, 2, 2], (0, 1, 2, 3)) == 2


def make_results() -> list[TicketResult]:
    """5 tickets calculés à la main (3 passages chacun)."""
    return [
        result(1, ann(1, "bug", 1), ("bug", 1), ("bug", 1), ("bug", 1)),       # tout juste
        result(2, ann(2, "bug", 2), ("bug", 3), ("bug", 3), ("bug", 2)),       # P3 : à 1 près
        result(3, ann(3, "question", 3), ("bug", 1), ("bug", 1), ("bug", 1)),  # faux, 2 niveaux
        result(4, ann(4, "feature", 3), ("feature", 3), ("question", 3), ("feature", 3)),
        result(5, ann(5, "bug", 0), None, None, None),                         # tout en erreur
    ]


def test_metrics_on_hand_computed_case():
    m = compute_metrics(make_results())

    assert (m.type_accuracy.score.correct, m.type_accuracy.score.total) == (3, 5)
    assert m.priority_exact.score.correct == 2           # #1 et #4
    assert m.priority_within_one.score.correct == 3      # + #2 ; #3 (3 vs 1) et #5 faux
    assert [s.correct for s in m.type_accuracy.per_run] == [3, 2, 3]
    assert [s.correct for s in m.priority_exact.per_run] == [2, 2, 3]
    assert (m.stable.correct, m.type_stable.correct) == (3, 4)  # #2, #4 instables ; type : #4
    assert m.type_confusion["question"]["bug"] == 1
    assert m.type_confusion["bug"][ERROR] == 1
    assert m.priority_confusion["P2"]["P3"] == 1
    assert m.priority_confusion["P0"][ERROR] == 1
    assert (m.failed_runs, m.total_runs) == (3, 15)


def test_trivial_baseline_predicts_majority_annotation():
    m = compute_metrics(make_results())  # annotations : bug ×3 ; P3 ×2, P1, P2, P0

    assert m.type_accuracy.baseline_class == "bug"
    assert m.type_accuracy.baseline.correct == 3
    assert m.priority_exact.baseline_class == "P3"
    assert m.priority_exact.baseline.correct == 2
    assert m.priority_within_one.baseline.correct == 3  # P3, P3, P2 à un niveau de P3


def test_metrics_need_results():
    with pytest.raises(ValueError):
        compute_metrics([])


def test_disagreements_list_type_errors_first():
    wrong = disagreements(make_results())
    assert [r.number for r in wrong] == [3, 5, 2]


# --- résumé JSON --------------------------------------------------------------------------


def test_summary_has_context_and_no_issue_text(tmp_path):
    path = tmp_path / "dev.jsonl"
    write_candidates(path, [1, 2])
    annotations = {1: ann(1, note="NOTE-SECRET"), 2: ann(2, "question", 3)}
    save_annotations(tmp_path / "ann.jsonl", annotations)
    pairs, _ = select_annotated(load_tickets(path), annotations)
    llm = FakeLLMClient([out("bug", 2), out("bug", 2), out("question", 3), out("bug", 3)])
    results = run_triage(TriageAgent(llm), pairs, repeats=2)

    summary = build_summary(
        results, compute_metrics(results),
        date="2026-11-25T10:00:00+01:00", model="fake", num_ctx=8192, repeats=2,
        prompt_sha256=prompt_hashes(),
    )
    text = json.dumps(summary, ensure_ascii=False)

    for secret in ("TITLE-", "BODY-", "JUSTIFICATION-SECRET", "NOTE-SECRET", "LABEL-SECRET"):
        assert secret not in text
    assert summary["model"] == "fake" and summary["num_ctx"] == 8192
    assert summary["date"].startswith("2026-11-25")
    assert summary["metrics"]["type_accuracy"]["correct"] == 2
    assert summary["metrics"]["type_accuracy"]["baseline"]["predicts"] == "bug"
    assert len(summary["metrics"]["priority_exact"]["ci95"]) == 2
    assert summary["tickets"][1]["runs"] == [{"type": "question", "priority": 3},
                                             {"type": "bug", "priority": 3}]


def test_prompt_hash_changes_with_prompt_text():
    base = prompt_hashes({"triage_system": "A", "triage_user": "B"})
    assert base == prompt_hashes({"triage_system": "A", "triage_user": "B"})
    changed = prompt_hashes({"triage_system": "A.", "triage_user": "B"})
    assert changed["triage_system"] != base["triage_system"]
    assert changed["triage_user"] == base["triage_user"]
    assert changed["combined"] != base["combined"]
    assert set(prompt_hashes()) == {"triage_system", "triage_user", "combined"}


# --- rappels par classe et comparaison -------------------------------------------------------


def test_recalls_on_hand_computed_case():
    m = compute_metrics(make_results())

    t = {cls: (s.correct, s.total) for cls, s in m.type_recalls.items()}
    assert t == {"bug": (2, 3), "question": (0, 1), "feature": (1, 1)}  # #5 en erreur
    p = {cls: (s.correct, s.total) for cls, s in m.priority_recalls.items()}
    assert p == {"P0": (0, 1), "P1": (1, 1), "P2": (0, 1), "P3": (1, 2)}
    assert balanced_accuracy(m.type_recalls) == pytest.approx((2 / 3 + 0 + 1) / 3)
    assert balanced_accuracy(m.priority_recalls) == pytest.approx((0 + 1 + 0 + 0.5) / 4)


def test_absent_class_has_undefined_recall_and_is_left_out():
    matrix = {"P0": {"P0": 1, "P1": 0}, "P1": {"P0": 0, "P1": 0}, "P3": {"P0": 1, "P1": 1}}
    rec = recalls(matrix)
    assert rec["P1"] is None  # aucun ticket annoté P1 : indéfini, pas 0 %
    assert balanced_accuracy(rec) == pytest.approx((1 + 0) / 2)
    assert balanced_baseline(rec) == pytest.approx(1 / 2)


def test_always_majority_class_gets_one_over_k():
    # 5 bugs, 3 questions, 1 feature, tout prédit « bug » : exactitude 5/9, équilibrée 1/3
    matrix = {"bug": {"bug": 5}, "question": {"bug": 3}, "feature": {"bug": 1}}
    rec = recalls(matrix)
    assert balanced_accuracy(rec) == pytest.approx(1 / 3) == balanced_baseline(rec)


def test_summary_contains_recalls_and_balanced_accuracy():
    results = make_results()
    d = build_summary(results, compute_metrics(results))["metrics"]
    assert d["type_recalls"]["bug"]["correct"] == 2 and d["type_recalls"]["bug"]["total"] == 3
    assert d["priority_recalls"]["P3"]["total"] == 2
    assert d["type_balanced"]["rate"] == pytest.approx(5 / 9, abs=1e-4)
    assert d["type_balanced"]["baseline"] == pytest.approx(1 / 3, abs=1e-4)


def test_scores_from_old_summary_without_recall_fields():
    results = make_results()
    m = compute_metrics(results)
    summary = build_summary(results, m)
    for key in ("type_recalls", "type_balanced", "priority_recalls", "priority_balanced"):
        del summary["metrics"][key]  # format des résumés v1

    s = scores_from_summary(json.loads(json.dumps(summary)))  # aller-retour JSON

    assert s.type_recalls == m.type_recalls
    assert s.priority_recalls == m.priority_recalls
    assert (s.type_accuracy.correct, s.priority_exact.correct) == (3, 2)
    assert s.stable.correct == m.stable.correct


def test_changed_tickets_lists_only_changes():
    old = build_summary(make_results(), compute_metrics(make_results()))
    new_results = make_results()
    new_results[2] = result(3, ann(3, "question", 3), ("question", 3), ("question", 3))
    new_results[4] = result(5, ann(5, "bug", 0), ("bug", 0))
    new = build_summary(new_results, compute_metrics(new_results))

    assert changed_tickets(old, new) == [
        (3, "question P3", "bug P1", "question P3"),
        (5, "bug P0", ERROR, "bug P0"),
    ]
