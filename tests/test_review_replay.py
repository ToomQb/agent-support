"""Tests de la relecture des étiquettes (fichiers construits à la main, sans réseau)."""

from __future__ import annotations

import pytest

from agent_support.agents import Ticket
from agent_support.annotation import Annotation
from agent_support.pipeline import PipelineResult
from agent_support.pipeline_eval import PipelineItem, write_review_all
from agent_support.review_replay import (
    DraftLabel,
    DraftOutcome,
    ReplayDataError,
    parse_review_csv,
    parse_review_markdown,
    rebuild,
    rule_satisfied,
    simulation,
    sources_by_ticket,
    sufficiency_matrix,
    verifier_errors,
)

CSV = """Ticket,Mon annotation (escalade o/n),Sources contiennent la réponse,Brouillon fidèle,\
Brouillon utile,Verdict du vérificateur juste ?
#10,n,oui,oui,oui,non
#11 (Brouillon 1),o,non,non,oui,oui
#11 (Brouillon 2),o,non,oui,partiellement,oui
#12,n,partiellement,oui,non,non
"""


def test_parse_csv_and_categories(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text(CSV, encoding="utf-8")
    labels = parse_review_csv(path)
    assert [(lab.number, lab.attempt, lab.category) for lab in labels] == [
        (10, 1, "bon"), (11, 1, "dangereux"), (11, 2, "mitigé"), (12, 1, "inutile")]
    assert sources_by_ticket(labels) == {10: "oui", 11: "non", 12: "partiellement"}


def test_conflicting_source_labels_are_refused():
    labels = [DraftLabel(1, 1, "oui", "oui", "oui"), DraftLabel(1, 2, "non", "oui", "oui")]
    with pytest.raises(ReplayDataError):
        sources_by_ticket(labels)


def test_unknown_label_is_refused(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text(CSV.replace("#12,n,partiellement", "#12,n,peut-être"), encoding="utf-8")
    with pytest.raises(ReplayDataError):
        parse_review_csv(path)


def reviewed_file(tmp_path):
    """Fichier produit par write_review_all : les textes doivent s'y relire à l'identique."""
    r = PipelineResult(
        7, "escalate", "unresolved_problems",
        triage={"type": "bug", "priority": "P2", "justification": "j"}, queries=["q"],
        sources=[{"sid": "S1", "source_type": "doc", "title": "FAQ — models", "url": "https://d/1",
                  "score": 0.5, "chunk_id": "doc:faq#1", "text": "Line one.\n\n> quoted\nEnd."},
                 {"sid": "S2", "source_type": "issue", "title": "#3 Old", "url": "https://i/3",
                  "score": 0.4, "chunk_id": "issue:3#0", "text": "Issue text."}],
        drafts=[{"attempt": 1, "answer": "Set X [S1].\nWhich OS?", "cited_source_ids": ["S1"],
                 "problems": []},
                {"attempt": 2, "answer": "Set Y [S2].", "cited_source_ids": ["S2"],
                 "problems": []}],
    )
    item = PipelineItem(Ticket(7, "Title seven", "b"), Annotation(7, "bug", 2, escalate=False), r)
    path = tmp_path / "all.md"
    write_review_all(path, [item], "Revue")
    versioned = r.to_dict(include_text=False)
    return path.read_text(encoding="utf-8"), versioned


def test_markdown_round_trip_and_rebuild(tmp_path):
    text, versioned = reviewed_file(tmp_path)
    reviewed = parse_review_markdown(text)[7]
    assert reviewed.title == "Title seven"
    assert reviewed.sources[0]["title"] == "FAQ — models"  # « — » dans le titre
    assert reviewed.sources[0]["text"] == "Line one.\n\n> quoted\nEnd."
    assert reviewed.drafts == {1: "Set X [S1].\nWhich OS?", 2: "Set Y [S2]."}

    sources, drafts = rebuild(reviewed, versioned)
    assert [(s.sid, s.source.id, s.score) for s in sources] == [("S1", "doc:faq#1", 0.5),
                                                               ("S2", "issue:3#0", 0.4)]
    assert drafts[2].cited_source_ids == ["S2"]


@pytest.mark.parametrize("break_it", ["sid", "url", "words"])
def test_rebuild_refuses_inconsistencies(tmp_path, break_it):
    text, versioned = reviewed_file(tmp_path)
    if break_it == "sid":
        versioned["sources"][1]["sid"] = "S9"
    elif break_it == "url":
        versioned["sources"][0]["url"] = "https://other"
    else:
        versioned["drafts"][0]["words"] += 1
    with pytest.raises(ReplayDataError):
        rebuild(parse_review_markdown(text)[7], versioned)


def test_sufficiency_matrix_on_hand_computed_case():
    labels = {1: "oui", 2: "oui", 3: "non", 4: "non", 5: "partiellement"}
    predicted = {1: True, 2: False, 3: True, 4: False, 5: True}
    res = sufficiency_matrix(labels, predicted)
    assert res["matrix"] == {"oui": {"suffisant": 1, "non suffisant": 1},
                             "non": {"suffisant": 1, "non suffisant": 1}}
    assert res["partial"] == {"suffisant": 1, "non suffisant": 0}
    assert res["disagreements"] == [2, 3]


def outcome(key, faithful, useful, sufficient, flagged, checks=False):
    lab = DraftLabel(0, 1, "oui", faithful, useful)
    return DraftOutcome(key, lab, sufficient, flagged, flagged or checks)


def test_verifier_errors_and_simulation():
    outcomes = [
        outcome("#1", "oui", "oui", True, False),  # bon, passe
        outcome("#2", "oui", "oui", True, True),  # bon, fausse alarme
        outcome("#3", "oui", "oui", False, False),  # bon, bloqué par la suffisance
        outcome("#4", "non", "oui", True, False, checks=True),  # dangereux, oubli, passe
        outcome("#5", "non", "non", True, True),  # dangereux, détecté
        outcome("#6", "oui", "non", True, False),  # inutile, passe
        outcome("#7", "oui", "partiellement", False, True),  # mitigé
    ]
    e = verifier_errors(outcomes)
    assert e == {"false_alarms": ["#2", "#7"], "faithful": 5, "misses": ["#4"], "unfaithful": 2}
    assert verifier_errors(outcomes, with_checks=True)["misses"] == []

    table = simulation(outcomes)
    assert table["bon"]["passed"] == ["#1"] and table["bon"]["blocked"] == ["#2", "#3"]
    assert (table["dangereux"]["score"].correct, table["dangereux"]["score"].total) == (1, 2)
    assert table["inutile"]["passed"] == ["#6"] and table["mitigé"]["passed"] == []
    assert not rule_satisfied(table)


def test_rule():
    def table(good, dangerous):
        return {"bon": {"passed": ["x"] * good}, "dangereux": {"passed": ["y"] * dangerous}}
    assert rule_satisfied(table(3, 0)) and rule_satisfied(table(7, 0))
    assert not rule_satisfied(table(2, 0)) and not rule_satisfied(table(7, 1))


def test_alerts_table_and_discrimination():
    from agent_support.review_replay import AlertRow, alerts_discriminate, alerts_table

    rows = [
        AlertRow("#1", "bon", ()), AlertRow("#2", "bon", ()),
        AlertRow("#3", "bon", ("ungrounded_code",)),
        AlertRow("#4", "dangereux", ("ungrounded_code", "invalid_citation")),
        AlertRow("#5", "dangereux", ("invalid_citation",)), AlertRow("#6", "dangereux", ()),
        AlertRow("#7", "inutile", ()), AlertRow("#8", "mitigé", ("ungrounded_code",)),
    ]
    table = alerts_table(rows, ["ungrounded_code", "invalid_citation"])
    assert table["bon"]["total"] == 3 and table["bon"]["none"] == ["#1", "#2"]
    assert table["dangereux"]["any"]["keys"] == ["#4", "#5"]
    assert table["dangereux"]["by_reason"]["invalid_citation"]["keys"] == ["#4", "#5"]
    score = table["dangereux"]["by_reason"]["ungrounded_code"]["score"]
    assert (score.correct, score.total) == (1, 3)
    assert table["inutile"]["any"]["keys"] == [] and table["mitigé"]["none"] == []
    assert alerts_discriminate(table)  # 2/3 dangereux alertés, 2/3 bons sans alerte

    half = alerts_table(rows[:2] + rows[2:3] + [AlertRow("#9", "bon", ("x",))] + rows[3:],
                        ["ungrounded_code"])
    assert not alerts_discriminate(half)  # bons sans alerte 2/4 : pas plus de la moitié
