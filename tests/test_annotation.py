"""Tests de l'outil d'annotation : sauvegarde, reprise, navigation, boucle scriptée."""

from __future__ import annotations

import json

import pytest

from agent_support.annotation import (
    BODY_PREVIEW_CHARS,
    REVISITED_REASON,
    Annotation,
    AnnotationFileError,
    AnnotationSession,
    hard_decision_reasons,
    load_annotations,
    run,
    save_annotations,
)


def candidate(number: int, body: str = "corps", state_reason: str = "completed") -> dict:
    return {
        "number": number,
        "html_url": f"https://github.com/ollama/ollama/issues/{number}",
        "created_at": "2026-10-10T00:00:00Z",
        "title": f"Titre {number}",
        "body": body,
        "comments": [{"author": "rick", "author_association": "COLLABORATOR",
                      "created_at": "2026-10-11T00:00:00Z", "body": f"RÉSOLUTION-{number}"}],
        "state_reason": state_reason,
    }


CANDIDATES = [candidate(30), candidate(10), candidate(20)]  # ordre mélangé, comme le vrai fichier


class ScriptedIO:
    """Joue les réponses dans l'ordre et garde la chronologie des affichages et invites."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.log: list[tuple[str, str]] = []

    def ask(self, prompt: str) -> str:
        self.log.append(("ask", prompt))
        if not self.answers:
            raise EOFError  # plus de réponses : comme une fin d'entrée
        return self.answers.pop(0)

    def show(self, text: str) -> None:
        self.log.append(("show", text))

    def shown(self) -> str:
        return "\n".join(text for kind, text in self.log if kind == "show")


def session_for(tmp_path, candidates=CANDIDATES) -> AnnotationSession:
    out = tmp_path / "annotations.jsonl"
    return AnnotationSession(list(candidates), load_annotations(out), out)


# --- modèle et fichier ------------------------------------------------------------------


def test_annotation_validation():
    with pytest.raises(ValueError):
        Annotation(1, "doc", 1, False)
    with pytest.raises(ValueError):
        Annotation(1, "bug", 4, False)
    with pytest.raises(ValueError):
        Annotation(1, "bug", True, False)  # un booléen n'est pas une priorité
    with pytest.raises(ValueError):
        Annotation(1, "bug", 1, "o")


def test_save_then_load_round_trip(tmp_path):
    path = tmp_path / "annotations.jsonl"
    annotations = {
        20: Annotation(20, "bug", 1, True, "régression"),
        10: Annotation(10, "question", 3, False),
    }

    save_annotations(path, annotations)

    assert load_annotations(path) == annotations
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["number"] for line in lines] == [10, 20]  # trié par numéro
    assert set(lines[0]) == {"number", "type", "priority", "escalate", "note"}  # aucun texte
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_file_is_empty(tmp_path):
    assert load_annotations(tmp_path / "absent.jsonl") == {}


@pytest.mark.parametrize(
    "bad_line",
    ['{"number": 2, "type": "bug"', '{"number": 2, "type": "x", "priority": 1, "escalate": true}',
     '{"number": 1, "type": "bug", "priority": 1, "escalate": true}'],  # doublon de la ligne 1
)
def test_invalid_line_reports_line_number_and_keeps_file(tmp_path, bad_line):
    path = tmp_path / "annotations.jsonl"
    content = '{"number": 1, "type": "bug", "priority": 1, "escalate": true}\n' + bad_line + "\n"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(AnnotationFileError, match="ligne 2"):
        load_annotations(path)
    assert path.read_text(encoding="utf-8") == content


# --- session : reprise et navigation ----------------------------------------------------


def test_resume_starts_at_first_unannotated_in_candidate_order(tmp_path):
    save_annotations(tmp_path / "annotations.jsonl", {30: Annotation(30, "bug", 1, True)})

    session = session_for(tmp_path)

    assert session.current()["number"] == 10
    assert session.progress() == (1, 3)


def test_everything_annotated_means_nothing_current(tmp_path):
    save_annotations(tmp_path / "annotations.jsonl",
                     {n: Annotation(n, "bug", 1, True) for n in (10, 20, 30)})
    assert session_for(tmp_path).current() is None


def test_record_saves_immediately(tmp_path):
    session = session_for(tmp_path)

    session.record(Annotation(30, "feature", 3, True))

    assert load_annotations(session.out_path) == {30: Annotation(30, "feature", 3, True)}
    assert session.current()["number"] == 10


def test_record_rejects_wrong_ticket(tmp_path):
    with pytest.raises(ValueError):
        session_for(tmp_path).record(Annotation(10, "bug", 1, True))  # courant : #30


def test_skip_hides_ticket_for_session_but_not_on_resume(tmp_path):
    session = session_for(tmp_path)
    session.skip()  # #30
    session.record(Annotation(10, "bug", 2, True))
    session.record(Annotation(20, "bug", 2, True))

    assert session.current() is None  # #30 n'est plus proposé pendant la session
    assert session_for(tmp_path).current()["number"] == 30  # mais revient à la reprise


def test_back_replaces_annotation_without_duplicate(tmp_path):
    session = session_for(tmp_path)
    session.record(Annotation(30, "bug", 2, True))

    assert session.back()
    assert session.current()["number"] == 30
    session.record(Annotation(30, "question", 3, False, "corrigé"))

    assert session.current()["number"] == 10
    lines = session.out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert load_annotations(session.out_path)[30].type == "question"


def test_back_at_first_ticket_does_nothing(tmp_path):
    session = session_for(tmp_path)
    assert not session.back()
    assert session.current()["number"] == 30


def test_back_reaches_tickets_from_previous_session(tmp_path):
    save_annotations(tmp_path / "annotations.jsonl", {30: Annotation(30, "bug", 1, True)})
    session = session_for(tmp_path)  # reprise sur #10

    assert session.back()
    assert session.current()["number"] == 30
    assert 30 in session.revisited


def test_orphans(tmp_path):
    save_annotations(tmp_path / "annotations.jsonl", {99: Annotation(99, "bug", 1, True)})
    assert session_for(tmp_path).orphans() == [99]


# --- décisions difficiles ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("annotation", "state_reason", "expected_word"),
    [
        (Annotation(1, "bug", 2, False), "completed", "bug sans escalade"),
        (Annotation(1, "question", 3, True), "completed", "question avec escalade"),
        (Annotation(1, "feature", 3, False), "completed", "feature sans escalade"),
        (Annotation(1, "bug", 0, True), "completed", "priorité 0"),
        (Annotation(1, "bug", 2, True), "duplicate", "duplicate ou not_planned"),
        (Annotation(1, "bug", 2, True), "not_planned", "duplicate ou not_planned"),
    ],
)
def test_hard_decision_rules(annotation, state_reason, expected_word):
    reasons = hard_decision_reasons(annotation, state_reason)
    assert any(expected_word in r for r in reasons)


@pytest.mark.parametrize(
    "annotation",
    [Annotation(1, "bug", 2, True), Annotation(1, "question", 3, False),
     Annotation(1, "feature", 3, True)],
)
def test_typical_decisions_are_not_flagged(annotation):
    assert hard_decision_reasons(annotation, "completed") == []


def test_revisited_is_flagged():
    assert hard_decision_reasons(Annotation(1, "bug", 2, True), "completed", revisited=True) == [
        REVISITED_REASON
    ]


# --- boucle complète scriptée -----------------------------------------------------------


def test_comments_are_hidden_until_type_and_priority_are_entered(tmp_path):
    io = ScriptedIO(["b", "1", "o", "fix"])
    run(session_for(tmp_path, [candidate(30)]), io.ask, io.show)

    priority_prompt = next(i for i, (k, t) in enumerate(io.log) if k == "ask" and "Priorité" in t)
    resolution = next(i for i, (k, t) in enumerate(io.log) if k == "show" and "RÉSOLUTION-30" in t)
    assert resolution > priority_prompt


def test_full_session_annotate_skip_back_quit_then_resume(tmp_path):
    # #30 : bug P1, escalade, note ; #10 : passé ; #20 : retour à #10 (u), question P3,
    # sans note (revu avec « u » : l'outil redemande une note, Entrée confirme) ; quitter
    io = ScriptedIO(["b", "1", "o", "régression",
                     "s",
                     "u",
                     "q", "3", "n", "", "",
                     "quit"])
    session = session_for(tmp_path)

    run(session, io.ask, io.show)

    assert load_annotations(session.out_path) == {
        30: Annotation(30, "bug", 1, True, "régression"),
        10: Annotation(10, "question", 3, False),
    }
    assert "2/3 tickets annotés" in io.shown()

    resumed = session_for(tmp_path)
    assert resumed.current()["number"] == 20


def test_invalid_answer_is_asked_again(tmp_path):
    io = ScriptedIO(["x", "b", "7", "2", "peut-être", "o", ""])
    run(session_for(tmp_path, [candidate(30)]), io.ask, io.show)

    assert load_annotations(tmp_path / "annotations.jsonl")[30] == Annotation(30, "bug", 2, True)
    assert io.shown().count("Réponse invalide") == 3


def test_q_means_question_at_type_prompt_and_quit_elsewhere(tmp_path):
    io = ScriptedIO(["q", "q"])  # type = question, puis quitter à l'invite de priorité
    run(session_for(tmp_path), io.ask, io.show)
    assert load_annotations(tmp_path / "annotations.jsonl") == {}


def test_body_is_truncated_and_v_shows_everything(tmp_path):
    body = "a" * BODY_PREVIEW_CHARS + "FIN-DU-CORPS"
    io = ScriptedIO(["v", "quit"])
    run(session_for(tmp_path, [candidate(30, body=body)]), io.ask, io.show)

    shows = [t for k, t in io.log if k == "show"]
    preview = next(t for t in shows if t.startswith("a" * 10))
    assert "FIN-DU-CORPS" not in preview
    assert "12 caractères masqués" in preview
    assert any("FIN-DU-CORPS" in t for t in shows)  # après « v »


def test_hard_decision_without_note_asks_once(tmp_path):
    io = ScriptedIO(["b", "2", "n", "", "contournement documenté"])
    run(session_for(tmp_path, [candidate(30)]), io.ask, io.show)

    assert "Décision difficile sans note" in io.shown()
    assert load_annotations(tmp_path / "annotations.jsonl")[30].note == "contournement documenté"


def test_hard_decision_can_be_confirmed_without_note(tmp_path):
    io = ScriptedIO(["b", "2", "n", "", ""])
    run(session_for(tmp_path, [candidate(30)]), io.ask, io.show)

    assert load_annotations(tmp_path / "annotations.jsonl")[30].note == ""
    assert sum(1 for k, t in io.log if k == "ask" and "Note" in t) == 2  # une seule relance


@pytest.mark.parametrize(
    "answers",
    [["b", "2", "o", "quit"],  # à la première invite de note
     ["b", "2", "n", "", "QUIT"]],  # à la relance « décision difficile »
)
def test_quit_at_note_prompt_quits_without_saving_ticket(tmp_path, answers):
    io = ScriptedIO(answers)
    run(session_for(tmp_path, [candidate(30)]), io.ask, io.show)
    assert load_annotations(tmp_path / "annotations.jsonl") == {}


def test_ctrl_c_quits_without_losing_saved_work(tmp_path):
    session = session_for(tmp_path)
    answers = iter(["b", "1", "o", "ok"])

    def ask(prompt: str) -> str:
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt from None

    run(session, ask, lambda text: None)

    assert list(load_annotations(session.out_path)) == [30]
