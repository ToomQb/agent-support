"""Tests des scripts du jeu de mesure de la recherche (fichiers temporaires, sans réseau)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from conftest import doc_chunk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import annotate_retrieval  # noqa: E402
import check_retrieval_set  # noqa: E402
import make_retrieval_set  # noqa: E402

from agent_support.agents.research import SearchQueries  # noqa: E402
from agent_support.llm import FakeLLMClient  # noqa: E402
from agent_support.retrieval import Retriever, get_collection, index_chunks  # noqa: E402
from agent_support.retrieval_set import (  # noqa: E402
    RetrieverConfig,
    load_retrieval_annotations,
)


def write_jsonl(path: Path, rows) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# --- make_retrieval_set -------------------------------------------------------------------------


def test_make_retrieval_set(tmp_path):
    issues_dir = tmp_path / "issues"
    issues_dir.mkdir()
    for n in range(1, 31):
        (issues_dir / f"{n}.json").write_text(json.dumps(
            {"number": n, "created_at": f"2026-01-{n:02d}T00:00:00Z", "title": f"T{n}",
             "body": "B", "comments": [], "state_reason": "completed", "html_url": "u",
             "labels": []}), encoding="utf-8")
    dev = tmp_path / "dev_annotations.jsonl"
    write_jsonl(dev, [{"number": n, "type": "bug", "priority": 2, "escalate": False}
                      for n in (1, 2, 3)])
    out = tmp_path / "retrieval_candidates.jsonl"
    argv = ["--n", "10", "--n-eval", "5", "--issues-dir", str(issues_dir),
            "--dev-annotations", str(dev), "--out", str(out)]

    assert make_retrieval_set.main(argv) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    numbers = {r["number"] for r in rows}
    assert len(rows) == 10 and numbers.isdisjoint({1, 2, 3}) and max(numbers) <= 25
    assert set(rows[0]) == {"number", "html_url", "created_at", "title", "body", "comments",
                            "state_reason"}
    assert make_retrieval_set.main(argv) == 1  # refuse d'écraser
    assert make_retrieval_set.main([*argv, "--force"]) == 0


# --- annotate_retrieval -------------------------------------------------------------------------


@pytest.fixture
def setup(tmp_path):
    docs = tmp_path / "raw_docs" / "docs"
    docs.mkdir(parents=True)
    for name, text in (("faq.mdx", "---\ntitle: Local FAQ\n---\nSet OLLAMA_MODELS.\n"),
                       ("gpu.md", "# GPU\nCUDA\n"), ("linux.md", "# Linux\n"),
                       ("api.md", "# API\n")):
        (docs / name).write_text(text, encoding="utf-8")
    candidates = tmp_path / "retrieval_candidates.jsonl"
    write_jsonl(candidates, [
        {"number": n, "title": f"SECRET-TITLE-{n}", "body": f"SECRET-BODY-{n} " + "x" * 2500,
         "comments": [{"author": "a", "author_association": "MEMBER",
                       "body": f"SECRET-COMMENT-{n}"}], "state_reason": "completed"}
        for n in (101, 102, 103)])
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    return {"candidates": candidates, "docs": docs.parent, "out": tmp_path / "ann.jsonl",
            "eval_dir": eval_dir, "split": tmp_path / "split.json"}


def run_annotate(setup, answers, extra=()):
    shown: list[str] = []
    replies = iter(answers)
    argv = ["--candidates", str(setup["candidates"]), "--out", str(setup["out"]),
            "--docs", str(setup["docs"]), "--split", str(setup["split"]),
            "--eval-dir", str(setup["eval_dir"]), *extra]
    code = annotate_retrieval.main(argv, ask=lambda prompt: next(replies), show=shown.append)
    return code, "\n".join(shown)


def test_annotation_session(setup):
    code, shown = run_annotate(setup, [
        "r",                      # commentaires et clôture
        "g ollama_models",        # recherche en texte brut
        "1",                      # niveau manquant : refusé
        "1c 2p 3p 4p", "n",       # plus de 3 pages : avertissement, non confirmé
        "2c 3p", "via la FAQ",    # ticket 101 (1 = api.md, 2 = faq.mdx, 3 = gpu.md)
        "s",                      # ticket 102 passé
        "n", "",                  # ticket 103 : aucune page
        # 102 reste à faire : fin de liste, la session s'arrête
    ])
    assert code == 0
    assert "SECRET-COMMENT-101" in shown and "state_reason = completed" in shown
    assert "docs/faq.mdx:4" in shown  # numéro de ligne de la recherche brute
    assert "niveau manquant" in shown and "Attention : 4 pages" in shown
    assert "caractères masqués" in shown  # corps tronqué à 2000 caractères

    saved = load_retrieval_annotations(setup["out"])
    assert saved[101].describe() == ("docs/faq.mdx (complète), docs/gpu.md (partielle) ; "
                                     "note : via la FAQ")
    assert saved[103].none and 102 not in saved
    text = setup["out"].read_text(encoding="utf-8")
    assert "SECRET" not in text  # aucun texte d'issue dans le fichier versionné

    # reprise : le premier ticket non annoté est 102
    code, shown = run_annotate(setup, ["3c", "", "quit"])
    assert "Ticket #102" in shown and "Ticket #101" not in shown
    assert load_retrieval_annotations(setup["out"])[102].has_complete


def test_annotation_back_and_quit(setup):
    code, shown = run_annotate(setup, ["n", "", "u", "1p", "", "quit"])
    saved = load_retrieval_annotations(setup["out"])
    assert saved[101].pages[0].level == "p"  # « u » a permis de corriger le ticket 101
    assert 102 not in saved


def test_annotation_refuses_eval_files_and_tickets(setup, tmp_path):
    evil = setup["eval_dir"] / "candidates.jsonl"  # jamais ouvert : refusé sur son nom
    code = annotate_retrieval.main(["--candidates", str(evil), "--eval-dir",
                                    str(setup["eval_dir"])], ask=input, show=print)
    assert code == 1 and not evil.exists()

    setup["split"].write_text(json.dumps({"eval_numbers": [102]}), encoding="utf-8")
    code, _ = run_annotate(setup, [])
    assert code == 1 and not setup["out"].exists()


# --- check_retrieval_set ------------------------------------------------------------------------


def test_check_refuses_eval_files_without_final(tmp_path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    code = check_retrieval_set.main(
        ["--candidates", str(eval_dir / "candidates.jsonl"),
         "--annotations", str(eval_dir / "annotations.jsonl"), "--eval-dir", str(eval_dir),
         "--no-rewrite"], llm=FakeLLMClient([]))
    assert code == 1


@pytest.mark.parametrize("rewrite", [False, True])
def test_check_writes_summary_without_text(tmp_path, fake_client, embedding, monkeypatch,
                                           capsys, rewrite):
    index_chunks(get_collection(fake_client, "doc", embedding),
                 [doc_chunk(1, "Set OLLAMA_MODELS to move models", path="docs/faq.mdx"),
                  doc_chunk(2, "CUDA drivers", path="docs/gpu.mdx")])
    get_collection(fake_client, "issue", embedding)
    monkeypatch.setitem(check_retrieval_set.RETRIEVERS, "minilm", RetrieverConfig(
        "minilm", "all-MiniLM-L6-v2", lambda: Retriever(fake_client, embedding)))
    candidates = tmp_path / "retrieval_candidates.jsonl"
    write_jsonl(candidates, [{"number": n, "title": f"SECRET-TITLE models {n}",
                              "body": "SECRET-BODY"} for n in (1, 2, 3, 4)])
    annotations = tmp_path / "retrieval_annotations.jsonl"
    write_jsonl(annotations, [
        {"number": 1, "pages": [{"page": "docs/faq.mdx", "level": "c"}], "none": False,
         "note": ""},
        {"number": 2, "pages": [{"page": "docs/gpu.mdx", "level": "p"}], "none": False,
         "note": ""},
        {"number": 3, "pages": [], "none": True, "note": "SECRET-NOTE-ISSUE"}])
    out_dir = tmp_path / "results"
    llm = FakeLLMClient([SearchQueries(queries=["SECRET-QUERY models"])] * 2)
    argv = ["--candidates", str(candidates), "--annotations", str(annotations),
            "--out-dir", str(out_dir), "--split", str(tmp_path / "absent.json"),
            "--eval-dir", str(tmp_path / "eval"), *([] if rewrite else ["--no-rewrite"])]

    assert check_retrieval_set.main(argv, llm=llm) == 0
    printed = capsys.readouterr().out
    assert "page entière" in printed and "ancienne issue" in printed  # réserves avant résultats
    assert printed.index("page entière") < printed.index("Plafond")
    assert "sans page                  : 1/3" in printed
    assert "Score du premier résultat" in printed and "tickets sans page" in printed
    assert "note de version" in printed and "titre seul" in printed and "CHUNKS" in printed
    assert "au moins une page complète : 1/3" in printed and "au moins une page          : 2/3" \
        in printed

    (summary,) = out_dir.glob("retrieval_set_minilm_*.json")
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["config"]["rewrite"] is rewrite
    assert data["config"]["embedding_model"] == "all-MiniLM-L6-v2"
    assert (data["annotated"], data["with_page"], data["with_complete_page"], data["none"],
            data["not_annotated"]) == (3, 2, 1, 1, 1)
    assert set(data["hits"]["all_pages"]) == ({"direct", "rewrite"} if rewrite else {"direct"})
    assert len(data["annotations_sha256"]) == 64
    assert "SECRET" not in summary.read_text(encoding="utf-8")
    assert len(llm.calls) == (2 if rewrite else 0)  # aucun modèle sans réécriture
