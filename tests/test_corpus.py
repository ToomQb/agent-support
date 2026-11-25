"""Tests du chargement du corpus et de la séparation index / évaluation."""

from __future__ import annotations

import json

import pytest

from agent_support.ingestion.chunking import chunk_issue
from agent_support.ingestion.corpus import (
    build_eval_candidates,
    load_docs,
    load_issues,
    sample_dev_issues,
    split_index_eval,
    write_jsonl,
)


def make_issues(n: int) -> list[dict]:
    # numéros décroissants avec le temps, pour vérifier qu'on trie bien par date
    return [
        {
            "number": 1000 - i,
            "title": f"Issue {i}",
            "body": "corps",
            "labels": ["bug"],
            "state_reason": "completed",
            "created_at": f"2026-01-{i + 1:02d}T00:00:00Z",
            "html_url": f"https://github.com/ollama/ollama/issues/{1000 - i}",
            "comments": [{"author": "a", "author_association": "NONE", "body": "c"}],
        }
        for i in range(n)
    ]


def test_split_keeps_most_recent_for_eval():
    split = split_index_eval(make_issues(10), n_eval=3)

    assert [i["created_at"][:10] for i in split.eval] == ["2026-01-08", "2026-01-09", "2026-01-10"]
    assert len(split.index) == 7
    assert split.cutoff == "2026-01-08T00:00:00Z"
    summary = split.summary()
    assert summary["cutoff_created_at"] == split.cutoff
    assert summary["last_index_created_at"] == "2026-01-07T00:00:00Z"
    assert set(summary["index_numbers"]).isdisjoint(summary["eval_numbers"])


def test_split_breaks_ties_by_number():
    issues = make_issues(4)
    for issue in issues:
        issue["created_at"] = "2026-01-01T00:00:00Z"
    split = split_index_eval(issues, n_eval=2)
    assert [i["number"] for i in split.eval] == [999, 1000]


@pytest.mark.parametrize("n_eval", [0, 5, 6])
def test_split_rejects_invalid_size(n_eval):
    with pytest.raises(ValueError):
        split_index_eval(make_issues(5), n_eval=n_eval)


def test_no_eval_issue_reaches_index_chunks():
    split = split_index_eval(make_issues(10), n_eval=3)
    indexed = {c.metadata["issue_number"] for i in split.index for c in chunk_issue(i)}
    assert indexed.isdisjoint(i["number"] for i in split.eval)


def test_candidates_have_no_labels_and_seeded_shuffle():
    issues = make_issues(20)

    first = build_eval_candidates(issues, seed=1)
    again = build_eval_candidates(issues, seed=1)

    assert first == again  # reproductible
    assert [c["number"] for c in first] != [i["number"] for i in issues]  # pas chronologique
    assert sorted(c["number"] for c in first) == sorted(i["number"] for i in issues)
    assert all("labels" not in c for c in first)
    assert set(first[0]) == {
        "number", "html_url", "created_at", "title", "body", "comments", "state_reason"
    }


def test_dev_sample_never_contains_eval_issues():
    split = split_index_eval(make_issues(30), n_eval=10)

    sample = sample_dev_issues(split, n=20, seed=7)  # tout l'index : le pire cas

    eval_numbers = {i["number"] for i in split.eval}
    assert len(sample) == 20
    assert eval_numbers.isdisjoint(i["number"] for i in sample)


def test_dev_sample_is_reproducible_and_order_independent():
    issues = make_issues(30)
    split = split_index_eval(issues, n_eval=10)
    shuffled = split_index_eval(list(reversed(issues)), n_eval=10)

    first = [i["number"] for i in sample_dev_issues(split, n=5, seed=7)]
    assert first == [i["number"] for i in sample_dev_issues(shuffled, n=5, seed=7)]
    assert first != [i["number"] for i in sample_dev_issues(split, n=5, seed=8)]


@pytest.mark.parametrize("n", [0, 21])
def test_dev_sample_rejects_invalid_size(n):
    with pytest.raises(ValueError):
        sample_dev_issues(split_index_eval(make_issues(30), n_eval=10), n=n, seed=7)


def test_write_jsonl_refuses_to_overwrite(tmp_path):
    path = tmp_path / "candidates.jsonl"
    assert write_jsonl(path, [{"a": 1}, {"a": 2}]) == 2

    with pytest.raises(FileExistsError):
        write_jsonl(path, [{"a": 3}])
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"a": 1},
        {"a": 2},
    ]

    write_jsonl(path, [{"a": 3}], overwrite=True)
    assert path.read_text(encoding="utf-8") == '{"a": 3}\n'


def test_load_docs_and_issues(tmp_path):
    docs = tmp_path / "docs"
    (docs / "docs").mkdir(parents=True)
    (docs / "README.md").write_text("# R", encoding="utf-8")
    (docs / "docs" / "faq.mdx").write_text("# F", encoding="utf-8")
    (docs / "docs" / "logo.png").write_bytes(b"\x89PNG")
    assert [d.path for d in load_docs(docs)] == ["README.md", "docs/faq.mdx"]

    issues = tmp_path / "issues"
    issues.mkdir()
    for number in (7, 3):
        (issues / f"{number}.json").write_text(json.dumps({"number": number}), encoding="utf-8")
    assert [i["number"] for i in load_issues(issues)] == [3, 7]
