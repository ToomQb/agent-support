"""Tests des mesures de qualité de la recherche."""

from __future__ import annotations

import pytest

from agent_support.retrieval import Source
from agent_support.retrieval.metrics import doc_path, first_relevant_rank, hit_counts, hit_rates


def source(source_id: str, source_type: str = "doc") -> Source:
    return Source(id=source_id, url="", text="", score=0.5, source_type=source_type, title="")


def test_doc_path():
    assert doc_path(source("doc:docs/api/errors.mdx#12")) == "docs/api/errors.mdx"
    assert doc_path(source("issue:42#0", "issue")) is None


def test_first_relevant_rank():
    results = [source("issue:1#0", "issue"), source("doc:docs/cli.mdx#0"),
               source("doc:docs/faq.mdx#4")]
    assert first_relevant_rank(results, ["docs/faq.mdx"]) == 3
    assert first_relevant_rank(results, ["docs/faq.mdx", "docs/cli.mdx"]) == 2
    assert first_relevant_rank(results, ["docs/gpu.mdx"]) is None


def test_hit_rates():
    rates = hit_rates([1, 2, 4, None])
    assert rates == {1: 0.25, 3: 0.5, 5: 0.75}
    assert hit_rates([]) == {1: 0.0, 3: 0.0, 5: 0.0}
    assert hit_rates([3], ks=(2, 3)) == pytest.approx({2: 0.0, 3: 1.0})


def test_hit_counts_are_integers():
    assert hit_counts([1, 2, 4, None]) == {1: 1, 3: 2, 5: 3}
    assert hit_counts([]) == {1: 0, 3: 0, 5: 0}
