"""Mesures de qualité de la recherche (rang de la première source attendue, top-k)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from agent_support.retrieval.retriever import Source


def doc_path(source: Source) -> str | None:
    """Chemin du fichier de doc d'une source (« doc:docs/faq.mdx#3 » -> « docs/faq.mdx »)."""
    if source.source_type != "doc":
        return None
    return source.id.removeprefix("doc:").rsplit("#", 1)[0]


def first_relevant_rank(results: Sequence[Source], expected_paths: Iterable[str]) -> int | None:
    """Rang (à partir de 1) du premier résultat issu d'une doc attendue, None si absent."""
    expected = set(expected_paths)
    for rank, source in enumerate(results, 1):
        if doc_path(source) in expected:
            return rank
    return None


def hit_rates(ranks: Sequence[int | None], ks: Iterable[int] = (1, 3, 5)) -> dict[int, float]:
    """Part des questions dont la première source attendue est dans le top k."""
    if not ranks:
        return {k: 0.0 for k in ks}
    return {k: sum(r is not None and r <= k for r in ranks) / len(ranks) for k in ks}


def hit_counts(ranks: Sequence[int | None], ks: Iterable[int] = (1, 3, 5)) -> dict[int, int]:
    """Nombre de questions dont la première source attendue est dans le top k (en entiers)."""
    return {k: sum(r is not None and r <= k for r in ranks) for k in ks}
