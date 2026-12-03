"""BM25 écrit à la main et recherche hybride (BM25 + vectorielle) par fusion des rangs.

Pourquoi : la recherche vectorielle rapproche des sens voisins, mais rate souvent un
nom exact (OLLAMA_HOST, num_ctx) ; BM25 compte les mots exacts. On fusionne les deux
classements par leurs RANGS (Reciprocal Rank Fusion), sans mélanger des scores
d'échelles différentes.

- Jetons : suites de lettres, chiffres et « _ », en minuscules. OLLAMA_HOST reste un
  seul jeton (« ollama_host ») ; la ponctuation sépare.
- BM25 classique : k1 = 1,5, b = 0,75, idf = ln(1 + (N - df + 0,5) / (df + 0,5)).
- RRF : score(d) = somme sur les classements de 1 / (k_rrf + rang), k_rrf = 60.
- HybridRetriever : même interface que Retriever. Docs seulement : une recherche
  d'issues (ou fusionnée) est déléguée telle quelle au retriever vectoriel.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from typing import Any

from agent_support.ingestion.chunking import Chunk
from agent_support.retrieval.retriever import Source, _title

K1 = 1.5
B = 0.75
RRF_K = 60
_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class BM25Index:
    def __init__(self, docs: Sequence[tuple[str, str]], k1: float = K1, b: float = B) -> None:
        """docs : (identifiant, texte)."""
        self.k1, self.b = k1, b
        self.ids = [doc_id for doc_id, _ in docs]
        self.tf = [Counter(tokenize(text)) for _, text in docs]
        self.lengths = [sum(tf.values()) for tf in self.tf]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query_tokens: Iterable[str], index: int) -> float:
        tf, length = self.tf[index], self.lengths[index]
        norm = self.k1 * (1 - self.b + self.b * length / self.avg_length) if self.avg_length else 0
        total = 0.0
        for token in query_tokens:
            f = tf.get(token, 0)
            if f:
                total += self.idf[token] * f * (self.k1 + 1) / (f + norm)
        return total

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Les k meilleurs (identifiant, score) ; seuls les documents avec un jeton commun."""
        tokens = [t for t in dict.fromkeys(tokenize(query)) if t in self.idf]
        if not tokens:
            return []
        scored = [(self.ids[i], self.score(tokens, i)) for i in range(len(self.ids))]
        scored = [s for s in scored if s[1] > 0]
        return sorted(scored, key=lambda s: (-s[1], s[0]))[:k]


def rrf(rankings: Sequence[Sequence[str]], k_rrf: int = RRF_K) -> list[tuple[str, float]]:
    """Fusion des rangs : identifiants triés par somme de 1 / (k_rrf + rang)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores.items(), key=lambda s: (-s[1], s[0]))


class HybridRetriever:
    """Docs : fusion RRF du top `depth` vectoriel et du top `depth` BM25. Issues : vectoriel."""

    def __init__(self, vector: Any, doc_chunks: Sequence[Chunk], depth: int = 20,
                 k_rrf: int = RRF_K) -> None:
        self.vector = vector
        self.depth, self.k_rrf = depth, k_rrf
        self.chunks = {c.id: c for c in doc_chunks}
        self.bm25 = BM25Index([(c.id, c.text) for c in doc_chunks])

    def search(self, query: str, k: int = 5, source_type: str | None = None,
               exclude_issues: Collection[int] = ()) -> list[Source]:
        if source_type != "doc":
            return self.vector.search(query, k=k, source_type=source_type,
                                      exclude_issues=exclude_issues)
        if k <= 0:
            raise ValueError(f"k doit être positif (reçu {k})")
        vector_hits = self.vector.search(query, k=self.depth, source_type="doc")
        by_id = {s.id: s for s in vector_hits}
        bm25_ids = [doc_id for doc_id, _ in self.bm25.search(query, self.depth)]
        fused = rrf([[s.id for s in vector_hits], bm25_ids], self.k_rrf)[:k]
        return [self._source(doc_id, score, by_id.get(doc_id)) for doc_id, score in fused]

    def _source(self, doc_id: str, score: float, vector_hit: Source | None) -> Source:
        if vector_hit is not None:
            base = vector_hit
            return Source(base.id, base.url, base.text, score, "doc", base.title)
        chunk = self.chunks[doc_id]
        return Source(chunk.id, str(chunk.metadata.get("url", "")), chunk.text, score, "doc",
                      _title("doc", chunk.metadata))
