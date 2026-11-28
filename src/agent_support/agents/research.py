"""Agent de recherche : ticket -> 1 à 3 requêtes -> sources numérotées S1, S2…

Choix principaux :
- Réécriture par le LLM (sortie structurée SearchQueries) : un ticket mêle souvent
  logs, contexte et question ; des requêtes courtes, dans le vocabulaire de la doc,
  rapprochent la recherche sémantique des bons passages.
- Docs et issues interrogées SÉPARÉMENT, avec un quota chacune : on ne compare jamais
  leurs scores (une issue bavarde ne doit pas évincer la doc).
- Plusieurs requêtes : entrelacement par rang (1er de chaque requête, puis 2e…), sans
  comparer les scores d'une requête à l'autre ; doublons supprimés.
- Issues : un chunk au plus par issue, pour citer des tickets différents.
- Le ticket traité est exclu de la recherche (exclude_issues, filtre dans ChromaDB).
- Aucun seuil : l'agent ne juge jamais si les sources suffisent (étape 7).
- rewrite=False : pas de réécriture, la requête est le titre (pour mesurer l'apport
  de la réécriture à l'étape 9). Le comportement par défaut reste la réécriture.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agent_support.agents.prompts import load_prompt, render_prompt
from agent_support.agents.triage import MAX_TITLE_CHARS, Ticket, prepare_body
from agent_support.llm import LLMClient, LLMUsage
from agent_support.retrieval import Source

# Une issue a jusqu'à 8 chunks : on en demande plus par requête pour garder
# assez d'issues DIFFÉRENTES après « un chunk par issue ».
ISSUE_FETCH_FACTOR = 3
# Sans réécriture et sans titre : début du corps comme requête.
FALLBACK_QUERY_CHARS = 150

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=150)]


class SearchQueries(BaseModel):
    """Sortie de la réécriture."""

    model_config = ConfigDict(extra="forbid")

    queries: list[Query] = Field(min_length=1, max_length=3, description="1 to 3 short queries.")


@dataclass(frozen=True)
class NumberedSource:
    """Une source avec son identifiant de citation (S1, S2…)."""

    sid: str
    source: Source

    @property
    def source_type(self) -> str:
        return self.source.source_type

    @property
    def title(self) -> str:
        return self.source.title

    @property
    def url(self) -> str:
        return self.source.url

    @property
    def score(self) -> float:
        return self.source.score

    @property
    def text(self) -> str:
        return self.source.text


@dataclass(frozen=True)
class ResearchResult:
    queries: tuple[str, ...]
    sources: tuple[NumberedSource, ...]
    usage: LLMUsage
    truncated: bool


class Searcher(Protocol):
    def search(
        self,
        query: str,
        k: int = 5,
        source_type: str | None = None,
        exclude_issues: Collection[int] = (),
    ) -> list[Source]: ...


def unique_queries(queries: Iterable[str]) -> list[str]:
    """Supprime les requêtes identiques à la casse et aux espaces près (ordre conservé)."""
    seen: set[str] = set()
    result = []
    for query in queries:
        key = " ".join(query.split()).casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(" ".join(query.split()))
    return result


def issue_key(source: Source) -> str:
    """« issue:123#4 » -> « issue:123 » : un seul chunk par issue."""
    return source.id.split("#", 1)[0]


def interleave(
    ranked: Sequence[Sequence[Source]], limit: int, key: Callable[[Source], str] = lambda s: s.id
) -> list[Source]:
    """1er de chaque liste, puis 2e… ; doublons (même clé) supprimés ; au plus `limit`."""
    seen: set[str] = set()
    result: list[Source] = []
    for rank in range(max((len(r) for r in ranked), default=0)):
        for results in ranked:
            if rank >= len(results):
                continue
            source = results[rank]
            if key(source) in seen:
                continue
            seen.add(key(source))
            result.append(source)
            if len(result) == limit:
                return result
    return result


def number_sources(docs: Sequence[Source], issues: Sequence[Source]) -> tuple[NumberedSource, ...]:
    """Docs d'abord, puis issues : S1, S2…"""
    return tuple(NumberedSource(f"S{i}", s) for i, s in enumerate([*docs, *issues], 1))


def title_query(ticket: Ticket) -> str:
    """Requête sans réécriture : le titre, ou à défaut le début du corps."""
    title = " ".join(ticket.title[:MAX_TITLE_CHARS].split())
    return title or " ".join(ticket.body.split())[:FALLBACK_QUERY_CHARS] or "(empty)"


def build_research_prompt(ticket: Ticket) -> tuple[str, str, bool]:
    """Renvoie (prompt système, prompt utilisateur, corps tronqué ?), comme le triage."""
    body, truncated = prepare_body(ticket.body)
    user = render_prompt(
        "research_user",
        title=ticket.title[:MAX_TITLE_CHARS].strip() or "(no title)",
        body=body.strip() or "(empty)",
    )
    return load_prompt("research_system"), user, truncated


class ResearchAgent:
    def __init__(
        self,
        llm: LLMClient,
        retriever: Searcher,
        n_docs: int = 4,
        n_issues: int = 3,
        rewrite: bool = True,
    ) -> None:
        if n_docs < 0 or n_issues < 0 or n_docs + n_issues == 0:
            raise ValueError(f"quotas invalides : n_docs={n_docs}, n_issues={n_issues}")
        self._llm = llm
        self._retriever = retriever
        self.n_docs = n_docs
        self.n_issues = n_issues
        self.rewrite_enabled = rewrite

    def rewrite(self, ticket: Ticket) -> tuple[list[str], LLMUsage, bool]:
        system, prompt, truncated = build_research_prompt(ticket)
        response = self._llm.complete_structured(prompt, SearchQueries, system=system)
        return unique_queries(response.value.queries), response.usage, truncated

    def search(
        self, queries: Sequence[str], exclude_issues: Collection[int] = ()
    ) -> tuple[NumberedSource, ...]:
        docs: list[Source] = []
        issues: list[Source] = []
        if self.n_docs:
            per_query = [self._retriever.search(q, k=self.n_docs, source_type="doc")
                         for q in queries]
            docs = interleave(per_query, self.n_docs)
        if self.n_issues:
            per_query = [
                self._retriever.search(q, k=self.n_issues * ISSUE_FETCH_FACTOR,
                                       source_type="issue", exclude_issues=exclude_issues)
                for q in queries
            ]
            issues = interleave(per_query, self.n_issues, key=issue_key)
        return number_sources(docs, issues)

    def research(self, ticket: Ticket, exclude_issues: Collection[int] = ()) -> ResearchResult:
        if self.rewrite_enabled:
            queries, usage, truncated = self.rewrite(ticket)
        else:
            queries, usage, truncated = [title_query(ticket)], LLMUsage(0, 0, 0.0), False
        sources = self.search(queries, exclude_issues)
        return ResearchResult(tuple(queries), sources, usage, truncated)
