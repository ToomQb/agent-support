"""Orchestrateur simple (sans LangGraph) : un ticket -> réponse vérifiée ou escalade.

Enchaînement : triage -> décision avant rédaction (P0, feature) -> recherche ->
rédaction -> contrôles en code -> vérification -> décision (au plus une nouvelle
rédaction). Les règles sont dans agents/escalation.py ; ce module ne fait qu'enchaîner.

- Agents injectés : les tests passent des faux ; l'étape 8 reprendra ces fonctions
  dans LangGraph.
- Erreurs : LLMError -> « llm_error » ; ChromaError pendant la recherche ->
  « retrieval_error ». Toute autre exception remonte : une erreur de programmation
  ne doit pas devenir une escalade silencieuse.
- PipelineResult.to_dict(include_text=False) ne contient aucun texte (ni réponse, ni
  justification, ni affirmation, ni texte de source, ni message d'erreur) : c'est ce
  qui va dans les résultats versionnés.
"""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from typing import Any

from chromadb.errors import ChromaError

from agent_support.agents.answer import AnswerAgent, Revision
from agent_support.agents.checks import Problem, run_checks
from agent_support.agents.escalation import Verdict, after_verification, before_drafting, escalate
from agent_support.agents.research import NumberedSource, ResearchAgent
from agent_support.agents.triage import Ticket, TriageAgent
from agent_support.agents.verifier import VerifierAgent
from agent_support.llm import LLMError, LLMUsage

WORD_LIMIT_MARKER = "words, at most"  # message du validateur de DraftAnswer


@dataclass(frozen=True)
class StepUsage:
    name: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float


@dataclass
class PipelineResult:
    number: int | None
    decision: str = "escalate"
    reason: str = ""
    triage: dict[str, Any] | None = None  # type, priority, justification
    queries: list[str] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    drafts: list[dict[str, Any]] = field(default_factory=list)
    verifications: list[dict[str, Any]] = field(default_factory=list)
    error: dict[str, str] | None = None  # step, type, message
    steps: list[StepUsage] = field(default_factory=list)
    total_latency_s: float = 0.0

    @property
    def final_answer(self) -> str | None:
        return self.drafts[-1]["answer"] if self.decision == "answer" else None

    @property
    def word_limit_rejected(self) -> bool:
        """Rédaction rejetée (après relance) parce qu'elle dépassait 150 mots."""
        return bool(self.error and WORD_LIMIT_MARKER in self.error["message"])

    def tokens(self) -> tuple[int, int]:
        return (sum(s.input_tokens for s in self.steps), sum(s.output_tokens for s in self.steps))

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "number": self.number,
            "decision": self.decision,
            "reason": self.reason,
            "triage": self.triage,
            "queries": self.queries,
            "sources": self.sources,
            "drafts": self.drafts,
            "verifications": self.verifications,
            "error": self.error,
            "word_limit_rejected": self.word_limit_rejected,
            "steps": [asdict(s) for s in self.steps],
            "total_latency_s": round(self.total_latency_s, 3),
        }
        if include_text:
            return data
        data["triage"] = (
            {k: v for k, v in self.triage.items() if k != "justification"} if self.triage else None
        )
        data["queries"] = len(self.queries)  # les requêtes reprennent le ticket
        # Le titre d'une source issue est un titre de ticket : texte d'issue, retiré aussi.
        data["sources"] = [{k: v for k, v in s.items() if k not in ("text", "title")}
                           for s in self.sources]
        data["drafts"] = [
            {"attempt": d["attempt"], "words": len(d["answer"].split()),
             "cited_source_ids": d["cited_source_ids"],
             "problems": [p["reason"] for p in d["problems"]]}
            for d in self.drafts
        ]
        data["verifications"] = [
            {"attempt": v["attempt"], "sufficient": v["sufficient"],
             "claims": len(v["claims"]),
             "supported_claims": sum(c["supported"] for c in v["claims"]),
             "problems": [p["reason"] for p in v["problems"]]}
            for v in self.verifications
        ]
        if self.error:
            data["error"] = {k: v for k, v in self.error.items() if k != "message"}
        return data


def _model(agent: Any) -> str:
    """Nom du modèle de l'agent (attribut du client LLM), sans modifier les agents."""
    return str(getattr(getattr(agent, "_llm", None), "model", ""))


def _source_dict(s: NumberedSource) -> dict[str, Any]:
    return {"sid": s.sid, "source_type": s.source_type, "title": s.title, "url": s.url,
            "score": round(s.score, 4), "chunk_id": s.source.id, "text": s.text}


def _problems(problems: Collection[Problem]) -> list[dict[str, str]]:
    return [{"reason": p.reason, "detail": p.detail} for p in problems]


def process_ticket(
    ticket: Ticket,
    *,
    triage_agent: TriageAgent,
    research_agent: ResearchAgent,
    answer_agent: AnswerAgent,
    verifier: VerifierAgent,
    exclude_issues: Collection[int] = (),
) -> PipelineResult:
    start = time.perf_counter()
    result = PipelineResult(ticket.number)

    def record(name: str, agent: Any, usage: LLMUsage) -> None:
        result.steps.append(StepUsage(name, _model(agent), usage.input_tokens,
                                      usage.output_tokens, usage.latency_s))

    def finish(verdict: Verdict, step: str | None = None,
               exc: Exception | None = None) -> PipelineResult:
        result.decision, result.reason = verdict.decision, verdict.reason
        if exc is not None:
            result.error = {"step": step or "", "type": type(exc).__name__, "message": str(exc)}
        result.total_latency_s = time.perf_counter() - start
        return result

    # 1. Triage (agent figé : qwen2.5:3b)
    try:
        triaged = triage_agent.triage(ticket)
    except LLMError as exc:
        return finish(escalate("llm_error"), "triage", exc)
    record("triage", triage_agent, triaged.usage)
    t = triaged.result
    result.triage = {"type": t.type, "priority": t.priority, "justification": t.justification}
    verdict = before_drafting(t)
    if verdict is not None:
        return finish(verdict)

    # 2. Recherche (le ticket traité est exclu)
    t0 = time.perf_counter()
    try:
        found = research_agent.research(ticket, exclude_issues)
    except LLMError as exc:
        return finish(escalate("llm_error"), "research", exc)
    except ChromaError as exc:  # dont « hnsw segment reader » (voir retrieval/index.py)
        return finish(escalate("retrieval_error"), "research", exc)
    elapsed = time.perf_counter() - t0
    if research_agent.rewrite_enabled:
        record("rewrite", research_agent, found.usage)
    result.steps.append(StepUsage("search", "", 0, 0, max(0.0, elapsed - found.usage.latency_s)))
    result.queries = list(found.queries)
    result.sources = [_source_dict(s) for s in found.sources]
    sources = found.sources

    # 3. Rédaction, contrôles, vérification ; au plus une nouvelle rédaction
    revision: Revision | None = None
    attempt = 1
    while True:
        try:
            drafted = answer_agent.answer(ticket, sources, revision)
        except LLMError as exc:
            return finish(escalate("llm_error"), f"draft_{attempt}", exc)
        record(f"draft_{attempt}", answer_agent, drafted.usage)
        checks = run_checks(drafted.draft, sources, ticket)
        result.drafts.append({"attempt": attempt, "answer": drafted.draft.answer,
                              "cited_source_ids": list(drafted.draft.cited_source_ids),
                              "problems": _problems(checks)})
        try:
            verified = verifier.verify(ticket, sources, drafted.draft)
        except LLMError as exc:
            return finish(escalate("llm_error"), f"verify_{attempt}", exc)
        record(f"verify_{attempt}", verifier, verified.usage)
        result.verifications.append({
            "attempt": attempt, "sufficient": verified.sufficient,
            "reason": verified.result.reason,
            "claims": [c.model_dump() for c in verified.result.claims],
            "problems": _problems(verified.problems),
        })

        problems = [*checks, *verified.problems]
        next_step = after_verification(problems, verified.sufficient, attempt)
        if next_step != "revise":
            return finish(next_step)
        revision = Revision(drafted.draft.answer, tuple(p.describe() for p in problems))
        attempt += 1
