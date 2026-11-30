"""Pipeline d'un ticket : résultat, étapes partagées, et deux orchestrations.

- process_ticket (point d'entrée) : exécute le graphe LangGraph (agent_support/graph.py).
- process_ticket_sequential : l'orchestration séquentielle d'origine, conservée comme
  référence ; les tests vérifient que le graphe donne exactement le même résultat.

Enchaînement : triage -> décision avant rédaction (P0, feature) -> recherche ->
suffisance des sources (une fois ; non suffisant -> escalade sans rédiger) ->
rédaction -> contrôles en code -> vérification des affirmations (demandes
d'informations écartées) -> décision (au plus une nouvelle rédaction). Les règles sont
dans agents/escalation.py ; ce module ne fait qu'enchaîner.

Mode « assistant » (mode="assistant") : aucun filtre LLM ne bloque. Pas de brouillon
seulement pour P0, feature, et une erreur de triage, de recherche ou de rédaction
(statut « no_draft »). Sinon une seule rédaction, statut « draft_ready » ou
« draft_with_warnings » selon les contrôles en code ; suffisance et vérificateur sont
gardés comme avis (« unavailable » si leur appel échoue). Le mode « filter » (défaut de
la fonction) est celui de l'étape 7.

- Agents injectés : les tests passent des faux.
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
from typing import Any, Literal

from chromadb.errors import ChromaError

from agent_support.agents.answer import AnswerAgent, Revision
from agent_support.agents.checks import Problem, run_checks
from agent_support.agents.escalation import (
    Verdict,
    after_sufficiency,
    after_verification,
    assistant_status,
    before_drafting,
    escalate,
)
from agent_support.agents.research import NumberedSource, ResearchAgent
from agent_support.agents.sufficiency import SufficiencyAgent
from agent_support.agents.triage import Ticket, TriageAgent
from agent_support.agents.verifier import VerifierAgent
from agent_support.llm import LLMError, LLMUsage

WORD_LIMIT_MARKER = "words, at most"  # message du validateur de DraftAnswer
Mode = Literal["filter", "assistant"]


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
    reason: str = ""  # mode assistant : le statut, ou la raison de « no_draft »
    mode: str = "filter"
    status: str | None = None  # mode assistant : no_draft, draft_ready, draft_with_warnings
    triage: dict[str, Any] | None = None  # type, priority, justification
    queries: list[str] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    sufficiency: dict[str, Any] | None = None  # missing_information, sufficient, raw, reason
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
            "mode": self.mode,
            "status": self.status,
            "triage": self.triage,
            "queries": self.queries,
            "sources": self.sources,
            "sufficiency": self.sufficiency,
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
        if self.sufficiency and self.sufficiency.get("unavailable"):
            data["sufficiency"] = {"unavailable": True, "error_type": "LLMError"}
        elif self.sufficiency:
            data["sufficiency"] = {
                "sufficient": self.sufficiency["sufficient"],
                "raw_sufficient": self.sufficiency["raw_sufficient"],
                "missing_information": len(self.sufficiency["missing_information"]),
            }
        data["verifications"] = [
            {"attempt": v["attempt"], "unavailable": True, "error_type": "LLMError"}
            if v.get("unavailable") else
            {"attempt": v["attempt"], "called": v["called"],
             "excluded_requests": len(v["excluded_requests"]),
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


def check_mode(mode: str) -> None:
    if mode not in ("filter", "assistant"):
        raise ValueError(f"mode inconnu : {mode!r}")


def record_step(result: PipelineResult, name: str, agent: Any, usage: LLMUsage) -> None:
    """Ajoute une étape LLM (nom, modèle, tokens, latence) au résultat."""
    result.steps.append(StepUsage(name, _model(agent), usage.input_tokens,
                                  usage.output_tokens, usage.latency_s))


def finish_result(result: PipelineResult, verdict: Verdict, *, assistant: bool, start: float,
                  step: str | None = None, exc: Exception | None = None) -> PipelineResult:
    """Termine le traitement : décision, raison, erreur éventuelle, latence totale."""
    result.decision, result.reason = verdict.decision, verdict.reason
    if assistant:  # P0, feature, erreur de triage / recherche / rédaction
        result.status = "no_draft"
    if exc is not None:
        result.error = {"step": step or "", "type": type(exc).__name__, "message": str(exc)}
    result.total_latency_s = time.perf_counter() - start
    return result


def process_ticket(
    ticket: Ticket,
    *,
    triage_agent: TriageAgent,
    research_agent: ResearchAgent,
    answer_agent: AnswerAgent,
    sufficiency_agent: SufficiencyAgent,
    verifier: VerifierAgent,
    exclude_issues: Collection[int] = (),
    mode: Mode = "filter",
) -> PipelineResult:
    """Point d'entrée : exécute le graphe LangGraph (même résultat que la version séquentielle)."""
    from agent_support.graph import build_graph, run_graph  # graph importe ce module

    check_mode(mode)
    graph = build_graph(triage_agent=triage_agent, research_agent=research_agent,
                        answer_agent=answer_agent, sufficiency_agent=sufficiency_agent,
                        verifier=verifier)
    return run_graph(graph, ticket, exclude_issues=exclude_issues, mode=mode)


def process_ticket_sequential(
    ticket: Ticket,
    *,
    triage_agent: TriageAgent,
    research_agent: ResearchAgent,
    answer_agent: AnswerAgent,
    sufficiency_agent: SufficiencyAgent,
    verifier: VerifierAgent,
    exclude_issues: Collection[int] = (),
    mode: Mode = "filter",
) -> PipelineResult:
    """Orchestration séquentielle d'origine (référence des tests d'équivalence)."""
    check_mode(mode)
    assistant = mode == "assistant"
    start = time.perf_counter()
    result = PipelineResult(ticket.number, mode=mode)

    def record(name: str, agent: Any, usage: LLMUsage) -> None:
        record_step(result, name, agent, usage)

    def finish(verdict: Verdict, step: str | None = None,
               exc: Exception | None = None) -> PipelineResult:
        return finish_result(result, verdict, assistant=assistant, start=start, step=step,
                             exc=exc)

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

    # 3. Suffisance des sources (jamais la réponse) ; non suffisant -> escalade sans rédiger
    try:
        judged = sufficiency_agent.assess(ticket, sources)
    except LLMError as exc:
        if not assistant:
            return finish(escalate("llm_error"), "sufficiency", exc)
        result.sufficiency = {"unavailable": True, "error_type": type(exc).__name__,
                              "message": str(exc)}
        return _assist(result, ticket, sources, answer_agent, verifier, record, start)
    record("sufficiency", sufficiency_agent, judged.usage)
    result.sufficiency = {"missing_information": list(judged.result.missing_information),
                          "sufficient": judged.sufficient,
                          "raw_sufficient": judged.raw_sufficient,
                          "reason": judged.result.reason}
    if assistant:
        return _assist(result, ticket, sources, answer_agent, verifier, record, start)
    verdict = after_sufficiency(judged.sufficient)
    if verdict is not None:
        return finish(verdict)

    # 4. Rédaction, contrôles, vérification ; au plus une nouvelle rédaction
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
        if verified.called:
            record(f"verify_{attempt}", verifier, verified.usage)
        result.verifications.append({
            "attempt": attempt, "called": verified.called,
            "excluded_requests": list(verified.excluded),
            "reason": verified.result.reason,
            "claims": [c.model_dump() for c in verified.result.claims],
            "problems": _problems(verified.problems),
        })

        problems = [*checks, *verified.problems]
        next_step = after_verification(problems, attempt)
        if next_step != "revise":
            return finish(next_step)
        revision = Revision(drafted.draft.answer, tuple(p.describe() for p in problems))
        attempt += 1


def _assist(
    result: PipelineResult,
    ticket: Ticket,
    sources: tuple[NumberedSource, ...],
    answer_agent: AnswerAgent,
    verifier: VerifierAgent,
    record: Any,
    start: float,
) -> PipelineResult:
    """Mode assistant après la suffisance : une rédaction, contrôles, avis du vérificateur."""
    result.decision = "escalate"  # tout brouillon passe par un humain
    try:
        drafted = answer_agent.answer(ticket, sources)
    except LLMError as exc:
        result.reason, result.status = "llm_error", "no_draft"
        result.error = {"step": "draft_1", "type": type(exc).__name__, "message": str(exc)}
        result.total_latency_s = time.perf_counter() - start
        return result
    record("draft_1", answer_agent, drafted.usage)
    checks = run_checks(drafted.draft, sources, ticket)
    result.drafts.append({"attempt": 1, "answer": drafted.draft.answer,
                          "cited_source_ids": list(drafted.draft.cited_source_ids),
                          "problems": _problems(checks)})
    try:
        verified = verifier.verify(ticket, sources, drafted.draft)
    except LLMError as exc:  # avis indisponible : le brouillon reste
        result.verifications.append({"attempt": 1, "unavailable": True,
                                     "error_type": type(exc).__name__, "message": str(exc)})
    else:
        if verified.called:
            record("verify_1", verifier, verified.usage)
        result.verifications.append({
            "attempt": 1, "called": verified.called,
            "excluded_requests": list(verified.excluded),
            "reason": verified.result.reason,
            "claims": [c.model_dump() for c in verified.result.claims],
            "problems": _problems(verified.problems),
        })
    result.status = result.reason = assistant_status(checks)
    result.total_latency_s = time.perf_counter() - start
    return result
