"""Orchestration du pipeline en graphe LangGraph (même résultat que process_ticket_sequential).

Nœuds (chacun appelle un agent ou une fonction existante, sans rien changer) :
    triage -> gate (P0, feature) -> research -> sufficiency -> draft -> checks -> verify
    -> decide, avec une boucle decide -> draft pour l'unique nouvelle rédaction.
- Sorties anticipées par arêtes conditionnelles : chaque nœud pose `route` dans l'état
  (« continue », « end » ou « revise ») ; le résultat est alors déjà complet.
- Les deux modes (« filter », étape 7 ; « assistant ») sont UN seul graphe : `mode` est un
  champ de l'état, lu par les nœuds sufficiency, draft, verify et decide.
- Erreurs : seuls LLMError et ChromaError sont interceptés, aux mêmes endroits que
  l'orchestration séquentielle ; toute autre exception remonte telle quelle.
- Le résultat est le PipelineResult existant (mêmes champs, tokens et latences par
  étape) ; les fonctions record_step, finish_result, _source_dict et _problems sont
  celles de pipeline.py.
- Pas de checkpointer : l'état reste en mémoire (il contient le texte du ticket).
"""

from __future__ import annotations

import time
from collections.abc import Collection
from typing import Any, TypedDict

from chromadb.errors import ChromaError
from langgraph.graph import END, START, StateGraph

from agent_support.agents.answer import DraftAnswer, Revision
from agent_support.agents.checks import Problem, run_checks
from agent_support.agents.escalation import (
    after_sufficiency,
    after_verification,
    assistant_status,
    before_drafting,
    escalate,
)
from agent_support.agents.research import NumberedSource
from agent_support.agents.triage import Ticket, TriageResult
from agent_support.llm import LLMError
from agent_support.pipeline import (
    Mode,
    PipelineResult,
    StepUsage,
    _problems,
    _source_dict,
    check_mode,
    finish_result,
    record_step,
)

NODES = ("triage", "gate", "research", "sufficiency", "draft", "checks", "verify", "decide")


class PipelineState(TypedDict, total=False):
    # entrées
    ticket: Ticket
    exclude_issues: Collection[int]
    mode: str
    # résultat, rempli au fil des nœuds
    result: PipelineResult
    # valeurs de travail
    start: float
    route: str  # « continue », « end » ou « revise »
    triage: TriageResult
    sources: tuple[NumberedSource, ...]
    attempt: int
    revision: Revision | None
    draft: DraftAnswer
    checks: list[Problem]
    verifier_problems: list[Problem]


def build_graph(*, triage_agent: Any, research_agent: Any, answer_agent: Any,
                sufficiency_agent: Any, verifier: Any) -> Any:
    """Graphe compilé ; les agents sont capturés par les nœuds (injectables dans les tests)."""

    def end(state: PipelineState, verdict: Any, step: str | None = None,
            exc: Exception | None = None) -> PipelineState:
        finish_result(state["result"], verdict, assistant=state["mode"] == "assistant",
                      start=state["start"], step=step, exc=exc)
        return {"route": "end"}

    def triage(state: PipelineState) -> PipelineState:
        result = state["result"]
        try:
            triaged = triage_agent.triage(state["ticket"])
        except LLMError as exc:
            return end(state, escalate("llm_error"), "triage", exc)
        record_step(result, "triage", triage_agent, triaged.usage)
        t = triaged.result
        result.triage = {"type": t.type, "priority": t.priority,
                         "justification": t.justification}
        return {"route": "continue", "triage": t}

    def gate(state: PipelineState) -> PipelineState:
        verdict = before_drafting(state["triage"])
        return end(state, verdict) if verdict is not None else {"route": "continue"}

    def research(state: PipelineState) -> PipelineState:
        result = state["result"]
        t0 = time.perf_counter()
        try:
            found = research_agent.research(state["ticket"], state["exclude_issues"])
        except LLMError as exc:
            return end(state, escalate("llm_error"), "research", exc)
        except ChromaError as exc:  # dont « hnsw segment reader » (journalisé par le retriever)
            return end(state, escalate("retrieval_error"), "research", exc)
        elapsed = time.perf_counter() - t0
        if research_agent.rewrite_enabled:
            record_step(result, "rewrite", research_agent, found.usage)
        result.steps.append(StepUsage("search", "", 0, 0,
                                      max(0.0, elapsed - found.usage.latency_s)))
        result.queries = list(found.queries)
        result.sources = [_source_dict(s) for s in found.sources]
        return {"route": "continue", "sources": found.sources}

    def sufficiency(state: PipelineState) -> PipelineState:
        result, assistant = state["result"], state["mode"] == "assistant"
        try:
            judged = sufficiency_agent.assess(state["ticket"], state["sources"])
        except LLMError as exc:
            if not assistant:
                return end(state, escalate("llm_error"), "sufficiency", exc)
            result.sufficiency = {"unavailable": True, "error_type": type(exc).__name__,
                                  "message": str(exc)}
            return {"route": "continue"}
        record_step(result, "sufficiency", sufficiency_agent, judged.usage)
        result.sufficiency = {"missing_information": list(judged.result.missing_information),
                              "sufficient": judged.sufficient,
                              "raw_sufficient": judged.raw_sufficient,
                              "reason": judged.result.reason}
        if not assistant:
            verdict = after_sufficiency(judged.sufficient)
            if verdict is not None:
                return end(state, verdict)
        return {"route": "continue"}

    def draft(state: PipelineState) -> PipelineState:
        result, attempt = state["result"], state["attempt"]
        try:
            if state["mode"] == "assistant":
                result.decision = "escalate"  # tout brouillon passe par un humain
                drafted = answer_agent.answer(state["ticket"], state["sources"])
            else:
                drafted = answer_agent.answer(state["ticket"], state["sources"],
                                              state["revision"])
        except LLMError as exc:
            return end(state, escalate("llm_error"), f"draft_{attempt}", exc)
        record_step(result, f"draft_{attempt}", answer_agent, drafted.usage)
        return {"route": "continue", "draft": drafted.draft}

    def checks(state: PipelineState) -> PipelineState:
        drafted = state["draft"]
        found = run_checks(drafted, state["sources"], state["ticket"])
        state["result"].drafts.append({"attempt": state["attempt"], "answer": drafted.answer,
                                       "cited_source_ids": list(drafted.cited_source_ids),
                                       "problems": _problems(found)})
        return {"checks": found}

    def verify(state: PipelineState) -> PipelineState:
        result, attempt = state["result"], state["attempt"]
        try:
            verified = verifier.verify(state["ticket"], state["sources"], state["draft"])
        except LLMError as exc:
            if state["mode"] != "assistant":
                return end(state, escalate("llm_error"), f"verify_{attempt}", exc)
            result.verifications.append({"attempt": attempt, "unavailable": True,
                                         "error_type": type(exc).__name__,
                                         "message": str(exc)})
            return {"route": "continue", "verifier_problems": []}
        if verified.called:
            record_step(result, f"verify_{attempt}", verifier, verified.usage)
        result.verifications.append({
            "attempt": attempt, "called": verified.called,
            "excluded_requests": list(verified.excluded),
            "reason": verified.result.reason,
            "claims": [c.model_dump() for c in verified.result.claims],
            "problems": _problems(verified.problems),
        })
        return {"route": "continue", "verifier_problems": list(verified.problems)}

    def decide(state: PipelineState) -> PipelineState:
        result = state["result"]
        if state["mode"] == "assistant":  # statut fondé sur les seules alertes en code
            result.status = result.reason = assistant_status(state["checks"])
            result.total_latency_s = time.perf_counter() - state["start"]
            return {"route": "end"}
        problems = [*state["checks"], *state["verifier_problems"]]
        next_step = after_verification(problems, state["attempt"])
        if next_step != "revise":
            return end(state, next_step)
        return {"route": "revise", "attempt": state["attempt"] + 1,
                "revision": Revision(state["draft"].answer,
                                     tuple(p.describe() for p in problems))}

    graph = StateGraph(PipelineState)
    for name, node in (("triage", triage), ("gate", gate), ("research", research),
                       ("sufficiency", sufficiency), ("draft", draft), ("checks", checks),
                       ("verify", verify), ("decide", decide)):
        graph.add_node(name, node)

    def route(state: PipelineState) -> str:
        return state["route"]

    graph.add_edge(START, "triage")
    for node, following in (("triage", "gate"), ("gate", "research"),
                            ("research", "sufficiency"), ("sufficiency", "draft"),
                            ("draft", "checks"), ("verify", "decide")):
        graph.add_conditional_edges(node, route, {"continue": following, "end": END})
    graph.add_edge("checks", "verify")
    graph.add_conditional_edges("decide", route, {"revise": "draft", "end": END})
    return graph.compile()


def run_graph(graph: Any, ticket: Ticket, *, exclude_issues: Collection[int] = (),
              mode: Mode = "filter") -> PipelineResult:
    """Traite un ticket avec le graphe compilé ; renvoie le PipelineResult."""
    check_mode(mode)
    state: PipelineState = {
        "ticket": ticket, "exclude_issues": exclude_issues, "mode": mode,
        "result": PipelineResult(ticket.number, mode=mode), "start": time.perf_counter(),
        "attempt": 1, "revision": None, "route": "continue",
    }
    return graph.invoke(state)["result"]
