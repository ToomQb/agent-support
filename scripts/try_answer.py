"""Recherche + rédaction sur une issue INDEXÉE, avec le vrai modèle, pour juger à la main.

Usage :
    python scripts/try_answer.py 16885
    python scripts/try_answer.py 16885 --show-prompt
    python scripts/try_answer.py 16885 --model qwen2.5:3b --n-docs 4 --n-issues 3

Refuse les issues d'évaluation. Le ticket lui-même est exclu de la recherche (règle du
CLAUDE.md : il est dans l'index). Modèle : --model, sinon LLM_MODEL (.env), sinon 7b.
"""

from __future__ import annotations

import argparse
import json
import sys

from _common import DATA, PROCESSED, PROJECT_ROOT, open_retriever
from dotenv import load_dotenv

from agent_support.agents import AnswerAgent, ResearchAgent, Ticket
from agent_support.agents.answer import build_answer_prompt
from agent_support.agents.research import build_research_prompt
from agent_support.llm import LLMError, LLMUsage, OllamaClient, resolve_model


def usage_line(name: str, u: LLMUsage) -> str:
    return f"{name} : {u.input_tokens} tokens en entrée, {u.output_tokens} en sortie, " \
           f"{u.latency_s:.1f} s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recherche et rédaction sur une issue indexée.")
    parser.add_argument("number", type=int)
    parser.add_argument("--model", default=None, help="défaut : LLM_MODEL, sinon qwen2.5:7b")
    parser.add_argument("--n-docs", type=int, default=4)
    parser.add_argument("--n-issues", type=int, default=3)
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    split = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))
    if args.number in split["eval_numbers"]:
        print(f"Refusé : #{args.number} est une issue d'évaluation.", file=sys.stderr)
        return 1
    if args.number not in split["index_numbers"]:
        print(f"Inconnu : #{args.number} n'est pas une issue indexée.", file=sys.stderr)
        return 1

    load_dotenv(PROJECT_ROOT / ".env")
    model = resolve_model(args.model)
    issue = json.loads((DATA / "raw" / "issues" / f"{args.number}.json").read_text("utf-8"))
    ticket = Ticket.from_issue(issue)
    llm = OllamaClient(model=model)
    research = ResearchAgent(llm, open_retriever(), n_docs=args.n_docs, n_issues=args.n_issues)
    print(f"#{args.number} {issue['title']}\nmodèle : {model}")

    if args.show_prompt:
        system, prompt, _ = build_research_prompt(ticket)
        print(f"\n--- recherche : système ---\n{system}\n--- recherche : utilisateur ---\n{prompt}")

    try:
        found = research.research(ticket, exclude_issues={args.number})
    except LLMError as exc:
        print(f"Erreur LLM (réécriture) : {exc}", file=sys.stderr)
        return 1
    # Assertion de sûreté, redondante avec le filtre ChromaDB : le ticket ne se cite pas.
    own = f"issue:{args.number}#"
    assert not any(s.source.id.startswith(own) for s in found.sources), "ticket traité retrouvé"

    print("\nRequêtes :")
    for q in found.queries:
        print(f"  - {q}")
    print("\nSources :")
    for s in found.sources:
        print(f"  {s.sid:<4}[{s.source_type:<5}] {s.score:.3f}  {s.title[:70]}\n"
              f"        {s.url}")

    if args.show_prompt:
        system, prompt, _ = build_answer_prompt(ticket, found.sources)
        print(f"\n--- rédaction : système ---\n{system}\n--- rédaction : utilisateur ---\n{prompt}")

    try:
        outcome = AnswerAgent(llm).answer(ticket, found.sources)
    except LLMError as exc:
        print(f"Erreur LLM (rédaction) : {exc}", file=sys.stderr)
        return 1

    d, c = outcome.draft, outcome.check
    print(f"\nRéponse ({len(d.answer.split())} mots) :\n{d.answer}")
    print(f"\nSources citées (liste) : {', '.join(d.cited_source_ids) or 'aucune'}")
    status = f"SIGNALÉE : identifiants inexistants {list(c.unknown)}" if c.flagged else "valides"
    print(f"Citations : {status}")
    if c.not_listed or c.not_in_text:
        print(f"  (info) dans le texte sans la liste : {list(c.not_listed)} ; "
              f"dans la liste sans le texte : {list(c.not_in_text)}")
    print(f"\n{usage_line('réécriture', found.usage)}\n{usage_line('rédaction ', outcome.usage)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
