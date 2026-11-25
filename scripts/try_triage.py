"""Triage d'une issue INDEXÉE avec le vrai modèle, pour juger le résultat à la main.

Usage :
    python scripts/try_triage.py 16885
    python scripts/try_triage.py 16885 --show-prompt
    python scripts/try_triage.py 16885 --num-ctx 4096

Refuse les issues d'évaluation. Le label GitHub (choix du rapporteur, souvent posé
automatiquement par le gabarit « Bug report ») est montré APRÈS le résultat, comme
repère imparfait, pas comme vérité.
"""

from __future__ import annotations

import argparse
import json
import sys

from _common import DATA, PROCESSED

from agent_support.agents import Ticket, TriageAgent, build_prompt
from agent_support.llm import LLMError, OllamaClient
from agent_support.llm.ollama_client import DEFAULT_NUM_CTX


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Triage d'une issue indexée.")
    parser.add_argument("number", type=int)
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    args = parser.parse_args(argv)

    split = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))
    if args.number in split["eval_numbers"]:
        print(f"Refusé : #{args.number} est une issue d'évaluation.", file=sys.stderr)
        return 1
    if args.number not in split["index_numbers"]:
        print(f"Inconnu : #{args.number} n'est pas une issue indexée.", file=sys.stderr)
        return 1

    issue = json.loads((DATA / "raw" / "issues" / f"{args.number}.json").read_text("utf-8"))
    ticket = Ticket.from_issue(issue)
    if args.show_prompt:
        system, prompt, _ = build_prompt(ticket)
        print(f"--- système ---\n{system}\n--- utilisateur ---\n{prompt}\n---------------")

    try:
        outcome = TriageAgent(OllamaClient(num_ctx=args.num_ctx)).triage(ticket)
    except LLMError as exc:
        print(f"Erreur LLM : {exc}", file=sys.stderr)
        return 1

    r, u = outcome.result, outcome.usage
    print(f"#{args.number} {issue['title']}")
    truncated = " (tronqué pour le prompt)" if outcome.truncated else ""
    print(f"corps : {len(ticket.body)} car.{truncated}")
    print(f"\n=> {r.type}, {r.priority}")
    print(f"   {r.justification}")
    print(f"\ntokens : {u.input_tokens} entrée / {u.output_tokens} sortie ; "
          f"latence {u.latency_s:.1f} s (num_ctx={args.num_ctx})")
    print(f"label GitHub du rapporteur (repère imparfait) : {issue['labels'] or 'aucun'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
