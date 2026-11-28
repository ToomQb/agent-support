"""Test de fumée du vérificateur sur eval/verifier_cases.jsonl (10 cas inventés à la main).

Usage :
    python scripts/check_verifier.py [--model qwen2.5:7b]

Une seule passe avec le vrai modèle. Pour chaque cas : contrôles en code (attendus /
obtenus), affirmations du vérificateur, sufficient (attendu / obtenu). Résumé en
entiers. Dix cas = test de fumée, pas une mesure de fidélité.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from _common import EVAL_DIR, PROJECT_ROOT
from dotenv import load_dotenv

from agent_support.agents.checks import run_checks
from agent_support.agents.verifier import VerifierAgent
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import LLMError, OllamaClient, resolve_model
from agent_support.triage_eval import prompt_hashes
from agent_support.verifier_cases import load_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test de fumée du vérificateur.")
    parser.add_argument("--cases", type=Path, default=EVAL_DIR / "verifier_cases.jsonl")
    parser.add_argument("--model", default=None, help="défaut : LLM_MODEL, sinon qwen2.5:7b")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(PROJECT_ROOT / ".env")
    model = resolve_model(args.model)
    verifier = VerifierAgent(OllamaClient(model=model))

    cases = load_cases(args.cases)
    print(f"{len(cases)} cas, vérificateur {model}\n")

    rows = []
    for case in cases:
        ticket, sources, draft, expected = case.ticket, case.sources, case.draft, case.expected
        checks = sorted({p.reason for p in run_checks(draft, sources, ticket)})
        row = {"id": case.id, "expected": expected, "checks": checks, "error": None}
        print(f"{case.id}  {case.description}")
        print(f"   contrôles en code : attendu {expected['checks']}, obtenu {checks}")
        try:
            outcome = verifier.verify(ticket, sources, draft)
        except LLMError as exc:
            row["error"] = "LLMError"
            print(f"   vérificateur : ERREUR LLM ({exc})\n")
            rows.append(row)
            continue
        verifier_problems = sorted({p.reason for p in outcome.problems})
        row.update(sufficient=outcome.sufficient, verifier_problems=verifier_problems,
                   claims=len(outcome.result.claims),
                   supported_claims=sum(c.supported for c in outcome.result.claims),
                   latency_s=round(outcome.usage.latency_s, 2))
        for c in outcome.result.claims:
            mark = "soutenue" if c.supported else "NON soutenue"
            print(f"   - [{c.source_id or 'aucune'}] {mark} : {c.claim}")
        print(f"   problèmes du vérificateur : {verifier_problems or 'aucun'}")
        print(f"   sufficient : attendu {expected['sufficient']}, obtenu {outcome.sufficient}"
              f"   ({outcome.result.reason})")
        print(f"   {outcome.usage.input_tokens} tokens en entrée, "
              f"{outcome.usage.latency_s:.1f} s\n")
        rows.append(row)

    ok = [r for r in rows if r["error"] is None]
    bad = [r for r in ok if r["expected"]["unsupported"]]
    good = [r for r in ok if not r["expected"]["unsupported"]]
    detected = sum("unsupported_claim" in r["verifier_problems"] for r in bad)
    detected_any = sum(bool(r["verifier_problems"] or r["checks"]) for r in bad)
    false_alarms = sum(bool(r["verifier_problems"]) for r in good)
    sufficient_ok = sum(r["sufficient"] == r["expected"]["sufficient"] for r in ok)
    checks_ok = sum(r["checks"] == sorted(r["expected"]["checks"]) for r in rows)
    summary = {
        "unsupported_detected_by_verifier": [detected, len(bad)],
        "unsupported_detected_by_checks_or_verifier": [detected_any, len(bad)],
        "false_alarms_on_faithful_answers": [false_alarms, len(good)],
        "sufficient_correct": [sufficient_ok, len(ok)],
        "code_checks_exact": [checks_ok, len(rows)],
        "llm_errors": len(rows) - len(ok),
    }
    print("Résumé (une passe, test de fumée sur 10 cas) :")
    print(f"  affirmations non soutenues détectées par le vérificateur : {detected}/{len(bad)}")
    print(f"  … par les contrôles en code OU le vérificateur          : {detected_any}/{len(bad)}")
    print(f"  fausses alarmes du vérificateur sur réponses fidèles    : {false_alarms}/{len(good)}")
    print(f"  sufficient correct                                       : {sufficient_ok}/{len(ok)}")
    print(f"  contrôles en code exactement conformes                   : {checks_ok}/{len(rows)}")
    print(f"  erreurs LLM                                              : {summary['llm_errors']}")

    now = datetime.now().astimezone()
    out = EVAL_DIR / "results" / f"verifier_{now:%Y%m%d-%H%M}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    hashes = prompt_hashes({n: (PROJECT_ROOT / "src/agent_support/agents/prompts" / f"{n}.md")
                            .read_text(encoding="utf-8")
                            for n in ("verifier_system", "verifier_user")})
    write_json_atomic(out, {"date": now.isoformat(timespec="seconds"), "model": model,
                            "prompt_sha256": hashes, "summary": summary, "cases": rows})
    print(f"\nRésumé écrit : {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
