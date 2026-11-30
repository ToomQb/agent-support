"""Rejoue la suffisance et le nouveau vérificateur sur les brouillons que tu as relus.

Usage :
    python scripts/replay_review.py [--model qwen2.5:7b]

Entrées (par défaut, mesure du 26/11 à 12:54) :
- eval/pipeline_review_dev_v1.csv : tes étiquettes (numéros et étiquettes seulement) ;
- data/review/pipeline_dev_20261126-1254_all.md : sources et brouillons relus (texte) ;
- eval/results/pipeline_dev_20261126-1254_943deae3.json : chunk_id, score, citations ;
- eval/dev_candidates.jsonl : texte des tickets (jeu de développement uniquement).
Une passe : 1 appel de suffisance par ticket, 1 appel du vérificateur par brouillon
(quel que soit le verdict de suffisance). Rien n'est retouché après les résultats.
Sorties : eval/results/replay_dev_<date>_<hash>.json (sans texte, versionné) et
data/runs/replay_dev_<date>_<hash>.json (avec texte, ignoré par Git).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from _common import DATA, EVAL_DIR, PROCESSED, PROJECT_ROOT
from dotenv import load_dotenv

from agent_support.agents.checks import run_checks
from agent_support.agents.prompts import load_prompt
from agent_support.agents.sufficiency import SufficiencyAgent
from agent_support.agents.verifier import VerifierAgent
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import LLMError, OllamaClient, resolve_model
from agent_support.llm.ollama_client import DEFAULT_NUM_CTX
from agent_support.review_replay import (
    CATEGORIES,
    RULE,
    DraftOutcome,
    ReplayDataError,
    draft_key,
    parse_review_csv,
    parse_review_markdown,
    rebuild,
    rule_satisfied,
    simulation,
    sources_by_ticket,
    sufficiency_matrix,
    verifier_errors,
)
from agent_support.triage_eval import (
    EvalDataError,
    EvalGuardError,
    Score,
    check_paths,
    dataset_kind,
    load_tickets,
    prompt_hashes,
)

PROMPTS = ("sufficiency_system", "sufficiency_user", "verifier_system", "verifier_user")
LIMITS = (
    "ces 20 tickets ont servi à concevoir ces changements : ce sont des tickets de "
    "réglage, résultats optimistes",
    "même modèle (qwen2.5:7b) pour le rédacteur, l'agent de suffisance et le vérificateur",
    "une seule passe",
    "déterminisme imparfait : une autre passe peut donner d'autres verdicts",
    "simulation : contrôles en code et nouvelle rédaction non pris en compte",
)


def pct(x: float) -> str:
    return f"{round(100 * x)} %"


def wilson(score: Score) -> str:
    lo, hi = score.ci95
    return f"{score.correct}/{score.total}  IC95 Wilson [{pct(lo)} ; {pct(hi)}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relecture des étiquettes de la revue v1.")
    parser.add_argument("--labels", type=Path, default=EVAL_DIR / "pipeline_review_dev_v1.csv")
    parser.add_argument("--review", type=Path,
                        default=DATA / "review" / "pipeline_dev_20261126-1254_all.md")
    parser.add_argument("--summary", type=Path, default=EVAL_DIR / "results" /
                        "pipeline_dev_20261126-1254_943deae3.json")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "dev_candidates.jsonl")
    parser.add_argument("--model", default=None, help="défaut : LLM_MODEL, sinon qwen2.5:7b")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    parser.add_argument("--dry-run", action="store_true",
                        help="contrôle la reconstruction (sans appel LLM) puis s'arrête")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        check_paths([args.candidates, args.labels], EVAL_DIR, final=False)  # avant d'ouvrir
        for path in (args.labels, args.review, args.summary, args.candidates):
            if not path.exists():
                raise EvalDataError(f"Fichier absent : {path}")
        labels = parse_review_csv(args.labels)
        source_labels = sources_by_ticket(labels)
        reviewed = parse_review_markdown(args.review.read_text(encoding="utf-8"))
        versioned = {t["number"]: t for t in
                     json.loads(args.summary.read_text(encoding="utf-8"))["tickets"]}
        tickets = load_tickets(args.candidates)
        eval_numbers = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))[
            "eval_numbers"]
        dataset_kind(source_labels, eval_numbers, final=False)  # refuse un ticket d'éval
        missing = [n for n in source_labels if n not in reviewed or n not in versioned
                   or n not in tickets]
        if missing:
            raise ReplayDataError(f"tickets introuvables : {missing}")
        rebuilt = {n: rebuild(reviewed[n], versioned[n]) for n in source_labels}
        for lab in labels:
            if lab.attempt not in rebuilt[lab.number][1]:
                raise ReplayDataError(f"#{lab.number} : brouillon {lab.attempt} absent")
    except (EvalGuardError, EvalDataError, ReplayDataError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        n_sources = sum(len(s) for s, _ in rebuilt.values())
        n_rebuilt = sum(len(d) for _, d in rebuilt.values())
        print(f"Reconstruction cohérente : {len(rebuilt)} tickets, {n_sources} sources, "
              f"{n_rebuilt} brouillons ; {len(labels)} étiquettes de brouillon")
        return 0

    load_dotenv(PROJECT_ROOT / ".env")
    model = resolve_model(args.model)
    llm = OllamaClient(model=model, num_ctx=args.num_ctx)
    sufficiency, verifier = SufficiencyAgent(llm), VerifierAgent(llm)
    hashes = prompt_hashes({name: load_prompt(name) for name in PROMPTS})
    n_drafts = len(labels)
    print(f"{len(source_labels)} tickets, {n_drafts} brouillons ; modèle {model}, num_ctx "
          f"{args.num_ctx}, prompts {hashes['combined'][:8]} (figés pour cette mesure)")
    print(f"Règle de décision fixée avant les résultats : {RULE}\n")

    # 1. Suffisance : un appel par ticket, sur les sources que tu as étiquetées
    tickets_out: dict[int, dict] = {}
    for n in source_labels:
        try:
            out = sufficiency.assess(tickets[n], rebuilt[n][0])
        except LLMError as exc:
            tickets_out[n] = {"error": "LLMError", "message": str(exc)}
            print(f"  suffisance #{n} : ERREUR LLM", file=sys.stderr)
            continue
        tickets_out[n] = {"sufficient": out.sufficient, "raw_sufficient": out.raw_sufficient,
                          "missing_information": list(out.result.missing_information),
                          "reason": out.result.reason,
                          "latency_s": round(out.usage.latency_s, 2)}
        print(f"  suffisance #{n} : {out.sufficient} (brut {out.raw_sufficient})",
              file=sys.stderr)

    # 2. Vérificateur : un appel par brouillon
    multiple = {n for n in source_labels if len(rebuilt[n][1]) > 1}
    drafts_out, outcomes = [], []
    for lab in labels:
        n, key = lab.number, draft_key(lab.number, lab.attempt, lab.number in multiple)
        sources, drafts = rebuilt[n]
        draft = drafts[lab.attempt]
        checks = sorted({p.reason for p in run_checks(draft, sources, tickets[n])})
        row = {"key": key, "number": n, "attempt": lab.attempt, "category": lab.category,
               "faithful": lab.faithful, "useful": lab.useful, "code_checks": checks}
        try:
            v = verifier.verify(tickets[n], sources, draft)
        except LLMError as exc:
            row.update(error="LLMError", message=str(exc))
            drafts_out.append(row)
            print(f"  vérificateur {key} : ERREUR LLM", file=sys.stderr)
            continue
        problems = sorted({p.reason for p in v.problems})
        row.update(called=v.called, problems=problems, excluded_requests=list(v.excluded),
                   claims=[c.model_dump() for c in v.result.claims], reason=v.result.reason,
                   latency_s=round(v.usage.latency_s, 2))
        drafts_out.append(row)
        print(f"  vérificateur {key} : {problems or 'aucun problème'} ; "
              f"{len(v.excluded)} phrase(s) écartée(s)", file=sys.stderr)
        sufficient = tickets_out[n].get("sufficient")
        if sufficient is not None:
            outcomes.append(DraftOutcome(key, lab, sufficient, bool(problems),
                                         bool(problems or checks)))

    errors = [n for n, t in tickets_out.items() if "error" in t]
    errors += [r["key"] for r in drafts_out if "error" in r]
    ok_tickets = {n: t for n, t in tickets_out.items() if "error" not in t}

    # --- rapport ---
    report: dict = {}
    print("\na. Suffisance contre tes étiquettes « sources contiennent la réponse »")
    for variant in ("raw_sufficient", "sufficient"):
        res = sufficiency_matrix(source_labels, {n: t[variant] for n, t in ok_tickets.items()})
        report[variant] = res
        name = "brut (raw_sufficient)" if variant == "raw_sufficient" else "après normalisation"
        print(f"\n  {name} — tickets clairs (lignes = toi, colonnes = agent)")
        print(f"  {'':<6}{'suffisant':>11}{'non suffisant':>15}")
        for lab, counts in res["matrix"].items():
            print(f"  {lab:<6}{counts['suffisant']:>11}{counts['non suffisant']:>15}")
        p = res["partial"]
        print(f"  « partiellement » ({sum(p.values())}) : {p['suffisant']} suffisant, "
              f"{p['non suffisant']} non suffisant")
        print(f"  désaccords (tickets clairs) : "
              f"{', '.join(f'#{n}' for n in res['disagreements']) or 'aucun'}")
    normalized = [n for n, t in ok_tickets.items() if t["raw_sufficient"] != t["sufficient"]]
    print(f"  normalisations (sufficient=true avec information manquante) : {len(normalized)}"
          f" {' '.join(f'#{n}' for n in normalized)}")

    print("\nb. Vérificateur contre tes étiquettes « brouillon fidèle »")
    for with_checks in (False, True):
        e = verifier_errors(outcomes, with_checks)
        report["verifier_with_checks" if with_checks else "verifier"] = e
        name = "contrôles en code OU vérificateur" if with_checks else "vérificateur seul"
        print(f"  {name} : fausses alarmes {len(e['false_alarms'])}/{e['faithful']} "
              f"{' '.join(e['false_alarms'])} ; oublis {len(e['misses'])}/{e['unfaithful']} "
              f"{' '.join(e['misses'])}")
    print("  phrases écartées comme demandes, par brouillon : " + ", ".join(
        f"{r['key']}={len(r['excluded_requests'])}" for r in drafts_out if "error" not in r))

    print("\nSimulation : la suffisance ET le vérificateur laissent passer le brouillon")
    table = simulation(outcomes)
    print(f"  {'catégorie':<11}{'passent':>9}  numéros (passent) / (bloqués)")
    for cat in CATEGORIES:
        t = table[cat]
        print(f"  {cat:<11}{t['score'].correct:>4}/{t['score'].total:<4} "
              f"{' '.join(t['passed']) or '—'} / {' '.join(t['blocked']) or '—'}")
    print(f"  bons qui passent        : {wilson(table['bon']['score'])}")
    print(f"  dangereux qui passent   : {wilson(table['dangereux']['score'])}")
    satisfied = rule_satisfied(table)
    print(f"\nRègle : {RULE}")
    print(f"  -> règle satisfaite : {'oui' if satisfied else 'non'}")
    print(f"\nErreurs LLM : {len(errors)} {errors or ''}")
    print("\nLimites :")
    for limit in LIMITS:
        print(f"  - {limit}")

    now = datetime.now().astimezone()
    stamp, h = f"{now:%Y%m%d-%H%M}", hashes["combined"][:8]
    context = {"date": now.isoformat(timespec="seconds"), "model": model,
               "num_ctx": args.num_ctx, "prompt_sha256": hashes,
               "labels_file": args.labels.name, "replayed_summary": args.summary.name,
               "rule": RULE, "rule_satisfied": satisfied, "limits": list(LIMITS),
               "llm_errors": errors}
    sim = {cat: {"passed": t["passed"], "blocked": t["blocked"], **t["score"].to_dict()}
           for cat, t in table.items()}
    public = {
        **context, "sufficiency": {k: report[k] for k in ("raw_sufficient", "sufficient")},
        "normalized": normalized, "verifier": report["verifier"],
        "verifier_with_checks": report["verifier_with_checks"], "simulation": sim,
        "tickets": [{"number": n, "sources_label": source_labels[n],
                     **({"error": "LLMError"} if "error" in t else {
                         "sufficient": t["sufficient"], "raw_sufficient": t["raw_sufficient"],
                         "missing_information": len(t["missing_information"])})}
                    for n, t in tickets_out.items()],
        "drafts": [{k: (len(v) if k in ("excluded_requests", "claims") else v)
                    for k, v in r.items() if k not in ("reason", "message")}
                   for r in drafts_out],
    }
    out = EVAL_DIR / "results" / f"replay_dev_{stamp}_{h}.json"
    write_json_atomic(out, public)
    full = DATA / "runs" / f"replay_dev_{stamp}_{h}.json"
    full.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(full, {**context, "tickets": tickets_out, "drafts": drafts_out})
    print(f"\nRésumé (sans texte) : {out.relative_to(PROJECT_ROOT)}")
    print(f"Complet (avec texte, ignoré par Git) : {full.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
