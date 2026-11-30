"""Mesure du pipeline complet sur un jeu annoté : répondre ou escalader, comparé à « escalate ».

Usage (jeu de développement, par défaut) :
    python scripts/eval_pipeline.py                 # mode assistant (défaut)
    python scripts/eval_pipeline.py --mode filter   # mode de l'étape 7 (filtres LLM)
    python scripts/eval_pipeline.py --mode filter --review-all
    python scripts/eval_pipeline.py --no-rewrite --model qwen2.5:7b

Mode assistant : aucune décision répondre / escalader ; statuts (no_draft, draft_ready,
draft_with_warnings), alertes en code par raison, avis de suffisance et du vérificateur ;
le fichier de revue de chaque brouillon est toujours écrit (data/review/…_assistant.md).

Mêmes garde-fous qu'eval_triage.py : le jeu d'évaluation est refusé sans --final.
Sorties : résumé JSON sans texte dans eval/results/ (versionné) ; résultats complets
avec texte dans data/runs/ et fichiers de revue Markdown dans data/review/ (ignorés
par Git).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from _common import DATA, EVAL_DIR, PROCESSED, PROJECT_ROOT, open_retriever
from dotenv import load_dotenv

from agent_support.agents import AnswerAgent, ResearchAgent, TriageAgent
from agent_support.agents.prompts import load_prompt
from agent_support.agents.sufficiency import SufficiencyAgent
from agent_support.agents.verifier import VerifierAgent
from agent_support.annotation import AnnotationFileError, load_annotations
from agent_support.graph import build_graph, run_graph
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import OllamaClient, resolve_model
from agent_support.llm.ollama_client import DEFAULT_MODEL, DEFAULT_NUM_CTX
from agent_support.pipeline_eval import (
    PROMPT_NAMES,
    AssistantMetrics,
    PipelineItem,
    PipelineMetrics,
    build_run,
    build_summary,
    compute_assistant_metrics,
    compute_metrics,
    run_pipeline,
    write_review,
    write_review_all,
)
from agent_support.triage_eval import (
    EvalDataError,
    EvalGuardError,
    Score,
    balanced_accuracy,
    balanced_baseline,
    check_paths,
    dataset_kind,
    file_sha256,
    load_tickets,
    prompt_hashes,
    select_annotated,
)

LIMITS = (
    "les 20 tickets relus à la main (revue v1) servent désormais au réglage : résultats "
    "optimistes sur le jeu de développement",
    "même modèle pour le rédacteur, l'agent de suffisance et le vérificateur (erreurs "
    "corrélées possibles)",
    "une seule passe ; déterminisme imparfait (même configuration, sorties parfois "
    "différentes)",
    "dix cas construits pour le vérificateur = test de fumée, pas une mesure de fidélité",
    "jeu de dev : le ticket traité est exclu, mais ses doublons éventuels restent dans "
    "l'index (une issue sœur peut donner la réponse)",
    "24 tickets : intervalles larges",
)


def pct(x: float) -> str:
    return f"{round(100 * x)} %"


def fmt(score: Score) -> str:
    lo, hi = score.ci95
    return f"{score.correct}/{score.total} ({pct(score.rate)})  IC95 [{pct(lo)} ; {pct(hi)}]"


def show_item(item: PipelineItem) -> None:
    r, a = item.result, item.expected
    tri = f"{r.triage['type']} {r.triage['priority']}" if r.triage else "?"
    print(f"\n  #{item.ticket.number} {item.ticket.title[:80]}")
    print(f"     toi : escalade {'oui' if a.escalate else 'non'} ({a.type} P{a.priority})"
          f" ; système : {r.decision} ({r.reason}) ; triage {tri}")
    if a.note:
        print(f"     ta note : {a.note}")
    if r.error:
        print(f"     erreur : {r.error['step']} {r.error['type']} : {r.error['message'][:200]}")
    for q in r.queries:
        print(f"     requête : {q}")
    for s in r.sources:
        print(f"     {s['sid']:<4}[{s['source_type']:<5}] {s['score']:.3f}  {s['title'][:70]}"
              f"\n          {s['url']}")
    if r.sufficiency:
        s = r.sufficiency
        print(f"     suffisance : {s['sufficient']} (brut {s['raw_sufficient']}) ; "
              f"{s['reason']} ; manque : {s['missing_information'] or 'rien'}")
    for d, v in zip(r.drafts, r.verifications + [None] * len(r.drafts), strict=False):
        print(f"     réponse {d['attempt']} ({len(d['answer'].split())} mots) : {d['answer']}")
        problems = [f"{p['reason']}({p['detail'][:60]})" for p in d["problems"]]
        if v:
            problems += [f"{p['reason']}({p['detail'][:60]})" for p in v["problems"]]
            print(f"     vérification : {v['reason']} ; demandes écartées : "
                  f"{len(v['excluded_requests'])}")
        print(f"     problèmes : {problems or 'aucun'}")


def report(m: PipelineMetrics, items: list[PipelineItem]) -> None:
    rec = m.recalls
    print("\nDécision (répondre / escalader) comparée à ton annotation « escalate »")
    print(f"  système                       {fmt(m.accuracy)}")
    print(f"  référence : toujours escalader {fmt(m.always_escalate)}")
    print(f"  référence : jamais escalader   {fmt(m.never_escalate)}")
    for cls, score in rec.items():
        label = "rappel « répondre »" if cls == "answer" else "rappel « escalader »"
        print(f"  {label:<30}{score.correct}/{score.total}" if score else f"  {label} —")
    print(f"  exactitude équilibrée          {pct(balanced_accuracy(rec))}"
          f"   (référence triviale {pct(balanced_baseline(rec))})")
    print("\nMatrice (lignes = toi, colonnes = système)")
    print(f"  {'':<10}{'answer':>9}{'escalate':>10}")
    for row, counts in m.matrix.items():
        print(f"  {row:<10}{counts['answer']:>9}{counts['escalate']:>10}")

    print("\nRaisons de décision (colonnes = ton annotation)")
    print(f"  {'':<26}{'escalade':>9}{'pas d’esc.':>11}")
    for reason, counts in m.reasons.items():
        print(f"  {reason:<26}{counts['escalate']:>9}{counts['answer']:>11}")
    print(f"  erreurs de recherche (retrieval_error) : {m.retrieval_errors}")
    print(f"  rédactions rejetées pour plus de 150 mots : {m.word_limit_rejections} "
          f"(le validateur les refuse : aucune réponse acceptée ne dépasse 150 mots)")

    print(f"\nTemps par ticket : médiane {m.latency_s['median']:.1f} s, "
          f"moyenne {m.latency_s['mean']:.1f} s ; tokens par ticket : "
          f"{m.input_tokens['mean']:.0f} en entrée, {m.output_tokens['mean']:.0f} en sortie "
          f"(moyenne)")
    for name, s in m.steps.items():
        print(f"  {name:<10} ×{s['count']:<3} médiane {s['latency_s']:6.2f} s, "
              f"{s['input_tokens']:6.0f} / {s['output_tokens']:4.0f} tokens")

    by_number = {i.ticket.number: i for i in items}
    print(f"\nErreur 1 — réponse donnée alors que tu avais noté escalade : "
          f"{len(m.answered_but_escalate_expected)}")
    for n in m.answered_but_escalate_expected:
        show_item(by_number[n])
    print(f"\nErreur 2 — escalade alors que tu avais noté pas d'escalade : "
          f"{len(m.escalated_but_answer_expected)}")
    for n in m.escalated_but_answer_expected:
        show_item(by_number[n])

    print("\nLimites connues :")
    for limit in LIMITS:
        print(f"  - {limit}")


def report_assistant(m: AssistantMetrics) -> None:
    def nums(numbers: list[int]) -> str:
        return " ".join(f"#{n}" for n in numbers) or "—"

    print("\nMode assistant : statuts (entiers)")
    for status, count in m.statuses.items():
        print(f"  {status:<21}{count:>3}")
    print("\nStatuts croisés avec ton annotation « escalate »")
    print(f"  {'':<21}{'escalade':>9}{'pas d’esc.':>11}")
    for status in m.statuses:
        print(f"  {status:<21}{m.statuses_by_annotation['escalate'][status]:>9}"
              f"{m.statuses_by_annotation['answer'][status]:>11}")
    print(f"  raisons de no_draft : {m.no_draft_reasons or 'aucune'}")
    print(f"\nAlertes en code (brouillons avec au moins une alerte de cette raison, sur "
          f"{m.drafts} brouillons)")
    for reason, numbers in m.alerts_by_reason.items():
        print(f"  {reason:<26}{len(numbers):>3}  {nums(numbers)}")
    print(f"  au moins une alerte       {len(m.drafts_with_alerts):>3}  "
          f"{nums(m.drafts_with_alerts)}")
    print("\nAvis informatifs (ne bloquent rien)")
    for key, numbers in m.sufficiency.items():
        print(f"  suffisance {key:<17}{len(numbers):>3}  {nums(numbers)}")
    for key, numbers in m.verifier.items():
        print(f"  vérificateur {key:<15}{len(numbers):>3}  {nums(numbers)}")
    print(f"\nTemps par ticket : médiane {m.latency_s['median']:.1f} s, moyenne "
          f"{m.latency_s['mean']:.1f} s ; tokens par ticket : {m.input_tokens['mean']:.0f} en "
          f"entrée, {m.output_tokens['mean']:.0f} en sortie (moyenne)")
    for name, s in m.steps.items():
        print(f"  {name:<12} ×{s['count']:<3} médiane {s['latency_s']:6.2f} s, "
              f"{s['input_tokens']:6.0f} / {s['output_tokens']:4.0f} tokens")
    print("\nLimites connues :")
    for limit in LIMITS:
        print(f"  - {limit}")


def git_state() -> dict[str, object] | None:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "--short", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mesure du pipeline complet.")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "dev_candidates.jsonl")
    parser.add_argument("--annotations", type=Path, default=EVAL_DIR / "dev_annotations.jsonl")
    parser.add_argument("--model", default=None, help="pipeline : LLM_MODEL, sinon qwen2.5:7b")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    parser.add_argument("--mode", choices=("assistant", "filter"), default="assistant",
                        help="assistant (défaut) : brouillon jamais bloqué par un LLM ; "
                             "filter : mode de l'étape 7")
    parser.add_argument("--no-rewrite", action="store_true", help="requête = titre du ticket")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "results")
    parser.add_argument("--review-dir", type=Path, default=DATA / "review")
    parser.add_argument("--runs-dir", type=Path, default=DATA / "runs")
    parser.add_argument("--review-all", action="store_true",
                        help="écrit aussi data/review/…_all.md : chaque brouillon, même escaladé")
    parser.add_argument("--final", action="store_true",
                        help="autorise le jeu d'évaluation : mesure finale (étape 9) uniquement")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        check_paths([args.candidates, args.annotations], EVAL_DIR, args.final)  # avant d'ouvrir
        for path in (args.candidates, args.annotations):
            if not path.exists():
                raise EvalDataError(f"Fichier absent : {path}")
        annotations = load_annotations(args.annotations)
        tickets = load_tickets(args.candidates)
        split_path = PROCESSED / "split.json"
        if not split_path.exists():
            raise EvalDataError(
                "split.json absent : lance d'abord `python scripts/build_chunks.py`."
            )
        eval_numbers = json.loads(split_path.read_text(encoding="utf-8"))["eval_numbers"]
        dataset = dataset_kind({*tickets, *annotations}, eval_numbers, args.final)
        pairs, ignored = select_annotated(tickets, annotations)
        if not pairs:
            raise EvalDataError(f"Aucun ticket annoté dans {args.annotations}.")
    except (EvalGuardError, EvalDataError, AnnotationFileError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    load_dotenv(PROJECT_ROOT / ".env")
    model = resolve_model(args.model)
    triage_llm = OllamaClient(num_ctx=args.num_ctx)  # triage figé : qwen2.5:3b
    llm = OllamaClient(model=model, num_ctx=args.num_ctx)
    research = ResearchAgent(llm, open_retriever(), rewrite=not args.no_rewrite)
    agents = {"triage_agent": TriageAgent(triage_llm), "research_agent": research,
              "answer_agent": AnswerAgent(llm), "sufficiency_agent": SufficiencyAgent(llm),
              "verifier": VerifierAgent(llm)}
    hashes = prompt_hashes({name: load_prompt(name) for name in PROMPT_NAMES})
    if dataset == "eval":
        print("*** MESURE FINALE SUR LE JEU D'ÉVALUATION (--final) ***")
    print(f"Jeu {dataset} : {len(pairs)} tickets annotés ({ignored} ignorés) ; triage "
          f"{DEFAULT_MODEL}, pipeline {model}, num_ctx {args.num_ctx}, réécriture "
          f"{'non' if args.no_rewrite else 'oui'}, prompts {hashes['combined'][:8]}, "
          f"mode {args.mode}")

    graph = build_graph(**agents)  # orchestration LangGraph (graph.py), compilée une fois

    def process(ticket):  # le ticket traité est exclu de la recherche (règle CLAUDE.md)
        return run_graph(graph, ticket, exclude_issues={ticket.number}, mode=args.mode)

    def progress(i: int, total: int, item: PipelineItem) -> None:
        r = item.result
        outcome = r.status if r.mode == "assistant" else (
            f"{r.decision} {'ok' if item.correct else '≠'}")
        print(f"  [{i}/{total}] #{item.ticket.number} -> {outcome} ({r.reason})  "
              f"{r.total_latency_s:.0f} s", file=sys.stderr)

    items = run_pipeline(pairs, process, progress)
    metrics: PipelineMetrics | AssistantMetrics
    if args.mode == "assistant":
        metrics = compute_assistant_metrics(items)
        report_assistant(metrics)
    else:
        metrics = compute_metrics(items)
        report(metrics, items)

    now = datetime.now().astimezone()
    context = dict(
        date=now.isoformat(timespec="seconds"), dataset=dataset,
        candidates_file=args.candidates.name, annotations_file=args.annotations.name,
        annotations_sha256=file_sha256(args.annotations),
        triage_model=DEFAULT_MODEL, pipeline_model=model, num_ctx=args.num_ctx,
        rewrite=not args.no_rewrite, mode=args.mode, prompt_sha256=hashes, git=git_state(),
        limits=list(LIMITS),
    )
    summary = build_summary(items, metrics, **context)
    stamp = f"{now:%Y%m%d-%H%M}"
    out = args.out_dir / f"pipeline_{dataset}_{stamp}_{hashes['combined'][:8]}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, summary)
    run_file = args.runs_dir / out.name  # même nom, AVEC texte, ignoré par Git
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_file, build_run(items, **context))
    print(f"\nRésumé (sans texte) : {out.relative_to(PROJECT_ROOT)}")
    print(f"Résultats complets (avec texte, ignorés par Git) : "
          f"{run_file.relative_to(PROJECT_ROOT)}")
    if args.mode == "assistant":
        review = args.review_dir / f"pipeline_{dataset}_{stamp}_assistant.md"
        drafted = write_review_all(review, items,
                                   f"Revue des brouillons (mode assistant) — jeu {dataset}, "
                                   f"{stamp}")
        print(f"Revue des brouillons ({drafted} tickets) : {review.relative_to(PROJECT_ROOT)}")
        return 0
    review = args.review_dir / f"pipeline_{dataset}_{stamp}.md"
    answered = write_review(review, items, f"Revue des réponses — jeu {dataset}, {stamp}")
    print(f"Revue manuelle ({answered} réponses) : {review.relative_to(PROJECT_ROOT)}")
    if args.review_all:
        review_all = args.review_dir / f"pipeline_{dataset}_{stamp}_all.md"
        drafted = write_review_all(review_all, items,
                                   f"Revue de tous les brouillons — jeu {dataset}, {stamp}")
        print(f"Revue de tous les brouillons ({drafted} tickets) : "
              f"{review_all.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
