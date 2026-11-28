"""Mesure du pipeline complet sur un jeu annoté : répondre ou escalader, comparé à « escalate ».

Usage (jeu de développement, par défaut) :
    python scripts/eval_pipeline.py
    python scripts/eval_pipeline.py --no-rewrite --model qwen2.5:7b
    python scripts/eval_pipeline.py --review-all   # revue de chaque brouillon, même escaladé

Mêmes garde-fous qu'eval_triage.py : le jeu d'évaluation est refusé sans --final.
Sorties : résumé JSON sans texte dans eval/results/ (versionné) ; fichier de revue
Markdown des réponses données dans data/review/ (ignoré par Git).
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
from agent_support.agents.verifier import VerifierAgent
from agent_support.annotation import AnnotationFileError, load_annotations
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import OllamaClient, resolve_model
from agent_support.llm.ollama_client import DEFAULT_MODEL, DEFAULT_NUM_CTX
from agent_support.pipeline import process_ticket
from agent_support.pipeline_eval import (
    PROMPT_NAMES,
    PipelineItem,
    PipelineMetrics,
    build_summary,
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
    "même modèle pour le rédacteur et le vérificateur (erreurs corrélées possibles)",
    "dix cas construits pour le vérificateur = test de fumée, pas une mesure de fidélité",
    "jeu de dev : le ticket traité est exclu, mais ses doublons éventuels restent dans "
    "l'index (une issue sœur peut donner la réponse)",
    "24 tickets, un seul passage : intervalles larges, résultats non déterministes",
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
    for d, v in zip(r.drafts, r.verifications + [None] * len(r.drafts), strict=False):
        print(f"     réponse {d['attempt']} ({len(d['answer'].split())} mots) : {d['answer']}")
        problems = [f"{p['reason']}({p['detail'][:60]})" for p in d["problems"]]
        if v:
            problems += [f"{p['reason']}({p['detail'][:60]})" for p in v["problems"]]
            print(f"     vérification : sufficient={v['sufficient']} ; {v['reason']}")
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
    parser.add_argument("--no-rewrite", action="store_true", help="requête = titre du ticket")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "results")
    parser.add_argument("--review-dir", type=Path, default=DATA / "review")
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
              "answer_agent": AnswerAgent(llm), "verifier": VerifierAgent(llm)}
    hashes = prompt_hashes({name: load_prompt(name) for name in PROMPT_NAMES})
    if dataset == "eval":
        print("*** MESURE FINALE SUR LE JEU D'ÉVALUATION (--final) ***")
    print(f"Jeu {dataset} : {len(pairs)} tickets annotés ({ignored} ignorés) ; triage "
          f"{DEFAULT_MODEL}, pipeline {model}, num_ctx {args.num_ctx}, réécriture "
          f"{'non' if args.no_rewrite else 'oui'}, prompts {hashes['combined'][:8]}")

    def process(ticket):  # le ticket traité est exclu de la recherche (règle CLAUDE.md)
        return process_ticket(ticket, exclude_issues={ticket.number}, **agents)

    def progress(i: int, total: int, item: PipelineItem) -> None:
        mark = "ok" if item.correct else "≠"
        print(f"  [{i}/{total}] #{item.ticket.number} -> {item.result.decision} "
              f"({item.result.reason}) {mark}  {item.result.total_latency_s:.0f} s",
              file=sys.stderr)

    items = run_pipeline(pairs, process, progress)
    metrics = compute_metrics(items)
    report(metrics, items)

    now = datetime.now().astimezone()
    summary = build_summary(
        items, metrics,
        date=now.isoformat(timespec="seconds"), dataset=dataset,
        candidates_file=args.candidates.name, annotations_file=args.annotations.name,
        annotations_sha256=file_sha256(args.annotations),
        triage_model=DEFAULT_MODEL, pipeline_model=model, num_ctx=args.num_ctx,
        rewrite=not args.no_rewrite, prompt_sha256=hashes, git=git_state(),
        limits=list(LIMITS),
    )
    stamp = f"{now:%Y%m%d-%H%M}"
    out = args.out_dir / f"pipeline_{dataset}_{stamp}_{hashes['combined'][:8]}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, summary)
    review = args.review_dir / f"pipeline_{dataset}_{stamp}.md"
    answered = write_review(review, items, f"Revue des réponses — jeu {dataset}, {stamp}")
    print(f"\nRésumé (sans texte) : {out.relative_to(PROJECT_ROOT)}")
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
