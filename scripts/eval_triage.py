"""Mesure du triage sur un jeu annoté : exactitudes, matrices, stabilité, désaccords.

Usage (jeu de développement, par défaut) :
    python scripts/eval_triage.py
    python scripts/eval_triage.py --repeats 3 --num-ctx 8192

Le jeu d'évaluation (eval/candidates.jsonl, eval/annotations.jsonl) est refusé, sauf
avec --final, réservé à la mesure finale (étape 9).
Résumé JSON sans texte d'issue dans eval/results/, pour comparer les versions du prompt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from _common import EVAL_DIR, PROCESSED, PROJECT_ROOT

from agent_support.agents import TriageAgent
from agent_support.annotation import AnnotationFileError, load_annotations
from agent_support.ingestion.github import write_json_atomic
from agent_support.llm import OllamaClient
from agent_support.llm.ollama_client import DEFAULT_MODEL, DEFAULT_NUM_CTX
from agent_support.triage_eval import (
    ERROR,
    Accuracy,
    EvalDataError,
    EvalGuardError,
    Matrix,
    Metrics,
    Recalls,
    Score,
    TicketResult,
    balanced_accuracy,
    balanced_baseline,
    build_summary,
    check_paths,
    compute_metrics,
    dataset_kind,
    disagreements,
    file_sha256,
    load_tickets,
    prompt_hashes,
    run_triage,
    select_annotated,
)


def pct(x: float) -> str:
    return f"{round(100 * x)} %"


def fmt(score: Score) -> str:
    lo, hi = score.ci95
    return f"{score.correct}/{score.total} ({pct(score.rate)})  IC95 [{pct(lo)} ; {pct(hi)}]"


def show_accuracy(title: str, acc: Accuracy, note: str = "") -> None:
    print(f"\n{title}{note}")
    print(f"  modèle              {fmt(acc.score)}")
    print(f"  référence triviale  {fmt(acc.baseline)}  (toujours « {acc.baseline_class} »)")
    print(f"  par passage         {', '.join(f'{s.correct}/{s.total}' for s in acc.per_run)}")


def show_recalls(title: str, rec: Recalls) -> None:
    print(f"\nRappel par classe ({title})")
    for cls, score in rec.items():
        if score is None:
            print(f"  {cls:<10} —  (aucun ticket annoté)")
        else:
            few = "   (trop peu de tickets pour conclure)" if score.total < 3 else ""
            print(f"  {cls:<10} {score.correct}/{score.total} ({pct(score.rate)}){few}")
    print(f"  exactitude équilibrée {pct(balanced_accuracy(rec))}"
          f"   (référence triviale {pct(balanced_baseline(rec))})")


def show_matrix(title: str, matrix: Matrix) -> None:
    cols = [c for c in next(iter(matrix.values()))
            if c != ERROR or any(row[c] for row in matrix.values())]  # « erreur » si utile
    width = max(len(c) for c in [*cols, *matrix, "toi \\ modèle"]) + 2
    print(f"\n{title} (lignes = toi, colonnes = modèle)")
    print("  " + "toi \\ modèle".ljust(width) + "".join(c.rjust(width) for c in cols))
    for row, counts in matrix.items():
        print("  " + row.ljust(width) + "".join(str(counts[c]).rjust(width) for c in cols))


def show_disagreements(results: list[TicketResult]) -> None:
    wrong = disagreements(results)
    print(f"\nDésaccords à relire : {len(wrong)}")
    for r in wrong:
        e = r.expected
        unstable = "   [instable]" if not r.stable else ""
        print(f"\n  #{r.number}  toi : {e.type} P{e.priority}   modèle : {r.predicted_label}"
              f"   passages : {' | '.join(run.label for run in r.runs)}{unstable}")
        rep = r.representative()
        if rep:
            print(f"     justification : {rep.justification}")
        if e.note:
            print(f"     ta note : {e.note}")


def report(metrics: Metrics, results: list[TicketResult]) -> None:
    show_accuracy("Type", metrics.type_accuracy)
    show_accuracy("Priorité exacte", metrics.priority_exact)
    show_accuracy("Priorité à un niveau près", metrics.priority_within_one,
                  " — mesure INDULGENTE : P0 prédit pour un P1 compte comme juste")
    show_recalls("type", metrics.type_recalls)
    show_recalls("priorité", metrics.priority_recalls)
    show_matrix("Matrice du type", metrics.type_confusion)
    show_matrix("Matrice de la priorité", metrics.priority_confusion)
    print(f"\nStabilité sur {metrics.repeats} passages")
    print(f"  type et priorité    {metrics.stable.correct}/{metrics.stable.total}")
    print(f"  type seul           {metrics.type_stable.correct}/{metrics.type_stable.total}")
    print(f"\nCoût : latence médiane {metrics.median_latency_s:.2f} s par appel, "
          f"{metrics.mean_input_tokens:.0f} tokens en entrée et "
          f"{metrics.mean_output_tokens:.0f} en sortie en moyenne ; "
          f"passages en erreur : {metrics.failed_runs}/{metrics.total_runs}")
    show_disagreements(results)


def git_state() -> dict[str, object] | None:
    """Commit courant et présence de modifications non committées (lecture seule)."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "--short", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mesure du triage sur un jeu annoté.")
    parser.add_argument("--candidates", type=Path, default=EVAL_DIR / "dev_candidates.jsonl")
    parser.add_argument("--annotations", type=Path, default=EVAL_DIR / "dev_annotations.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "results")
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

    hashes = prompt_hashes()
    if dataset == "eval":
        print("*** MESURE FINALE SUR LE JEU D'ÉVALUATION (--final) ***")
    print(f"Jeu {dataset} : {len(pairs)} tickets annotés ({ignored} candidats non annotés "
          f"ignorés), {args.repeats} passages, {args.model}, num_ctx {args.num_ctx}, "
          f"prompt {hashes['combined'][:8]}")

    def progress(i: int, total: int, r: TicketResult) -> None:
        print(f"  [{i}/{total}] #{r.number} -> {' | '.join(run.label for run in r.runs)}",
              file=sys.stderr)

    agent = TriageAgent(OllamaClient(model=args.model, num_ctx=args.num_ctx))
    results = run_triage(agent, pairs, args.repeats, progress)
    metrics = compute_metrics(results)
    report(metrics, results)

    now = datetime.now().astimezone()
    summary = build_summary(
        results, metrics,
        date=now.isoformat(timespec="seconds"),
        dataset=dataset,
        candidates_file=args.candidates.name,
        annotations_file=args.annotations.name,
        annotations_sha256=file_sha256(args.annotations),
        model=args.model,
        num_ctx=args.num_ctx,
        repeats=args.repeats,
        prompt_sha256=hashes,
        git=git_state(),
    )
    out = args.out_dir / f"triage_{dataset}_{now:%Y%m%d-%H%M}_{hashes['combined'][:8]}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, summary)
    shown = out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out
    print(f"\nRésumé écrit : {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
