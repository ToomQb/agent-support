"""Compare deux mesures du triage (résumés JSON de eval/results/), avant / après.

Usage :
    python scripts/compare_triage.py eval/results/ANCIEN.json eval/results/NOUVEAU.json

Les rappels sont recalculés depuis les matrices : marche aussi sur les résumés les plus
anciens. N'affiche que des numéros et des étiquettes, jamais de texte d'issue.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent_support.triage_eval import (
    Recalls,
    Score,
    balanced_accuracy,
    balanced_baseline,
    changed_tickets,
    scores_from_summary,
)


def pct(x: float) -> str:
    return f"{round(100 * x)} %"


def cell(score: Score | None) -> str:
    return "—" if score is None else f"{score.correct}/{score.total} ({pct(score.rate)})"


def row(label: str, before: str, after: str) -> None:
    print(f"  {label:<28}{before:>16}{after:>16}")


def recall_rows(title: str, old: Recalls, new: Recalls) -> None:
    print(f"\nRappel par classe ({title})")
    for cls in old:
        row(cls, cell(old[cls]), cell(new.get(cls)))
    row("exactitude équilibrée", pct(balanced_accuracy(old)), pct(balanced_accuracy(new)))
    row("  référence triviale", pct(balanced_baseline(old)), pct(balanced_baseline(new)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare deux mesures du triage.")
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    old, new = (json.loads(p.read_text(encoding="utf-8")) for p in (args.old, args.new))
    for key in ("annotations_sha256", "repeats", "dataset"):
        if old.get(key) != new.get(key):
            print(f"ATTENTION : {key} diffère ({old.get(key)} / {new.get(key)}) : "
                  f"la comparaison n'a pas de sens.", file=sys.stderr)

    a, b = scores_from_summary(old), scores_from_summary(new)
    print(f"Avant : prompt {old['prompt_sha256']['combined'][:8]}, {old['date']}")
    print(f"Après : prompt {new['prompt_sha256']['combined'][:8]}, {new['date']}")
    print(f"\n  {'':<28}{'avant':>16}{'après':>16}")
    row("type", cell(a.type_accuracy), cell(b.type_accuracy))
    row("priorité exacte", cell(a.priority_exact), cell(b.priority_exact))
    row("priorité à 1 niveau près *", cell(a.priority_within_one), cell(b.priority_within_one))
    recall_rows("type", a.type_recalls, b.type_recalls)
    recall_rows("priorité", a.priority_recalls, b.priority_recalls)
    print("\nStabilité")
    row("type et priorité", cell(a.stable), cell(b.stable))
    row("type seul", cell(a.type_stable), cell(b.type_stable))
    print("\n* mesure indulgente")

    changed = changed_tickets(old, new)
    print(f"\nTickets dont la prédiction a changé : {len(changed)}")
    for number, expected, before, after in changed:
        mark = "  ✓" if after == expected else ("  ✗ (était juste)" if before == expected else "")
        print(f"  #{number:<7} toi : {expected:<14} {before:>14} -> {after:<14}{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
