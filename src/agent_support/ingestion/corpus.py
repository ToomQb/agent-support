"""Chargement du corpus brut et séparation index / évaluation.

Séparation temporelle, comme en production : le système ne connaît que le passé.
Les `n_eval` issues les plus récentes (par created_at, puis numéro) sont réservées
à l'évaluation et ne doivent jamais être indexées.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOC_SUFFIXES = (".md", ".mdx")

# Champs exposés à l'annotateur : pas de labels GitHub (annotation « à l'aveugle »).
CANDIDATE_FIELDS = ("number", "html_url", "created_at", "title", "body", "comments", "state_reason")


@dataclass(frozen=True)
class DocFile:
    path: str  # chemin dans le dépôt, séparateurs "/"
    text: str


@dataclass(frozen=True)
class Split:
    index: list[dict[str, Any]]
    eval: list[dict[str, Any]]

    @property
    def cutoff(self) -> str:
        """created_at de la plus ancienne issue d'évaluation."""
        return self.eval[0]["created_at"]

    def summary(self) -> dict[str, Any]:
        return {
            "rule": "les n_eval issues les plus récentes (tri par created_at puis numéro) "
            "sont réservées à l'évaluation et exclues de l'index",
            "cutoff_created_at": self.cutoff,
            "last_index_created_at": self.index[-1]["created_at"] if self.index else None,
            "n_index": len(self.index),
            "n_eval": len(self.eval),
            "index_numbers": sorted(i["number"] for i in self.index),
            "eval_numbers": sorted(i["number"] for i in self.eval),
        }


def load_docs(docs_dir: Path) -> list[DocFile]:
    # Tri sur le chemin POSIX : même ordre sous Windows (insensible à la casse) et Linux.
    files = {
        p.relative_to(docs_dir).as_posix(): p
        for p in docs_dir.rglob("*")
        if p.suffix in DOC_SUFFIXES and p.is_file()
    }
    return [DocFile(rel, files[rel].read_text(encoding="utf-8")) for rel in sorted(files)]


def load_issues(issues_dir: Path) -> list[dict[str, Any]]:
    issues = [json.loads(p.read_text(encoding="utf-8")) for p in issues_dir.glob("*.json")]
    return sorted(issues, key=lambda i: i["number"])


def load_commit_sha(manifest_path: Path) -> str:
    return json.loads(manifest_path.read_text(encoding="utf-8"))["docs"]["commit_sha"]


def split_index_eval(issues: list[dict[str, Any]], n_eval: int = 100) -> Split:
    if not 0 < n_eval < len(issues):
        raise ValueError(f"n_eval={n_eval} invalide pour {len(issues)} issues")
    ordered = sorted(issues, key=lambda i: (i["created_at"], i["number"]))
    split = Split(index=ordered[:-n_eval], eval=ordered[-n_eval:])
    index_numbers = {i["number"] for i in split.index}
    assert index_numbers.isdisjoint(i["number"] for i in split.eval)
    return split


def sample_dev_issues(split: Split, n: int, seed: int) -> list[dict[str, Any]]:
    """Jeu de développement : n issues tirées au hasard PARMI LES ISSUES INDEXÉES.

    Tirage simple (sans équilibrage par label), graine fixe. Les issues d'évaluation ne
    peuvent pas être tirées. Attention : ces issues sont dans l'index ; pendant le
    développement, il faudra exclure le ticket traité des résultats de recherche.
    """
    if not 0 < n <= len(split.index):
        raise ValueError(f"n={n} invalide pour {len(split.index)} issues indexées")
    population = sorted(split.index, key=lambda i: i["number"])  # indépendant de l'ordre d'entrée
    sample = random.Random(seed).sample(population, n)
    eval_numbers = {i["number"] for i in split.eval}
    assert eval_numbers.isdisjoint(i["number"] for i in sample)
    return sample


def build_eval_candidates(
    eval_issues: list[dict[str, Any]], seed: int = 42
) -> list[dict[str, Any]]:
    """Tickets à annoter : champs sans annotation, ordre aléatoire à graine fixe.

    L'ordre aléatoire évite un biais si seules les premières lignes sont annotées.
    """
    candidates = [{key: issue.get(key) for key in CANDIDATE_FIELDS} for issue in eval_issues]
    random.Random(seed).shuffle(candidates)
    return candidates


def write_jsonl(path: Path, rows: Iterable[Any], *, overwrite: bool = False) -> int:
    """Écrit une ligne JSON par élément. Refuse d'écraser un fichier sauf `overwrite`.

    Écriture atomique : fichier temporaire puis `os.replace`. Un arrêt en cours
    d'écriture laisse l'ancien fichier intact.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    return count
