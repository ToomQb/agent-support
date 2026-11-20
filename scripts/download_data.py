"""Télécharge la doc Markdown et les issues fermées d'ollama/ollama dans data/raw/.

Usage :
    python scripts/download_data.py                  # docs + 500 issues
    python scripts/download_data.py --max-issues 20  # essai rapide
    python scripts/download_data.py --docs-only
    python scripts/download_data.py --issues-only

Le jeton est lu dans la variable GITHUB_TOKEN (fichier .env, voir .env.example).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from agent_support.ingestion.github import (
    ANONYMOUS_MAX_ISSUES,
    DEFAULT_REPO,
    GitHubClient,
    GitHubError,
    anonymous_limit_exceeded,
    download_docs,
    download_issues,
    write_json_atomic,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "data" / "raw"

logger = logging.getLogger("download_data")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-issues", type=int, default=500)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--docs-only", action="store_true")
    group.add_argument("--issues-only", action="store_true")
    return parser.parse_args(argv)


def load_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # pas une ligne par requête

    load_dotenv(PROJECT_ROOT / ".env")
    token = os.environ.get("GITHUB_TOKEN", "").strip() or None

    want_docs = not args.issues_only
    want_issues = not args.docs_only

    if want_issues and anonymous_limit_exceeded(token, args.max_issues):
        print(
            f"Erreur : GITHUB_TOKEN absent. Sans jeton, GitHub limite à 60 requêtes/heure,\n"
            f"ce qui est insuffisant pour {args.max_issues} issues avec commentaires.\n"
            f"Ajoute GITHUB_TOKEN dans .env (modèle : .env.example), ou lance avec\n"
            f"--max-issues {ANONYMOUS_MAX_ISSUES} ou moins.",
            file=sys.stderr,
        )
        return 2
    if not token:
        logger.warning("Pas de GITHUB_TOKEN : limite de 60 requêtes/heure")

    manifest_path = args.out / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest["repo"] = DEFAULT_REPO

    try:
        with GitHubClient(token) as client:
            if want_docs:
                docs = download_docs(client, args.out / "docs")
                manifest["docs"] = {
                    **docs,
                    "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            if want_issues:
                issues_dir = args.out / "issues"
                stats = download_issues(client, issues_dir, args.max_issues)
                manifest["issues"] = {
                    **stats,
                    "files_on_disk": len(list(issues_dir.glob("*.json"))),
                    "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            manifest["rate_limit_remaining"] = client.rate_limit_remaining
    except GitHubError as exc:
        logger.error("%s", exc)
        return 1

    write_json_atomic(manifest_path, manifest)
    logger.info("Manifeste écrit : %s", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
