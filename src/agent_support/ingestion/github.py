"""Téléchargement de la documentation et des issues fermées d'un dépôt GitHub.

Choix principaux :
- La gestion de la limite de requêtes est écrite à la main (pas de librairie de retry),
  pour rester lisible et explicable.
- `sleep` et `now` sont injectés : les tests vérifient les attentes sans attendre.
- Le jeton n'est utilisé que pour construire l'en-tête Authorization : il n'est jamais
  conservé en attribut, journalisé, ni inclus dans un message d'erreur.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

API_URL = "https://api.github.com"
RAW_URL = "https://raw.githubusercontent.com"
DEFAULT_REPO = "ollama/ollama"

# Sans jeton, GitHub n'autorise que 60 requêtes/heure : on refuse les gros téléchargements.
ANONYMOUS_MAX_ISSUES = 20

DOC_SUFFIXES = (".md", ".mdx")


class GitHubError(Exception):
    """Erreur définitive lors d'un appel à GitHub (message sans aucun secret)."""


class GitHubClient:
    """Client HTTP GitHub qui respecte la limite de requêtes.

    Stratégie :
    - après chaque réponse, lecture de X-RateLimit-Remaining / X-RateLimit-Reset ;
      si le quota est épuisé, on attend la réinitialisation avant la requête suivante ;
    - 403/429 dus à la limite : on attend (Retry-After, sinon Reset) puis on réessaie ;
    - 5xx ou erreur réseau : backoff exponentiel, `max_retries` tentatives au total.
    """

    def __init__(
        self,
        token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time,
        max_retries: int = 5,
        backoff_base: float = 2.0,
    ) -> None:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "agent-support-downloader",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.authenticated = bool(token)
        self.rate_limit_remaining: int | None = None
        self._http = httpx.Client(
            headers=headers, timeout=30.0, transport=transport, follow_redirects=True
        )
        self._sleep = sleep
        self._now = now
        self._max_retries = max_retries
        self._backoff_base = backoff_base

    def __repr__(self) -> str:
        return f"GitHubClient(authenticated={self.authenticated})"

    def __enter__(self) -> GitHubClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # --- requêtes -------------------------------------------------------------

    def get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        """GET avec gestion de la limite de requêtes et des erreurs transitoires."""
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as exc:
                # On ne chaîne pas l'exception d'origine : message court et maîtrisé.
                reason = f"erreur réseau ({type(exc).__name__})"
                self._retry_or_fail(attempt, f"GET {url} : {reason}")
                continue

            self._record_rate_limit(response)
            target = str(response.request.url)

            if self._is_rate_limited(response):
                wait = self._rate_limit_wait(response)
                logger.warning("Limite GitHub atteinte, attente de %.0f s", wait)
                if attempt == self._max_retries:
                    raise GitHubError(f"GET {target} : limite de requêtes toujours atteinte")
                self._sleep(wait)
                continue

            if response.status_code >= 500:
                self._retry_or_fail(attempt, f"GET {target} : HTTP {response.status_code}")
                continue

            if response.is_error:
                raise GitHubError(f"GET {target} : HTTP {response.status_code}")

            if self.rate_limit_remaining == 0:
                wait = self._rate_limit_wait(response)
                logger.warning("Quota épuisé, attente de %.0f s avant la suite", wait)
                self._sleep(wait)
            return response

        raise GitHubError(f"GET {url} : échec après {self._max_retries} tentatives")

    def paginate(self, url: str, params: dict[str, Any] | None = None) -> Iterator[Any]:
        """Itère sur les éléments de toutes les pages, en suivant l'en-tête Link."""
        next_url: str | None = url
        next_params = params
        while next_url:
            response = self.get(next_url, params=next_params)
            yield from response.json()
            next_url = response.links.get("next", {}).get("url")
            next_params = None  # l'URL "next" contient déjà les paramètres

    # --- limite de requêtes ---------------------------------------------------

    def _record_rate_limit(self, response: httpx.Response) -> None:
        remaining = response.headers.get("X-RateLimit-Remaining")
        if remaining is not None and remaining.isdigit():
            self.rate_limit_remaining = int(remaining)

    @staticmethod
    def _is_rate_limited(response: httpx.Response) -> bool:
        if response.status_code == 429:
            return True
        if response.status_code == 403:
            # Un 403 sans ces indices est un vrai refus d'accès : on ne réessaie pas.
            return (
                "Retry-After" in response.headers
                or response.headers.get("X-RateLimit-Remaining") == "0"
            )
        return False

    def _rate_limit_wait(self, response: httpx.Response) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None and retry_after.isdigit():
            return float(retry_after)
        reset = response.headers.get("X-RateLimit-Reset")
        if reset is not None and reset.isdigit():
            return max(int(reset) - self._now(), 0) + 1  # +1 s de marge
        return 60.0

    def _retry_or_fail(self, attempt: int, message: str) -> None:
        if attempt == self._max_retries:
            raise GitHubError(f"{message} (après {attempt} tentatives)")
        wait = self._backoff_base**attempt
        logger.warning("%s, nouvelle tentative dans %.0f s", message, wait)
        self._sleep(wait)


# --- politique sans jeton ---------------------------------------------------------


def anonymous_limit_exceeded(token: str | None, max_issues: int) -> bool:
    """Vrai si l'on tente un téléchargement d'issues trop gros sans jeton."""
    return not token and max_issues > ANONYMOUS_MAX_ISSUES


# --- écriture sur disque ----------------------------------------------------------


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Écrit via un fichier temporaire : pas de fichier à moitié écrit en cas d'arrêt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json_atomic(path: Path, data: Any) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    _write_bytes_atomic(path, payload.encode("utf-8"))


# --- documentation ----------------------------------------------------------------


def is_doc_path(path: str) -> bool:
    """Fichiers retenus : README.md à la racine et Markdown sous docs/."""
    return path == "README.md" or (path.startswith("docs/") and path.endswith(DOC_SUFFIXES))


def download_docs(
    client: GitHubClient, out_dir: Path, repo: str = DEFAULT_REPO, ref: str = "main"
) -> dict[str, Any]:
    """Télécharge la doc Markdown du dépôt dans `out_dir` (arborescence conservée).

    Une seule requête API (l'arbre Git) ; les contenus viennent de
    raw.githubusercontent.com, qui ne compte pas dans le quota de l'API.
    """
    tree = client.get(f"{API_URL}/repos/{repo}/git/trees/{ref}", params={"recursive": "1"})
    data = tree.json()
    if data.get("truncated"):
        logger.warning("Arbre Git tronqué par GitHub : certains fichiers peuvent manquer")

    commit_sha = data["sha"]
    paths = [e["path"] for e in data["tree"] if e["type"] == "blob" and is_doc_path(e["path"])]
    for path in paths:
        content = client.get(f"{RAW_URL}/{repo}/{commit_sha}/{quote(path)}").content
        _write_bytes_atomic(out_dir / path, content)
    logger.info("%d fichiers de documentation enregistrés", len(paths))
    return {"commit_sha": commit_sha, "count": len(paths)}


# --- issues -----------------------------------------------------------------------


def slim_comment(comment: dict[str, Any]) -> dict[str, Any]:
    return {
        "author": (comment.get("user") or {}).get("login"),
        "author_association": comment.get("author_association"),
        "created_at": comment.get("created_at"),
        "body": comment.get("body") or "",
    }


def slim_issue(issue: dict[str, Any], comments: list[dict[str, Any]]) -> dict[str, Any]:
    """Ne garde que les champs utiles au triage et au RAG."""
    return {
        "number": issue["number"],
        "title": issue["title"],
        "body": issue.get("body") or "",
        "labels": [label["name"] for label in issue.get("labels", [])],
        "state_reason": issue.get("state_reason"),
        "created_at": issue.get("created_at"),
        "closed_at": issue.get("closed_at"),
        "html_url": issue.get("html_url"),
        "author": (issue.get("user") or {}).get("login"),
        "comments": [slim_comment(c) for c in comments],
    }


def download_issues(
    client: GitHubClient, out_dir: Path, max_issues: int, repo: str = DEFAULT_REPO
) -> dict[str, int]:
    """Enregistre jusqu'à `max_issues` issues fermées ayant au moins un commentaire.

    Parcourt les issues de la plus récente à la plus ancienne. Les pull requests et
    les issues sans commentaire sont ignorées. Les issues déjà présentes sur disque
    comptent dans le total et ne sont pas retéléchargées (reprise possible).
    """
    stats = {"kept": 0, "downloaded": 0, "already_present": 0, "skipped_no_comments": 0}
    if max_issues <= 0:
        return stats
    out_dir.mkdir(parents=True, exist_ok=True)

    params = {"state": "closed", "sort": "created", "direction": "desc", "per_page": 100}
    for issue in client.paginate(f"{API_URL}/repos/{repo}/issues", params=params):
        if "pull_request" in issue:
            continue
        if issue.get("comments", 0) == 0:
            stats["skipped_no_comments"] += 1
            continue

        path = out_dir / f"{issue['number']}.json"
        if path.exists():
            stats["already_present"] += 1
        else:
            comments = list(client.paginate(issue["comments_url"], params={"per_page": 100}))
            write_json_atomic(path, slim_issue(issue, comments))
            stats["downloaded"] += 1
        stats["kept"] += 1

        if stats["kept"] % 50 == 0:
            logger.info("%d/%d issues", stats["kept"], max_issues)
        if stats["kept"] >= max_issues:
            break  # le générateur s'arrête : aucune page supplémentaire n'est demandée

    logger.info(
        "Issues : %(kept)d retenues (%(downloaded)d téléchargées, %(already_present)d déjà "
        "présentes), %(skipped_no_comments)d ignorées faute de commentaire",
        stats,
    )
    return stats
