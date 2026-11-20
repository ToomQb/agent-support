"""Tests du téléchargement GitHub, sans réseau (httpx.MockTransport)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import httpx
import pytest

from agent_support.ingestion.github import (
    ANONYMOUS_MAX_ISSUES,
    GitHubClient,
    GitHubError,
    anonymous_limit_exceeded,
    download_docs,
    download_issues,
    is_doc_path,
)

NOW = 1_000_000.0
ISSUES_URL = "https://api.github.com/repos/ollama/ollama/issues"


def make_client(
    handler: Callable[[httpx.Request], httpx.Response], token: str | None = None
) -> tuple[GitHubClient, list[float]]:
    """Client branché sur un faux serveur ; renvoie aussi la liste des attentes."""
    sleeps: list[float] = []
    client = GitHubClient(
        token,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        now=lambda: NOW,
        max_retries=3,
    )
    return client, sleeps


def issue(number: int, comments: int = 1, is_pr: bool = False) -> dict:
    data = {
        "number": number,
        "title": f"Issue {number}",
        "body": "corps",
        "labels": [{"name": "bug"}],
        "state_reason": "completed",
        "created_at": "2026-01-01T00:00:00Z",
        "closed_at": "2026-01-02T00:00:00Z",
        "html_url": f"https://github.com/ollama/ollama/issues/{number}",
        "user": {"login": "alice"},
        "comments": comments,
        "comments_url": f"{ISSUES_URL}/{number}/comments",
    }
    if is_pr:
        data["pull_request"] = {}
    return data


# --- client : pagination et limite de requêtes -------------------------------------


def test_paginate_follows_link_header():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[3])
        next_link = f'<{ISSUES_URL}?page=2>; rel="next"'
        return httpx.Response(200, json=[1, 2], headers={"Link": next_link})

    client, _ = make_client(handler)
    assert list(client.paginate(ISSUES_URL)) == [1, 2, 3]


def test_waits_until_reset_when_quota_exhausted():
    headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(NOW) + 30)}
    client, sleeps = make_client(lambda r: httpx.Response(200, json=[], headers=headers))

    client.get(ISSUES_URL)

    assert client.rate_limit_remaining == 0
    assert sleeps == [31]  # 30 s jusqu'au reset + 1 s de marge


def test_retries_after_secondary_rate_limit():
    responses = iter(
        [
            httpx.Response(403, headers={"Retry-After": "7"}),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    client, sleeps = make_client(lambda r: next(responses))

    assert client.get(ISSUES_URL).json() == {"ok": True}
    assert sleeps == [7]


def test_403_without_rate_limit_is_not_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(403)

    client, sleeps = make_client(handler)
    with pytest.raises(GitHubError, match="HTTP 403"):
        client.get(ISSUES_URL)
    assert len(calls) == 1
    assert sleeps == []


def test_server_error_then_success():
    responses = iter([httpx.Response(502), httpx.Response(200, json=[])])
    client, sleeps = make_client(lambda r: next(responses))

    client.get(ISSUES_URL)
    assert sleeps == [2.0]  # backoff_base ** 1


def test_server_error_gives_up_after_max_retries():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    client, sleeps = make_client(handler)
    with pytest.raises(GitHubError, match="3 tentatives"):
        client.get(ISSUES_URL)
    assert len(calls) == 3
    assert sleeps == [2.0, 4.0]  # backoff exponentiel entre les tentatives


# --- sécurité du jeton ---------------------------------------------------------------


def test_token_never_leaks(caplog):
    secret = "ghp_SECRET_TOKEN_123"
    seen_auth = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(500)

    client, _ = make_client(handler, token=secret)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(GitHubError) as exc_info:
        client.get(ISSUES_URL)

    assert seen_auth[0] == f"Bearer {secret}"  # le jeton est bien envoyé…
    assert secret not in str(exc_info.value)  # …mais n'apparaît nulle part ailleurs
    assert secret not in repr(client)
    assert secret not in caplog.text


def test_anonymous_limit():
    assert anonymous_limit_exceeded(None, ANONYMOUS_MAX_ISSUES + 1)
    assert not anonymous_limit_exceeded(None, ANONYMOUS_MAX_ISSUES)
    assert not anonymous_limit_exceeded("jeton", 500)


# --- issues ----------------------------------------------------------------------------


def issues_server(listing: list[dict], requested: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.url.path.endswith("/comments"):
            body = {"user": {"login": "bob"}, "body": "solution", "author_association": "MEMBER"}
            return httpx.Response(200, json=[body])
        return httpx.Response(200, json=listing)

    return handler


def test_download_issues_filters_and_stops_at_max(tmp_path):
    listing = [issue(10), issue(9, is_pr=True), issue(8, comments=0), issue(7), issue(6)]
    requested: list[str] = []
    client, _ = make_client(issues_server(listing, requested))

    stats = download_issues(client, tmp_path, max_issues=2)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["10.json", "7.json"]
    assert stats == {"kept": 2, "downloaded": 2, "already_present": 0, "skipped_no_comments": 1}
    # aucune requête de commentaires pour la PR, l'issue sans commentaire ni l'issue 6
    comment_calls = [p for p in requested if p.endswith("/comments")]
    assert comment_calls == ["/repos/ollama/ollama/issues/10/comments",
                             "/repos/ollama/ollama/issues/7/comments"]

    saved = json.loads((tmp_path / "10.json").read_text(encoding="utf-8"))
    assert saved["labels"] == ["bug"]
    assert saved["comments"][0] == {
        "author": "bob",
        "author_association": "MEMBER",
        "created_at": None,
        "body": "solution",
    }


def test_download_issues_resumes_without_refetching(tmp_path):
    (tmp_path / "10.json").write_text("{}", encoding="utf-8")
    requested: list[str] = []
    client, _ = make_client(issues_server([issue(10), issue(7)], requested))

    stats = download_issues(client, tmp_path, max_issues=5)

    assert stats["already_present"] == 1
    assert stats["downloaded"] == 1
    assert "/repos/ollama/ollama/issues/10/comments" not in requested
    assert (tmp_path / "10.json").read_text(encoding="utf-8") == "{}"  # non écrasé


# --- documentation ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("README.md", True),
        ("docs/api.md", True),
        ("docs/gpu/nvidia.mdx", True),
        ("docs/images/logo.png", False),
        ("llama/README.md", False),
        ("CONTRIBUTING.md", False),
    ],
)
def test_is_doc_path(path, expected):
    assert is_doc_path(path) is expected


def test_download_docs_writes_tree(tmp_path):
    tree = {
        "sha": "abc123",
        "truncated": False,
        "tree": [
            {"path": "README.md", "type": "blob"},
            {"path": "docs", "type": "tree"},
            {"path": "docs/faq.md", "type": "blob"},
            {"path": "main.go", "type": "blob"},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "raw.githubusercontent.com":
            assert "/abc123/" in request.url.path  # contenu figé au commit de l'arbre
            return httpx.Response(200, content=f"# {request.url.path}".encode())
        return httpx.Response(200, json=tree)

    client, _ = make_client(handler)
    result = download_docs(client, tmp_path)

    assert result == {"commit_sha": "abc123", "count": 2}
    assert (tmp_path / "docs" / "faq.md").read_text(encoding="utf-8").endswith("docs/faq.md")
    assert (tmp_path / "README.md").exists()
    assert not (tmp_path / "main.go").exists()
