"""Tests du découpage des docs et des issues."""

from __future__ import annotations

import pytest

from agent_support.ingestion.chunking import (
    HARD_CUT_OVERLAP,
    MAX_CHUNK_CHARS,
    MAX_CHUNKS_PER_ISSUE,
    MAX_CODE_BLOCK_CHARS,
    MAX_CODE_BLOCK_LINES,
    MAX_LOG_LINE_CHARS,
    MIN_LOG_RUN_LINES,
    Chunk,
    chunk_doc,
    chunk_issue,
    is_log_line,
    issue_chunk_quality,
    log_line_ratio,
    pack_units,
    split_long,
    split_markdown_sections,
    strip_frontmatter,
    truncate_code_blocks,
)

DOC = """---
title: FAQ
---

Intro générale.

## GPU

Texte GPU.

### NVIDIA

```shell
# ceci est un commentaire, pas un titre
nvidia-smi
```

## Réseau

Texte réseau.
"""


# --- Markdown ------------------------------------------------------------------------


def test_strip_frontmatter_extracts_title():
    title, body, removed = strip_frontmatter('---\ntitle: "Mon titre"\n---\ncorps')
    assert (title, body, removed) == ("Mon titre", "corps", 3)


def test_no_frontmatter_is_untouched():
    assert strip_frontmatter("# Titre\ntexte") == (None, "# Titre\ntexte", 0)


def test_sections_heading_paths_and_code_fences():
    sections = split_markdown_sections(DOC)

    assert [s.heading_path for s in sections] == [
        ("FAQ",),
        ("FAQ", "GPU"),
        ("FAQ", "GPU", "NVIDIA"),
        ("FAQ", "Réseau"),  # on remonte d'un niveau : NVIDIA sort du chemin
    ]
    assert "# ceci est un commentaire" in sections[2].text


def test_sections_start_lines_refer_to_original_file():
    lines = DOC.split("\n")
    for section in split_markdown_sections(DOC)[1:]:
        assert lines[section.start_line - 1].lstrip("#").strip() == section.heading_path[-1]


def test_chunk_doc_metadata_and_url():
    chunks = chunk_doc(DOC, "docs/faq.mdx", "abc123")

    assert [c.id for c in chunks] == [f"doc:docs/faq.mdx#{i}" for i in range(4)]
    gpu = chunks[1]
    assert gpu.text.startswith("FAQ > GPU\n\n")
    assert gpu.metadata["heading_path"] == "FAQ > GPU"
    assert gpu.metadata["url"] == "https://github.com/ollama/ollama/blob/abc123/docs/faq.mdx?plain=1#L7"
    assert gpu.metadata["title"] == "FAQ"


def test_chunk_doc_splits_long_sections():
    text = "## Long\n\n" + "\n\n".join(f"Paragraphe {i} " + "x" * 300 for i in range(10))
    chunks = chunk_doc(text, "docs/long.md", "sha")
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
    assert all(c.text.startswith("Long\n\n") for c in chunks)


# --- regroupement ----------------------------------------------------------------------


def test_pack_units_respects_limit_and_order():
    units = ["a" * 40, "b" * 40, "c" * 40]
    assert pack_units(units, limit=90) == ["a" * 40 + "\n\n" + "b" * 40, "c" * 40]


def test_split_long_hard_cut_has_overlap():
    text = "".join(str(i % 10) for i in range(1000))  # aucun séparateur
    pieces = split_long(text, limit=400)
    assert all(len(p) <= 400 for p in pieces)
    assert pieces[0][-HARD_CUT_OVERLAP:] == pieces[1][:HARD_CUT_OVERLAP]
    assert pieces[-1].endswith(text[-10:])  # rien n'est perdu à la fin


def test_hard_cut_terminates_when_limit_is_small():
    # régression : limite <= recouvrement provoquait une boucle infinie
    pieces = split_long("x" * 500, limit=HARD_CUT_OVERLAP)
    assert all(len(p) <= HARD_CUT_OVERLAP for p in pieces)
    assert sum(len(p) for p in pieces) >= 500


# --- troncature des blocs --------------------------------------------------------------


def test_truncate_long_code_block_keeps_head_and_tail():
    log = "\n".join(f"ligne {i}" for i in range(100))
    text, n = truncate_code_blocks(f"Avant\n```\n{log}\n```\nAprès")

    assert n == 1
    assert "ligne 0" in text and "ligne 99" in text
    assert "ligne 50" not in text
    assert "lignes tronquées" in text
    assert text.startswith("Avant") and text.endswith("Après")


def test_short_code_block_is_untouched():
    text = "```\n" + "\n".join(["x"] * MAX_CODE_BLOCK_LINES) + "\n```"
    assert truncate_code_blocks(text) == (text, 0)


def test_unclosed_code_block_is_truncated_until_end():
    text, n = truncate_code_blocks("```\n" + "\n".join(f"l{i}" for i in range(50)))
    assert n == 1
    assert text.endswith("```")


def test_giant_lines_are_cut_with_marker():
    text, n = truncate_code_blocks("```\n" + "y" * 5000 + "\nfin\n```")
    assert n == 1
    first_line = text.split("\n")[1]
    assert first_line == "y" * MAX_LOG_LINE_CHARS + " […]"
    assert "fin" in text


def test_issue_code_blocks_are_limited_to_600_chars():
    assert MAX_CODE_BLOCK_CHARS == 600
    # 15 lignes de 100 car. : pas de troncature par lignes, mais > 600 caractères
    block = "\n".join(f"{i:02d}" + "w" * 98 for i in range(15))
    text, n = truncate_code_blocks(f"```\n{block}\n```")

    body = text.removeprefix("```\n").removesuffix("\n```")
    assert n == 1
    assert "caractères tronqués" in body
    assert body.startswith("00") and body.rstrip("w").endswith("14")  # début et fin gardés
    assert len(body) <= MAX_CODE_BLOCK_CHARS + 50  # + le marqueur


# --- logs non délimités ----------------------------------------------------------------


def long_log_lines(n: int) -> list[str]:
    # lignes longues : 7 lignes dépassent déjà MAX_CODE_BLOCK_CHARS, ce qui rend le test
    # « 7 lignes non touchées » significatif (un vrai bloc de 7 lignes serait tronqué)
    return [f"time=2026-10-01T12:00:{i:02d}Z level=INFO msg=step{i} " + "k" * 300 for i in range(n)]


@pytest.mark.parametrize(
    "line",
    [
        "time=2026-10-01T12:00:00Z level=INFO source=server.go:1 msg=start",
        "ggml_cuda_init: found 1 CUDA devices:",
        "llama_model_loader: loaded meta data with 30 key-value pairs",
        "2026-10-01 12:00:01 ERROR something failed",
        "[2026/10/01 12:00:01] request done",
        "\t/usr/local/go/src/runtime/proc.go:283 +0x29",
        "goroutine 1 [running]:",
        "github.com/ollama/ollama/llm.(*llmServer).Completion(0xc000, {0x1, 0x2})",
        "Traceback (most recent call last):",
        '  File "/app/main.py", line 12, in <module>',
    ],
)
def test_log_line_patterns(line):
    assert is_log_line(line)


@pytest.mark.parametrize(
    "line",
    [
        "The time it takes to load the model is very long.",
        "Setting time=0 did not help, see below.",
        "I use llama 3 with ggml models.",
        "Version 0.12.3 released on 2026-10-01.",
        "",
    ],
)
def test_prose_is_not_a_log_line(line):
    assert not is_log_line(line)


def test_gin_access_pattern():
    assert is_log_line('[GIN] 2026/07/26 - 13:31:57 | 200 | 24.18s | ::1 | POST "/api/generate"')
    assert not is_log_line("[GIN] is the HTTP framework used by the server.")


def test_llama_server_pattern():
    assert is_log_line("srv  server_strea: conv_id=abc, n_tokens = 128")
    assert is_log_line("slot launch_slot_: id  0 | task 0 | processing task")
    assert not is_log_line("slot 0 seems to be stuck, any idea?")


def test_log_line_ratio():
    assert log_line_ratio("time=1 a\n\nprose\ntime=2 b\nggml_init: x") == 0.75
    assert log_line_ratio("") == 0.0


def test_issue_chunk_quality():
    header = "Issue #1 : titre\nStatut : fermée (completed)"
    chunks = [
        Chunk("a", f"{header}\n\n" + "\n".join(f"time={i} level=INFO" for i in range(5))),
        Chunk("b", f"{header}\n\n[mainteneur] rick :\nEssaie la 0.12."),
        Chunk("c", f"{header}\n\n[utilisateur] bob :\nMerci, time=0 n'aide pas."),
        Chunk("d", f"{header}\n\nDescription :\ntexte"),
    ]
    assert issue_chunk_quality(chunks) == {"log_heavy": 0.25, "with_maintainer": 0.25}
    assert issue_chunk_quality([]) == {"log_heavy": 0.0, "with_maintainer": 0.0}


def test_unfenced_log_is_truncated():
    log = "\n".join(f"time=2026-10-01T12:00:00Z level=INFO msg=step{i}" for i in range(50))
    text, n = truncate_code_blocks(f"Voici mes logs :\n{log}\nUne idée ?")

    assert n == 1
    assert "msg=step0" in text and "msg=step49" in text  # début et fin conservés
    assert "msg=step25" not in text
    assert text.startswith("Voici mes logs :") and text.endswith("Une idée ?")


def test_prose_mentioning_time_is_not_truncated():
    paragraph = "\n".join(
        f"The time it takes to answer grows each time I retry, attempt {i}. " + "m" * 60
        for i in range(30)
    )
    assert len(paragraph) > 1200
    assert truncate_code_blocks(paragraph) == (paragraph, 0)


def test_log_run_shorter_than_minimum_is_untouched():
    text = "\n".join(long_log_lines(MIN_LOG_RUN_LINES - 1))
    assert len(text) > 1200
    assert truncate_code_blocks(text) == (text, 0)


def test_log_run_at_minimum_is_truncated():
    _, n = truncate_code_blocks("\n".join(long_log_lines(MIN_LOG_RUN_LINES)))
    assert n == 1


# --- issues ----------------------------------------------------------------------------


def make_issue(n_comments: int = 1, comment_len: int = 50, body: str = "Ça plante.") -> dict:
    return {
        "number": 42,
        "title": "Crash au démarrage",
        "body": body,
        "labels": ["bug", "windows"],
        "state_reason": "completed",
        "created_at": "2026-07-01T00:00:00Z",
        "html_url": "https://github.com/ollama/ollama/issues/42",
        "comments": [
            {
                "author": f"user{i}",
                "author_association": "COLLABORATOR" if i == 0 else "NONE",
                "body": f"Commentaire {i} " + "z" * comment_len,
            }
            for i in range(n_comments)
        ],
    }


def test_short_issue_is_one_chunk_with_roles():
    chunks = chunk_issue(make_issue(n_comments=2))

    assert len(chunks) == 1
    text = chunks[0].text
    assert text.startswith("Issue #42 : Crash au démarrage\nStatut : fermée (completed)")
    assert "Description :\nÇa plante." in text
    assert "[mainteneur] user0 :" in text
    assert "[utilisateur] user1 :" in text


def test_long_issue_repeats_header_and_respects_limit():
    chunks = chunk_issue(make_issue(n_comments=5, comment_len=600))

    assert 1 < len(chunks) <= MAX_CHUNKS_PER_ISSUE
    assert all(c.text.startswith("Issue #42 : ") for c in chunks)
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_issue_chunks_are_capped_keeping_start_and_end():
    chunks = chunk_issue(make_issue(n_comments=30, comment_len=800))

    assert len(chunks) == MAX_CHUNKS_PER_ISSUE
    assert chunks[0].metadata["dropped_chunks"] > 0
    assert "Description" in chunks[0].text  # le problème est conservé…
    assert "Commentaire 29" in chunks[-1].text  # …et la résolution aussi


def test_issue_logs_are_truncated_before_chunking():
    log = "\n".join(f"time=... level=INFO msg=step {i}" for i in range(500))
    chunks = chunk_issue(make_issue(body=f"Voici les logs :\n```\n{log}\n```"))

    assert chunks[0].metadata["truncated_code_blocks"] == 1
    assert len(chunks) <= 2


def test_issue_metadata_is_scalar_only():
    metadata = chunk_issue(make_issue())[0].metadata

    assert metadata["labels"] == "bug,windows"
    assert metadata["has_maintainer_reply"] is True
    assert all(isinstance(v, str | int | float | bool) for v in metadata.values())
