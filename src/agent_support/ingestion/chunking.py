"""Découpage des docs et des issues en chunks prêts à indexer.

Choix principaux :
- Taille maximale de 1000 caractères : l'embedding par défaut de ChromaDB (MiniLM)
  tronque à 256 tokens (~1000 caractères) ; au-delà, le texte serait invisible.
- Docs : découpage par titres Markdown, en ignorant les `#` à l'intérieur des blocs
  de code ; chaque chunk commence par son chemin de titres (contexte pour l'embedding).
- Issues : un en-tête répété dans chaque chunk, blocs de code/logs tronqués
  (début + fin), et un plafond de chunks par issue (début + fin conservés).
- Identifiants déterministes : réindexer remplace au lieu de dupliquer.
- Métadonnées uniquement scalaires (str/int/bool) : contrainte de ChromaDB.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

MAX_CHUNK_CHARS = 1000
HARD_CUT_OVERLAP = 100

# Troncature des blocs de code/logs, appliquée aux issues uniquement
# (chunk_doc ne tronque jamais : les exemples de code de la doc sont gardés en entier).
MAX_CODE_BLOCK_LINES = 20
CODE_HEAD_LINES = 10
CODE_TAIL_LINES = 5
MAX_CODE_BLOCK_CHARS = 600  # un bloc tronqué tient dans une fraction de chunk
MAX_LOG_LINE_CHARS = 250  # une ligne de log géante (env=map[…]) ne remplit plus un chunk

# Logs non délimités : beaucoup d'utilisateurs collent leurs logs sans balises ```.
# Une suite d'au moins MIN_LOG_RUN_LINES lignes consécutives reconnues par l'un de ces
# motifs est traitée comme un bloc de code (même troncature début + fin).
# Les motifs sont testés en début de ligne (après les espaces), pour qu'une phrase
# contenant simplement le mot « time » ne soit pas prise pour un log.
MIN_LOG_RUN_LINES = 8
LOG_LINE_PATTERNS = {
    "go_structured": r"time=\S+",  # time=2026-10-01T12:00:00Z level=INFO source=…
    "gin_access": r"\[GIN\] \d{4}/\d{2}/\d{2} - \d{2}:\d{2}",  # [GIN] 2026/07/26 - 13:31:57 | 200
    "llama_server": r"(srv|slot)\s+[\w.]+: ",  # srv  server_strea: …, slot launch_slot_: id 0
    "llama_cpp": r"(ggml|llama)_\w+",  # ggml_cuda_init: …, llama_model_loader: …
    "timestamp": r"\[?\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}",  # 2026-10-01 12:00 …
    "go_source": r"\S+\.go:\d+",  # server/routes.go:123 ou /usr/local/go/…/proc.go:283
    "go_goroutine": r"goroutine \d+ \[",  # goroutine 1 [running]:
    "go_frame": r"[\w./-]+\.[\w.()*]+\(.*\)$",  # github.com/ollama/ollama/llm.(*S).Run(…)
    "python_trace": r"Traceback \(most recent call last\)|File \".+\", line \d+",
}

# Plafond de chunks par issue : on garde le début (problème) et la fin (résolution)
MAX_CHUNKS_PER_ISSUE = 8

MAX_TITLE_CHARS = 200
MAINTAINER_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
MAINTAINER_TAG = "[mainteneur]"
# Un chunk est « dominé par les logs » si plus de la moitié de ses lignes en sont.
LOG_HEAVY_THRESHOLD = 0.5
GITHUB_REPO = "ollama/ollama"

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FRONTMATTER_TITLE = re.compile(r"^title:\s*(.+?)\s*$")
_LOG_LINE = re.compile("|".join(f"(?:{pattern})" for pattern in LOG_LINE_PATTERNS.values()))


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


# --- blocs de code ------------------------------------------------------------------


def _fence_marker(line: str) -> str | None:
    match = _FENCE.match(line)
    return match.group(1) if match else None


def _closes_fence(line: str, marker: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(marker) and stripped.strip(marker[0]) == ""


def _truncate_block(lines: list[str]) -> tuple[list[str], bool]:
    """Garde le début et la fin d'un bloc trop long.

    Trois étapes : lignes géantes raccourcies, puis début + fin en lignes,
    puis début + fin en caractères.
    """
    truncated = any(len(line) > MAX_LOG_LINE_CHARS for line in lines)
    lines = [
        f"{line[:MAX_LOG_LINE_CHARS]} […]" if len(line) > MAX_LOG_LINE_CHARS else line
        for line in lines
    ]
    if len(lines) > MAX_CODE_BLOCK_LINES:
        hidden = len(lines) - CODE_HEAD_LINES - CODE_TAIL_LINES
        lines = [
            *lines[:CODE_HEAD_LINES],
            f"[… {hidden} lignes tronquées …]",
            *lines[-CODE_TAIL_LINES:],
        ]
        truncated = True
    text = "\n".join(lines)
    if len(text) > MAX_CODE_BLOCK_CHARS:
        head, tail = MAX_CODE_BLOCK_CHARS * 2 // 3, MAX_CODE_BLOCK_CHARS // 3
        hidden = len(text) - head - tail
        text = f"{text[:head]}\n[… {hidden} caractères tronqués …]\n{text[-tail:]}"
        lines = text.split("\n")
        truncated = True
    return lines, truncated


def is_log_line(line: str) -> bool:
    return _LOG_LINE.match(line.lstrip()) is not None


def log_line_ratio(text: str) -> float:
    """Part des lignes non vides qui ressemblent à des logs (0.0 si texte vide)."""
    lines = [line for line in text.split("\n") if line.strip()]
    return sum(map(is_log_line, lines)) / len(lines) if lines else 0.0


def _log_run_end(lines: list[str], start: int) -> int:
    """Indice de fin de la suite de lignes de log commençant à `start`."""
    end = start
    while end < len(lines) and is_log_line(lines[end]):
        end += 1
    return end


def truncate_code_blocks(text: str) -> tuple[str, int]:
    """Tronque les blocs de code et de logs trop longs.

    Deux sortes de blocs : délimités (``` ou ~~~) et suites d'au moins
    MIN_LOG_RUN_LINES lignes de log non délimitées. Un bloc délimité non fermé
    (fréquent dans les issues) va jusqu'à la fin du texte.
    Renvoie le texte et le nombre de blocs tronqués.
    """
    lines = text.split("\n")
    out: list[str] = []
    n_truncated = 0
    i = 0
    while i < len(lines):
        marker = _fence_marker(lines[i])
        if marker is None:
            run_end = _log_run_end(lines, i)
            if run_end - i >= MIN_LOG_RUN_LINES:
                body, truncated = _truncate_block(lines[i:run_end])
                n_truncated += truncated
                out += body
                i = run_end
            else:
                out.append(lines[i])
                i += 1
            continue
        j = i + 1
        while j < len(lines) and not _closes_fence(lines[j], marker):
            j += 1
        body, truncated = _truncate_block(lines[i + 1 : j])
        n_truncated += truncated
        out += [lines[i], *body, marker]
        i = j + 1
    return "\n".join(out), n_truncated


# --- regroupement en chunks ---------------------------------------------------------


def _hard_cut(text: str, limit: int) -> list[str]:
    """Dernier recours : coupe nette avec recouvrement, pour ne rien perdre aux bords.

    Le recouvrement est plafonné au quart de la limite : le pas reste toujours positif.
    """
    overlap = min(HARD_CUT_OVERLAP, limit // 4)
    pieces, start = [], 0
    while True:
        pieces.append(text[start : start + limit])
        if start + limit >= len(text):
            return pieces
        start += limit - overlap


def split_long(text: str, limit: int) -> list[str]:
    """Découpe un texte trop long : par paragraphes, puis par lignes, puis net."""
    if len(text) <= limit:
        return [text]
    for sep in ("\n\n", "\n"):
        parts = text.split(sep)
        if len(parts) > 1:
            return pack_units(parts, limit, sep)
    return _hard_cut(text, limit)


def pack_units(units: list[str], limit: int, sep: str = "\n\n") -> list[str]:
    """Regroupe des unités (paragraphes, commentaires…) en morceaux d'au plus `limit` car."""
    chunks: list[str] = []
    current = ""
    for unit in units:
        if not unit.strip():
            continue
        for piece in split_long(unit, limit):
            if not current:
                current = piece
            elif len(current) + len(sep) + len(piece) <= limit:
                current += sep + piece
            else:
                chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


# --- documentation ------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    start_line: int  # 1-indexé, dans le fichier d'origine
    text: str


def strip_frontmatter(text: str) -> tuple[str | None, str, int]:
    """Retire un frontmatter YAML. Renvoie (titre, corps, nombre de lignes retirées)."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return None, text, 0
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            title = None
            for line in lines[1:end]:
                match = _FRONTMATTER_TITLE.match(line)
                if match:
                    title = match.group(1).strip("\"'")
            return title, "\n".join(lines[end + 1 :]), end + 1
    return None, text, 0  # frontmatter non fermé : on ne touche à rien


def split_markdown_sections(text: str) -> list[Section]:
    """Découpe un fichier Markdown par titres, en conservant le chemin des titres.

    Les lignes commençant par `#` dans un bloc de code (commentaires shell…) ne sont
    pas des titres. Le titre du frontmatter sert de racine au chemin.
    """
    title, body, offset = strip_frontmatter(text)
    root = (title,) if title else ()
    stack: list[tuple[int, str]] = []  # (niveau, titre)

    sections: list[Section] = []
    current_lines: list[str] = []
    current_path = root
    current_start = offset + 1
    fence: str | None = None

    def flush() -> None:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append(Section(current_path, current_start, content))

    for i, line in enumerate(body.split("\n")):
        if fence is not None:
            if _closes_fence(line, fence):
                fence = None
            current_lines.append(line)
            continue
        marker = _fence_marker(line)
        if marker is not None:
            fence = marker
            current_lines.append(line)
            continue
        heading = _HEADING.match(line)
        if heading is None:
            current_lines.append(line)
            continue

        flush()
        level, heading_text = len(heading.group(1)), heading.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading_text))
        current_path = root + tuple(t for _, t in stack)
        current_start = offset + i + 1
        current_lines = []

    flush()
    return sections


def chunk_doc(text: str, path: str, commit_sha: str, repo: str = GITHUB_REPO) -> list[Chunk]:
    """Chunks d'un fichier de doc, avec chemin de titres et URL source précise."""
    chunks: list[Chunk] = []
    for section in split_markdown_sections(text):
        breadcrumb = " > ".join(section.heading_path) or path
        budget = MAX_CHUNK_CHARS - len(breadcrumb) - 2
        url = f"https://github.com/{repo}/blob/{commit_sha}/{path}?plain=1#L{section.start_line}"
        for piece in split_long(section.text, budget):
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"doc:{path}#{index}",
                    text=f"{breadcrumb}\n\n{piece}",
                    metadata={
                        "source_type": "doc",
                        "path": path,
                        "title": section.heading_path[0] if section.heading_path else path,
                        "heading_path": breadcrumb,
                        "url": url,
                        "start_line": section.start_line,
                        "chunk_index": index,
                    },
                )
            )
    return chunks


# --- issues -------------------------------------------------------------------------


def _comment_unit(comment: dict[str, Any]) -> tuple[str, int]:
    is_maintainer = comment.get("author_association") in MAINTAINER_ASSOCIATIONS
    tag = MAINTAINER_TAG if is_maintainer else "[utilisateur]"
    body, n_truncated = truncate_code_blocks(comment.get("body") or "")
    return f"{tag} {comment.get('author') or 'inconnu'} :\n{body}", n_truncated


def _cap(pieces: list[str]) -> tuple[list[str], int]:
    """Garde les MAX_CHUNKS_PER_ISSUE/2 premiers et derniers morceaux."""
    if len(pieces) <= MAX_CHUNKS_PER_ISSUE:
        return pieces, 0
    half = MAX_CHUNKS_PER_ISSUE // 2
    return pieces[:half] + pieces[-half:], len(pieces) - MAX_CHUNKS_PER_ISSUE


def issue_chunk_quality(chunks: list[Chunk]) -> dict[str, float]:
    """Indicateurs de qualité des chunks d'issues, en proportion (0 à 1).

    - log_heavy : chunks dont plus de LOG_HEAVY_THRESHOLD des lignes sont des logs ;
    - with_maintainer : chunks contenant le début d'un commentaire de mainteneur.
    L'en-tête répété (avant la première ligne vide) n'est pas compté.
    """
    if not chunks:
        return {"log_heavy": 0.0, "with_maintainer": 0.0}
    bodies = [c.text.split("\n\n", 1)[-1] for c in chunks]
    return {
        "log_heavy": sum(log_line_ratio(b) > LOG_HEAVY_THRESHOLD for b in bodies) / len(bodies),
        "with_maintainer": sum(MAINTAINER_TAG in b for b in bodies) / len(bodies),
    }


def chunk_issue(issue: dict[str, Any]) -> list[Chunk]:
    """Chunks d'une issue : titre, corps et commentaires, avec en-tête répété."""
    number = issue["number"]
    title = issue["title"][:MAX_TITLE_CHARS]
    header = f"Issue #{number} : {title}\nStatut : fermée ({issue.get('state_reason')})"

    body, n_truncated = truncate_code_blocks(issue.get("body") or "")
    units = [f"Description :\n{body.strip() or '(vide)'}"]
    for comment in issue.get("comments", []):
        unit, n = _comment_unit(comment)
        units.append(unit)
        n_truncated += n

    pieces, dropped = _cap(pack_units(units, MAX_CHUNK_CHARS - len(header) - 2))
    has_maintainer = any(
        c.get("author_association") in MAINTAINER_ASSOCIATIONS for c in issue.get("comments", [])
    )
    return [
        Chunk(
            id=f"issue:{number}#{index}",
            text=f"{header}\n\n{piece}",
            metadata={
                "source_type": "issue",
                "issue_number": number,
                "title": title,
                "url": issue.get("html_url") or "",
                "state_reason": issue.get("state_reason") or "",
                "created_at": issue.get("created_at") or "",
                "labels": ",".join(issue.get("labels", [])),
                "has_maintainer_reply": has_maintainer,
                "chunk_index": index,
                "dropped_chunks": dropped,
                "truncated_code_blocks": n_truncated,
            },
        )
        for index, piece in enumerate(pieces)
    ]
