"""Chargement des prompts, stockés dans des fichiers .md séparés du code.

Pourquoi des fichiers : ils se relisent et se comparent (diff Git) comme du texte,
sans toucher au code. Les gabarits utilisent string.Template ($title, $body) plutôt
que str.format : les tickets contiennent souvent du JSON avec des accolades.
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from string import Template


@cache
def load_prompt(name: str) -> str:
    return resources.files("agent_support.agents").joinpath("prompts", f"{name}.md").read_text(
        encoding="utf-8"
    )


def render_prompt(name: str, **values: str) -> str:
    """Remplit un gabarit ; une variable manquante lève KeyError (pas de prompt incomplet)."""
    return Template(load_prompt(name)).substitute(values)
