"""Les sources remontées pour les exemples inventés de la démo contiennent-elles la réponse ?

Usage :
    python scripts/check_examples.py

Pour chaque exemple de agent_support.demo.EXAMPLES, l'agent de recherche réel interroge le
vrai index, sans réécriture (requête = titre, sans modèle) puis avec réécriture (modèle
du pipeline). Les tickets du jeu de développement sont exclus de la recherche (numéros
lus dans dev_annotations.jsonl) ; ceux d'évaluation ne sont pas dans l'index.
Critère fixé AVANT de lancer : une source contient la réponse si son texte contient
tous les marqueurs d'un des ensembles ci-dessous. Rien n'est écrit sur disque.
"""

from __future__ import annotations

import sys

from _common import EVAL_DIR, PROJECT_ROOT, open_retriever
from dotenv import load_dotenv

from agent_support.agents import ResearchAgent
from agent_support.annotation import load_annotations
from agent_support.demo import EXAMPLES, FEATURED_EXAMPLE
from agent_support.llm import LLMError, OllamaClient, resolve_model

# Marqueurs de la réponse attendue (ensembles alternatifs), fixés avant toute exécution.
EXPECTED: dict[str, list[set[str]]] = {
    FEATURED_EXAMPLE: [{"OLLAMA_MODELS"}],
    "Accès à l'API depuis une autre machine": [{"OLLAMA_HOST", "0.0.0.0"}],
    "Début des longs prompts ignoré": [{"OLLAMA_CONTEXT_LENGTH"}, {"num_ctx"}],
    "GPU non utilisé après une mise à jour": [{"journalctl"}, {"nvidia-smi"}],
}


def contains_answer(text: str, alternatives: list[set[str]]) -> bool:
    return any(all(marker in text for marker in group) for group in alternatives)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(PROJECT_ROOT / ".env")
    exclude = set(load_annotations(EVAL_DIR / "dev_annotations.jsonl"))
    retriever = open_retriever()
    llm = OllamaClient(model=resolve_model())
    print(f"{len(exclude)} tickets de dev exclus de la recherche ; réécriture avec {llm.model}")

    for label, ticket in EXAMPLES.items():
        print(f"\n=== {label}\n    attendu : {EXPECTED[label]}")
        for rewrite in (False, True):
            agent = ResearchAgent(llm, retriever, rewrite=rewrite)
            try:
                found = agent.research(ticket, exclude)
            except LLMError as exc:
                print(f"  réécriture {'oui' if rewrite else 'non'} : ERREUR LLM ({exc})")
                continue
            hits = [s.sid for s in found.sources if contains_answer(s.text, EXPECTED[label])]
            print(f"  réécriture {'oui' if rewrite else 'non'} : requêtes {list(found.queries)}")
            for s in found.sources:
                mark = "  <- contient la réponse" if s.sid in hits else ""
                print(f"    {s.sid:<4}[{s.source_type:<5}] {s.score:.3f}  {s.title[:70]}{mark}")
            print(f"    -> {'OUI' if hits else 'NON'} : {len(hits)} source(s) avec la réponse")
            if label == FEATURED_EXAMPLE:
                for s in found.sources:
                    if s.sid in hits and s.source_type == "doc":
                        lines = [ln.strip() for ln in s.text.splitlines()
                                 if "OLLAMA_MODELS" in ln]
                        print(f"    {s.sid} (doc) : " + " | ".join(lines)[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
