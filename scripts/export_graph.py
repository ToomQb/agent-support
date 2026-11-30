"""Écrit le schéma du graphe LangGraph en Mermaid dans docs/graph.md (pour le README).

Usage :
    python scripts/export_graph.py

Le graphe est construit avec des agents factices (jamais appelés) : seule sa structure
est exportée, sans réseau ni modèle.
"""

from __future__ import annotations

import sys

from _common import PROJECT_ROOT

from agent_support.graph import build_graph

HEADER = """# Graphe d'orchestration (LangGraph)

Généré par `python scripts/export_graph.py` à partir de `src/agent_support/graph.py`.

```mermaid
{mermaid}```

- **Nœuds** : chacun appelle un agent ou une fonction existante.
  - `triage` : TriageAgent, qwen2.5:3b.
  - `gate` : décision avant rédaction (P0, feature).
  - `research` : réécriture des requêtes et recherche.
  - `sufficiency` : avis de suffisance des sources.
  - `draft` : rédaction.
  - `checks` : contrôles en code.
  - `verify` : vérification des affirmations.
  - `decide` : décision finale.
- **Arêtes en pointillés** : arêtes conditionnelles. Chaque nœud indique s'il faut
  continuer ou s'arrêter (sortie anticipée vers la fin), et `decide` peut renvoyer
  vers `draft` pour l'unique nouvelle rédaction.
- **Mode** : c'est un champ de l'état, donc un seul graphe sert aux deux modes.
  - Mode `filter` (étape 7) : la suffisance et le vérificateur peuvent mettre fin au traitement.
  - Mode `assistant` : ce sont des avis. Seuls P0, feature et les erreurs de triage,
    de recherche ou de rédaction suppriment le brouillon, et il n'y a pas de nouvelle
    rédaction.
- **Erreurs** : `LLMError` et `ChromaError` donnent les mêmes statuts que
  l'orchestration séquentielle (`process_ticket_sequential`), que les tests comparent
  au graphe. Toute autre exception remonte.
"""


def main() -> int:
    graph = build_graph(triage_agent=None, research_agent=None, answer_agent=None,
                        sufficiency_agent=None, verifier=None)
    mermaid = graph.get_graph().draw_mermaid()
    out = PROJECT_ROOT / "docs" / "graph.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HEADER.format(mermaid=mermaid), encoding="utf-8")
    print(f"Schéma écrit : {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
