# Graphe d'orchestration (LangGraph)

Généré par `python scripts/export_graph.py` à partir de `src/agent_support/graph.py`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	triage(triage)
	gate(gate)
	research(research)
	sufficiency(sufficiency)
	draft(draft)
	checks(checks)
	verify(verify)
	decide(decide)
	__end__([<p>__end__</p>]):::last
	__start__ --> triage;
	checks --> verify;
	decide -. &nbsp;end&nbsp; .-> __end__;
	decide -. &nbsp;revise&nbsp; .-> draft;
	draft -. &nbsp;end&nbsp; .-> __end__;
	draft -. &nbsp;continue&nbsp; .-> checks;
	gate -. &nbsp;end&nbsp; .-> __end__;
	gate -. &nbsp;continue&nbsp; .-> research;
	research -. &nbsp;end&nbsp; .-> __end__;
	research -. &nbsp;continue&nbsp; .-> sufficiency;
	sufficiency -. &nbsp;end&nbsp; .-> __end__;
	sufficiency -. &nbsp;continue&nbsp; .-> draft;
	triage -. &nbsp;end&nbsp; .-> __end__;
	triage -. &nbsp;continue&nbsp; .-> gate;
	verify -. &nbsp;end&nbsp; .-> __end__;
	verify -. &nbsp;continue&nbsp; .-> decide;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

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

## Essai de non-régression avec les vrais modèles (2026-11-30)

Un seul ticket du jeu de développement a été traité deux fois en mode assistant, avec qwen2.5:3b pour le triage et qwen2.5:7b pour le reste : une fois par l'orchestration séquentielle (`process_ticket_sequential`), une fois par le graphe. Les deux exécutions ne présentent aucune différence de statut, de raison, de raisons d'alertes en code, d'identifiants de sources ni d'étapes exécutées. Le texte du brouillon n'a pas été comparé, car le déterminisme n'est pas parfait.

C'est un test de fumée, pas une preuve. L'équivalence est vérifiée branche par branche, sans réseau, dans `tests/test_graph.py`.
