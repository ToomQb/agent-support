# agent-support

**agent-support** est un **système multi-agents** pour le **support technique**. À partir d'un ticket GitHub du dépôt ollama/ollama, cinq **agents LLM** (triage, recherche, avis de suffisance, rédaction, vérification) et des contrôles en code s'enchaînent de façon autonome, orchestrés par un graphe LangGraph, et produisent un brouillon de réponse sourcé. Un humain le relit avant tout envoi. Tout tourne en local (Ollama, ChromaDB).

**Stack** : Python, LangGraph, ChromaDB, Ollama (modèles locaux), Pydantic, Streamlit, pytest, ruff.

![Démo : Saisie du titre et du corps du ticket](docs/images/screen_demo1.png)
![Démo : triage, sources numérotées, brouillon](docs/images/screen_demo2.png)
![Démo : alertes des contrôles en code, temps et tokens par étape](docs/images/screen_demo3.png)


## Ce que fait le projet, et pour qui

Il s'adresse à un agent de support de premier niveau qui reçoit des tickets techniques. Pour chaque ticket, l'assistant fournit :

- un **triage** : type (bug, question, demande de fonctionnalité) et priorité (P0 à P3), avec une justification;
- des **sources numérotées** : extraits de la documentation d'Ollama et d'anciens tickets, avec leur lien;
- un **brouillon de réponse** qui cite ses sources ([S1], [S2]…);
- des **alertes des contrôles en code**, par exemple du code ou une variable d'environnement absents des sources;
- des **avis du LLM** (suffisance des sources, vérification des affirmations).

Ce n'est pas un système de réponse automatique. Rien n'est envoyé sans relecture humaine. Les tickets P0 et les demandes de fonctionnalité ne reçoivent pas de brouillon.


## Architecture

Schéma généré depuis le code (`docs/graph.md`, par `python scripts/export_graph.py`) :

```mermaid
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

- **triage** : qwen2.5:3b propose le type et la priorité à partir du seul titre et du corps.
- **gate** : un ticket P0 ou une demande de fonctionnalité sort sans brouillon, pour être traité par un humain.
- **research** : qwen2.5:7b réécrit le ticket en requêtes, puis ChromaDB cherche dans la documentation et les anciens tickets. Le ticket traité est exclu des résultats.
- **sufficiency** : le modèle donne un avis sur la question « les sources contiennent-elles la réponse ? ». Il voit le ticket et les sources, jamais le brouillon.
- **draft** : le modèle rédige un brouillon de 150 mots au plus, qui cite ses sources.
- **checks** : des contrôles en code, sans LLM, vérifient les citations, le code, les variables d'environnement et les numéros de ticket.
- **verify** : le modèle vérifie si chaque affirmation est dans les sources. Les demandes d'informations sont écartées avant cette étape.
- **decide** : la décision finale. En mode `assistant`, celui de la démo, le statut dépend des seules alertes en code et le brouillon est toujours remis à un humain. En mode `filter`, la suffisance et le vérificateur peuvent bloquer, avec au plus une nouvelle rédaction.

Le LLM est appelé par une interface unique (`src/agent_support/llm/`). Les tests utilisent un faux client, sans réseau.


## Ce que ce projet démontre

- **Une évaluation mise en place avant le réglage**, avec plusieurs garde-fous : références triviales, intervalles de Wilson, jeu d'évaluation mis de côté et refusé par les scripts, une seule itération par prompt (`eval/triage_iterations.md`, `src/agent_support/triage_eval.py`).
- **Des résultats négatifs conservés et documentés** : prompt v3, filtres LLM, alertes en code (`eval/results/`).
- **Des règles de décision écrites avant les résultats** (`eval/results/replay_dev_20261128-1546_fa647ccc.json`, `eval/results/alerts_dev_20261128-1646.json`).
- **Une décomposition mesurée des causes d'échec** : ce que la documentation contient (28 tickets sur 40 sans page) et ce que la recherche retrouve (7 des 12 tickets avec page au top 5), sur un jeu annoté par page (`eval/results/retrieval_set_minilm_20261202-1605.json`, `eval/retrieval_annotations.jsonl`).
- **Une orchestration LangGraph** dont l'équivalence avec la version séquentielle est testée branche par branche (`tests/test_graph.py`, `docs/graph.md`).
  

## Résultats

**À lire avant les chiffres.**
- Les résultats du triage, des filtres et des alertes viennent d'un **petit jeu de développement** : 24 tickets (`eval/triage_iterations.md`), dont 20 relus à la main (`eval/pipeline_review_dev_v1.csv`). Les prompts y ont été réglés, donc ces résultats sont optimistes.
- La recherche est mesurée sur un **autre tirage de 40 tickets** (`eval/results/retrieval_set_minilm_20261202-1605.json`).
- **Évaluation finale : non mesurée.** Les 100 tickets d'évaluation n'ont pas servi au réglage. Quelques-uns ont été lus et annotés à la main pendant la prise en main de l'outil d'annotation, sans qu'aucun résultat du système soit mesuré dessus. Une règle du prompt de triage sur les modèles non supportés a pu être influencée par l'un d'eux.
- **Modèles utilisés** : deux petits modèles locaux, quantifiés en Q4_K_M, choisis pour tourner sur un seul ordinateur personnel : qwen2.5:3b (3,1 milliards de paramètres) pour le triage, qwen2.5:7b (7,6 milliards) pour la recherche, la rédaction et les avis. À cette taille, les modèles suivent mal des consignes précises (s'abstenir, juger si les sources suffisent) : c'est une cause probable des résultats négatifs ci-dessous notamment lorsqu'il s'agit de vérification, sans être la seule.

Détails, tableaux et réserves : [docs/results.md](docs/results.md).

- **Relecture à la main des brouillons** : sur 20 tickets, 6 premiers brouillons étaient fidèles aux sources et utiles, et 5 n'étaient pas fidèles aux sources (`eval/pipeline_review_dev_v1.csv`). Un humain doit donc relire chaque brouillon ; dans une partie des cas, le brouillon lui fait gagner du temps.
- **Triage** : le type est juste pour 16 tickets sur 24 avec le prompt v2, contre 11/24 pour la règle triviale « toujours bug » ; l'écart reste dans la marge d'incertitude. La priorité exacte (12/24) ne fait pas mieux que « toujours P3 » (16/24). La v3 a dégradé le type à 13/24 (`eval/triage_iterations.md`).
- **Plafond de la documentation** : sur 40 tickets tirés au hasard parmi les issues indexées, 28 n'ont aucune page de doc qui réponde, soit environ 7 tickets sur 10 (IC95 55 % à 82 %). 12 ont au moins une page, dont 5 une page complète, soit de l'ordre d'un ticket sur huit (IC95 5 % à 26 %) (`eval/results/retrieval_set_minilm_20261202-1605.json`). La réponse peut exister hors de la documentation, par exemple dans une ancienne issue ou une note de version.
- **Recherche** : MiniLM place une page attendue dans le top 5 pour 7 des 12 tickets avec page (même fichier ; compté en chunks, cible = page entière, donc optimiste). Deux essais, nomic-embed-text et hybride BM25 + MiniLM, n'ont pas satisfait la règle fixée avant les résultats : 18/24 et 19/24 en hit@5 regroupé, contre 19/24 pour MiniLM (`eval/results/retrieval_rule_nomic_20261202-1606.json`, `eval/results/retrieval_rule_hybrid_20261202-1607.json`). MiniLM reste le défaut.
- **Deux mesures à ne pas comparer** : 3 tickets relus sur 20 dont les sources remontées contenaient la réponse (relecture des brouillons, jeu de réglage, `eval/pipeline_review_dev_v1.csv`) ; 5 tickets sur 40 avec une page complète dans la documentation (plafond de la documentation, autre tirage).
- **Filtres LLM (résultat négatif)** : sur les 3 tickets où, d'après ma relecture, les sources contenaient la réponse, l'agent de suffisance n'en a jugé aucun suffisant (`eval/results/replay_dev_20261128-1546_fa647ccc.json`). Les 24 tickets ont été escaladés, soit 10/24 décisions justes, autant que « toujours escalader » (`eval/results/pipeline_dev_20261126-1231_943deae3.json`). Le vérificateur a donné 16 fausses alarmes sur 17 brouillons fidèles (même fichier que le premier chiffre).
- **Alertes en code (résultat négatif)** : 5 bons brouillons sur 6 et 3 dangereux sur 5 ont au moins une alerte. Elles ne séparent pas les bons des mauvais (`eval/results/alerts_dev_20261128-1646.json`).
- **Mode assistant** : le brouillon est toujours remis à un humain. Il n'y a pas de mesure de bout en bout ; la médiane mesurée avec rédaction est de 23 s par ticket (`eval/results/pipeline_dev_20261126-1231_943deae3.json`, mode `filter`).


## Limites

- **Petits modèles locaux** : qwen2.5:3b (3,1 milliards de paramètres) et qwen2.5:7b (7,6 milliards), quantifiés en Q4_K_M.
  - La taille des modèles est **une cause fortement probable** du manque de fiabilité des filtres LLM, mais pas la seule. Trois limites ne dépendent pas du modèle :
    - l'agent ne voit que le titre et le corps du ticket, alors que certaines annotations s'appuient sur sa résolution (`eval/triage_iterations.md`);
    - la documentation ne contient une page qui répond que pour 12 tickets sur 40 (`eval/results/retrieval_set_minilm_20261202-1605.json`); quand une page existe, MiniLM en place une dans le top 5 pour 7 sur 12 (même fichier). À part, la relecture des brouillons (jeu de réglage) a trouvé des sources remontées contenant la réponse pour 3 tickets sur 20 (`eval/pipeline_review_dev_v1.csv`);
    - les alertes en code sont déterministes et ne séparent pas les bons brouillons des mauvais (`eval/results/alerts_dev_20261128-1646.json`).
  - Un modèle plus capable est une piste non testée par manque de ressources.
- **Même modèle** pour le rédacteur, l'agent de suffisance et le vérificateur : leurs erreurs peuvent être corrélées.
- **Défaut intermittent de ChromaDB, présent dans la version 1.5.9.** Il se produit dans un cas précis, quand un même client lit les docs, puis les anciens tickets, puis de nouveau les docs. Il touche 0,7 % à 2,8 % des essais selon les séries. Aucun échec n'a été observé en 656 requêtes sur l'index réel (`src/agent_support/retrieval/index.py`). L'erreur est journalisée et le ticket est remis à un humain.
- **Corpus figé** : documentation et anciens tickets à une date donnée.
- **Population mesurée** : des issues fermées avec au moins un commentaire (`src/agent_support/ingestion/github.py`). La part de tickets que la documentation peut résoudre peut être différente sur un autre flux de tickets; ce n'est pas mesuré.
- **Annotations** : certaines annotations de type s'appuient sur la résolution du ticket, que l'agent ne voit pas (`eval/triage_iterations.md`). Les notes d'annotation de `eval/` sont des résumés personnels de tickets publics; aucun texte de ticket n'y est reproduit.
- **Déterminisme imparfait** même à température 0 : deux lancements identiques de la v1 ont différé d'un ticket (`eval/triage_iterations.md`).

## Comment lancer

**Prérequis** :
- Python 3.12 
- [Ollama](https://ollama.com) 
- un jeton GitHub en lecture seule pour télécharger les données, à mettre dans `.env` (copier `.env.example`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,demo]"

ollama pull qwen2.5:3b
ollama pull qwen2.5:7b

python scripts/download_data.py   # documentation et anciens tickets dans data/raw/
python scripts/build_chunks.py    # découpage et séparation index / évaluation
python scripts/build_index.py     # index ChromaDB dans data/chroma/

streamlit run app.py --server.address localhost
```

Détails de la démo : `docs/demo.md`.

## Structure du dépôt

```
src/agent_support/
  agents/        triage, recherche, suffisance, rédaction, contrôles en code, vérification,
                 politique d'escalade ; prompts dans agents/prompts/
  llm/           interface LLM unique : client Ollama et faux client pour les tests
  retrieval/     découpage, index ChromaDB, recherche ; variantes BM25 et nomic, non branchées par défaut
  ingestion/     téléchargement depuis l'API GitHub
  pipeline.py    résultat d'un ticket et orchestration séquentielle de référence
  graph.py       orchestration LangGraph (utilisée par la démo et l'évaluation)
  demo.py        logique de la démo, testable sans Streamlit
  *_eval.py      mesures (triage, pipeline), review_replay.py (relecture)
scripts/         téléchargement, indexation, mesures, export du graphe
eval/            annotations du jeu de développement, critères, résultats versionnés sans texte
tests/           tests sans réseau (faux LLM, faux ChromaDB), dont l'interface Streamlit
docs/            démo, schéma du graphe, journal des tests
app.py           démo Streamlit
data/            données téléchargées, index, revues : ignoré par Git
```

## Tests

```powershell
pytest              # sans réseau : faux client LLM et faux ChromaDB
pytest -m ollama    # tests qui appellent un vrai modèle (exclus par défaut)
ruff check .
```

Dernier passage : 512 tests passés le 2026-12-02 (`docs/tests.md`).

Les tests couvrent :
- les agents et la politique d'escalade;
- l'équivalence entre le graphe et l'orchestration séquentielle, branche par branche;
- la logique de la démo et l'interface Streamlit (`streamlit.testing`);
- l'absence de texte de ticket dans les résultats versionnés.
