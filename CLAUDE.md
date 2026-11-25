# agent-support

## Objectif
Système multi-agents qui traite des tickets GitHub du dépôt ollama/ollama :
1. triage (bug / question / demande de fonctionnalité, priorité)
2. recherche dans la documentation et les anciens tickets (RAG)
3. rédaction d'une réponse sourcée
4. vérification que la réponse est appuyée par les sources, sinon escalade vers un humain

Projet de portfolio : le code doit être lisible, testé et expliqué.

## Stack
Python 3.12, environnement virtuel .venv, LangGraph, ChromaDB, Ollama
(modèle local, par défaut qwen2.5:3b), Streamlit, pytest, ruff.
Windows / PowerShell.

## Structure prévue
- src/agent_support/ : retrieval, agents, graphe d'orchestration
- scripts/ : téléchargement des données (docs et issues via l'API GitHub)
- data/ : données téléchargées, ignorées par Git
- eval/ : jeu de test annoté et script d'évaluation
- tests/ : tests unitaires
- app.py : démo Streamlit

## Commandes
- Activer l'environnement : .\.venv\Scripts\Activate.ps1
- Tests : pytest
- Lint : ruff check .
- Démo : streamlit run app.py

## Règles de travail
- Propose un plan et attends ma validation avant de coder.
- Avance par petites étapes, avec un test pour chaque fonction importante.
- Demande-moi avant d'installer une nouvelle dépendance.
- Le LLM est appelé via une interface unique, pour pouvoir passer d'un modèle local à une API sans toucher aux agents.
- Explique brièvement tes choix : je dois pouvoir les justifier en entretien.
- Ne jamais committer .env, de clé API, ni les données brutes.
- Ne modifie rien en dehors de ce dossier.
- Ne lis jamais le fichier .env et n'affiche jamais le contenu des variables secrètes.
- Les issues du jeu de développement sont dans l'index : à partir de l'étape 6, exclure le ticket traité des résultats de recherche pendant le développement.

## Évaluation
Mesurer : précision du triage, fidélité de la réponse aux sources,
escalade à raison, temps et coût par ticket.