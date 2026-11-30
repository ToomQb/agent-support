# Démo de l'assistant de support

La démo Streamlit (`app.py`) montre l'assistant en **mode assistant** : pour chaque ticket, elle produit un brouillon de réponse sourcé **à relire par un humain**. Aucun filtre LLM ne bloque le brouillon. Les avis du modèle sont affichés à titre indicatif.

L'interface n'appelle qu'une fonction, `agent_support.demo.run_assistant`. Elle exécute le graphe LangGraph (`src/agent_support/graph.py`, schéma dans [graph.md](graph.md)) en mode assistant. L'indicateur d'étape suit les nœuds du graphe.

## Prérequis

1. L'environnement Python du projet, avec Streamlit : `pip install -e ".[demo]"`.
2. Ollama lancé, avec les deux modèles :
   ```powershell
   ollama serve
   ollama pull qwen2.5:3b   # triage (figé)
   ollama pull qwen2.5:7b   # recherche, rédaction, avis
   ```
   Le modèle du pipeline peut être changé avec la variable `LLM_MODEL`.
3. L'index de recherche construit (`data/chroma`) : `python scripts/build_index.py`.

Si Ollama ne répond pas ou si un modèle manque, la démo affiche la commande à lancer.

## Lancement

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

La page s'ouvre sur http://localhost:8501.

**Durée attendue : 20 à 30 secondes par ticket avec deux modèles.** Elle est plus longue pour le premier ticket, le temps de charger les modèles en mémoire. Un indicateur affiche l'étape en cours : triage, recherche, avis de suffisance, rédaction, avis du vérificateur.

## Ce que montre la page

**Barre latérale**
- Les modèles utilisés : triage, et pipeline (recherche, rédaction et avis).
- L'interrupteur de réécriture des requêtes.
- Trois lignes de limites.

**Entrée** : trois façons de choisir un ticket.
- **Un exemple inventé.** L'exemple vedette, « Déplacer le dossier des modèles », a une réponse qui figure clairement dans la documentation d'Ollama (`OLLAMA_MODELS`).
- **Un ticket du jeu de développement**, par numéro. Ce ticket est exclu de la recherche dans les anciens tickets. Les tickets du jeu d'évaluation sont refusés.
- **Une saisie libre.**

**Sortie**, dans cet ordre :
1. Le bandeau « Brouillon à relire par un humain », toujours visible.
2. Le triage : type, priorité et justification.
3. Les sources numérotées : type, titre, score de similarité et lien.
4. Le brouillon, avec ses citations `[S1]`.
5. Les alertes des contrôles en code : la raison et l'élément fautif.
   - **En rouge** : `ungrounded_code` (du code absent des sources et du ticket) et `ungrounded_env_var` (une variable d'environnement absente des sources et du ticket).
   - **En note grise** : les autres raisons (affirmation technique sans citation, citation inexistante…).
6. Une section repliable « Avis du LLM (peu fiables avec un modèle de 7 milliards de paramètres) », qui contient l'avis de suffisance des sources et l'avis du vérificateur d'affirmations.
7. Le temps et les tokens par étape.

**Pas de brouillon**
- **P0 et demandes de fonctionnalité** : la page affiche « Pas de brouillon : à traiter par un humain », avec la raison.
- **Erreur technique** : la page affiche un message clair, sans trace. Pour une erreur ChromaDB (le défaut intermittent connu de la base de recherche), il suffit de relancer. L'avertissement reste journalisé dans la console.

## À savoir avant de présenter

- **Alerte rouge `ungrounded_env_var`** : elle n'a **jamais été observée sur de vrais brouillons**. Sur les 23 brouillons relus du jeu de développement, aucun ne l'a déclenchée. Elle n'est testée que sur des cas construits à la main.
- **Valeur des alertes en code** : sur les 20 premiers brouillons relus, elles n'ont pas séparé les bons brouillons des dangereux. 5 bons sur 6 ont au moins une alerte, et 3 dangereux sur 5 en ont une (`eval/results/alerts_dev_20261128-1646.json`). Ce sont des tickets de réglage.
- **Avis du LLM** : ils sont peu fiables avec un modèle de 7 milliards de paramètres. Sur les tickets relus, l'avis de suffisance a jugé toutes les sources insuffisantes, et le vérificateur a signalé 16 brouillons fidèles sur 17.

## Vérification des exemples sur le vrai index (30/11)

Commande : `python scripts/check_examples.py`.
- La recherche utilise le vrai index. Les tickets du jeu de développement en sont exclus.
- Le critère a été fixé avant de lancer : une source « contient la réponse » si son texte contient les marqueurs attendus.
- Aucun exemple n'a été modifié après coup.

| Exemple | Sans réécriture | Avec réécriture |
|---|---|---|
| Déplacer le dossier des modèles (vedette) — `OLLAMA_MODELS` | oui (1 doc) | oui (2 docs, 1 ticket) |
| Accès à l'API depuis une autre machine — `OLLAMA_HOST` et `0.0.0.0` | non | oui (1 ancien ticket seulement) |
| Début des longs prompts ignoré — `OLLAMA_CONTEXT_LENGTH` ou `num_ctx` | non | oui (2 docs, 3 tickets) |
| GPU non utilisé après une mise à jour — `journalctl` ou `nvidia-smi` | oui (1 doc, 1 ticket) | oui (1 doc, 1 ticket) |

Un marqueur présent dans une source ne prouve pas qu'elle réponde à la question. Il faut relire les sources affichées. Pour une capture, garder la réécriture activée.

## Capturer des écrans

- **Contenu** : utiliser les **exemples inventés**, de préférence l'exemple vedette. Ne pas mettre dans un fichier versionné le texte d'un ticket du jeu de développement.
- **Affichage** : thème clair (menu ⋮ > Settings > Light) et fenêtre d'au moins 1 400 px de large. Le mode « wide » est déjà activé.
- **Captures conseillées** :
  1. La page d'accueil, avec la barre latérale (modèles et limites).
  2. Le résultat complet de l'exemple vedette : bandeau, triage, sources et brouillon.
  3. Les alertes en code et la section « Avis du LLM » dépliée.
  4. Le tableau des temps et tokens par étape.
  5. Un cas « pas de brouillon » : saisie libre d'une demande de fonctionnalité.
- **Outil** : celui du système. Sous Windows, `Win + Maj + S` ; sinon l'extension de capture de page entière du navigateur.
- **Emplacement** : par exemple `docs/images/`. Aucune capture n'est fournie pour l'instant.
