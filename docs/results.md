# Résultats détaillés

Résumé dans le [README](../README.md#résultats). Les chemins sont relatifs à la racine du dépôt.

**À lire avant les chiffres.**
- **L'évaluation finale n'a pas été mesurée.** Les 100 tickets d'évaluation (`eval/triage_iterations.md`) n'ont pas servi au réglage. Quelques-uns ont été lus et annotés à la main pendant la prise en main de l'outil d'annotation, sans qu'aucun résultat du système soit mesuré dessus. Une règle du prompt de triage sur les modèles non supportés a pu être influencée par l'un d'eux.
- **Les prompts ont été réglés sur un petit jeu de développement** : 24 tickets (`eval/triage_iterations.md`), dont 20 ont été relus à la main, soit 23 brouillons (`eval/pipeline_review_dev_v1.csv`). Les résultats y sont donc optimistes.
- **Les intervalles de confiance sont larges** avec ces effectifs.

## Relecture manuelle des brouillons

- **Sur les 20 premiers brouillons** (un par ticket relu), 6 étaient fidèles aux sources et utiles, et 5 n'étaient pas fidèles aux sources (`eval/pipeline_review_dev_v1.csv`).
- **Ce que cela signifie** : un humain doit relire chaque brouillon. Dans une partie des cas, le brouillon lui fait gagner du temps.

## Triage : itérations v1 à v3

Source : `eval/triage_iterations.md` (3 passages par ticket, température 0). Fichiers détaillés : `eval/results/triage_dev_20261125-*.json`.

| Version | Modèle | Changement | Type exact | Rappel « question » | Priorité exacte | Priorité, exactitude équilibrée |
|---|---|---|---|---|---|---|
| v1 | qwen2.5:3b | définitions seules | 13/24 | 0/10 | 6/24 | 52 % |
| v2 | qwen2.5:3b | + règles observables | 16/24 | 3/10 | 12/24 | 70 % |
| v3 | qwen2.5:3b | + règle P3, 3 exemples, règle resserrée | 13/24 | 1/10 | 8/24 | 59 % |
| v2 | qwen2.5:7b | même prompt | 16/24 | 4/10 | 15/24 | 79 % |

Références triviales : « toujours bug » 11/24, « toujours P3 » 16/24 (`eval/triage_iterations.md`).

- **v2 (16/24 contre 11/24 pour la règle triviale)** : l'écart reste dans la marge d'incertitude. Par rapport à v1 (13/24), les règles fondées sur ce que dit le ticket corrigent surtout la tendance à tout classer en bug. Le rappel « question » passe de 0/10 à 3/10, ce qui reste faible.
- **v3 (13/24)** : elle est moins bonne que v2. Trois changements ont été faits à la fois, donc on ne sait pas lequel a dégradé le résultat. Le prompt retenu est v2.
- **Priorité** : en exactitude simple, le modèle ne fait pas mieux que « toujours P3 » (12/24 contre 16/24 en v2, qwen2.5:3b). Il fait mieux en exactitude équilibrée, qui compte autant chaque niveau de priorité.
- **7b contre 3b** : même nombre de types justes, avec une meilleure stabilité d'un passage à l'autre (23/24 contre 19/24, `eval/triage_iterations.md`). Le modèle de 7 milliards n'a pas amélioré le type sur ce jeu.

## Recherche

### Plafond de la documentation

Jeu séparé : 40 tickets tirés au hasard parmi les issues indexées, hors jeu de développement. Pour chacun, j'ai annoté les pages de documentation qui contiennent toute la réponse (« complète ») ou une partie (`eval/retrieval_annotations.jsonl`). Résultats : `eval/results/retrieval_set_minilm_20261202-1605.json`.

| | Tickets | IC95 (Wilson) |
|---|---|---|
| Aucune page de la doc | 28/40 (environ 7 sur 10) | 55 % à 82 % |
| Au moins une page | 12/40 | 18 % à 45 % |
| Au moins une page complète | 5/40 (de l'ordre d'un sur huit) | 5 % à 26 % |

« Aucune page » ne veut pas dire « aucune réponse » : la réponse peut se trouver dans une ancienne issue ou une note de version, qui ne sont pas mesurées ici.

### Recherche dans la documentation

- **MiniLM (défaut)**, sans réécriture : une page attendue est dans le top 5 pour 7 des 12 tickets avec page, au top 1 pour 1 ; pour les 5 tickets avec une page complète, 2/5 au top 5 (`eval/results/retrieval_set_minilm_20261202-1605.json`).
- **Unité et cible** : hit@k compte les k premiers chunks (pas les pages distinctes), comme `scripts/check_retrieval.py`. La cible est une page entière : un chunk de la bonne page compte même s'il ne contient pas la réponse, donc les hit@k sont optimistes. La requête est le titre seul.

### Deux essais, une règle fixée avant les résultats

Règle : un changement est gardé si le hit@5 regroupé (12 tickets avec page + 12 questions de `eval/retrieval_questions.jsonl`, soit 24 éléments, sans réécriture) gagne au moins 3 éléments, et si aucun des deux ensembles ne perd plus d'un élément. C'est un filtre de bon sens, pas une preuve : l'effectif est petit. MiniLM trouvait déjà les 12 questions au top 5 : elles ne pouvaient que perdre.

| Configuration | Tickets hit@1 / @3 / @5 (sur 12) | Questions hit@1 / @3 / @5 (sur 12) | Regroupé hit@5 (sur 24) | Règle |
|---|---|---|---|---|
| MiniLM (référence) | 1 / 5 / 7 | 10 / 10 / 12 | 19 | — |
| nomic-embed-text (index séparé, préfixes de tâche) | 1 / 4 / 6 | 9 / 11 / 12 | 18 | non satisfaite (`eval/results/retrieval_rule_nomic_20261202-1606.json`) |
| Hybride BM25 + MiniLM (fusion des rangs) | 4 / 8 / 8 | 8 / 11 / 11 | 19 | non satisfaite (`eval/results/retrieval_rule_hybrid_20261202-1607.json`) |

Chaque essai a été lancé une fois. **MiniLM reste le défaut.** Observation hors règle, à vérifier sur un échantillon plus grand : l'hybride place la page attendue plus haut pour les tickets (hit@1 de 1 à 4 sur 12), mais perd une question au top 5. Ce n'est pas une preuve, l'effectif est petit.

### Relecture des brouillons : une autre mesure

- **L'index** contient 816 chunks de documentation et 1 814 chunks d'anciens tickets (`src/agent_support/retrieval/index.py`).
- **Les sources remontées ne contenaient la réponse complète que dans une minorité de cas.** Sur les 20 tickets relus (jeu de réglage), j'ai jugé qu'elles contenaient la réponse pour 3 tickets, partiellement pour 9, pas du tout pour 8 (`eval/pipeline_review_dev_v1.csv`). Même un rédacteur parfait n'aurait eu de quoi répondre entièrement que pour 3 tickets sur 20. Cette mesure (sources remontées, jeu de réglage) n'est pas comparable au plafond ci-dessus (pages de la documentation, autre tirage de 40 tickets).
- **Les quatre exemples inventés de la démo**, vérifiés sur le vrai index : la réponse attendue est dans les sources pour 4/4 avec réécriture des requêtes, et 2/4 sans (`docs/demo.md`). Le critère est la présence d'un mot-clé, ce qui ne prouve pas que la source réponde à la question.

### Détecter l'absence de réponse : trois signaux

| Signal | Jeu | Mesure |
|---|---|---|
| Avis de suffisance du LLM | jeu de réglage (20 tickets relus) | 0 jugé suffisant sur les 3 cas clairs où les sources contenaient la réponse (`eval/results/replay_dev_20261128-1546_fa647ccc.json`) |
| Alertes en code | jeu de réglage (20 premiers brouillons) | 5 bons sur 6 et 3 dangereux sur 5 ont au moins une alerte (`eval/results/alerts_dev_20261128-1646.json`) |
| Score du premier résultat (MiniLM, sans réécriture) | 40 tickets du plafond | médiane 0,508 pour les 12 tickets avec page, 0,456 pour les 28 sans page (`eval/results/retrieval_set_minilm_20261202-1605.json`) |

Aucun de ces signaux ne sépare les deux groupes à cet effectif. C'est cohérent avec une limite de capacité, mais non testé avec un modèle plus grand.

## Filtres LLM : résultat négatif (mode `filter`)

- **Décisions** : le pipeline a escaladé les 24 tickets. Il obtient 10 décisions justes sur 24, exactement comme la règle « toujours escalader » (10/24), et a donné 0 réponse sur les 14 tickets où une réponse était attendue (`eval/results/pipeline_dev_20261126-1231_943deae3.json`). Avec ces filtres, le système n'apporte rien par rapport à « tout transmettre à un humain ».
- **Agent de suffisance contre ma relecture** : 0 ticket jugé suffisant sur 20, dont 0/3 pour les cas où les sources contenaient la réponse (`eval/results/replay_dev_20261128-1546_fa647ccc.json`). Il dit toujours non, ce qui ne permet pas de trier.
- **Vérificateur d'affirmations contre ma relecture** : 16 fausses alarmes sur 17 brouillons fidèles aux sources, 0 oubli sur 6 brouillons non fidèles (même fichier). Il ne laisse passer aucun brouillon dangereux, mais bloque presque tous les bons.
- **Règle fixée avant les résultats** : la réponse automatique était jugée acceptable si 0 brouillon dangereux sur 6 passait et au moins 3 bons sur 7 passaient. Résultat : 0 bon sur 7 passe, la règle n'est pas satisfaite (même fichier).

## Alertes en code : résultat négatif

- **Résultat** : sur les 20 premiers brouillons relus, ont au moins une alerte 5 bons sur 6, 3 dangereux sur 5, 3 inutiles sur 5 et 2 mitigés sur 4 (`eval/results/alerts_dev_20261128-1646.json`).
- **Critère fixé avant les résultats** : plus de la moitié des dangereux devaient déclencher une alerte, et plus de la moitié des bons ne pas en déclencher. Il n'est pas atteint (même fichier). Une alerte ne signale donc pas, à elle seule, un mauvais brouillon.
- **Alerte jamais observée** : « variable d'environnement absente des sources » ne s'est déclenchée sur aucun de ces brouillons (même fichier, `docs/demo.md`).

## Mode assistant

Les résultats négatifs ont conduit au mode assistant : aucun filtre LLM ne bloque le brouillon, tout passe par un humain, et les avis du LLM restent affichés à titre indicatif.

- **Pas de mesure de bout en bout** de ce mode avec les modèles.
- **Temps par ticket** : la médiane mesurée avec rédaction et vérification est de 23 s (`eval/results/pipeline_dev_20261126-1231_943deae3.json`, mode `filter`). `docs/demo.md` annonce 20 à 30 s en mode assistant. Il faut donc s'attendre à attendre une demi-minute par ticket sur une machine personnelle.
