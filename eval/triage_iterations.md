# Triage : itérations sur le jeu de développement

Jeu de développement : 24 tickets indexés, annotés à la main (11 bug, 10 question,
3 feature ; priorités : 1 P0, 0 P1, 7 P2, 16 P3). 3 passages par ticket,
température 0, graine fixe, `num_ctx` = 8192. Le triage ne reçoit que le titre et le corps.

Références triviales : type « toujours bug » = 11/24 (46 %), priorité « toujours P3 » = 16/24 (67 %),
exactitude équilibrée = 33 %.

## Résultats

| Version | Modèle | Hash du prompt | Changement | Type | Type équilibré | Rappel « question » | Priorité exacte | Priorité équilibrée | Stabilité (type + priorité) | Tokens en entrée | Latence médiane |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 | qwen2.5:3b | d917b146 | définitions seules | 13/24 | 56 % | 0/10 | 6/24 | 52 % | 19/24 | 928 | 0,50 s |
| v2 | qwen2.5:3b | 0d154990 | + règles observables dans le titre et le corps | 16/24 | 74 % | 3/10 | 12/24 | 70 % | 19/24 | 1164 | 0,67 s |
| v3 | qwen2.5:3b | e1e2d724 | + règle P3, 3 exemples inventés, règle resserrée | 13/24 | 56 % | 1/10 | 8/24 | 59 % | 21/24 | 1470 | n/d |
| v2 | qwen2.5:7b | 0d154990 | même prompt, modèle plus gros | 16/24 | 66 % | 4/10 | 15/24 | 79 % | 23/24 | 1164 | 0,80 s |

Version retenue : prompt v2. Modèle : à confirmer à l'étape 9 (3b contre 7b sur le jeu d'évaluation).

## Ce que j'en retiens

- v1 -> v2 : les règles observables corrigent surtout le biais « tout est un bug » (rappel de « question » de 0/10 à 3/10).
- v3 : dégradation (5 tickets dégradés, 1 amélioré). Trois changements à la fois, donc l'effet de chacun
  n'est pas isolable. Hypothèses non vérifiées : les exemples attirent les prédictions, ou 300 tokens
  de plus diluent les règles pour un modèle de 3 milliards de paramètres.
- 3b -> 7b : même exactitude sur le type (4 tickets corrigés, 4 dégradés), meilleure stabilité.
  Les tickets encore faux sont ceux dont l'annotation dépend de la résolution (commentaires),
  que le triage ne voit pas.
- Sur la priorité, le modèle ne bat pas « toujours P3 » en exactitude simple ; il le bat en exactitude équilibrée.

## Limites

- 24 tickets : les intervalles de confiance se recouvrent presque tous. Un écart de 2 ou 3 tickets n'est pas significatif.
- Les règles du prompt v2 viennent de mes critères d'annotation, écrits en partie à partir de ces mêmes tickets :
  les gains sur ce jeu sont optimistes. Seul le jeu d'évaluation (100 tickets mis de côté,
  jamais utilisé pour régler le prompt) mesurera la généralisation.
- Plusieurs annotations de type utilisent la résolution du ticket (commentaires, raison de clôture),
  que l'agent ne voit pas : l'exactitude mesurée sous-estime ce que le triage peut faire avec le seul
  titre et corps. Ces cas relèvent de la recherche dans la documentation.
- P1 n'a aucun ticket annoté et P0 un seul : aucune conclusion possible sur ces classes.
- Le déterminisme n'est pas parfait, même à température 0 : deux lancements identiques de la v1 ont
  différé d'un ticket.
- Cas de règle ambiguë : une demande promotionnelle auto-fermée est annotée « feature » par convention.