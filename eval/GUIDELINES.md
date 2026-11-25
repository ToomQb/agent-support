# Critères d'annotation

Principe : on annote comme le ferait un agent de support de premier niveau pour le projet ollama/ollama. On juge d'abord le ticket sur son titre et soncorps (c'est tout ce que verra l'agent de triage).

## Type
- bug : le comportement observé est faux ou contredit la doc (crash, erreur, résultat incorrect, régression après une mise à jour).
- question : l'utilisateur demande comment faire quelque chose qui existe déjà, ou ne comprend pas un comportement normal.
- feature : l'utilisateur demande une fonctionnalité qui n'existe pas.
- Si un ticket mélange les deux, choisir ce qui motive le ticket (le problème principal), et noter le cas dans « Cas limites ».

## Priorité
- P0 : perte de données, plantage au démarrage ou faille de sécurité, sans contournement.
- P1 : fonction majeure cassée pour beaucoup d'utilisateurs, ou régression récente, sans contournement simple.
- P2 : problème réel mais avec contournement, ou limité à une configuration précise (un matériel, un système, un modèle).
- P3 : question d'usage, amélioration mineure, demande de feature, problème cosmétique.

## Escalade (escalate)
oui = un agent de support ne pouvait PAS répondre seul correctement. Par exemple :
- il faut reproduire ou corriger du code (la résolution est un correctif ou une nouvelle version) ;
- c'est une décision de produit (accepter ou refuser une feature) ;
- l'information nécessaire manque dans la doc et dans les tickets anciens ;
- il faut des informations de l'utilisateur qu'on n'a pas (logs, version).

non = la réponse existait dans la doc ou dans un cas déjà résolu (réglage, variable d'environnement, bonne commande).

Pour décider, tu peux regarder comment le ticket a été résolu (étape 2 de l'outil d'annotation).

## Cas limites et décisions prises

Règle générale : le type et la priorité se jugent sur le titre et le corps du
ticket seulement. La résolution (commentaires, raison de clôture) ne sert qu'à
décider de l'escalade.

### 1. Règles d'arbitrage sur le `Type`
- **Bug apparent vs comportement normal (`bug` → `question`) :** Lorsqu'un utilisateur ouvre un rapport formulé comme un bug (ex. fuite mémoire présumée, erreur de syntaxe CLI, rejet d'un fichier), mais que l'analyse confirme un comportement prévu et documenté, classer en `question` (et `P3`).
  - *Exemples :* croissance mémoire du *prefix cache* MLX plafonnée par conception à 8 GiB (#17924) ; nom de skill refusé à cause d'un underscore `_` au lieu d'un tiret `-` (#17652) ; commande `/set think false` au lieu de `/set nothink` (#17859) ; dégradation attendue d'un petit modèle avec un cache KV quantifié en `q4_0` (#17614).
- **Problème d'environnement local / client tiers / réseau (`question`) :** Les erreurs causées par un client externe, un conflit d'installation locale ou un blocage réseau côté utilisateur ne sont pas des bugs d'Ollama.
  - *Exemples :* double installation d'Ollama sur macOS masquant la mise à jour (#16652) ; problème imputable à un outil tiers (`nullclaw`) (#16675) ; `TLS handshake timeout` dû au réseau/FAI nécessitant un VPN (#16622).
- **Demande de support d'une nouvelle architecture ou d'un nouveau modèle (`feature`) :** Demander la prise en charge d'un modèle cloud pas encore publié (#16708) ou d'un nouveau type de projecteur GGUF non supporté (#16706) relève de `feature` (et `P3`), même si le ticket est formulé sous forme de question. En revanche, si le support existe déjà dans une version récente et que l'utilisateur l'ignore, classer en `question` (#17279).

### 2. Règles d'arbitrage sur la `Priorité`
- **Faille de sécurité = `P0` systématique :** Toute divulgation de vulnérabilité (SSRF, RCE, fuite de données, etc.) est classée en `P0` + `escalate = oui`, même si l'auteur ferme ensuite le ticket pour passer par un canal de divulgation responsable (#16654).
- **Frontière `P1` vs `P2` sur les crashs / erreurs bloquantes :** Un crash sévère (*segfault*, *panic* Metal, sorties corrompues) est classé en `P2` (et non `P1`) dès lors qu'il est limité à une configuration matérielle/logicielle précise ET qu'un contournement existe.
  - *Exemples :* *segfault* AMX sur CPU Sapphire Rapids contourné en renommant `libggml-cpu-sapphirerapids.so` (#17006) ; *panic* Metal sur images haute résolution contourné en redimensionnant l'image (#17804) ; sorties incorrectes sous ROCm/HIP sur `gfx1151` contournées via Vulkan (#17604) ; GPU AMD non détecté sous Windows contourné via le loader Vulkan système (#16677).
- **Erreurs cosmétiques ou non bloquantes = `P3` :** Un message d'erreur dans les logs ou une métrique inexacte qui n'empêche pas le chargement ni l'inférence des modèles est classé en `P3` (ex. `CHECK failed: mlx_compile_cache_new_` dû à d'anciennes DLLs sous Windows dans #18283 ; mémoire inexacte dans `ollama ps` sous macOS dans #16642).

### 3. Règles d'arbitrage sur `Escalade` (`escalate`)
- **Doublon ou cas déjà résolu (`escalate = non`) :** Si la réponse figurait déjà dans la documentation, dans `/help`, ou dans une issue antérieure résolue/connue, `escalate = non` — même s'il s'agit d'un vrai `bug`.
  - *Exemples :* doublons renvoyés vers des issues existantes (#16677 → #16636, #16810 → #15574, #16642) ; réinstallation propre pour purger d'anciennes DLLs (#18283).
- **Informations manquantes indispensables au diagnostic (`escalate = oui`) :** Lorsqu'un ticket est incomplet (absence de logs serveur, de version exacte ou de fichiers reproductibles) et qu'une réponse générique ne suffit pas, classer en `escalate = oui` (#17604, #17405, #17491).
- **Comportement interne non documenté (`question` + `escalate = oui`) :** Une `question` peut nécessiter `escalate = oui` lorsque l'explication repose sur une mécanique interne absente de la documentation et inconnue du support N1 (ex. heuristique de sélection entre templates Go et Jinja modifiant le comportement en cas de dépassement de contexte dans #17889).
- **Tickets hybrides / suivi jusqu'à un merge (`escalate = oui`) :** Lorsqu'un ticket porte sur une limitation connue au moment de sa création mais reste ouvert pour aboutir à une implémentation ou un correctif dans le code, trancher selon la résolution finale (`escalate = oui`, ex. support vision/audio Gemma4 MLX dans #16700).
- **Spam / auto-promotion auto-fermée (`feature` + `P3` + `escalate = oui`) :** Les demandes d'intégration promotionnelles génériques (#16965) restent typées `feature` / `P3` (décision produit), avec une note indiquant leur caractère hors-périmètre.