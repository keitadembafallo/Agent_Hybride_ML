# Limites connues & perspectives — agent PEEM

Document assumé pour la soutenance : ces points sont **identifiés et tracés**, pas
découverts en séance. Aucun n'est bloquant pour le prototype ; chacun a une
perspective de correction.

## 1. `planner.enhance` masque toute exception (dégradation gracieuse trop large)

**Constat.** Le chemin d'enrichissement LLM (`planner/planner.py`, `enhance`) entoure
l'appel LLM d'un `try / except Exception: return plan`. Cette dégradation
gracieuse (Phase 2) garantit qu'une défaillance de l'enrichissement ne fait jamais
crasher le pipeline — il retombe sur le plan déterministe courant.

**Limite.** Le `except Exception` est **indifférencié** : il attrape aussi bien une
**coupure réseau/API** (cas visé) qu'un **bug interne** de l'enrichissement
(construction de prompt, parsing, erreur de programmation). Aujourd'hui l'agent ne
**distingue donc pas** une panne d'infrastructure d'un défaut logiciel dans
`enhance` : les deux se traduisent par « le LLM n'a rien proposé de neuf » et un
arrêt silencieux de la boucle.

**Atténuation en place (Phase 4).** `main.run_correction_loop` enveloppe le client
dans `_OutageAwareLLM`, qui **classe** l'exception : si elle est de nature réseau
(`ConnectionError`/`TimeoutError`/`OSError` ou nom de classe SDK type
`APIConnectionError`), la boucle émet `llm.unavailable` et conclut proprement
(`pipeline.concluded`, `reason=llm_unavailable_fallback`). Mais cette classification
n'a lieu **qu'à la frontière de la boucle** : un bug interne d'`enhance` qui ne
remonte jamais (puisque `enhance` l'avale) reste **invisible** dans la trace.

**Perspective (non faite, à assumer).** Resserrer le `except` d'`enhance` côté cœur
pour **re-lever** les exceptions non réseau (laissant le garde-fou de la boucle les
voir), ou émettre un événement distinct `llm.enhance_error` portant le type
d'exception. Cela rendrait observable la différence panne réseau ↔ bug interne.
*Non corrigé dans cette phase pour ne pas modifier le module cœur `planner`.*

## 2. Coût LLM = estimation (mock), jamais mesuré en conditions réelles

Aucune clé API n'est disponible : toute la validation tourne sur un mock. Le coût
rapporté (`estimated_cost_usd`) est calculé à partir de comptes de tokens **simulés**
et étiqueté sans ambiguïté « coût indicatif (mock), non mesuré en conditions
réelles » dans `results.json` (`type:"estimation"`, `cost_basis:"mock"`). Le champ
`real_cost_usd: null` est le **point d'extension** prévu pour un coût réel quand une
clé sera fournie. Le coût n'est **pas** comptabilisé comme une métrique mesurée.

## 3. Détection de dérive : PSI seulement, KS non implémenté

`compute_psi` / `detect_drift` couvrent le Population Stability Index. Le test de
Kolmogorov–Smirnov mentionné dans le dossier est laissé comme **point d'extension
commenté**, volontairement non mélangé au PSI. Aucune fabrication de KS.

## 4. Dérive démontrée par injection, pas câblée dans le flux nominal

`detect_drift` est exercé via `scripts/inject_drift.py` et la catégorie C du banc
(référence persistée + données décalées). Il n'est pas encore branché
automatiquement dans `main.run_pipeline` (création de référence sur un run nominal,
contrôle au run suivant). Extension directe possible sans changement d'architecture.

## 5. Périmètre : un seul template, défaut-deny par conception

Le Planner matche un unique template (`tabular_classification_v1`). Tout objectif
hors périmètre est **rejeté proprement** (`PlannerException`, aucune exécution) — ce
n'est pas une faiblesse mais la posture de sécurité voulue (cf. tests adversariaux).
Étendre le périmètre = ajouter des templates, sans toucher au moteur.

## 6. Modèles « boostés » mappés sur HistGradientBoosting

Pour éviter une dépendance externe (`xgboost`/`lightgbm`), les suggestions
`xgboost_model` / `lightgbm_model` du catalogue sont réalisées via
`HistGradientBoostingClassifier`. `lightgbm_model` peut apparaître comme « non
applicable sur ce stack » selon l'environnement — c'est attendu, pas une panne.
