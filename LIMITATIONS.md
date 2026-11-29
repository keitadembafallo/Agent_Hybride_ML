# Limites connues & perspectives — agent PEEM

Document assumé pour la soutenance : ces points sont **identifiés et tracés**, pas
découverts en séance. Aucun n'est bloquant pour le prototype ; chacun a une
perspective de correction.

## 1. `planner.enhance` : `except` étroit d'un côté, validation hors `try` de l'autre

**Constat exact (relu dans le code le 2026-11-22).** Le `try / except Exception`
de `enhance` (`planner/planner.py`) n'entoure **que** `llm_client.call`
(lignes 141-145). La **validation** de la réponse
(`validator.validate_llm_suggestions`, ligne 148) est **hors** du `try`.

**Deux limites distinctes en découlent.**

- **(a) `except` indifférencié autour de l'appel.** Il attrape aussi bien une
  **coupure réseau/API** (cas visé) qu'un **bug interne** survenant pendant
  l'appel. L'agent ne distingue donc pas une panne d'infrastructure d'un défaut
  logiciel à cet endroit : les deux se traduisent par « le LLM n'a rien proposé de
  neuf » et un arrêt silencieux de la boucle.
- **(b) Validation hors `try` — non documentée auparavant.** Une réponse LLM non
  JSON (prose, markdown) lève `InvalidLLMResponseException` **hors** de `enhance`.
  Dans `run_correction_loop`, le `except` ne rattrape que les coupures réseau et
  **re-lève** le reste → **le CLI crashe**. C'est le point **W1** de la campagne
  (voir `docs/RAPPORT_TESTS.md`, section 8). La formulation « le pipeline ne
  crashe jamais » décrit donc un **objectif**, pas une propriété vérifiée.

**Atténuation en place (Phase 4).** `main.run_correction_loop` enveloppe le client
dans `_OutageAwareLLM`, qui **classe** l'exception : si elle est de nature réseau
(`ConnectionError`/`TimeoutError`/`OSError` ou nom de classe SDK type
`APIConnectionError`), la boucle émet `llm.unavailable` et conclut proprement
(`pipeline.concluded`, `reason=llm_unavailable_fallback`). Deux réserves :
cette classification n'a lieu **qu'à la frontière de la boucle** — un bug interne
d'`enhance` qui ne remonte jamais (puisque `enhance` l'avale) reste **invisible** ;
et une exception qui **s'échappe** (cas (b), validation) n'est pas couverte non
plus, puisque la boucle re-lève tout ce qu'elle ne classe pas comme réseau. La
classification elle-même se fait par **sous-chaîne du nom de classe** (point
**W5**), ce qui peut masquer un vrai bug en fausse coupure réseau.

**Perspective (non faite, à assumer).** Resserrer le `except` d'`enhance` côté cœur
pour **re-lever** les exceptions non réseau (laissant le garde-fou de la boucle les
voir), ou émettre un événement distinct `llm.enhance_error` portant le type
d'exception. En complément, traiter **W1** : englober la validation dans le `try`,
ou attraper `InvalidLLMResponseException` dans `run_correction_loop` et la traiter
comme « rien de neuf » (arrêt propre, appel consommé). Cela rendrait observable la
différence panne réseau ↔ bug interne **et** supprimerait le crash sur une réponse
en prose. *Non corrigé dans cette phase pour ne pas modifier le module cœur
`planner`.*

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

**Précision vérifiée (2026-11-22).** Le CLI ne persiste même pas les événements de
dérive : `_build_components` (`main.py`) abonne `EventStore.append` à une liste
explicite de 16 types qui **n'inclut ni** `evaluator.drift_detected` **ni**
`evaluator.drift_halt`. Une dérive calculée dans le flux nominal serait donc
**calculée mais non tracée** tant que cet abonnement n'est pas complété.

## 5. Périmètre : un seul template, défaut-deny par conception

Le Planner matche un unique template (`tabular_classification_v1`). Tout objectif
hors périmètre est **rejeté proprement** (`PlannerException`, aucune exécution) — ce
n'est pas une faiblesse mais la posture de sécurité voulue (cf. tests adversariaux).
Étendre le périmètre = ajouter des templates, sans toucher au moteur.

## 6. Modèles « boostés » : vrais boosters, repli HistGradientBoosting

**Résolu (recommandation n°1 du rapport comparatif).** Les suggestions
`xgboost_model` / `lightgbm_model` du catalogue entraînent désormais les **vrais
boosters** (`xgboost.XGBClassifier` / `lightgbm.LGBMClassifier`) **quand ils sont
installés**. L'adaptateur applique le même garde de disponibilité que pour
`TargetEncoder` : si `xgboost`/`lightgbm` sont absents, la suggestion retombe
**gracieusement** sur `HistGradientBoostingClassifier` (la suggestion reste
supportée, aucun crash, les tests passent sur un stack sans boosters).

Les boosters sont configurés **mono-thread et déterministes** (`n_jobs=1`,
`random_state=42`, `deterministic=True`/`force_row_wise=True` côté LightGBM,
`tree_method="hist"` côté XGBoost) — cohérent avec la thèse de reproductibilité
d'IGNIS : on échange la vitesse parallèle contre un résultat stable au rejeu.

**Chiffre public associé.** `scripts/run_openml_benchmark.py` mesure l'AUC
(5-fold CV, seeds figés) sur un sous-ensemble binaire de l'AutoML Benchmark
d'OpenML / OpenML-CC18. Dernière mesure (mode `boosted`, 10 datasets) :
**AUC moyenne ≈ 0,894, médiane ≈ 0,934, 10/10 PASS au seuil 0,75** ; les vrais
boosters remportent le meilleur modèle sur 3 datasets. Résultats détaillés :
`runs/benchmark/openml_results_boosted.json`. Cela répond à la faiblesse
« aucune validation publique » du rapport comparatif.

## 7. Limites identifiées par la campagne de tests, **non corrigées**

Ces points sont documentés dans `docs/RAPPORT_TESTS.md` et **restent ouverts** au
2026-11-22 (constat par lecture statique, aucun test exécuté pour l'établir).
Ils ne figuraient pas dans les sections 1 à 6 ci-dessus.

| # | Limite | Impact | État |
|---|---|---|---|
| **W2** | `StateManager` : read-modify-write non atomique, `_save` en `open("w")` (truncate), aucun verrou | Mises à jour perdues sous concurrence ; **budget LLM non garanti** (plafond d'appels) ; objectif « ~30 pipelines en parallèle » non tenu | Non corrigé |
| **W3** | `EventStore.get_all` : `json.loads` sans garde | Une ligne corrompue rend **toute** la trace illisible ; `main.run_pipeline` lit `get_all()` au démarrage → crash avant planification | Non corrigé |
| **W4** | `StateManager._load` : `json.load` sans garde | Un `state.json` tronqué casse toute lecture d'état, donc le budget LLM | Non corrigé |
| **W5** | `_is_llm_outage` : classification par sous-chaîne du nom de classe | Un vrai bug logique peut être **masqué** en fausse coupure réseau | Non corrigé |
| **W6** | `evaluate_result` : aucune garde d'entrée | `ValueError` sklearn brute sur cible mono-classe ou longueurs incohérentes ; méthode publique non défensive | Non corrigé |

**Incohérence à noter.** `memory/replay.py` (chargement par répertoire) et
`dashboard/app.py` **tolèrent** déjà une ligne illisible (`try/except → continue`),
alors que `EventStore.get_all` ne le fait pas. La robustesse existe donc à la
périphérie mais pas dans l'API Memory cœur.
