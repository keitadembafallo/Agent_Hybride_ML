# Limites connues & perspectives — agent PEEM

Document assumé pour la soutenance : ces points sont **identifiés et tracés**, pas
découverts en séance. Aucun n'est bloquant pour le prototype ; chacun a une
perspective de correction.

## 1. W1/W5 — réponses LLM invalides et classification des pannes (corrigés)

**État historique (constat du 2026-11-22, reproduit sur `HEAD` le 2026-11-30).**
Le `try / except Exception` de `enhance` (`planner/planner.py`) n'entourait que
`llm_client.call`. La validation (`validator.validate_llm_suggestions`) était
hors du `try` : une réponse non JSON (prose, markdown) levait
`InvalidLLMResponseException`, qui traversait `enhance` puis était re-levée par
`run_correction_loop` → **crash** du CLI (W1). Par ailleurs, `_is_llm_outage`
classait les exceptions par **sous-chaîne du nom de classe**
(`Connection`/`Timeout`/`Unavailable`/`APIError`) et attrapait tout `OSError` :
un bug interne nommé `ConnectionParsingTimeoutBug` était pris pour une coupure
réseau (W5). Preuve pré-correctif : `pytest tests/campaign -q` sur `HEAD` →
**9 échecs, 3 réussites**, dont les 3 tests W1/W5.

**Correctif appliqué (vérifié le 2026-11-30).**

- **W1.** `planner.enhance` englobe désormais la validation dans un
  `try/except InvalidLLMResponseException`. Une réponse non-chaîne (`None`,
  `bytes`, objet) est convertie en `InvalidLLMResponseException` par le
  validateur, donc traitée par le même chemin. L'appel reste comptabilisé (il a
  eu lieu) et la réponse brute reste tracée par `llm.call_logged` ;
  `planner.llm_enhance_error` (`stage=validate_response`,
  `fallback=deterministic`) est émis ; aucune suggestion n'est appliquée ; la
  boucle s'arrête sans ré-exécuter et conclut par un verdict normal
  (`correction_loop_exhausted` si la CV reste sous le seuil).
- **W5.** `_is_llm_outage` classe par **type** : `isinstance` pour
  `ConnectionError`/`TimeoutError`, puis couple exact `(module, classe)` pour
  `openai`, `anthropic`, `httpx` et `httpcore`, sans importer ces SDK. Une
  exception non réseau est mémorisée dans `_OutageAwareLLM.internal_error` ;
  la boucle émet `llm.internal_error` et s'arrête **sans** émettre
  `llm.unavailable`. Une vraie coupure émet toujours `llm.unavailable` et
  conclut par `llm_unavailable_fallback`.

**Preuve mesurée (2026-11-30, WSL2).** `pytest tests/campaign -q` →
**6 réussites, 6 échecs** (W2/W3/W4/W6) ; les 3 tests W1/W5 passent.
`pytest --ignore=tests/campaign -q` → **586 réussites, 0 échec**. Trois runs
réels à client simulé sont conservés sous `runs/w1_w5_proofs/` (prose non JSON,
coupure réseau, `TypeError` interne).

**Reste ouvert.** W2, W3, W4 et W6 (§7). La distinction panne réseau ↔ bug
interne est désormais observable dans la trace, mais la robustesse concurrente
et la tolérance à la corruption de la Memory ne sont pas traitées ici.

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

## 7. Limites identifiées par la campagne de tests, **restant ouvertes**

Ces points sont documentés dans `docs/RAPPORT_TESTS.md` et **restent ouverts** au
2026-11-30 (statut mesuré par exécution). **W1 et W5 sont corrigés** (voir §1) ;
ils ne figurent donc plus dans ce tableau. Les points ci-dessous ne figuraient
pas dans les sections 1 à 6 ci-dessus.

| # | Limite | Impact | État |
|---|---|---|---|
| **W2** | `StateManager` : read-modify-write non atomique, `_save` en `open("w")` (truncate), aucun verrou | Mises à jour perdues sous concurrence ; **budget LLM non garanti** (plafond d'appels) ; objectif « ~30 pipelines en parallèle » non tenu | Non corrigé |
| **W3** | `EventStore.get_all` : `json.loads` sans garde | Une ligne corrompue rend **toute** la trace illisible ; `main.run_pipeline` lit `get_all()` au démarrage → crash avant planification | Non corrigé |
| **W4** | `StateManager._load` : `json.load` sans garde | Un `state.json` tronqué casse toute lecture d'état, donc le budget LLM | Non corrigé |
| **W6** | `evaluate_result` : aucune garde d'entrée | `ValueError` sklearn brute sur cible mono-classe ou longueurs incohérentes ; méthode publique non défensive | Non corrigé |

**W5** (classification par sous-chaîne du nom de classe) est **corrigé** depuis
le 2026-11-30 : voir §1. **W1** (réponse LLM non JSON) l'est également.

**Incohérence à noter.** `memory/replay.py` (chargement par répertoire) et
`dashboard/app.py` **tolèrent** déjà une ligne illisible (`try/except → continue`),
alors que `EventStore.get_all` ne le fait pas. La robustesse existe donc à la
périphérie mais pas dans l'API Memory cœur.
