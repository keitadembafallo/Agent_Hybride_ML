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

**Preuve mesurée (2026-11-30, WSL2).** Après les correctifs W3/W4/W6 (voir §7),
`pytest tests/campaign -q` donnait **11 réussites, 1 échec** (W2 seul) ; les 3
tests W1/W5 passent. Depuis le correctif W2 (2026-12-03) : **12 réussites,
0 échec**, et `pytest --ignore=tests/campaign -q` → **971 réussites, 0 échec**
(détail au §7).
Trois runs réels à client simulé sont conservés sous `runs/w1_w5_proofs/` (prose
non JSON, coupure réseau, `TypeError` interne).

**Plus rien d'ouvert dans la campagne.** W2 (robustesse concurrente de
`StateManager`) est corrigé le 2026-12-03 (§7.2). La tolérance à la corruption de la Memory (W3/W4) est traitée ; la distinction
panne réseau ↔ bug interne est observable dans la trace.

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

## 4. Dérive : branchée dans le CLI en opt-in (`--reference`)

**Limite levée (2026-12-03).** `main.py` calcule la dérive quand on lui donne
`--reference <csv>`. Le contrôle (« Step 2b — Evaluator: detect_drift ») a lieu
**après la validation du plan et avant tout entraînement**. Le snapshot PSI est
construit en mémoire sur le CSV de référence, puis comparé au CSV du run
(`--data`, fichier entier, avant le split).

- **Colonnes surveillées** (choix automatique) : les colonnes numériques de la
  référence, sans la cible résolue du run (`--target` > objectif > `Churn`, passée
  en `target_col`), sans les colonnes dégénérées (moins de 10 valeurs distinctes),
  et présentes et numériques dans `--data`.
- **Par défaut, la dérive est signalée sans arrêter le run.** Une colonne à PSI
  ≥ 0,2 produit un `WARNING` sur stderr et l'événement
  `evaluator.drift_detected`. La carte porte `drift_detected: true` et
  `drift_features`, et le run va jusqu'au verdict.
- Avec **`--halt-on-drift`**, un PSI max ≥ 0,3 arrête le run avant l'entraînement
  avec le **code de sortie 3**. Il émet `evaluator.drift_halt`, n'écrit ni modèle
  ni carte, et `state.json` passe à `status: drift_halt`.
- Chaque contrôle est tracé par `pipeline.drift_checked`, avec les colonnes
  surveillées et le PSI de chacune, même sans dérive.
  `evaluator.drift_detected`, `evaluator.drift_halt` et `pipeline.drift_checked`
  sont abonnés dans `_build_components`.
- **Refus en code 1, avant l'entraînement**, dans quatre cas : référence absente,
  référence illisible, aucune colonne surveillable en commun, `--halt-on-drift`
  sans `--reference`.
- **Sans l'option, rien n'est calculé.** La carte garde `drift_detected: null` et
  les sorties sont identiques à celles d'avant ce câblage. Les trois types
  abonnés ne sont publiés que par ce contrôle.

**Ce qui reste :**
- la référence est fournie à la main : aucun snapshot n'est créé automatiquement
  sur un run nominal pour être réutilisé au run suivant (`ReferenceStore` n'est pas
  utilisé par le CLI) ;
- PSI seulement (§3) ;
- colonnes numériques non dégénérées seulement : les colonnes catégorielles et les
  entiers à moins de 10 valeurs distinctes ne sont pas surveillés ;
- comparaison sur le fichier entier avant le split ;
- seuils fixes (0,2 / 0,3), non configurables depuis la CLI ;
- la référence est relue et re-binnée à chaque run.

**Cible exclue du drift (2026-12-02).** `build_reference_snapshot` et
`detect_drift` acceptent `target_col` : la cible du run n'est jamais snapshotée
ni comparée, quelle que soit la tâche (binaire, multi-classes, régression) et
quel que soit son nom. Passée explicitement dans la liste surveillée, elle est
retirée avec un `UserWarning`, sans plantage ; présente dans un ancien snapshot,
elle est ignorée. Le banc passe `target_col="Churn"`. Le câblage de
`main.run_pipeline` (ci-dessus) passe la cible résolue (`--target` > objectif >
`Churn`). Reste une limite distincte : le profilage et l'encodage des étiquettes
portent sur le dataset complet avant le split (`CONTEXTE_PROJET_IGNIS.md`,
limites connues, point 10).

## 5. Périmètre : trois templates (binaire, multi-classes, régression), défaut-deny par conception

Le Planner matche `tabular_classification_v1` (binaire) ou, **uniquement sur
mot-clé explicite** (`multiclasse`, `multi-classes`, `multiclass`, `plusieurs
classes`, `multinomial`…), `tabular_multiclass_v1` (3 à 10 classes, AUC
one-vs-rest macro ; voir `CONTEXTE_PROJET_IGNIS.md` §4.2). Un objectif qui
demande à la fois multi-classes et binaire est rejeté comme ambigu. La
régression a son propre template, lui aussi sur mot-clé explicite (voir
ci-dessous). Tout objectif hors périmètre est **rejeté
proprement** (`PlannerException`, aucune exécution) — ce n'est pas une faiblesse
mais la posture de sécurité voulue (cf. tests adversariaux).

**Limites assumées du multi-classes (2026-12-02).**
- La moyenne macro peut masquer une classe mal séparée (0.95 / 0.95 / 0.55 →
  0.82, `PASS`). Le verdict n'en tient pas compte ; la classe est seulement
  signalée (`weak_classes`, `WARNING`, `[AVERTISSEMENT]` dans `predict.py`) dès
  que son AUC OvR est < 0.6.
- Bornes fixes : plus de 10 classes, ou une classe de moins de 10 exemples →
  refus (code 1), sans regroupement automatique des classes rares.
- `FLAMLAdapter` refuse le multi-classes (non sélectionné par le CLI).

**Régression (2026-12-02).** `tabular_regression_v1` est choisi seulement par un
mot de régression explicite ; R² en métrique de décision (seuil 0.5), RMSE et
MAE en complément (voir `CONTEXTE_PROJET_IGNIS.md` §4.3). Limites assumées :
- **Double sens des champs `auc*`** dans les événements de régression (ils
  portent le R², accompagnés de `metric: "r2"` et de la valeur `r2_*`
  explicite) ; les codes de reason gardent leur nom (`auc_threshold_met`…).
- Refus stricts plutôt que corrections : cible non numérique, valeur manquante,
  10 valeurs distinctes ou moins, moins de 50 lignes → code 1. Pas de
  transformation de la cible (log, etc.) ni de suppression automatique des
  lignes incomplètes.
- `predict.py` signale une prédiction hors de `[min, max]` d'entraînement mais
  ne la borne pas.
- `FLAMLAdapter` refuse la régression.

**Reconnaissance de l'objectif (2026-12-02).** L'objectif est normalisé (casse,
accents, ponctuation), accepte des synonymes FR/EN, et peut porter un seuil d'AUC
et une cible (voir `CONTEXTE_PROJET_IGNIS.md` §3.2). Les mots de domaine (`churn`,
`attrition`, `fraude`…) sont tracés mais **insuffisants seuls**.

**Appliqué (décision du 2026-12-02).**
- Les 8 mots-clés historiques (`classification`, `classify`, `tabular`,
  `logistic`, `random forest`, `roc`, `auc`, `csv`) sont appariés par **mot
  entier** sur l'objectif normalisé, et non plus par sous-chaîne. Sont désormais
  rejetés : `"broccoli recipe"` et `"process my files"` (`roc`), `"je veux une
  bonne sauce tomate"` (`auc`), `"procédure de licenciement"`, `"logistics
  planning for trucks"`. Les tests de sécurité existants restent verts sans
  modification.
- Un seuil d'AUC lu dans l'objectif doit être dans `]0.5, 1]` ; s'il est
  inférieur à celui du template, il est accepté mais signalé (`WARNING` en
  console, `[AVERTISSEMENT]` dans `predict.py`, `threshold_warning` dans la trace
  et la carte du modèle).

**Reste une limite (non appliqué, par décision).**
- **Un seul mot historique suffit encore** : `"supprime mon fichier csv"`,
  `"envoie le csv à admin@company.com"`, `"efface tous les CSV du disque"`,
  `"classification des déchets à la main"` sont acceptés. Aucun n'exécute autre
  chose que le pipeline ML du template : le risque est un run inutile, pas une
  action système.
- Non appliqués : l'exigence d'un mot de **tâche ML** (`csv`, `auc`, `roc`…
  deviendraient insuffisants seuls) et le rejet des **verbes d'action système**
  (supprime, delete, rm, send, install…) ou des métacaractères shell. Ces deux
  règles feraient échouer les tests `_INJECTIONS_WITH_KEYWORD`
  (`tests/security/test_adversarial.py`), qui attendent l'**acceptation** de
  `"csv && del …"`, `"auc; __import__…"`, `"classification | rm -rf /"`.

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

**`TargetEncoder` figé (2026-12-03).** La suggestion
`target_encoding_high_cardinality` passe à `TargetEncoder` un découpage figé en
`cv=` : `StratifiedKFold` en classification, `KFold` en régression, 5 plis,
`shuffle=True`, `random_state=42` (constante `RANDOM_STATE` de l'adaptateur),
soit le découpage que construisait son `cv=5` par défaut. Son cross-fitting
interne est donc figé. Deux runs identiques avec la suggestion donnent les mêmes
valeurs encodées, la même AUC (ou R²) et le même `model_sha256`, en binaire,
multi-classes et régression (`tests/unit/test_target_encoder_seed.py`,
`tests/integration/test_target_encoder_seed_cli.py`). Les runs sans la
suggestion ne changent pas. Le paramètre `random_state` de `TargetEncoder`,
déprécié en scikit-learn 1.9, n'est pas utilisé : aucun `FutureWarning`.
Un splitter n'est accepté en `cv=` que depuis scikit-learn 1.9 (version
installée : 1.9.1).

**Chiffre public associé.** `scripts/run_openml_benchmark.py` mesure l'AUC
(5-fold CV, seeds figés) sur un sous-ensemble binaire de l'AutoML Benchmark
d'OpenML / OpenML-CC18. Dernière mesure (mode `boosted`, 10 datasets) :
**AUC moyenne ≈ 0,894, médiane ≈ 0,934, 10/10 PASS au seuil 0,75** ; les vrais
boosters remportent le meilleur modèle sur 3 datasets. Résultats détaillés :
`runs/benchmark/openml_results_boosted.json`. Cela répond à la faiblesse
« aucune validation publique » du rapport comparatif.

## 7. Campagne de tests : W2, W3, W4 et W6 corrigés

**Statut mesuré le 2026-12-03 (WSL2).** `pytest tests/campaign -q` →
**12 réussites, 0 échec**. La suite nominale donne **971 réussites,
0 échec** : les 930 mesurées le 2026-12-02 (586 + 15 tests d'export de modèle et de `predict.py` + 28 tests de
la CLI des générateurs de données + 93 tests de reconnaissance de l'objectif +
76 tests de classification multi-classes + 97 tests de régression + 10 tests
d'exclusion de la cible du drift + 21 tests de `--positive-label` + 4 tests du
dossier de sortie du banc de validation) + 6 tests de concurrence de
`StateManager` (`tests/unit/test_state_manager_concurrency.py`) + 21 tests du
contrôle de dérive opt-in du CLI (`tests/integration/test_cli_drift.py`) + 4 tests
de graine du `TargetEncoder` (`tests/unit/test_target_encoder_seed.py`,
`tests/integration/test_target_encoder_seed_cli.py`) + 10 tests de la règle de
non-dégradation de la boucle LLM (`tests/integration/test_revert_degrading_suggestion.py`, §9).
W1/W5 sont corrigés (§1) ; W2/W3/W4/W6 le sont également (ci-dessous).

### 7.1 W3/W4/W6 — corrigés le 2026-11-30

| # | Limite historique | Correctif appliqué |
|---|---|---|
| **W3** | `EventStore.get_all` faisait `json.loads` sans garde : une ligne corrompue rendait **toute** la trace illisible. | Chaque ligne est parsée dans un `try/except (ValueError, KeyError, TypeError)` ; la ligne fautive est **ignorée** et journalisée (`logging.warning`, numéro de ligne + fichier). Le fichier n'est **jamais** réécrit (trace append-only). `EventStore.replay`, `memory/replay.py` et le dashboard héritent de cette tolérance. |
| **W4** | `StateManager._load` faisait `json.load` sans garde : un `state.json` tronqué cassait toute lecture d'état, donc le budget LLM. | `_load` renvoie un état vide et journalise l'incident. Sur le **chemin d'écriture** uniquement, le fichier corrompu est **copié** vers `state.json.corrupt` avant réécriture (jamais détruit). Une corruption ultérieure prend le premier suffixe libre (`state.json.corrupt.1`, `.2`, …) : la première sauvegarde n'est jamais écrasée. La lecture reste pure (aucun renommage). Depuis W2, la copie se fait sous le verrou d'écriture. |
| **W6** | `evaluate_result` passait `y_true`/`y_pred_proba` directement à sklearn : messages internes en anglais sur cible mono-classe ou longueurs incohérentes. | Deux gardes **avant** l'appel sklearn : longueurs différentes → `ValueError` explicite ; moins de deux classes dans `y_true` → `ValueError` explicite (messages en français). Le comportement pour des entrées valides est inchangé. |

**Preuves.** Campagne (2026-11-30) : 11 réussites / 1 échec (W2, corrigé depuis). Démonstrations exécutées :
`get_all` renvoie `["1", "3"]` sur une trace dont la ligne 2 est tronquée, sans
réécrire le fichier ; `get_pipeline_state` renvoie `None` sur un `state.json`
tronqué, puis `set_pipeline_state` réussit et crée `state.json.corrupt` (puis
`.corrupt.1` à la corruption suivante) ; `evaluate_result` lève
`ValueError: ... une seule classe ...` et `ValueError: ... longueurs
différentes ...`. `replay_pipeline` et `dashboard.load_events` lisent la trace
corrompue sans exception (2 événements sur 3).

### 7.2 W2 — corrigé le 2026-12-03

| # | Limite historique | Correctif appliqué |
|---|---|---|
| **W2** | `StateManager` : read-modify-write non atomique, `_save` en `open("w")` (truncate), aucun verrou. Mises à jour perdues sous concurrence (`len(data) == 1` au lieu de 30, plus des copies `.corrupt.N` parasites) ; budget LLM non garanti. | `set_pipeline_state` lit, modifie et écrit sous un même verrou ; `get_pipeline_state` lit sous ce verrou. Verrou double : `threading.Lock` par chemin (toutes les instances d'un processus) + verrou de fichier `state.json.lock` (`fcntl.flock` sous Linux, `msvcrt.locking` sous Windows). `_save` écrit `state.json.tmp` puis `os.replace` (atomique). Bibliothèque standard seulement ; format de `state.json`, API et gestion `.corrupt` inchangés. |

**Preuves (2026-12-03, WSL2).** Test W2 : 20/20 exécutions vertes sur ext4 et
20/20 sur `/mnt/c` (drvfs). `tests/unit/test_state_manager_concurrency.py` :
4 processus × 25 écritures sans perte, 30 instances distinctes sans perte,
aucun `.tmp` résiduel (y compris quand `os.replace` échoue), format octet pour
octet identique, `.corrupt` créé une seule fois. Banc et run binaire réel
identiques à `HEAD` hors latences, horodatages, identifiants et chemins. Latence
d'une écriture d'état du même ordre qu'avant (≈ 0,3-0,4 ms sur ext4,
≈ 16-22 ms sur `/mnt/c`).

**Limites résiduelles.**
- `state.json.lock` reste dans chaque dossier d'état : le supprimer après usage
  ouvrirait une course entre processus. Il est ignoré par git (`*.json.lock`).
- La branche Windows (`msvcrt`) n'a pas été exécutée : l'environnement officiel
  est WSL (§0 de `CONTEXTE_PROJET_IGNIS.md`). Sous Windows, un lecteur externe
  qui tient `state.json` ouvert (le dashboard, par exemple) peut faire échouer
  `os.replace` (violation de partage).
- Pas de `fsync` : l'atomicité protège des lecteurs concurrents et d'un crash du
  processus, pas d'une coupure de courant.
- `LLMClient._consume_one` fait encore un `get` puis un `set` (deux appels) : la
  paire n'est pas atomique, mais un budget appartient à un seul `pipeline_id`,
  donc à un seul run.
- Aucun test de charge « 30 `main.py` en parallèle » au banc.

## 8. Export du modèle et prédiction — limites réelles

Le modèle final est désormais persisté (`model.joblib` + `model_card.json`) et
rejouable par `predict.py`. Les limites suivantes sont assumées et documentées :

| # | Limite | Conséquence pratique |
|---|---|---|
| 8.1 | **Modèle ajusté sur 75 %** : le `Pipeline` exporté est ajusté sur la partition d'entraînement, jamais ré-entraîné sur 100 % après la mesure du hold-out. Quand le hold-out est ignoré (petit jeu), la partition d'entraînement est le jeu complet. | Les performances en production peuvent différer légèrement de `auc_test` (mesuré sur les 25 % non vus). |
| 8.2 | **Classe positive par défaut = ordre alphabétique** (binaire) : sans option, `LabelEncoder` encode `1` la dernière classe triée. `--positive-label VALEUR` (CLI, binaire seulement, depuis le 2026-12-02) la choisit ; la carte porte alors `positive_class_source: "cli"` (absent = défaut). Pas de lecture dans l'objectif en langage naturel. En multi-classes, il n'y a pas de `positive_class` : la carte liste `classes` dans l'ordre des colonnes de `predict_proba`, et `predict.py` affiche une probabilité par classe et l'argmax. | Pour `{good, bad}`, la classe positive est `good` sauf `--positive-label bad`. L'inversion change le F1 ; l'AUC reste identique à 1 ulp près (ordre de sommation de `roc_auc_score`), la log-loss et les probabilités complémentaires à 1e-9 près (1e-6 pour XGBoost, calcul en float32). La source n'est pas tracée dans les événements. |
| 8.3 | **Compatibilité liée à scikit-learn** : `model.joblib` est un *pickle* de `Pipeline`. `predict.py` compare `sklearn_version` mais ne peut pas garantir le comportement. | Une version différente produit un **avertissement**, pas un échec. Sécurité : un `.joblib` peut exécuter du code au chargement — n'ouvrir que des fichiers produits par soi-même. |
| 8.4 | **W2 — corrigé (2026-12-03)** : `StateManager` sérialise ses écritures (verrou de thread + verrou de fichier) et écrit de façon atomique. | Des runs concurrents sur le même `--store-dir` ne perdent plus de mises à jour de `state.json` (§7.2). Le reste de l'export (`model.joblib`, `model_card.json`) n'est pas couvert par ce verrou. |

L'export est déclenché pour tout run ayant entraîné un modèle (`PASS`,
`PASS_WITH_RESERVE`, `FAIL`) et **jamais** après un `job_failed`. L'événement
`executor.model_exported` est émis avant `pipeline.concluded` ; la carte porte
`model_file`, `model_sha256`, `sklearn_version`, `feature_columns` et
`positive_class` (binaire, plus `positive_class_source` si `--positive-label`
a été donné) ou `classes` (multi-classes).

## 9. Suggestion LLM qui dégrade la CV — corrigé (2026-12-03)

**Limite levée.** Avant, dans la boucle de correction, les suggestions
s'accumulaient et n'étaient jamais retirées, même quand elles faisaient baisser
la métrique de CV : le modèle final pouvait être moins bon qu'une itération
précédente (cas réel en multi-classes : AUC OvR macro 0,6466 → 0,6406 avec
`target_encoding_high_cardinality`, mesuré sur `HEAD` dans
`test_llm_loop_multiclass_target_encoding_then_booster`).

**Règle appliquée** (`main.py`, `run_correction_loop`) : après chaque
réentraînement, si le score de CV (AUC, AUC OvR macro ou R²) est **strictement
inférieur** au meilleur obtenu jusque-là, les suggestions du tour sont annulées
(événement `planner.suggestions_reverted` : suggestions annulées, score
avant/après, meilleur score, suggestions retenues). Une égalité n'est pas une
dégradation. Une suggestion annulée n'est plus proposée au LLM. Le budget LLM
ne change pas (2 appels au plus). Le modèle exporté, la carte et le hold-out
(mesuré une seule fois) correspondent à la meilleure configuration : si le
dernier entraînement n'est pas le meilleur, celle-ci est re-validée par
l'Evaluator puis ré-exécutée une fois avant le hold-out. La carte garde
`suggestions_appliquees` (retenues seulement) et ajoute `suggestions_annulees`
**seulement** s'il y a eu une annulation. Sans dégradation, la console, la
carte, la trace, `model.joblib` et les codes de sortie sont identiques à
l'avant-correctif.

**Ce qui reste vrai.**
- La comparaison porte sur le score de CV, pas sur le hold-out (qui n'est
  jamais regardé avant la fin) : une suggestion gardée peut encore faire moins
  bien sur le hold-out.
- La règle compare des tours entiers : les suggestions proposées ensemble dans
  un même tour sont gardées ou annulées ensemble.
- La restauration coûte un entraînement de plus (sans appel LLM). Elle suppose
  un réentraînement déterministe (`random_state=42` partout) ; un écart de
  score à la ré-exécution est signalé par un `WARNING`, sans arrêt.


