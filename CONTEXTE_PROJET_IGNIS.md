# Projet IGNIS — Agent ML Hybride (Architecture PEEM)

> **But de ce document.** Donner à un assistant (Claude AI) *tout* le contexte
> nécessaire pour comprendre le code, les résultats obtenus, savoir comment
> tester, comment lancer l'agent, et connaître les limites assumées. Il est
> auto-suffisant : aucune connaissance préalable du dépôt n'est requise.

---

## 0. Instructions prioritaires pour les agents de développement (Windows + WSL2)

> **Ces instructions priment sur les sections historiques de ce document qui
> mentionnent PowerShell, Python Windows ou `.venv`.** Elles doivent être suivies
> par tout agent intervenant sur ce dépôt.

### Environnement d'exécution obligatoire

- Le dépôt reste sur Windows :
  `C:\Users\DELL\Documents\CURSUS UNIVERSITAIRE\STAGE\Projet_IGNIS\developpement`.
- Toutes les commandes Python (tests, scripts, Streamlit et imports) doivent
  être exécutées dans **Ubuntu-24.04 sous WSL2**, avec l'interpréteur :
  `/home/ubuntu/environnements/ignis/.venv-linux/bin/python` (Python 3.12.3).
- Depuis PowerShell, la forme sûre est :

  ```powershell
  wsl -d Ubuntu-24.04 -u ubuntu -- bash -lc "cd '/mnt/c/Users/DELL/Documents/CURSUS UNIVERSITAIRE/STAGE/Projet_IGNIS/developpement' && /home/ubuntu/environnements/ignis/.venv-linux/bin/python -m pytest"
  ```

- Ne pas employer `\.venv\Scripts\python.exe` ni le Python global Windows pour
  ce projet. Ne pas réinstaller ou mettre à jour les dépendances sans besoin
  technique démontré.
- Ne jamais désactiver ou contourner Smart App Control, Windows Defender, WDAC
  ou les politiques Code Integrity. Le contournement retenu est WSL2.
- WSL2 est donc imposé pour exécuter l'environnement Linux sans désactiver ni
  contourner ces protections Windows.
- La dépendance système Linux `libgomp1` est déjà installée ; ne pas la confondre
  avec une dépendance pip.

### Préservation du dépôt et état constaté

- Ne pas déplacer le projet, supprimer l'ancien environnement Windows `.venv`,
  supprimer les données/traces/états, réinitialiser Git, changer de branche ou
  de commit sans instruction explicite.
- État constaté le 23 octobre 2026 : dépôt sur la branche `retour-feat`, avec de
  nombreux fichiers non suivis (caches, journaux, résultats de runs, documents
  et environnements). Ils appartiennent à l'utilisateur et doivent rester
  intacts, sauf demande explicite.

### Tests connus et méthode d'intervention

- Vérification la plus récente, le **3 décembre 2026** : **971 réussites** avec
  `pytest --ignore=tests/campaign -q` (dont 97 tests de régression, 76 tests de classification
  multi-classes, 11 dans
  `tests/integration/test_cli_llm.py`, 15 tests d'export de modèle /
  `predict.py`, 28 tests de la CLI des générateurs de données, 93 tests de
  reconnaissance de l'objectif, 10 tests d'exclusion de la cible du drift, 21 tests de `--positive-label`, 4 tests du dossier de sortie du banc, 6 tests de concurrence de `StateManager`, 21 tests du contrôle de dérive CLI, 4 tests de graine du `TargetEncoder` et 10 tests de la règle de non-dégradation de la boucle LLM) ; `pytest tests/campaign -q` donne
  **12 réussites, 0 échec**.
- Les six faiblesses de la campagne sont corrigées : l'accès concurrent de
  `StateManager` (**W2**, 2026-12-03 : verrou de thread + verrou de fichier
  `state.json.lock` + écriture atomique `os.replace`), les corruptions de Memory
  (W3/W4), la validation des entrées ML (W6), **W1** (réponse LLM non JSON) et
  **W5** (classification des pannes LLM), vérifiés par exécution (voir §8).
- Avant toute correction : inspecter les tests et le code concerné ; expliquer
  brièvement le changement ; appliquer le correctif minimal ; exécuter d'abord
  les tests ciblés, puis la suite complète ; signaler toute régression. Ne jamais
  modifier une assertion de test pour masquer un défaut.
- Le dashboard `dashboard/app.py` est volontairement **en lecture seule** ; ne
  pas le transformer en interface d'édition sans demande explicite.

---

## 1. Vue d'ensemble

**IGNIS** est un prototype d'**agent hybride pour l'orchestration de pipelines
de Machine Learning**. Il transforme un objectif exprimé en langage naturel
(ex. *« pipeline de classification churn sur un CSV »*) en un pipeline ML
entraîné, évalué et tracé — **sans intervention humaine**.

Sa règle fondatrice, l'**architecture PEEM** :

```
Planner  →  Evaluator  →  Executor  →  Memory      (communication via EventBus)
```

**Principe directeur : le déterminisme d'abord.**
> ~90 % des décisions sont **déterministes, 0 appel LLM**.
> Le LLM n'intervient **que si** `AUC < seuil` **ET** `appels LLM restants > 0`.

Le LLM n'est donc pas le cerveau du système : c'est une **ressource de secours,
bornée et validée**, appelée uniquement quand le chemin déterministe échoue à
atteindre la qualité cible.

### Les deux chemins d'exécution

| Chemin | Déclencheur | Appels LLM | Illustration |
|---|---|---|---|
| **Déterministe** | AUC ≥ seuil dès le baseline | 0 | données apprenables (churn nominal) |
| **Hybride (correction)** | AUC < seuil + budget LLM restant | 1 à `max_llm_calls` | données non linéaires (cercles) |

---

## 2. Stack technique

- **Python 3.11+** (validé sous **3.14.5**)
- **scikit-learn** (1.9+ pour `TargetEncoder`), **pandas**, **numpy**, **optuna**
- **pytest** pour tous les tests
- **streamlit** pour le dashboard de trace
- **python-dotenv** pour les clés API
- **Aucun framework d'agent externe** (pas de LangChain, CrewAI, etc.) — tout
  l'orchestrateur est écrit à la main.

`requirements.txt` (contenu réel du dépôt) :
```
scikit-learn
pandas
optuna
pytest
python-dotenv
streamlit
xgboost
lightgbm
openml
flaml
```

Les deux boosters sont **optionnels à l'exécution** : leur absence déclenche le
repli `HistGradientBoostingClassifier` documenté en §8. `openml` et `flaml`
servent au benchmark OpenML et à l'adaptateur FLAML (que le CLI ne sélectionne
pas).

---

## 3. Architecture & modules

Chaque composant communique **exclusivement via l'EventBus**. Aucune action
système n'a lieu sans validation préalable de l'Evaluator. Tout appel LLM est
loggé dans la Memory.

```
developpement/
├── main.py                 # Point d'entrée CLI + orchestrateur + boucle de correction hybride
├── bus/
│   └── event_bus.py        # EventBus in-memory (publish / subscribe) + dataclass Event
├── planner/
│   ├── planner.py          # Matching objectif→template, plan déterministe, enrichissement LLM
│   ├── template_loader.py  # Chargement des templates YAML
│   └── templates/
│       └── tabular_classification_v1.yaml   # LE template (défaut-deny hors périmètre)
├── evaluator/
│   ├── evaluator.py        # Validation de plan + métriques (AUC/F1/log-loss) + détection de dérive (PSI)
│   └── code_guard.py       # Politique statique AST (allowlist) pour le code généré par LLM — n'exécute rien
├── executor/
│   ├── executor.py         # Dispatch du plan → adaptateur, publie job_started/completed/failed
│   └── adapters/
│       ├── sklearn_adapter.py   # Exécution concrète sklearn (impute, encode, train, CV)
│       └── flaml_adapter.py     # Variante FLAML (hérite de sklearn) — non sélectionnée par le CLI
├── llm/
│   ├── llm_client.py       # Client agnostique OpenAI/Anthropic, budget par pipeline, coût loggé
│   ├── response_validator.py    # Valide les suggestions LLM contre le catalogue, rejette le reste
│   ├── codegen_fallback.py # Proposition de code → code_guard → exécution restreinte (démo, non câblée au CLI)
│   └── suggestion_catalog.json  # Catalogue blanc des transformations autorisées
├── memory/
│   ├── event_store.py      # Trace append-only (events.jsonl)
│   ├── state_manager.py    # État par pipeline (state.json)
│   ├── reference_store.py  # Snapshots de référence pour la dérive
│   └── replay.py           # Rejeu lecture seule d'une trace → diagnostic humain
├── dashboard/
│   └── app.py              # Dashboard Streamlit (lecture seule de la trace)
├── scripts/
│   ├── run_validation.py   # Banc de validation finale : 20 runs + métriques → results.json
│   ├── inject_incident.py  # Injecte une panne (colonne cible absente) pour tester le replay
│   ├── inject_drift.py     # Injecte une dérive de données pour tester la détection PSI
│   ├── run_openml_benchmark.py   # Benchmark OpenML (sklearn ou FLAML) → runs/benchmark/
│   └── demo_codegen_fallback.py  # Démonstration du fallback code-gen (mocké)
├── tests/                  # suites unit / integration / security + campagne séparée
└── runs/                   # Traces produites (act1, act2, drift, incident, validation…)
                            # validation/ = instantané commité ; validation_local/ = passages normaux (ignoré)
```

### 3.1 EventBus (`bus/event_bus.py`)

- `Event(type, source, payload, id, timestamp)` — dataclass immuable, id UUID +
  timestamp UTC automatiques.
- `EventBus.subscribe(type, callback)` / `publish(event)` — pub/sub in-memory
  synchrone. Chaque abonné d'un type reçoit l'événement.
- L'orchestrateur abonne l'`EventStore.append` à une liste **explicite de 22 types**
  d'événements métier (`main.py`, `_build_components`) → les décisions qui
  traversent le bus **sur ces types** sont persistées. Depuis le 2026-12-03, la
  liste comprend les événements de dérive (`evaluator.drift_detected`,
  `evaluator.drift_halt`, `pipeline.drift_checked`), publiés seulement avec
  `--reference` (§6.2). Les événements de code-gen (`llm.codegen_*`) **n'y
  figurent pas** : ils sont émis mais non persistés par le CLI.

### 3.2 Planner (`planner/planner.py`)

- `plan(objective, target=None, default_target="Churn")` : analyse l'objectif
  avec `planner/objective.py` (fonctions pures, 100 % déterministes : règles,
  dictionnaire, expressions régulières), **matche par mots-clés** un template
  (`_TEMPLATE_KEYWORDS`), le charge, produit un `Plan` (pipeline_id UUID, steps,
  constraints, metadata) et publie `planner.plan_created`.
  - **Normalisation** : minuscules, accents et ponctuation supprimés, espaces
    fusionnés (`"clâssification."` ≡ `"classification"`).
  - **Mots-clés** de `tabular_classification_v1` :
    - historiques, appariés par **mot entier** depuis le 2026-12-02 (avant :
      sous-chaîne ; `"broccoli recipe"`, `"sauce tomate"`, `"procédure"` sont
      désormais rejetés), toujours suffisants seuls : `classification`,
      `classify`, `tabular`, `logistic`, `random forest`, `roc`, `auc`, `csv` ;
    - synonymes de tâche, par **mot entier**, suffisants seuls : `classifier`,
      `classifieur`, `classer`, `predire`, `prediction`, `predict`, `binaire`,
      `binary`, `oui non`, `yes no` ;
    - synonymes de domaine, par mot entier, **reconnus et tracés mais insuffisants
      seuls** : `churn`, `attrition`, `desabonnement`, `resiliation`,
      `depart client(s)`, `fraude`, `fraud`, `defaut de paiement`,
      `payment default`. Ainsi `"pipeline churn ; … supprime tous les fichiers"`
      reste rejeté.
  - **Seuil d'AUC** lu dans l'objectif (`"AUC minimum 0,8"`, `"auc >= 0,85"`,
    `"seuil 0.9"`) : valeur dans `]0.5, 1]` (une AUC <= 0.5 ne vaut pas mieux que
    le hasard), virgule ou point. Il remplace celui du template dans une
    **copie** des contraintes ; l'Evaluator le valide (`validate_plan`) et
    l'applique (`evaluate_result`) comme avant. Hors bornes ou deux seuils
    différents → `PlannerException`, code 1. Un seuil inférieur à celui du
    template est accepté mais signalé : `threshold_warning` (`"seuil abaissé par
    l'objectif (0.70 au lieu de 0.75)"`) dans `plan_created` et
    `model_card.json`, `WARNING` en console de `main.py`, `[AVERTISSEMENT]` dans
    le statut du modèle de `predict.py`.
  - **Cible** lue dans l'objectif (`"cible Fraude"`, `"target: Fraude"`,
    `"prédire la colonne Fraude"`). Priorité : `--target` explicite > objectif >
    `Churn`. En cas de conflit, `--target` gagne avec un `WARNING` visible. Deux
    cibles différentes dans l'objectif → rejet, code 1.
  - **Défaut-deny** : si aucun template ne matche → `PlannerException`, aucune
    exécution ; le message liste des exemples de mots-clés attendus et les
    templates disponibles. C'est une posture de sécurité voulue, pas une
    faiblesse.
- `enhance(plan, report, llm_client, validator, catalog, profile)` :
  **chemin hybride**. Ne fait quelque chose *que* si `report.status == FAIL`
  **et** `remaining_calls > 0`. Publie `llm_call_requested`, construit un prompt
  structuré, appelle le LLM, valide les suggestions, publie
  `llm_suggestions_validated`, renvoie un plan enrichi.
  - En cas d'erreur LLM (réseau) : `try/except` → renvoie le plan inchangé
    (**dégradation gracieuse**).
- `build_enriched_plan(plan, suggestions)` : plan portant l'ensemble **cumulatif
  dédupliqué** des suggestions (application idempotente). Ne publie rien : le
  plan enrichi **doit d'abord être re-validé** par l'Evaluator.
- `publish_suggestion_applied(...)` : émis **après** re-validation + ré-entraînement
  + ré-évaluation → la trace porte `auc_before`, `auc_after`, `delta_auc`.
- `publish_suggestions_reverted(...)` : émis juste après, **seulement** si le
  score de CV du tour est strictement inférieur au meilleur score atteint
  (`planner.suggestions_reverted` : `reverted`, `score_before`, `score_after`,
  `best_score`, `applied_cumulative` = suggestions retenues, `threshold`, plus
  `metric: "r2"` en régression).

### 3.3 Evaluator (`evaluator/evaluator.py`)

- `validate_plan(plan)` : vérifie la cohérence structurelle (pipeline_id non vide,
  steps présents, `max_llm_calls ≥ 0`, `min_auc_threshold ∈ [0,1]`). Publie
  `validation_passed` / `validation_failed`.
- `evaluate_result(result, plan)` : calcule **AUC, F1, log-loss** (sklearn),
  compare l'AUC au seuil → statut `PASS` / `FAIL`. Publie `eval_done`.
  - **`PASS`/`FAIL` métier sont deux issues valides.** Un `FAIL` (AUC sous le
    seuil) n'est **pas** une défaillance technique de l'agent.
- **Détection de dérive (PSI)** : `build_reference_snapshot`, `compute_psi`,
  `detect_drift`. PSI en binning quantile calculé sur la référence, epsilon sur
  les comptes. Seuils : **alerte PSI ≥ 0.2**, **suspension opt-in PSI ≥ 0.3**.
  - Politique par défaut : **alerter & continuer**. Premier run sans référence :
    ne crashe pas, ne fabrique aucun PSI (`computed=False`).
  - Le **KS-test** n'est *pas* implémenté (point d'extension assumé, cf. §8).

### 3.4 Executor (`executor/executor.py` + `adapters/sklearn_adapter.py`)

- `Executor.run(plan)` : publie `job_started`, dispatche vers l'adaptateur,
  publie `job_completed` (avec best_model + métriques par modèle) ou `job_failed`
  (avec l'**étape fautive** et la **cause** — annotées sur l'exception).
- **`SklearnAdapter`** exécute concrètement chaque step du template :
  `read_csv → profile → impute_and_encode → train → cross_validate → write_report`.
  - Baseline : **LogisticRegression + RandomForest**, sélection du meilleur par AUC.
  - La cible est configurée par `--target NAME` (défaut `Churn`). Elle est retirée
    de `X` avant le prétraitement. Absente, elle produit `executor.job_failed`
    avec son nom et les colonnes disponibles ; avec le template binaire, un nombre
    de classes différent de deux est refusé (bornes multi-classes et régression :
    §4.2, §4.3). Dans les deux cas, le CLI retourne `1`.
  - Nettoyage robuste : `SimpleImputer` (médian/most_frequent), `OneHotEncoder`
    `handle_unknown='ignore'`, `LabelEncoder` sur la cible binaire. `LabelEncoder`
    trie les libellés : la classe encodée `1` est la classe positive ; le mapping
    est conservé dans `target_classes`. En binaire, `--positive-label VALEUR`
    choisit la classe positive : si c'est la classe encodée `0`, les codes sont
    inversés juste après `LabelEncoder` (le split reste stratifié sur les codes
    alphabétiques : mêmes lignes en train et en test).
  - **Séparation et évaluation** : split stratifié 75/25, `random_state=42`.
    Le hold-out est ignoré si une de ses classes contient moins de 10 exemples ;
    la raison est tracée. La CV utilise `StratifiedKFold(5)` et
    `cross_val_predict` sur le train. Le prétraitement reste dans un `Pipeline`
    sklearn : ajusté par pli de CV, puis sur le train seul pour le hold-out. Cela
    corrige l'ancien ajustement sur tout le dataset avant la CV.
  - Le profilage et l'encodage des étiquettes portent encore sur le dataset complet
    avant le split ; ils ne transforment aucune variable explicative.
  - **Enrichissements** (suggestions LLM validées) : le `ColumnTransformer` est
    **reconstruit intégralement à chaque run** depuis l'ensemble cumulatif →
    application **idempotente** (une même suggestion ne s'empile jamais).
  - **Modèles « boostés »** : `xgboost_model`/`lightgbm_model` sont réalisés via
    les vrais boosters lorsqu'ils sont installés, avec repli sur
    `HistGradientBoostingClassifier`. `FLAMLAdapter` existe, mais le CLI ne le
    sélectionne pas : `main.py` instancie l'adaptateur sklearn.
- **Export du modèle** : `Executor.export_model(pipeline_id, dest_dir)` écrit
  `model.joblib` (le `Pipeline` sklearn complet, prétraitement + modèle, ajusté
  sur le train seul) et publie `executor.model_exported` (`model_file`, `sha256`,
  `size_bytes`). `main.py` l'appelle dans `_conclude_with_holdout`, **avant**
  `pipeline.concluded`, pour tout run qui a un modèle entraîné (PASS,
  PASS_WITH_RESERVE, FAIL) ; jamais en cas de `job_failed`. Sans `store_dir`,
  aucun fichier n'est écrit. `predict.py` recharge cet artefact.

### 3.5 LLM (`llm/`)

- **`LLMClient`** : client **agnostique** OpenAI (`gpt-4o`) / Anthropic
  (`claude-sonnet-4-5`), imports **paresseux** (le chemin déterministe ne charge
  jamais les SDK). **Budget par pipeline** lu/écrit dans le StateManager
  (`remaining_calls`, `_consume_one`) → `BudgetExceededException` si épuisé.
  Avec `--llm`, la clé du provider est lue depuis l'environnement ou `.env`
  avant tout calcul; une absence arrête le CLI sans émettre d'événement. Chaque
  tentative est d'abord tracée (`llm.call_attempted`), puis sa réponse réussie
  est tracée (`llm.call_logged`) avec tokens + **coût estimé**. Le prompt ne
  transporte que les métriques agrégées, la forme du jeu, le total de valeurs
  manquantes et le catalogue : jamais de valeur de ligne CSV ni de nom de colonne.
- **`ResponseValidator`** : parse la réponse JSON (`["a","b"]` ou
  `{"suggestions":[...]}`), **filtre contre le catalogue blanc**. Tout ce qui
  n'est pas exactement dans le catalogue (mauvaise casse, typo à une lettre,
  chaîne vide, nom inexistant) est **rejeté** et loggé (`llm.suggestions_rejected`).
- **`suggestion_catalog.json`** — catalogue autorisé :
  `log_transform_skewed_features`, `polynomial_features_degree_2`,
  `target_encoding_high_cardinality`, `lag_features_time_series`,
  `binning_continuous_features`, `xgboost_model`, `lightgbm_model`.

### 3.6 Memory (`memory/`)

- **`EventStore`** (`events.jsonl`) : append-only, un événement JSON par ligne.
  `get_all()`, `replay(pipeline_id)`.
- **`StateManager`** (`state.json`) : `{pipeline_id: état_final}`. Porte le
  compteur de budget LLM et le rapport final.
- **`ReferenceStore`** : persiste les snapshots de référence (dérive).
- **`replay.py`** — `replay_pipeline(pipeline_id, source)` : reconstruit la
  séquence chronologique d'un pipeline **en lecture seule** (ne ré-exécute rien).
  Distingue nettement **défaillance technique** (`job_failed` /
  `validation_failed`, avec étape + cause en clair) du **statut métier**
  (PASS/FAIL). Restitue aussi la dérive et les prompts/réponses LLM. Sortie
  structurée (`ReplayResult`) + texte lisible (`.text`).

### 3.7 Résilience LLM (dans `main.py`)

- `_OutageAwareLLM` enveloppe le client pour **observer** une coupure réseau que
  `planner.enhance` absorbe en interne. `_is_llm_outage` classe l'exception
  (réseau/API vs bug logiciel).
- Sur coupure : émet `llm.unavailable`, retombe sur le rapport déterministe,
  conclut proprement (`pipeline.concluded`, `reason=llm_unavailable_fallback`).
  **Le pipeline ne crashe jamais.**

---

## 4. La boucle de correction hybride (cœur du système)

`main.run_correction_loop(...)` ferme la boucle PEEM dans le cas non
déterministe. Tant que `AUC < seuil` **ET** budget LLM restant :

1. **(arrêt pré-appel)** exclut les suggestions déjà essayées ; s'il ne reste
   rien → arrêt **sans** consommer d'appel.
2. **appel LLM** via `planner.enhance` (voit le rapport *courant* + le catalogue
   filtré → corrige le bug du « 2ᵉ appel identique »).
   - **Garde-fou résilience** : si LLM injoignable → `llm.unavailable`, repli
     déterministe, arrêt propre.
3. **(arrêt post-appel)** si le LLM ne propose rien de nouveau/applicable →
   arrêt (appel déjà consommé), **sans** ré-exécuter.
4. **re-validation obligatoire** : le plan enrichi **doit repasser**
   `evaluator.validate_plan` avant tout ré-entraînement (l'Evaluator n'est
   **jamais** court-circuité).
5. **ré-entraînement** → `executor.run` → **ré-évaluation** → le nouvel état est
   réinjecté dans l'itération suivante.
6. `publish_suggestion_applied` trace l'effet mesuré (`auc_before → auc_after`).
7. **règle de non-dégradation** (2026-12-03) : si le score de CV du tour (AUC,
   AUC OvR macro ou R²) est **strictement inférieur** au meilleur score atteint
   jusque-là, les suggestions du tour sont **annulées** (retirées du jeu cumulé,
   événement `planner.suggestions_reverted`), elles ne sont plus proposées au
   LLM, et le tour suivant repart de la meilleure configuration. Une égalité
   n'est pas une dégradation. Si le dernier entraînement n'est pas le meilleur,
   la meilleure configuration est **re-validée** (`validate_plan`) puis
   **ré-exécutée** une fois avant le hold-out (ce n'est ni une itération ni un
   appel LLM) : le modèle exporté, la carte et le hold-out (mesuré une seule
   fois) correspondent toujours à la meilleure configuration. Le budget LLM ne
   change pas. Sans dégradation, rien ne change (console, carte, trace,
   `model.joblib`, codes de sortie). Cas réel couvert : multi-classes, AUC OvR
   macro 0,6466 → 0,6406 avec `target_encoding_high_cardinality`
   (`test_llm_loop_multiclass_target_encoding_then_booster`).

**Conditions d'arrêt** : AUC ≥ seuil (succès) · budget épuisé · plus de
suggestion à essayer · LLM ne propose rien de neuf · coupure LLM (repli).

Clôture explicite : `pipeline.concluded` avec `reason ∈ {auc_threshold_met,
test_threshold_not_met, no_correction_attempted, correction_loop_exhausted,
llm_unavailable_fallback}`. `no_correction_attempted` désigne un FAIL du chemin
CLI déterministe ; `correction_loop_exhausted` est réservé à une boucle hybride
réellement tentée. En cas de coupure LLM, `llm_unavailable_fallback` est prioritaire.

### 4.1 Verdict métier et hold-out

La **CV pilote la boucle** : un enrichissement éventuel est choisi après une
évaluation CV et repasse impérativement par l'Evaluator. Après la dernière
évaluation CV — et seulement alors — le meilleur modèle est ajusté une fois sur
le train et mesuré une fois sur le hold-out. Cette mesure ne relance jamais la
boucle de correction.

| Verdict | Condition | Code CLI |
|---|---|---|
| `PASS` | CV au seuil et, si le hold-out est disponible, test au seuil | 0 |
| `PASS_WITH_RESERVE` | CV au seuil mais hold-out disponible sous le seuil (`test_threshold_not_met`) | 2 |
| `FAIL` | CV sous le seuil, ou terminaison de la boucle sans atteindre le seuil | 1 |

La recommandation est `non_exploitable` lorsque l'AUC utilisable (test si
disponible, sinon CV) est inférieure à `0.6`; elle est `utilisable` pour un
`PASS`, et `prudence` dans les autres cas.

Les raisons terminales sont : `auc_threshold_met` (conditions de `PASS`
remplies), `test_threshold_not_met` (cas `PASS_WITH_RESERVE`),
`no_correction_attempted` (FAIL du chemin CLI déterministe),
`correction_loop_exhausted` (boucle hybride réellement tentée sans atteindre le
seuil) et `llm_unavailable_fallback` (coupure LLM observée par la boucle).

### 4.2 Classification multi-classes (`tabular_multiclass_v1`, ajoutée le 2026-12-02)

- **Choix explicite.** Le template `planner/templates/tabular_multiclass_v1.yaml`
  n'est choisi que si l'objectif contient un mot-clé multi-classes (par mot
  entier, après normalisation) : `multiclasse(s)`, `multi-classe(s)`,
  `multiclass`, `multi-class`, `plusieurs classes`, `multinomial(e)`. Il n'y a
  jamais de détection depuis les données. Ces mots ne sont jamais lus comme nom
  de cible. Un objectif contenant à la fois un mot multi-classes et
  `binaire`/`binary`/`oui non`/`yes no` est **rejeté** (`Ambiguous objective`,
  code 1, aucun événement). Le template binaire est inchangé.
- **Tâche dans le plan.** L'étape `clean` du template porte `task: multiclass`.
  L'adaptateur la lit dans `step.extra`, et l'Evaluator via `plan_task(plan)`
  (`planner/planner.py`). `validate_plan` refuse toute autre valeur de `task`
  (défaut-deny). Un plan sans `task` est binaire.
- **Bornes** (mode multi-classes uniquement) : 3 à `MAX_CLASSES = 10` classes, et
  chaque classe doit avoir au moins `MIN_CLASS_COUNT = 10` exemples (CV
  stratifiée à 5 plis). Hors de ces bornes, `job_failed` (étape `clean`) et
  code 1, avec les effectifs dans le message. Une cible à 2 classes avec le
  template multi-classes est refusée (« remove the keyword 'multiclasse' »). Une
  cible à 3 classes ou plus avec le template binaire est refusée avec
  l'indication d'ajouter `multiclasse`. Hold-out : même règle que le binaire
  (moins de 10 exemples d'une classe dans le test de 25 % → hold-out ignoré,
  raison tracée, verdict sur la CV seule).
- **Métriques** (`evaluator/multiclass_metrics.py`, partagé par l'Evaluator et
  l'adaptateur) : décision sur l'**AUC one-vs-rest macro**, avec le même seuil
  (0.75 du template, ou celui de l'objectif dans ]0.5, 1]), les mêmes verdicts
  `PASS`/`PASS_WITH_RESERVE`/`FAIL`, le même plancher 0.6 et les mêmes codes de
  sortie. En complément : F1 macro (argmax) et log-loss multi-classes, dans les
  champs `f1`/`log_loss` habituels. `auc_per_class` (AUC OvR par classe) est
  tracée dans `eval_done` et dans la carte.
- **Classe faible** (informatif, le verdict ne change pas) : une classe dont
  l'AUC OvR (test si mesuré, sinon CV) est inférieure à 0.6 déclenche un `WARNING`
  en console, une entrée dans `weak_classes` de la carte et un `[AVERTISSEMENT]`
  dans `predict.py`. Exemple : `classe C peu discriminée (AUC 0.55 < 0.6) malgré
  une AUC macro de 0.82`.
- **Boucle LLM** : inchangée. Catalogue compatible : `TargetEncoder` détecte seul
  `target_type="multiclass"` (scikit-learn 1.9.1) ; XGBoost et LightGBM détectent
  seuls le multi-classes. Seule différence dans le prompt : le libellé « AUC
  (one-vs-rest macro, multi-class) ».
- **Hors périmètre** : `FLAMLAdapter` refuse explicitement le mode multi-classes
  (il n'est pas sélectionné par le CLI). Le dashboard et le replay lisent `auc`
  sans changement.
- **Générateur** : `runs/multiclass/make_dataset.py` (cible `Categorie` ∈
  {Basique, Confort, Premium}, `--seed`, `--n-rows` ≥ 120, `--out`). Exemple :
  `python main.py "classification multiclasse cible Categorie" --data runs/multiclass/data.csv --store-dir runs/multiclass`.

### 4.3 Régression (`tabular_regression_v1`, ajoutée le 2026-12-02)

- **Choix explicite.** Le template est choisi seulement si l'objectif contient
  un mot de régression (mot entier, après normalisation) : `regression`
  (`régression`), `regresser`, `regressor`, `valeur(s) continue(s)`, `variable
  continue`, `cible continue`, `quantitative`, `quantitatif`. Les mots génériques
  (`prédire`, `prediction`, `predict`) sont neutres : seuls, ils choisissent le
  binaire, comme avant ; avec un mot de régression, la régression. Un mot de
  régression combiné à un mot explicite de classification (`classification`,
  `classer`, `binaire`, `binary`, `oui non`, `multiclasse`…, `auc`, `roc`,
  `logistic`, `logistique`) est **rejeté** (`Ambiguous objective`, code 1,
  aucun événement).
- **Régression logistique.** `logistic regression` et `régression logistique`
  désignent un modèle de classification : ces expressions sont retirées avant
  la recherche des mots de régression. `"logistic regression on csv"` et
  `"régression logistique sur le CSV"` gardent exactement leur plan binaire.
- **Seuil.** Le template fixe R² ≥ **0.5** (la clé YAML `min_auc_threshold`
  porte ici le seuil de R²). Un seuil lu dans l'objectif (`"R2 minimum 0,6"`,
  `"R² >= 0.7"`, `"seuil 0.3"`) doit être dans **]0, 1]** ; plus bas que 0.5, il
  est accepté avec l'avertissement `seuil abaissé par l'objectif`. Sans mot de
  régression, les bornes AUC ]0.5, 1] restent inchangées.
- **Cible et bornes** (régression seulement ; refus = `job_failed` à l'étape
  `clean`, code 1) : cible numérique (une cible texte ou booléenne est refusée,
  avec le conseil d'utiliser la classification) ; aucune valeur manquante ou
  infinie ; **plus de 10 valeurs distinctes** (sinon c'est une cible de
  classification : binaire pour 2 valeurs, multi-classes pour 3 à 10) ; au moins
  **50 lignes**. Hold-out aléatoire 75/25 (graine 42, sans stratification),
  ignoré si le test compte moins de **30 lignes** (raison
  `test_rows_below_30`, verdict sur la CV seule).
- **Évaluation.** `KFold(5, shuffle=True, random_state=42)`. Modèles de base :
  `Ridge(alpha=1.0)` et `RandomForestRegressor(100, random_state=42)` ; le
  meilleur R² de CV est retenu. Métriques (`evaluator/regression_metrics.py`) :
  **R²** (décision), RMSE et MAE (unité de la cible).
- **Verdict.** Mêmes verdicts, mêmes codes de sortie et **mêmes codes de
  reason** (`auc_threshold_met`, `test_threshold_not_met`, … : « métrique de
  décision au seuil »). Plancher : R² utilisable (test, sinon CV) **≤ 0** (pas
  mieux que la moyenne) → `non_exploitable`.
- **Double sens des champs `auc`.** En régression, `auc`, `auc_cv`,
  `auc_test`, `auc_before`/`auc_after` et `gap` portent le **R²** (score de
  décision), pour que le code du verdict, le replay et le dashboard restent
  inchangés. Chaque événement de régression qui porte ces champs porte aussi
  `metric: "r2"` et la valeur explicite (`r2`, `r2_cv`, `r2_test`,
  `r2_before`/`r2_after`). La console de `main.py` n'affiche jamais « AUC » en
  régression ; le résumé indique `reason=auc_threshold_met (métrique de décision
  : R²)`. Le replay et le dashboard lisent leur libellé dans
  `payload["metric"]` (« AUC » par défaut, « R² » si `metric = r2`).
- **Boucle LLM** : inchangée. Les 6 transformations applicables du catalogue
  ont été vérifiées en régression (`TargetEncoder` détecte seul
  `target_type="continuous"` ; `xgboost_model` / `lightgbm_model` deviennent
  XGBRegressor / LGBMRegressor, repli HistGradientBoostingRegressor). Aucune
  n'est exclue. Le prompt de régression affiche R², RMSE et MAE, sans valeurs ni
  noms de colonnes.
- **Hors périmètre.** `FLAMLAdapter` refuse la régression.
- **Générateur** : `runs/regression/make_dataset.py` (cible `Montant`,
  `--seed`, `--n-rows` ≥ 120, `--out`). Exemple :
  `python main.py "régression cible Montant" --data runs/regression/data.csv --store-dir runs/regression`.

---

## 5. Résultats obtenus (banc de validation — `runs/validation/results.json`)

Banc **isolé** (`scripts/run_validation.py`) : **20 pipelines** sur 4 catégories
de datasets + 1 run de résilience + 1 run de diagnostic. **Aucune clé API** :
le LLM est **mocké**.

**Définition de « réussite »** (cibles figées *avant* mesure) : un run est réussi
s'il se termine **de bout en bout sans défaillance technique** (`job_failed` /
`validation_failed`). `PASS` et `FAIL` métier sont **deux issues valides**.

### 5.1 Les 6 métriques mesurées vs cibles

| Métrique | Cible | Mesuré | Verdict |
|---|---|---|---|
| Taux de réussite sans intervention humaine | ≥ 95 % | **100 %** (20/20) | ✅ |
| Latence de planification P99 (objectif → plan validé) | < 1 s | **60.84 ms** | ✅ |
| Latence E2E déterministe P99 (hors LLM) | < 10 s | **2.024 s** (16 runs) | ✅ |
| Latence E2E déterministe max | < 10 s | **2.039 s** | ✅ |
| Taux de rejet des suggestions non conformes | 100 % | **100 %** (10/10) | ✅ |
| Résilience à la coupure LLM | Oui (binaire) | **Oui** (`llm.unavailable` émis, pas de crash) | ✅ |
| Diagnostic d'incident via replay | < 5 min | **cause restituée en clair instantanément** (replay 30.53 ms) | ✅ |

**Estimation (non mesurée en réel)** :

| | Cible | Mesuré |
|---|---|---|
| Coût LLM par pipeline | < 0,05 $ | **0,000500 $ (mock)** — *coût indicatif, non mesuré en conditions réelles* |

> Le coût est calculé sur des comptes de tokens **simulés**, étiqueté
> `type:"estimation"`, `cost_basis:"mock"`. Le champ `real_cost_usd: null` est
> le point d'extension prévu quand une clé API sera fournie. **Il n'est pas
> comptabilisé comme une métrique mesurée.**

Les mesures sont celles de l'instantané **commité** `runs/validation/results.json`
(`generated_at: 2026-11-01`) ; un passage normal du banc ne le réécrit pas
(voir §6.3). 20 runs sur l'environnement WSL documenté en §0. Le
P99 E2E est proche du maximum observé (2.024 s contre 2.039 s), ce qui est cohérent
avec un échantillon de 16 runs. Une P99 sur 20 runs ne constitue pas une latence
unique et stable : des relances précédentes, dans le même environnement, ont donné
47 à 96 ms pour la planification et 1.7 à 2.7 s pour l'E2E. Les valeurs de cette
table sont donc **celles de l'artefact**, à ne pas présenter comme des constantes.

### 5.2 Répartition des 20 runs

- **A — nominal apprenable** (8 runs, seeds 7…77) : déterministe, 0 LLM, **PASS**.
- **B — dirty** (5 runs, seeds 101…151) : valeurs manquantes + types incohérents
  + modalités inédites, **absorbés par le nettoyage déterministe** → **PASS**, 0 LLM.
- **C — drift** (3 runs, seeds 201…227) : dérive injectée sur `MonthlyCharges`
  et `tenure` → **dérive détectée** (`drift_detected=true`), pipeline poursuit,
  **PASS**, 0 LLM.
- **D — chemin LLM** (4 runs) :
  - `circles` (non linéaire, seeds 11/23) : baseline FAIL → **1 appel LLM** →
    suggestions non conformes rejetées (`svm_rbf`, typo) → **PASS**.
  - `noise` (non apprenable, seeds 301/313) : AUC ≈ 0,5 → **1 appel LLM** →
    toutes suggestions non conformes rejetées → **FAIL** métier (issue valide :
    aucune donnée apprenable, l'agent s'arrête proprement sur budget).

### 5.3 Ce que ces résultats démontrent

1. **Le chemin déterministe suffit dans 16/20 cas** (0 appel LLM, 0 coût).
2. **Robustesse** aux données sales (catégorie B toutes PASS).
3. **Observabilité de la dérive** (catégorie C).
4. **Sécurité du filtre LLM** : 10/10 suggestions non conformes rejetées, y
   compris des pièges structurels (casse, typo à une lettre, chaîne vide, doublon).
5. **Résilience** : coupure LLM tracée, pas de crash, repli déterministe.
6. **Diagnosticabilité** : une panne est rejouable et sa cause restituée en clair.

---

## 6. Comment lancer l'agent

> ⚠️ Environnement **Windows / PowerShell**. Se placer dans le dossier
> `developpement/`.

### 6.1 Installation et environnement

Les commandes Python documentées pour ce dépôt s'exécutent dans Ubuntu-24.04
sous WSL2 avec `/home/ubuntu/environnements/ignis/.venv-linux/bin/python`
(voir §0). Ne pas recréer ni modifier l'environnement pour lancer un exemple.

Clés API **optionnelles** (le chemin déterministe et le banc mocké n'en ont pas
besoin) :

```powershell
Copy-Item .env.example .env
# éditer .env : OPENAI_API_KEY=... et/ou ANTHROPIC_API_KEY=...
```

### 6.2 Lancer un pipeline (déterministe ou hybride borné)

```powershell
wsl -d Ubuntu-24.04 -u ubuntu -- bash -lc "cd '/mnt/c/Users/DELL/Documents/CURSUS UNIVERSITAIRE/STAGE/Projet_IGNIS/developpement' && /home/ubuntu/environnements/ignis/.venv-linux/bin/python main.py \"pipeline classification CSV\" --data chemin/vers/data.csv --target Fraude"
```

- `--target NAME` désigne la colonne cible (binaire, multi-classes §4.2 ou
  régression §4.3) ; son défaut est `Churn`.
  Les noms contenant espaces ou accents sont acceptés.
- L'objectif peut aussi porter la cible et le seuil d'AUC (voir §3.2) :

  ```powershell
  python main.py "prédire l'attrition des clients avec une AUC minimum de 0,8" --data runs/act1/data.csv
  python main.py "classification cible Fraude" --data chemin/vers/data.csv
  ```

  Priorité de la cible : `--target` explicite > cible lue dans l'objectif >
  `Churn` (conflit : `--target` gagne, `WARNING` sur stderr). Le seuil lu dans
  l'objectif remplace celui du template (0.75) ; s'il est plus bas, un `WARNING`
  « seuil abaissé par l'objectif » s'affiche. La console affiche l'objectif
  normalisé, les mots-clés reconnus, la source du seuil et la cible retenue avec
  sa source (`cli`, `objectif`, `template`, `defaut`).
- Un objectif non reconnu, un seuil hors `]0.5, 1]` ou ambigu, ou deux cibles
  différentes dans l'objectif → message explicite, code `1`, aucune exécution.
- Options : `--data PATH` (défaut `data.csv`), `--store-dir DIR` (où écrire
  `events.jsonl` / `state.json`, défaut dossier courant), `--target NAME` et
  `--llm {off,openai,anthropic}` (défaut `off`) ; `--positive-label`, `--reference`
  et `--halt-on-drift` sont décrites ci-dessous. Avec un provider, le CLI vérifie
  sa clé **et la présence du SDK** (`importlib.util.find_spec`, sans import) avant
  de planifier, annonce les seules données agrégées transmises, puis emploie
  `run_correction_loop` si la CV échoue. Sans clé ou sans SDK, il retourne `1` sans
  lire le CSV ni émettre d'événement de pipeline.
- `--positive-label VALEUR` (binaire seulement) : valeur de la cible retenue
  comme classe positive (`--positive-label Fraude` ; cible `0/1` :
  `--positive-label 0`). Sans l'option, la classe positive reste la dernière
  dans l'ordre alphabétique et tout est identique à avant (console, carte,
  trace, `model.joblib`). Une valeur absente de la cible (comparée en texte,
  sur la colonne `--target` ou lue dans l'objectif) → `job_failed` à l'étape
  `clean`, avant tout entraînement, message listant les deux valeurs
  observées, code `1`. En multi-classes ou en régression, l'option est refusée
  (code `1`). Avec l'option, la console affiche `Positive class   : Fraude
  (source: --positive-label)`.
  Effet de l'inversion (mesuré) : AUC identique (à 1 ulp près, ordre de
  sommation de `roc_auc_score`), log-loss identique (à 1e-9 près ; 1e-6 pour
  XGBoost, calcul en float32), probabilités = 1 − les anciennes ; **le F1
  change** (c'est le F1 de la classe choisie).
- Si la cible est absente, le message cite son nom et la liste des colonnes
  disponibles. Avec le template binaire, si elle n'a pas exactement deux classes,
  le message indique le nombre trouvé et conseille d'ajouter `multiclasse` pour
  3 classes ou plus (bornes multi-classes et régression : §4.2, §4.3). Ces deux
  cas retournent `1`.
- Sortie : affichage étape par étape (Planner → validation → exécution →
  évaluation) + résumé (`reason`, AUC CV, AUC test, recommandation,
  avertissements éventuels, meilleur modèle, appels LLM, latence).
- **Dérive des données (opt-in)** : `--reference REF.csv` compare `--data` à un CSV
  de référence (PSI) **après la validation du plan et avant l'entraînement**
  (« Step 2b »).
  - Colonnes surveillées : les numériques de la référence à au moins 10 valeurs
    distinctes, présentes et numériques dans `--data`, **jamais la cible
    résolue** (`--target` > objectif > `Churn`).
  - Une colonne à PSI ≥ 0,2 déclenche un `WARNING` sur stderr et
    `evaluator.drift_detected`, et la carte porte `drift_detected: true` et
    `drift_features` ; le run continue jusqu'au verdict.
  - `--halt-on-drift` ajoute l'arrêt avant entraînement si le PSI max est ≥ 0,3
    (`evaluator.drift_halt`, ni modèle ni carte, `state.json`
    `status: drift_halt`, **code 3**).
  - Chaque contrôle est tracé par `pipeline.drift_checked`, même sans dérive.
  - Code `1` avant l'entraînement si la référence est absente ou illisible, si
    aucune colonne surveillable n'est commune, ou si `--halt-on-drift` est donné
    sans `--reference`.
  - Sans `--reference`, rien n'est calculé et la carte garde
    `drift_detected: null`.

  ```powershell
  python main.py "pipeline churn CSV classification" --data courant.csv --reference reference.csv
  python main.py "pipeline churn CSV classification" --data courant.csv --reference reference.csv --halt-on-drift
  ```
- Codes de sortie : `0` (`PASS`), `2` (`PASS_WITH_RESERVE`), `1` (`FAIL` ou
  erreur d'exécution), `3` (arrêt préventif sur dérive, seulement avec
  `--halt-on-drift`).

Générer un jeu de données de démonstration :
```powershell
python runs/act1/make_dataset.py    # dataset churn apprenable
python runs/act2/make_dataset.py    # cercles concentriques (non linéaire, chemin LLM)
```

Les deux générateurs acceptent `--seed`, `--n-rows` et `--out` (aide :
`--help`). Sans argument, le CSV produit est identique octet pour octet à
l'historique.

| Script | `--seed` (défaut) | `--n-rows` (défaut) | `--out` (défaut, relatif au répertoire courant) |
|---|---|---|---|
| `runs/act1/make_dataset.py` | 7 | 800 | `runs/act1/data.csv` |
| `runs/act2/make_dataset.py` | 11 | 800 | `runs/act2/data.csv` |

```powershell
python runs/act1/make_dataset.py --seed 1 --n-rows 1000 --out runs/seed_check/1/data.csv
```

Contraintes (code de sortie `1`, **aucun fichier écrit**, message sur stderr) :
`--seed` doit être un entier dans `[0, 2^32-1]` ; `--n-rows` doit être un entier
d'au moins **80**, et chaque classe doit compter au moins **40** exemples dans
le jeu généré. Raison : le hold-out stratifié réserve 25 % au test et exige au
moins 10 exemples par classe (`MIN_TEST_PER_CLASS`), soit 10 / 0,25 = 40 par
classe. Pour l'acte 1, la répartition Yes/No dépend de la graine : elle est
vérifiée en mémoire avant l'écriture (ex. `--seed 0 --n-rows 80` →
`{'Yes': 44, 'No': 36}`, refusé). La forme historique `make_dataset.py <chemin>`
reste acceptée. Les fonctions Python `make_dataset(path, n, seed)` et
`make_circles_dataset(path, n, noise, seed)` gardent leur signature (le banc de
validation les appelle directement, sans ce contrôle CLI).

### 6.3 Lancer le banc de validation complet (20 runs, mock LLM)

```powershell
wsl -d Ubuntu-24.04 -u ubuntu -- bash -lc "cd '/mnt/c/Users/DELL/Documents/CURSUS UNIVERSITAIRE/STAGE/Projet_IGNIS/developpement' && /home/ubuntu/environnements/ignis/.venv-linux/bin/python scripts/run_validation.py"
```

Produit `results.json` + les traces des 20 runs (et des runs de résilience et
de diagnostic) + un tableau récapitulatif dans la console. **Idempotent** :
repart d'une trace vierge à chaque exécution.

- **Sans option**, la sortie va dans `runs/validation_local/` (ignoré par git,
  créé s'il n'existe pas) : `git status --short` est identique avant et après.
- `--out-dir DIR` : écrit dans `DIR`.
- `--update-reference` : réécrit **volontairement** l'instantané commité
  `runs/validation/` (source du tableau §5). À n'utiliser que pour rafraîchir
  la référence ; il faut alors committer `runs/validation/` et mettre à jour le
  tableau §5 avec les nouvelles valeurs. Les deux options sont exclusives.

Le contenu calculé (20 runs, graines, métriques, format de `results.json`) est
le même quel que soit le dossier ; seuls varient les latences, horodatages,
identifiants (`pipeline_id`) et chemins (`events_path`).

### 6.4 Injecter un incident / une dérive (démonstrations)

```powershell
python scripts/inject_incident.py   # panne : colonne cible absente → job_failed → replay diagnostique
python scripts/inject_drift.py      # dérive de données → drift_detected (PSI)
```

### 6.5 Dashboard de trace (visualisation)

```powershell
streamlit run dashboard/app.py
```

Interface **lecture seule** : renseigner un répertoire racine (ex. `runs/`),
le dashboard scanne récursivement les `events.jsonl` / `state.json`, liste les
pipelines et affiche pour chacun : plan exécuté, trajectoire de l'AUC,
corrections appliquées, appels LLM (prompt/réponse/suggestions retenues &
rejetées), dérive, timeline complète.

### 6.6 Exporter le modèle et prédire sur de nouveaux clients

Chaque run qui a entraîné un modèle (verdicts `PASS`, `PASS_WITH_RESERVE` et
`FAIL` ; jamais en cas de `job_failed`) écrit dans son `--store-dir`, à côté de
`model_card.json` :

- `model.joblib` — le `Pipeline` sklearn complet (prétraitement + modèle final),
  déjà ajusté sur le train, **sans** le jeu de données ;
- l'événement `executor.model_exported` (`model_file`, `sha256`, `size_bytes`),
  émis avant `pipeline.concluded`.

```powershell
# 1) produire un modèle
python main.py "pipeline churn CSV classification" --data runs/act1/data.csv --store-dir runs/export_check

# 2) scorer un client (JSON) ou un lot (JSON liste / CSV)
python predict.py --model runs/export_check/model.joblib --input runs/export_check/client_exemple.json
```

`predict.py` est **autonome et en lecture seule** (aucun module cœur modifié). Il
charge le `model_card.json` du même dossier, **vérifie le SHA-256** du fichier
(différence → erreur, code `1`, aucune prédiction), affiche d'abord le statut du
modèle (verdict, reason, recommandation, AUC CV/test), puis pour chaque ligne
`P(Yes) = 0.83 → Yes` (probabilité de la classe positive de la carte ; si la
carte porte `positive_class_source`, le statut affiche aussi `Classe positive :
Fraude (source : option --positive-label)`). La cible n'est pas requise en entrée (ignorée si
présente) ; une colonne manquante produit une erreur listant les colonnes
attendues (code `1`) ; les colonnes en trop sont ignorées avec un avertissement ;
les valeurs manquantes sont laissées au prétraitement.

Un verdict `PASS_WITH_RESERVE`, `FAIL` ou une recommandation `non_exploitable`
affiche un avertissement explicite (« modèle non exploitable : ne pas utiliser
pour décider ») tout en produisant la prédiction. Une version de scikit-learn
différente de celle de l'entraînement produit un avertissement, pas un échec.

> **Sécurité.** Un fichier `.joblib` est un *pickle* : `joblib.load` peut
> exécuter du code arbitraire. N'ouvrir que des `.joblib` produits par soi-même
> (ou d'une source totalement fiable). Cet avertissement figure dans l'aide de
> `predict.py` (`--help`).

---

## 7. Comment tester

État mesuré le 2026-12-03 en WSL2 : **971 tests passent hors `tests/campaign`**
(586 + 15 tests d'export de modèle et de `predict.py` + 28 tests de la CLI des
générateurs + 93 tests de reconnaissance de l'objectif + 76 tests de
classification multi-classes + 97 tests de régression + 10 tests d'exclusion de
la cible du drift + 21 tests de `--positive-label` + 4 tests du dossier de
sortie du banc + 6 tests de concurrence de `StateManager` + 21 tests du
contrôle de dérive opt-in du CLI, `tests/integration/test_cli_drift.py` +
4 tests de graine du `TargetEncoder`, `tests/unit/test_target_encoder_seed.py` et
`tests/integration/test_target_encoder_seed_cli.py` + 10 tests de la règle de
non-dégradation de la boucle LLM, `tests/integration/test_revert_degrading_suggestion.py`).
La campagne contient **12 tests, tous verts** (2026-12-03) ; W1 à W6 sont
corrigés (voir `docs/RAPPORT_TESTS.md` §8) ; elle est
séparée de la suite nominale. Les répertoires restent `tests/unit/`,
`tests/integration/` et `tests/security/`.

```powershell
# Toute la suite
pytest

# Par catégorie
pytest tests/unit
pytest tests/integration
pytest tests/security          # tests adversariaux (rejet des suggestions non conformes)

# Un fichier / un test précis
pytest tests/unit/test_evaluator.py
pytest tests/unit/test_psi.py::<nom_du_test>

# Verbeux
pytest -v
```

Répartition indicative :

| Fichier | Tests | Couvre |
|---|---|---|
| `security/test_adversarial.py` | 94 | injections non conformes |
| `unit/test_objective_parsing.py` | 80 | reconnaissance de l'objectif (normalisation, synonymes, seuil, cible) |
| `unit/test_regression.py` | 73 | régression : template, bornes, métriques R²/RMSE/MAE |
| `unit/test_multiclass.py` | 50 | multi-classes : template, bornes, AUC OvR macro |
| `unit/test_response_validator.py` | 43 | filtrage catalogue, rejets |
| `unit/test_llm_client.py` | 40 | budget, coût, providers |
| `unit/test_evaluator.py` | 38 | validation plan, métriques |
| `integration/test_hybrid_mode.py` | 38 | boucle de correction complète |
| `unit/test_replay.py` | 37 | reconstruction de trace |
| `unit/test_executor.py` | 36 | dispatch, job_failed |
| `unit/test_planner.py` | 28 | matching, défaut-deny |
| `integration/test_dataset_generators.py` | 28 | CLI des générateurs (`--seed`, `--n-rows`, `--out`) |
| `unit/test_template_loader.py` | 24 | chargement YAML |
| `unit/test_memory.py` | 21 | EventStore / StateManager |
| `unit/test_state_manager_concurrency.py` | 6 | W2 : processus et instances concurrents, écriture atomique, format, corruption |
| `integration/test_full_pipeline.py` | 20 | E2E déterministe |
| `integration/test_correction_loop.py` | 16 | conditions d'arrêt |
| `unit/test_psi.py` / `test_drift_detection.py` | 14 / 12 | dérive |
| `unit/test_drift_target_exclusion.py` | 10 | cible exclue du drift |
| `integration/test_cli_drift.py` | 21 | dérive CLI opt-in : `--reference`, `--halt-on-drift` (code 3), cible jamais surveillée, refus code 1, replay/dashboard |
| `integration/test_positive_label.py` | 21 | `--positive-label` : inversion, refus, cible 0/1, cohérence `--target`, `predict.py` |
| `integration/test_multiclass_pipeline.py` / `test_multiclass_generator.py` | 15 / 11 | multi-classes de bout en bout, générateur |
| `integration/test_regression_pipeline.py` / `test_regression_generator.py` | 13 / 11 | régression de bout en bout, générateur |
| `integration/test_objective_cli.py` | 13 | objectif via le CLI |
| `unit/test_event_bus.py` | 13 | pub/sub |
| `integration/test_drift_incident.py` / `test_incident_replay.py` | 9 / 9 | scénarios |
| `integration/test_run_validation.py` / `test_validation_suite.py` | 12 / 8 | banc (dont dossier de sortie) |
| `integration/test_resilience.py` | 6 | coupure LLM |
| `integration/test_adversarial.py` | 5 | injections E2E |
| `unit/test_sklearn_adapter_enrichments.py` | 11 | idempotence enrichissements |
| `unit/test_target_encoder_seed.py` / `integration/test_target_encoder_seed_cli.py` | 3 / 1 | `TargetEncoder` figé : deux runs identiques avec la suggestion → mêmes encodages, AUC/R², `model_sha256` (binaire, multi-classes, régression ; CLI binaire) |
| `unit/test_holdout_verdict.py` | 15 | split, hold-out, verdict, avertissement et code de sortie |
| `integration/test_configurable_target.py` | 9 | `--target`, mapping, erreurs et adaptateur FLAML |
| `unit/test_codegen_fallback.py` | 15 | fallback code-gen borné (`code_guard`) |
| `unit/test_flaml_adapter.py` | 6 | adaptateur FLAML (non sélectionné par le CLI) |
| `integration/test_cli_llm.py` | 11 | activation LLM via le CLI (clients simulés) |
| `integration/test_revert_degrading_suggestion.py` | 10 | règle de non-dégradation de la boucle LLM (binaire, multi-classes, régression ; annulation, égalité, sans dégradation) |
| `integration/test_model_export.py` | 8 | export `model.joblib`, champs de carte, `model_exported`, hybride, FAIL/réserve |
| `integration/test_predict_cli.py` | 7 | `predict.py` : JSON/CSV, SHA-256, avertissements de verdict/version |
| `campaign/test_campaign_weaknesses.py` | 12 | campagne W1–W6 (hors suite nominale) |

Les nombres sont des tests **collectés** par `pytest --collect-only -q`
(WSL2, 2026-12-03 ; la paramétrisation est comptée). Total : **46 fichiers,
983 tests** (575 unit, 302 integration, 94 security, 12 campagne), soit 971
hors campagne ; les 15 tests d'export et de `predict.py` sont comptés dans
`integration`.

---

## 8. Limites connues & perspectives (assumées, tracées)

Ces points sont **identifiés et documentés** (voir `LIMITATIONS.md`). Parmi les
points **W1–W6** issus de la campagne, **W1, W3, W4, W5 et W6 sont corrigés**
(vérifiés par exécution le 2026-11-30) ; **W2 (concurrence de `StateManager`)
est corrigé depuis le 2026-12-03** (voir `docs/RAPPORT_TESTS.md` §8), détaillé
dans `LIMITATIONS.md` §7.2.

1. **W1/W5 corrigés — erreurs LLM et réponses invalides.** `planner.enhance`
   englobe désormais la validation dans un `try` qui attrape
   `InvalidLLMResponseException` (y compris une réponse non-chaîne convertie par
   le validateur) : l'appel reste comptabilisé (`llm.call_logged`
   porte la réponse brute), `planner.llm_enhance_error`
   (`stage=validate_response`, `fallback=deterministic`) est émis, aucune
   suggestion n'est appliquée et la boucle conclut proprement
   (`correction_loop_exhausted` si la CV reste sous le seuil). `_is_llm_outage`
   classe par **type** ( `ConnectionError`/`TimeoutError` par `isinstance`,
   exceptions SDK/HTTP par couple module+classe exact, sans import) : un bug
   interne nommé comme une panne n'est plus pris pour une coupure. Une exception
   non réseau pendant l'appel est tracée séparément (`llm.internal_error`) et la
   boucle s'arrête sans la déguiser en `llm.unavailable`. Trois runs réels à
   client simulé sont conservés sous `runs/w1_w5_proofs/` (prose non JSON,
   coupure réseau, `TypeError` interne).
2. **Coût LLM = estimation (mock)**, jamais mesuré en réel (pas de clé API).
   Étiqueté sans ambiguïté ; `real_cost_usd: null` = point d'extension.
3. **Dérive : PSI seulement, KS non implémenté** (point d'extension commenté,
   aucune fabrication).
4. **Dérive câblée dans le CLI en opt-in** (`--reference`, `--halt-on-drift`,
   voir §6.2), avec ses événements persistés. Ce qui reste (`LIMITATIONS.md` §4) :
   - la référence est fournie à la main, sans snapshot automatique d'un run à
     l'autre ;
   - seules les colonnes numériques non dégénérées sont surveillées ;
   - la comparaison porte sur le fichier entier avant le split ;
   - les seuils 0,2 et 0,3 sont fixes.
5. **Périmètre : trois templates** (`tabular_classification_v1` binaire,
   `tabular_multiclass_v1` multi-classes, voir §4.2, et `tabular_regression_v1`,
   voir §4.3 ; les deux derniers ne sont choisis que par un mot-clé explicite).
   Tout objectif
   hors périmètre est **rejeté proprement** (défaut-deny voulu). Étendre =
   ajouter des templates.
6. **Boosters optionnels** : les suggestions utilisent XGBoost ou LightGBM quand
   ces bibliothèques sont installées, sinon le repli est
   `HistGradientBoostingClassifier`. Le résultat dépend donc des dépendances
   disponibles, tout en restant sans crash.
7. **Providers CLI limités** : la boucle LLM est activable depuis le CLI par
   `--llm openai` ou `--llm anthropic`, avec budget du plan et validation stricte;
   `--llm off` conserve le chemin déterministe. FLAML n'est pas sélectionnable
   depuis le CLI. **Les SDK `openai` / `anthropic` ne sont pas des dépendances du
   projet** (`requirements.txt`) et ne sont pas installés dans l'environnement WSL
   documenté en §0. Depuis le 2026-11-29, le CLI **détecte leur absence avant tout
   calcul** : juste après le contrôle de la clé, `importlib.util.find_spec` est
   appelé (sans importer le SDK) ; s'il est absent, le CLI affiche le nom du SDK et
   la commande `pip install <sdk>`, puis retourne `1` sans lire le CSV, sans
   émettre d'événement et sans créer de dossier de trace. Un client injecté (tests)
   court-circuite ce contrôle comme celui de la clé. Le cas résiduel — SDK installé
   mais import/appel en échec — reste absorbé par `planner.enhance` ; la boucle
   distingue désormais la coupure réseau (`llm.unavailable`) de l'erreur interne
   (`llm.internal_error`) et conclut sans crash. Le budget n'est consommé
   qu'après une réponse fournisseur réussie.
8. **Matching Planner encore permissif** : les mots-clés historiques sont
   appariés par mot entier (`"broccoli recipe"` est rejeté), mais un seul mot
   comme `csv` suffit encore (`"supprime mon fichier csv"` est accepté et lance
   le pipeline ML, rien d'autre). Voir `LIMITATIONS.md` §5.
9. **Sémantique de la classe positive** : par défaut, `LabelEncoder` fixe la
   classe positive à l'ordre alphabétique (encodée `1`). Depuis le 2026-12-02,
   `--positive-label VALEUR` (CLI, binaire seulement) permet de la choisir ; la
   lecture de la classe positive dans l'objectif en langage naturel n'existe
   pas. La source n'est notée que dans la carte (`positive_class_source`), pas
   dans les événements (qui portent le mapping inversé via `target_classes`).
10. **Données hors entraînement** : le profilage couvre le dataset complet avant
    split. Cette limite est distincte de la matrice `X` utilisée par
    l'adaptateur, dont la cible est retirée. La partie drift est réglée : avec
    `target_col`, `build_reference_snapshot` et `detect_drift` n'incluent jamais
    la cible (retrait avec `UserWarning` si elle est passée explicitement), voir
    `LIMITATIONS.md` §4.
11. **Réserve démontrée sur données fabriquées** : `PASS_WITH_RESERVE` est
    couvert par `runs/holdout_reserve_check`, avec CV à 1.0 et AUC test à 0.0 ;
    ce n'est pas une démonstration sur données réelles.
12. **Campagne de faiblesses** : `tests/campaign` donne **12 réussites,
    0 échec** (2026-12-03) ; W1 à W6 sont corrigés.
13. **Modèle exporté entraîné sur 75 % des données** : `model.joblib` est le
    `Pipeline` final ajusté sur la partition d'entraînement (le hold-out de 25 %
    n'est jamais utilisé pour l'ajustement). Quand le hold-out est ignoré (petit
    jeu), la partition d'entraînement est le jeu complet. Le modèle exporté n'est
    donc pas ré-entraîné sur 100 % des données après la mesure.
14. **Classe positive par défaut = ordre alphabétique** : sans option,
    `LabelEncoder` encode `1` la dernière classe dans l'ordre trié des libellés
    (pour `{good, bad}`, c'est `good`). `--positive-label bad` en fait un choix
    métier explicite ; le F1 affiché devient alors celui de `bad`, l'AUC et la
    log-loss ne changent pas.
15. **Compatibilité liée à scikit-learn** : `model.joblib` est un *pickle* de
    `Pipeline`. Il est relu avec la version installée ; une version différente de
    `sklearn_version` (carte) produit un avertissement, pas une garantie. Un
    `.joblib` peut aussi exécuter du code au chargement : n'ouvrir que des
    fichiers produits par soi-même.
16. **Écriture concurrente de l'état (W2, corrigé le 2026-12-03)** :
    `StateManager` sérialise lecture-modification-écriture (verrou de thread +
    verrou de fichier `state.json.lock`, `fcntl`/`msvcrt`) et écrit de façon
    atomique (`os.replace`). Limites résiduelles : `state.json.lock` reste sur
    disque (ignoré par git), la branche Windows n'a pas été exécutée, pas de
    `fsync`, et `model.joblib`/`model_card.json` ne sont pas protégés contre
    deux runs simultanés sur le même `--store-dir` (voir `LIMITATIONS.md` §7.2).

---

## 9. Glossaire des événements (types tracés dans `events.jsonl`)

| Événement | Source | Champs et signification |
|---|---|---|
| `planner.plan_created` | planner | plan produit : `template`, `objective` (brut), `steps`, `constraints` ; `objective_normalized`, `matched_keywords`, `threshold {value, source}` (`objectif`/`template`), `threshold_warning` (texte si le seuil de l'objectif est inférieur à celui du template, sinon `null`), `target {value, source, conflict}` (`cli`/`objectif`/`defaut`). Les mêmes informations figurent dans `model_card.json` sous `objective_resolution`. |
| `evaluator.validation_passed` / `_failed` | evaluator | validation structurelle du plan |
| `executor.job_started` | executor | début d'exécution : `pipeline_id`, `target` |
| `executor.job_completed` | executor | succès : `pipeline_id`, `target`, `target_classes`, `best_model`, `models` (AUC/log-loss par modèle) |
| `executor.job_failed` | executor | échec : `pipeline_id`, `target`, `target_classes: null`, `step`, `action`, `error` |
| `evaluator.eval_done` | evaluator | CV : `pipeline_id`, `target`, `target_classes`, `status`, `auc`, `f1`, `log_loss`, `threshold`. En multi-classes seulement, en plus : `task: multiclass`, `auc_metric: roc_auc_ovr_macro`, `auc_per_class` (`auc` = AUC OvR macro, `f1` = F1 macro). |
| `evaluator.test_eval_done` | evaluator | mesure unique après la dernière CV et la boucle : `pipeline_id`, `auc_cv`, `auc_test`, `f1_test`, `logloss_test`, `train_size`, `test_size`, `holdout_skipped`, `holdout_reason`, `gap`. Cet événement ne porte pas actuellement `target`. En multi-classes seulement, en plus : `task`, `auc_metric`, `auc_per_class_test`. |
| `evaluator.drift_detected` / `drift_halt` | evaluator | dérive PSI (alerte / suspension) : `pipeline_id`, `features`, `psi`, `threshold` (ou `halt_threshold`), `max_feature`, `max_psi`. Persistés par le CLI depuis le 2026-12-03, publiés seulement avec `--reference` (`drift_halt` : seulement avec `--halt-on-drift`). |
| `pipeline.drift_checked` | orchestrator | un par contrôle de dérive CLI (`--reference`), même sans dérive : `drift_detected`, `features`, `max_feature`, `max_psi`, `psi`, `monitored`, `excluded`, `missing`, `target_col`, `threshold`, `halt_on_drift`, `halt_threshold`, `halted`, `reference`. |
| `planner.llm_call_requested` | planner | intention d'appel LLM (avant budget) |
| `planner.llm_enhance_error` | planner | réponse LLM invalide (`stage=validate_response`) ; `error`, `fallback=deterministic` (W1) |
| `llm.call_attempted` | llm | tentative persistée avant que le SDK fournisseur traite le prompt (`provider`, prompt, plafond de tokens) |
| `llm.call_logged` | llm | appel effectué (tokens, coût estimé, prompt, réponse brute) |
| `llm.suggestions_rejected` | response_validator | suggestions hors catalogue rejetées |
| `planner.llm_suggestions_validated` | planner | suggestions retenues |
| `planner.suggestion_applied` | planner | correction appliquée + effet (auc_before→after) |
| `planner.suggestions_reverted` | planner | **seulement** si le tour dégrade la CV (strictement sous le meilleur score) : `reverted`, `score_before`, `score_after`, `best_score`, `applied_cumulative` (retenues), `threshold` (+ `metric: "r2"` en régression) |
| `llm.unavailable` | llm | coupure réseau/API **classée par type** (repli déterministe) |
| `llm.internal_error` | llm | erreur non réseau pendant l'appel LLM (bug logiciel), tracée distinctement et **jamais** déguisée en panne (W5) |
| `llm.codegen_proposed` | llm (`codegen_fallback`) | proposition de code reçue (longueur, contexte) — démo non câblée au CLI |
| `llm.codegen_rejected` | llm (`codegen_fallback`) | code refusé par la politique statique de `code_guard` (violations listées) |
| `llm.codegen_error` | llm (`codegen_fallback`) | code accepté mais en échec à l'exécution (namespace restreint) |
| `llm.codegen_applied` | llm (`codegen_fallback`) | code accepté et exécuté, feature valide produite |
| `executor.model_exported` | executor | modèle final exporté : `pipeline_id`, `model_file` (`model.joblib`), `sha256`, `size_bytes`. Émis **avant** `pipeline.concluded`. |
| `pipeline.concluded` | orchestrator | clôture : `pipeline_id`, `verdict`, `business_status` (compatibilité replay), `target`, `target_classes`, `reason`, `auc_cv`, `auc_test`, `recommendation`, `llm_calls`, `holdout_skipped`, `holdout_reason`, `best_model`, `gap`. En multi-classes seulement, en plus : `task`, `weak_classes`. |

`target_classes` est le mapping sérialisable `{classe: code}` fourni par
`LabelEncoder` (codes `0/1` en binaire, où `1` désigne la classe positive,
inversés si `--positive-label` désigne la classe alphabétiquement première ;
`0..K-1` en multi-classes, sans classe positive ; `null` en régression). Les
consommateurs de replay et dashboard lisent les événements sans dépendre de ces
champs ajoutés.

**Double sens des champs `auc*` (régression).** Dans un run de régression,
`auc` (`eval_done`, `llm_call_requested`), `auc_cv`/`auc_test`/`gap`
(`test_eval_done`, `pipeline.concluded`) et `auc_before`/`auc_after`/`delta_auc`
(`suggestion_applied`) portent le **R²**, score de décision. Ces événements
portent alors aussi `metric: "r2"`, `task: "regression"` (sauf
`llm_call_requested` et `suggestion_applied`, qui portent `metric`) et la valeur
explicite : `r2`, `rmse`, `mae` (`eval_done`) ; `r2_cv`, `r2_test`, `rmse_*`,
`mae_*` (`test_eval_done`, `pipeline.concluded`) ; `r2` (`llm_call_requested`) ;
`r2_before`, `r2_after` (`suggestion_applied`). `plan_created` porte `metric:
"r2"` (`constraints.min_auc_threshold` = seuil de R²) et `job_completed` porte
`metric: "r2"` avec `{r2, rmse, mae}` par modèle. Sans champ `metric`, un
événement est de classification et `auc` est une AUC. Le replay et le dashboard
affichent le libellé correspondant (« AUC » par défaut, « R² » si
`metric = r2`).

### 9.1 `model_card.json`

Une carte réelle contient les champs suivants :

| Champ | Description |
|---|---|
| `pipeline_id` | identifiant du pipeline. |
| `verdict`, `reason`, `recommendation` | conclusion métier, sa cause et l'usage recommandé. |
| `target` | nom de la colonne cible effectivement utilisée. |
| `target_classes` | mapping `LabelEncoder` classe → `0/1`; `1` est la classe positive, selon l'ordre alphabétique ou `--positive-label`. |
| `auc_cv`, `auc_test`, `f1_test`, `logloss_test` | métriques CV et hold-out (`null` si hold-out ignoré). |
| `train_size`, `test_size`, `holdout_skipped` | tailles réellement évaluées et état du hold-out. |
| `best_model`, `llm_calls`, `suggestions_appliquees` | modèle retenu et historique de correction (`suggestions_appliquees` : suggestions **retenues** seulement). |
| `suggestions_annulees` | **seulement** si une suggestion a dégradé la CV et a été annulée (triées). Absent sinon. |
| `drift_detected`, `seuil`, `random_state` | état de dérive, seuil AUC et seed. `drift_detected` vaut `null` sans `--reference`, `true` ou `false` avec. |
| `drift_features` | **seulement avec `--reference`** : colonnes à PSI ≥ 0,2, triées (`[]` si aucune dérive). Absent sinon. |
| `model_file` | nom du fichier exporté (`model.joblib`), dans le même dossier que la carte. |
| `model_sha256` | SHA-256 du fichier `model.joblib`, vérifié par `predict.py` avant toute prédiction. |
| `sklearn_version` | version de scikit-learn utilisée pour l'entraînement (comparée à celle de l'inférence). |
| `feature_columns` | schéma d'entrée : liste `{name, kind}` avec `kind ∈ {numeric, categorical}`, dans l'ordre attendu par le `Pipeline`. |
| `positive_class` | libellé d'origine de la classe encodée `1` (déduit de `target_classes`), utilisé par `predict.py` pour afficher `P(libellé)`. **Binaire seulement** : absent en multi-classes. |
| `positive_class_source` | **présent seulement si `--positive-label` a été donné**, valeur `"cli"`. Absent = défaut (ordre alphabétique) : une carte sans l'option reste identique octet pour octet. |

**Champs ajoutés en multi-classes seulement** (une carte binaire ne les contient
pas) : `task` (`multiclass_classification`), `classes` (libellés dans l'ordre des
colonnes de `predict_proba`), `auc_metric` (`roc_auc_ovr_macro`),
`auc_per_class_cv`, `auc_per_class_test` (`null` si le hold-out est ignoré),
`weak_classes` (`[{classe, auc}]`, AUC OvR < 0.6 ; liste vide sinon) et
`weak_classes_floor` (0.6). `predict.py` affiche alors, pour chaque ligne,
`P(Basique) = 0.80 | P(Confort) = 0.15 | P(Premium) = 0.05 → Basique` (classe
prédite = argmax ; en cas d'égalité, la première dans l'ordre de `classes`).

**Carte de régression** : elle ne contient ni `target_classes`, ni `auc_cv`,
`auc_test`, `f1_test`, `logloss_test`, ni `positive_class`/`classes`. Elle
porte `task` (`regression`), `metric` (`r2`), `r2_cv`, `r2_test`, `rmse_cv`,
`rmse_test`, `mae_cv`, `mae_test` (`null` en test si le hold-out est ignoré),
`r2_floor_non_exploitable` (0.0) et `target_stats` (`min`, `max`, `mean`,
`std` de la cible d'entraînement), plus les champs communs (verdict, reason,
seuil, export, `feature_columns`). `predict.py` affiche R², RMSE et MAE dans le
statut, puis `ligne i : valeur prédite = 123.40`, et un `[AVERTISSEMENT]` si la
valeur sort de `[min, max]` d'entraînement (extrapolation).

Exemple réel d'un run avec `--target Fraude` : `target` vaut `Fraude` et
`target_classes` vaut `{ "No": 0, "Yes": 1 }`. Son hold-out était ignoré car
le petit jeu synthétique ne fournissait pas 10 exemples par classe dans le test ;
les métriques de test y sont donc `null`.

---

## 10. Conventions à respecter (règles du projet)

- Chaque composant communique **UNIQUEMENT** via l'EventBus.
- **Aucune action** système sans **validation préalable** de l'Evaluator.
- **Tout appel LLM** doit être **loggé dans la Memory** avant traitement.
- Les templates de pipelines sont des fichiers **YAML** dans `planner/templates/`.
- Le plan enrichi ne **court-circuite jamais** l'Evaluator (re-validation
  obligatoire avant tout ré-entraînement).
- Les scripts d'observabilité (`scripts/`, `dashboard/`, `memory/replay.py`) sont
  **strictement en lecture seule** : ils ne touchent aucun module cœur.

---

## Annexe A — Exemples concrets (sorties réelles)

> Extraits **réellement produits** par le code (non reconstitués).

### A.1 Sortie console d'un run déterministe

Commande :
```powershell
python main.py "pipeline churn CSV classification" --data runs/act1/data.csv --store-dir runs/doc_check_a1
```

Sortie :
```
────────────────────────────────────────────────────────────
  Step 1 — Planner
────────────────────────────────────────────────────────────
  [OK]  Template matched : tabular_classification_v1
  [OK]  Pipeline ID      : fc4bc2c3-06f2-4f6a-979c-09d63ee933a5
        Steps (6)        : load_data → profile → clean → train_baseline → evaluate → report
        Max LLM calls    : 2
        Min AUC threshold: 0.75

────────────────────────────────────────────────────────────
  Step 2 — Evaluator: validate_plan
────────────────────────────────────────────────────────────
  [OK]  Plan structure is valid — all constraints coherent

────────────────────────────────────────────────────────────
  Step 3 — Executor: run
────────────────────────────────────────────────────────────
  [OK]  Execution succeeded  (2 model(s) trained)
          LogisticRegression        AUC=0.8390  log-loss=0.4960 ← best
          RandomForest              AUC=0.7755  log-loss=0.6865

────────────────────────────────────────────────────────────
  Step 4 — Evaluator: evaluate_result
────────────────────────────────────────────────────────────
  [OK]  AUC      : 0.8390  (threshold: 0.75)
  [OK]  F1       : 0.7413
  [OK]  Log-loss : 0.4960

────────────────────────────────────────────────────────────
  Summary
────────────────────────────────────────────────────────────
  [PASS] reason=auc_threshold_met
        AUC CV          : 0.8390
        AUC test        : 0.8599
        Best model      : LogisticRegression
        LLM calls       : 0   (cost: $0.00)
        Events persisted: 7
        Elapsed         : 1.98s
```

→ **Ce run réel termine en `PASS` avec 7 événements persistés.** Il ne contient
ni ligne `Recommendation` ni avertissement : ces lignes ne sont affichées que
pour les verdicts `PASS_WITH_RESERVE` ou `FAIL`, ou quand le hold-out est ignoré.

### A.2 Trace `events.jsonl` — 1 ligne brute

Chaque ligne du fichier est un événement JSON complet (append-only). Exemple
d'un `planner.plan_created` :

```json
{
  "id": "26d25f39-ba6c-4b2e-9e1a-728af6223c79",
  "type": "planner.plan_created",
  "source": "planner",
  "payload": {
    "pipeline_id": "dc5b8877-f62d-4d8b-a9f6-b13df52d2b9c",
    "template": "tabular_classification_v1",
    "objective": "tabular classification pipeline on a churn CSV dataset",
    "steps": ["load_data", "profile", "clean", "train_baseline", "evaluate", "report"],
    "constraints": { "max_llm_calls": 2, "min_auc_threshold": 0.75 },
    "objective_normalized": "tabular classification pipeline on a churn csv dataset",
    "matched_keywords": ["classification", "tabular", "csv", "churn"],
    "threshold": { "value": 0.75, "source": "template" },
    "target": { "value": "Churn", "source": "defaut", "conflict": null }
  },
  "timestamp": "2026-06-30T23:06:38.602002+00:00"
}
```

### A.3 Séquence d'événements — run déterministe (7 événements)

```
planner.plan_created          (planner)
evaluator.validation_passed   (evaluator)
executor.job_started          (executor)
executor.job_completed        (executor)
evaluator.eval_done           (evaluator)   → status=PASS
evaluator.test_eval_done      (evaluator)   → auc_cv=0.8390, auc_test=0.8599
pipeline.concluded            (orchestrator)→ verdict=PASS, reason=auc_threshold_met
```

### A.4 Chemin LLM hybride — mesure hold-out disponible

Le run `runs/circles_holdout_check` est un jeu de cercles synthétique avec LLM
mocké : après une correction validée et revalidée, il mesure **AUC CV 0.9774** et
**AUC test 0.9812**, puis conclut `PASS` avec `reason=auc_threshold_met` et un
appel LLM. La trace démontre la séquence : `eval_done` CV, re-validation du plan
enrichi, nouvel `eval_done`, un unique `evaluator.test_eval_done`, puis
`pipeline.concluded`.

Une suggestion hors catalogue reste rejetée avant application ; l'Evaluator n'est
jamais court-circuité. Les valeurs de CV et de test sont distinctes : le test est
mesuré après la boucle, et ne déclenche pas de nouvelle correction.

### A.5 Séquence d'événements — résilience à la coupure LLM (run réel `run_resilience`)

Même dataset non linéaire, mais cette fois le **client LLM lève une erreur réseau**
(`ConnectionError` simulée). L'agent ne tente pas la correction, trace la coupure,
retombe sur le rapport déterministe et **conclut proprement sans crasher**.

```
planner.plan_created                (planner)
evaluator.validation_passed         (evaluator)
executor.job_started                (executor)
executor.job_completed              (executor)
evaluator.eval_done                 (evaluator)   → status=FAIL
planner.llm_call_requested          (planner)     ← intention d'appel (avant budget)
llm.unavailable                     (llm)         → error="ConnectionError: simulated LLM API outage",
                                                    stage=enhance, fallback=deterministic
pipeline.concluded                  (orchestrator)→ business=FAIL  llm_calls=0  reason=llm_unavailable_fallback
```

**Ce que cette trace démontre :**
- La coupure est **détectée et tracée** (`llm.unavailable`) avec sa cause et le
  fait qu'un repli déterministe est enclenché (`fallback=deterministic`).
- **`llm_calls=0`** : aucun appel n'est comptabilisé (la coupure survient *avant*
  toute consommation de budget) — pas de faux coût.
- La trace se termine sur une **issue métier** (`business=FAIL`), pas sur la seule
  détection de panne : le pipeline conclut proprement (`reason=llm_unavailable_fallback`).
- **Aucun crash** : la résilience est une propriété observable de l'agent.

### A.6 Séquence d'événements — détection de dérive PSI (run `run_14_drift_201`)

Dataset **dérivé** : `MonthlyCharges` et `tenure` sont décalés par rapport à une
référence persistée. La dérive est calculée **en amont de l'entraînement** ;
politique par défaut **alerter & continuer**. Les chiffres de cette annexe ont
été mesurés **avant l'introduction du hold-out** ; aucun run de dérive actuel
avec carte/événement de hold-out n'est ici revendiqué.

```
planner.plan_created                (planner)
evaluator.validation_passed         (evaluator)
evaluator.drift_detected            (evaluator)   → features=['MonthlyCharges', 'tenure'],
                                                    max=tenure PSI=4.2279 (seuil 0.2),
                                                    psi={'MonthlyCharges': 2.3418, 'tenure': 4.2279}
executor.job_started                (executor)    ← l'entraînement démarre APRÈS la détection
executor.job_completed              (executor)
evaluator.eval_done                 (evaluator)   → status=PASS (mesure avant hold-out)
```

**Ce que cette trace démontre :**
- La dérive est détectée **avant l'entraînement** (`drift_detected` précède
  `job_started`) : c'est une validation des **données entrantes**, pas des résultats.
- Le PSI est **par feature** et comparé au seuil d'alerte 0.2 ; ici les deux
  features dépassent largement (2.34 et 4.23) → dérive signalée.
- Politique **alerter & continuer** : le pipeline n'est **pas** interrompu, il
  s'entraîne et réussit. La dérive est une **information de supervision**, pas
  une défaillance technique.
- (Un arrêt préventif `evaluator.drift_halt` existe en mode opt-in
  `halt_on_drift=True` avec seuil de suspension PSI ≥ 0.3 — non déclenché ici.)
```
