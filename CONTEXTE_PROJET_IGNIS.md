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
  `C:\Users\DELL\Documents\STAGE\Projet_IGNIS\developpement`.
- Toutes les commandes Python (tests, scripts, Streamlit et imports) doivent
  être exécutées dans **Ubuntu-24.04 sous WSL2**, avec l'interpréteur :
  `/home/ubuntu/environnements/ignis/.venv-linux/bin/python` (Python 3.12.3).
- Depuis PowerShell, la forme sûre est :

  ```powershell
  wsl -d Ubuntu-24.04 -u ubuntu -- bash -lc "cd /mnt/c/Users/DELL/Documents/STAGE/Projet_IGNIS/developpement && /home/ubuntu/environnements/ignis/.venv-linux/bin/python -m pytest"
  ```

- Ne pas employer `\.venv\Scripts\python.exe` ni le Python global Windows pour
  ce projet. Ne pas réinstaller ou mettre à jour les dépendances sans besoin
  technique démontré.
- Ne jamais désactiver ou contourner Smart App Control, Windows Defender, WDAC
  ou les politiques Code Integrity. Le contournement retenu est WSL2.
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

- La dernière exécution connue de la suite complète comptait **552 réussites et
  9 échecs fonctionnels**, tous dans `tests/campaign/test_campaign_weaknesses.py`.
  Ce ne sont pas des erreurs d'installation.
- Faiblesses identifiées : réponse LLM non JSON (W1), accès concurrent/corruption
  de `StateManager` (W2/W4), lignes JSON invalides d'`EventStore` (W3),
  classification trop large des pannes LLM dans `_is_llm_outage` (W5) et
  validation des entrées ML (classe cible unique et longueurs incohérentes, W6).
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
- **scikit-learn** (1.3+ pour `TargetEncoder`), **pandas**, **numpy**, **optuna**
- **pytest** pour tous les tests
- **streamlit** pour le dashboard de trace
- **python-dotenv** pour les clés API
- **Aucun framework d'agent externe** (pas de LangChain, CrewAI, etc.) — tout
  l'orchestrateur est écrit à la main.

`requirements.txt` :
```
scikit-learn
pandas
optuna
pytest
python-dotenv
streamlit
```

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
│   └── evaluator.py        # Validation de plan + métriques (AUC/F1/log-loss) + détection de dérive (PSI)
├── executor/
│   ├── executor.py         # Dispatch du plan → adaptateur, publie job_started/completed/failed
│   └── adapters/
│       └── sklearn_adapter.py   # Exécution concrète sklearn (impute, encode, train, CV)
├── llm/
│   ├── llm_client.py       # Client agnostique OpenAI/Anthropic, budget par pipeline, coût loggé
│   ├── response_validator.py    # Valide les suggestions LLM contre le catalogue, rejette le reste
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
│   └── inject_drift.py     # Injecte une dérive de données pour tester la détection PSI
├── tests/                  # 22 fichiers, ~473 tests (unit / integration / security)
└── runs/                   # Traces produites (act1, act2, drift, incident, validation…)
```

### 3.1 EventBus (`bus/event_bus.py`)

- `Event(type, source, payload, id, timestamp)` — dataclass immuable, id UUID +
  timestamp UTC automatiques.
- `EventBus.subscribe(type, callback)` / `publish(event)` — pub/sub in-memory
  synchrone. Chaque abonné d'un type reçoit l'événement.
- L'orchestrateur abonne l'`EventStore.append` à chaque type d'événement métier
  → **toute décision qui traverse le bus est persistée**.

### 3.2 Planner (`planner/planner.py`)

- `plan(objective)` : normalise l'objectif, **matche par mots-clés** un template
  (`_TEMPLATE_KEYWORDS`), le charge, produit un `Plan` (pipeline_id UUID, steps,
  constraints, metadata) et publie `planner.plan_created`.
  - **Défaut-deny** : si aucun template ne matche → `PlannerException`, aucune
    exécution. C'est une posture de sécurité voulue, pas une faiblesse.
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
  - Nettoyage robuste : `SimpleImputer` (médian/most_frequent), `OneHotEncoder`
    `handle_unknown='ignore'`, `LabelEncoder` sur la cible (binaire obligatoire).
  - **Cross-validation** : `StratifiedKFold(5)`, `cross_val_predict` (proba
    out-of-fold) → AUC/log-loss honnêtes.
  - **Enrichissements** (suggestions LLM validées) : le `ColumnTransformer` est
    **reconstruit intégralement à chaque run** depuis l'ensemble cumulatif →
    application **idempotente** (une même suggestion ne s'empile jamais).
  - **Modèles « boostés »** : `xgboost_model`/`lightgbm_model` sont réalisés via
    `HistGradientBoostingClassifier` (**pas** de dépendance xgboost/lightgbm réelle).

### 3.5 LLM (`llm/`)

- **`LLMClient`** : client **agnostique** OpenAI (`gpt-4o`) / Anthropic
  (`claude-sonnet-4-5`), imports **paresseux** (le chemin déterministe ne charge
  jamais les SDK). **Budget par pipeline** lu/écrit dans le StateManager
  (`remaining_calls`, `_consume_one`) → `BudgetExceededException` si épuisé.
  Chaque appel est loggé (`llm.call_logged`) avec tokens + **coût estimé**
  (table de prix input/output par provider).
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

**Conditions d'arrêt** : AUC ≥ seuil (succès) · budget épuisé · plus de
suggestion à essayer · LLM ne propose rien de neuf · coupure LLM (repli).

Clôture explicite : `pipeline.concluded` avec `reason ∈ {auc_threshold_met,
test_threshold_not_met, no_correction_attempted, correction_loop_exhausted,
llm_unavailable_fallback}`. `no_correction_attempted` désigne un FAIL du chemin
CLI déterministe ; `correction_loop_exhausted` est réservé à une boucle hybride
réellement tentée. En cas de coupure LLM, `llm_unavailable_fallback` est prioritaire.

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
| Latence de planification P99 (objectif → plan validé) | < 1 s | **8.90 ms** | ✅ |
| Latence E2E déterministe P99 (hors LLM) | < 10 s | **1.558 s** (16 runs) | ✅ |
| Latence E2E déterministe max | < 10 s | **1.568 s** | ✅ |
| Taux de rejet des suggestions non conformes | 100 % | **100 %** (10/10) | ✅ |
| Résilience à la coupure LLM | Oui (binaire) | **Oui** (`llm.unavailable` émis, pas de crash) | ✅ |
| Diagnostic d'incident via replay | < 5 min | **cause restituée en clair instantanément** (replay 12.84 ms) | ✅ |

**Estimation (non mesurée en réel)** :

| | Cible | Mesuré |
|---|---|---|
| Coût LLM par pipeline | < 0,05 $ | **0,000500 $ (mock)** — *coût indicatif, non mesuré en conditions réelles* |

> Le coût est calculé sur des comptes de tokens **simulés**, étiqueté
> `type:"estimation"`, `cost_basis:"mock"`. Le champ `real_cost_usd: null` est
> le point d'extension prévu quand une clé API sera fournie. **Il n'est pas
> comptabilisé comme une métrique mesurée.**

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

### 6.1 Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Clés API **optionnelles** (le chemin déterministe et le banc mocké n'en ont pas
besoin) :

```powershell
Copy-Item .env.example .env
# éditer .env : OPENAI_API_KEY=... et/ou ANTHROPIC_API_KEY=...
```

### 6.2 Lancer un pipeline (chemin déterministe)

```powershell
python main.py "pipeline churn CSV classification" --data chemin/vers/data.csv
```

- Le CSV doit contenir une colonne cible **binaire** nommée `Churn`
  (l'adaptateur est câblé sur `target_col="Churn"`).
- Options : `--data PATH` (défaut `data.csv`), `--store-dir DIR` (où écrire
  `events.jsonl` / `state.json`, défaut dossier courant).
- Sortie : affichage étape par étape (Planner → validation → exécution →
  évaluation) + résumé (statut PASS/FAIL, best model, appels LLM, latence).
- Code de sortie : `0` si PASS, `1` si FAIL ou erreur.

Générer un jeu de données de démonstration :
```powershell
python runs/act1/make_dataset.py    # dataset churn apprenable
```

### 6.3 Lancer le banc de validation complet (20 runs, mock LLM)

```powershell
python scripts/run_validation.py
```

Produit `runs/validation/results.json` + un tableau récapitulatif dans la
console. **Idempotent** : repart d'une trace vierge à chaque exécution.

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

---

## 7. Comment tester

Suite de tests : **22 fichiers, ~473 tests** (`tests/unit/`,
`tests/integration/`, `tests/security/`).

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
| `unit/test_response_validator.py` | 43 | filtrage catalogue, rejets |
| `unit/test_llm_client.py` | 40 | budget, coût, providers |
| `unit/test_evaluator.py` | 38 | validation plan, métriques |
| `security/test_adversarial.py` | 38 | injections non conformes |
| `integration/test_hybrid_mode.py` | 38 | boucle de correction complète |
| `unit/test_replay.py` | 37 | reconstruction de trace |
| `unit/test_executor.py` | 36 | dispatch, job_failed |
| `unit/test_planner.py` | 28 | matching, défaut-deny |
| `unit/test_template_loader.py` | 24 | chargement YAML |
| `unit/test_memory.py` | 21 | EventStore / StateManager |
| `integration/test_full_pipeline.py` | 20 | E2E déterministe |
| `integration/test_correction_loop.py` | 15 | conditions d'arrêt |
| `unit/test_psi.py` / `test_drift_detection.py` | 14 / 12 | dérive |
| `unit/test_event_bus.py` | 13 | pub/sub |
| `integration/test_drift_incident.py` / `test_incident_replay.py` | 9 / 9 | scénarios |
| `integration/test_run_validation.py` / `test_validation_suite.py` | 8 / 8 | banc |
| `integration/test_resilience.py` | 6 | coupure LLM |
| `integration/test_adversarial.py` | 5 | injections E2E |
| `unit/test_sklearn_adapter_enrichments.py` | 11 | idempotence enrichissements |

---

## 8. Limites connues & perspectives (assumées, tracées)

Ces points sont **identifiés et documentés** (voir `LIMITATIONS.md`), pas
découverts en séance. Aucun n'est bloquant pour le prototype.

1. **`planner.enhance` masque toute exception** (`except Exception: return plan`).
   Dégradation gracieuse trop large : ne distingue pas panne réseau ↔ bug interne.
   *Atténué* à la frontière de la boucle par `_OutageAwareLLM` (classification de
   l'exception). *Perspective* : resserrer le `except` du cœur ou émettre
   `llm.enhance_error`.
2. **Coût LLM = estimation (mock)**, jamais mesuré en réel (pas de clé API).
   Étiqueté sans ambiguïté ; `real_cost_usd: null` = point d'extension.
3. **Dérive : PSI seulement, KS non implémenté** (point d'extension commenté,
   aucune fabrication).
4. **Dérive démontrée par injection**, pas encore câblée automatiquement dans le
   flux nominal de `run_pipeline` (extension directe, sans changement d'archi).
5. **Périmètre : un seul template** (`tabular_classification_v1`). Tout objectif
   hors périmètre est **rejeté proprement** (défaut-deny voulu). Étendre =
   ajouter des templates, sans toucher au moteur.
6. **Modèles boostés** mappés sur `HistGradientBoosting` (pas de dépendance
   xgboost/lightgbm). `lightgbm_model` peut apparaître « non applicable sur ce
   stack » selon l'environnement — attendu, pas une panne.

---

## 9. Glossaire des événements (types tracés dans `events.jsonl`)

| Événement | Source | Signification |
|---|---|---|
| `planner.plan_created` | planner | plan produit (template, steps, contraintes) |
| `evaluator.validation_passed` / `_failed` | evaluator | validation structurelle du plan |
| `executor.job_started` / `_completed` / `_failed` | executor | exécution (avec étape + cause si échec) |
| `evaluator.eval_done` | evaluator | métriques calculées + statut PASS/FAIL |
| `evaluator.test_eval_done` | evaluator | mesure unique du hold-out final (AUC CV/test, F1, log-loss, tailles, gap) |
| `evaluator.drift_detected` / `drift_halt` | evaluator | dérive PSI (alerte / suspension) |
| `planner.llm_call_requested` | planner | intention d'appel LLM (avant budget) |
| `llm.call_logged` | llm | appel effectué (tokens, coût estimé, prompt, réponse) |
| `llm.suggestions_rejected` | response_validator | suggestions hors catalogue rejetées |
| `planner.llm_suggestions_validated` | planner | suggestions retenues |
| `planner.suggestion_applied` | planner | correction appliquée + effet (auc_before→after) |
| `llm.unavailable` | llm | coupure réseau/API détectée (repli déterministe) |
| `pipeline.concluded` | orchestrator | clôture explicite (verdict PASS / PASS_WITH_RESERVE / FAIL, raison : notamment `no_correction_attempted` / `correction_loop_exhausted` / `llm_unavailable_fallback`, et recommandation) |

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
python main.py "pipeline churn CSV classification" --data runs/act1/data.csv
```

Sortie :
```
────────────────────────────────────────────────────────────
  Step 1 — Planner
────────────────────────────────────────────────────────────
  [OK]  Template matched : tabular_classification_v1
  [OK]  Pipeline ID      : 54a1a1ec-a682-45a5-abe1-0d1f01664b79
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
          LogisticRegression        AUC=0.8499  log-loss=0.4789 ← best
          RandomForest              AUC=0.8092  log-loss=0.5465

────────────────────────────────────────────────────────────
  Step 4 — Evaluator: evaluate_result
────────────────────────────────────────────────────────────
  [OK]  AUC      : 0.8499  (threshold: 0.75)
  [OK]  F1       : 0.7473
  [OK]  Log-loss : 0.4789

────────────────────────────────────────────────────────────
  Summary
────────────────────────────────────────────────────────────
  [PASS] AUC 0.8499 vs threshold 0.75
        Best model      : LogisticRegression
        LLM calls       : 0   (cost: $0.00)
        Events persisted: 5
        Elapsed         : 1.46s
```

→ **AUC 0.8499 ≥ seuil 0.75 dès le baseline : PASS, 0 appel LLM, 0 coût.**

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
    "constraints": { "max_llm_calls": 2, "min_auc_threshold": 0.75 }
  },
  "timestamp": "2026-06-30T23:06:38.602002+00:00"
}
```

### A.3 Séquence d'événements — run déterministe (5 événements)

```
planner.plan_created          (planner)
evaluator.validation_passed   (evaluator)
executor.job_started          (executor)
executor.job_completed        (executor)
evaluator.eval_done           (evaluator)   → status=PASS
```

### A.4 Séquence d'événements — chemin LLM hybride (run réel `run_17_llm_circles_11`)

Dataset **non linéaire** (cercles) : le baseline échoue, le LLM est sollicité une
fois, sa suggestion non conforme est rejetée, la suggestion valide est appliquée,
le pipeline repasse en PASS.

```
planner.plan_created                (planner)
evaluator.validation_passed         (evaluator)
executor.job_started                (executor)
executor.job_completed              (executor)
evaluator.eval_done                 (evaluator)   → status=FAIL  auc=0.4665  seuil=0.75
planner.llm_call_requested          (planner)
llm.call_logged                     (llm)         → openai, in=64tok out=12tok, cost=$0.0005,
                                                    resp=["xgboost_model", "svm_rbf"]
llm.suggestions_rejected            (response_validator) → ['svm_rbf']  reason=not_in_catalog
planner.llm_suggestions_validated   (planner)     → ['xgboost_model']
evaluator.validation_passed         (evaluator)   ← re-validation du plan enrichi (obligatoire)
executor.job_started                (executor)    ← ré-entraînement
executor.job_completed              (executor)
evaluator.eval_done                 (evaluator)   → status=PASS  auc=0.9806  seuil=0.75
planner.suggestion_applied          (planner)     → ['xgboost_model']  auc 0.4665→0.9806 (Δ+0.5141)  passed=True
pipeline.concluded                  (orchestrator)→ business=PASS  llm_calls=1  reason=auc_threshold_met
```

**Ce que cette trace démontre, point par point :**
- Le LLM n'est appelé **qu'après** un `FAIL` (AUC 0.4665 < 0.75) — jamais en amont.
- Une suggestion hors catalogue (`svm_rbf`) est **rejetée et tracée**, une seule
  (`xgboost_model`) est retenue.
- Le plan enrichi **repasse `validation_passed`** avant tout ré-entraînement
  (l'Evaluator n'est jamais court-circuité).
- L'effet est **mesuré et tracé** : AUC 0.4665 → 0.9806 (Δ +0.5141) → PASS.
- Clôture explicite avec `reason=auc_threshold_met` : **1 seul appel LLM** a suffi.

### A.5 Séquence d'événements — résilience à la coupure LLM (run réel `run_resilience`)

Même dataset non linéaire, mais cette fois le **client LLM lève une erreur réseau**
(`ConnectionError` simulée). L'agent ne tente pas la correction, trace la coupure,
retombe sur le rapport déterministe et **conclut proprement sans crasher**.

```
planner.plan_created                (planner)
evaluator.validation_passed         (evaluator)
executor.job_started                (executor)
executor.job_completed              (executor)
evaluator.eval_done                 (evaluator)   → status=FAIL  auc=0.4665  seuil=0.75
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

### A.6 Séquence d'événements — détection de dérive PSI (run réel `run_14_drift_201`)

Dataset **dérivé** : `MonthlyCharges` et `tenure` sont décalés par rapport à une
référence persistée. La dérive est calculée **en amont de l'entraînement** ;
politique par défaut **alerter & continuer** → le pipeline poursuit et réussit.

```
planner.plan_created                (planner)
evaluator.validation_passed         (evaluator)
evaluator.drift_detected            (evaluator)   → features=['MonthlyCharges', 'tenure'],
                                                    max=tenure PSI=4.2279 (seuil 0.2),
                                                    psi={'MonthlyCharges': 2.3418, 'tenure': 4.2279}
executor.job_started                (executor)    ← l'entraînement démarre APRÈS la détection
executor.job_completed              (executor)
evaluator.eval_done                 (evaluator)   → status=PASS  auc=0.8450
```

**Ce que cette trace démontre :**
- La dérive est détectée **avant l'entraînement** (`drift_detected` précède
  `job_started`) : c'est une validation des **données entrantes**, pas des résultats.
- Le PSI est **par feature** et comparé au seuil d'alerte 0.2 ; ici les deux
  features dépassent largement (2.34 et 4.23) → dérive signalée.
- Politique **alerter & continuer** : le pipeline n'est **pas** interrompu, il
  s'entraîne et **réussit** (PASS, AUC 0.8450). La dérive est une **information de
  supervision**, pas une défaillance technique.
- (Un arrêt préventif `evaluator.drift_halt` existe en mode opt-in
  `halt_on_drift=True` avec seuil de suspension PSI ≥ 0.3 — non déclenché ici.)
```
