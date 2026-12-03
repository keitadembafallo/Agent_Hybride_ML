# Agent ML Hybride — PEEM Architecture

## Contexte du projet
Agent hybride pour l'orchestration de pipelines ML.
Architecture : Planner → Evaluator → Executor → Memory via EventBus.
Règle fondamentale : 90 % des décisions sont déterministes, 0 appel LLM.
Le LLM n'intervient que si AUC < seuil ET appels restants > 0.

## Stack technique
- Python 3.11+
- scikit-learn, pandas, optuna
- pytest pour tous les tests
- Pas de framework agent externe (LangChain, CrewAI, etc.)

## Structure des modules
planner/   → templates YAML + logique de matching
executor/  → adaptateurs sklearn, mlflow
evaluator/ → validation plans + métriques + détection dérive
memory/    → EventStore (jsonl) + StateManager
llm/       → client agnostique OpenAI/Anthropic
bus/       → EventBus in-memory
tests/     → unit/ et integration/

## Conventions
- Chaque composant communique UNIQUEMENT via l'EventBus
- Aucune action système sans validation préalable de l'Evaluator
- Tout appel LLM doit être loggé dans la Memory avant traitement
- Les templates de pipelines sont des fichiers YAML dans planner/templates/

## État des tests (mesuré le 2026-12-03 en WSL2)

- Suite nominale : **971 réussites** mesurées hors `tests/campaign`
  (`pytest --ignore=tests/campaign -q`), dont 97 tests de régression
  (`tests/unit/test_regression.py`, `tests/integration/test_regression_pipeline.py`,
  `tests/integration/test_regression_generator.py`), 76 tests de classification
  multi-classes (`tests/unit/test_multiclass.py`,
  `tests/integration/test_multiclass_pipeline.py`,
  `tests/integration/test_multiclass_generator.py`), 11 dans
  `tests/integration/test_cli_llm.py`, 15 tests d'export de modèle
  (`test_model_export.py`, `test_predict_cli.py`), 28 tests de la CLI des
  générateurs (`test_dataset_generators.py`, `--seed`/`--n-rows`/`--out`) et
  93 tests de reconnaissance de l'objectif (`tests/unit/test_objective_parsing.py`,
  `tests/integration/test_objective_cli.py`) et 10 tests d'exclusion de la
  cible du drift (`tests/unit/test_drift_target_exclusion.py`) et 21 tests de
  l'option `--positive-label` (`tests/integration/test_positive_label.py`) et
  4 tests du dossier de sortie du banc (`TestOutputDir` dans
  `tests/integration/test_run_validation.py`) et 6 tests de concurrence de
  `StateManager` (`tests/unit/test_state_manager_concurrency.py`) et 21 tests
  du contrôle de dérive opt-in du CLI (`tests/integration/test_cli_drift.py`,
  `--reference` / `--halt-on-drift`, code de sortie 3) et 4 tests de graine du
  `TargetEncoder` (`tests/unit/test_target_encoder_seed.py`,
  `tests/integration/test_target_encoder_seed_cli.py` : deux runs identiques avec
  `target_encoding_high_cardinality` donnent le même `model_sha256`) et 10 tests
  de la règle de non-dégradation de la boucle LLM
  (`tests/integration/test_revert_degrading_suggestion.py`).
- Règle de non-dégradation (2026-12-03) : une suggestion LLM dont le tour fait
  passer la CV strictement sous le meilleur score est annulée
  (`planner.suggestions_reverted`, `suggestions_annulees` dans la carte) ; le
  modèle exporté et le hold-out sont ceux de la meilleure configuration.
  Voir `LIMITATIONS.md` §9.
- Banc de validation : `python scripts/run_validation.py` écrit dans
  `runs/validation/` **seulement** avec `--update-reference` ; sans option, la
  sortie va dans `runs/validation_local/` (ignoré par git), ou dans `--out-dir DIR`.
- Campagne `tests/campaign` : **12 tests, 12 réussites** (mesuré le 2026-12-03).
- **W1 à W6 sont tous corrigés** ; W2 (concurrence de `StateManager`) l'est
  depuis le 2026-12-03 : verrou de thread + verrou de fichier `state.json.lock`
  (laissé sur disque, ignoré par git via `*.json.lock`) et écriture atomique
  (`os.replace`). Voir `LIMITATIONS.md` §7.2 et `docs/RAPPORT_TESTS.md` §8.
- Ne jamais présenter un chiffre de test comme mesuré sans l'avoir exécuté.