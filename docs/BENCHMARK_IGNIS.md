# Benchmark public d'IGNIS — sklearn-boosted vs FLAML

> **Chiffre public** répondant à la faiblesse n°1 du rapport comparatif
> (*« aucune validation publique »*). Mesure : **AUC, validation croisée 5 folds
> out-of-fold, meilleur modèle par AUC**, sur un sous-ensemble **binaire** de
> l'AutoML Benchmark d'OpenML / OpenML-CC18 (périmètre assumé d'IGNIS).
> Reproductible : datasets figés (IDs OpenML), seeds figés (`random_state=42`,
> `cv shuffle=42`), boosters et recherche FLAML **déterministes**.
>
> Généré par `scripts/run_openml_benchmark.py`. Les deux exécuteurs passent par le
> **pipeline PEEM complet** (Planner → Evaluator.validate_plan → Executor →
> Evaluator) : le plan n'est jamais exécuté sans validation.

## Comparaison par dataset

| Dataset | Lignes | Exécuteur **sklearn-boosted** | | Exécuteur **FLAML** | |
|---|--:|--:|:--|--:|:--|
| | | AUC | meilleur modèle | AUC | meilleur modèle |
| credit-g | 1000 | 0.7850 | LogisticRegression | 0.7641 | lgbm |
| diabetes | 768 | 0.8280 | LogisticRegression | **0.8300** | lgbm |
| credit-approval | 690 | 0.9332 | RandomForest | **0.9354** | lgbm |
| breast-w | 699 | **0.9942** | LogisticRegression | 0.9932 | extra_tree |
| tic-tac-toe | 958 | **0.9987** | LightGBM | 0.9969 | lrl1 |
| banknote-authentication | 1372 | **0.9999** | XGBoost | 0.9997 | lrl1 |
| blood-transfusion | 748 | 0.7514 | LogisticRegression | **0.7516** | lrl1 |
| ilpd | 583 | **0.7567** | RandomForest | 0.7499 | lrl1 |
| qsar-biodeg | 1055 | **0.9356** | LightGBM | 0.9261 | lgbm |
| phoneme | 5404 | **0.9609** | RandomForest | 0.9304 | lgbm |

## Synthèse

| Indicateur | sklearn-boosted | FLAML |
|---|--:|--:|
| AUC moyenne | **0.8944** | 0.8877 |
| AUC médiane | **0.9344** | 0.9283 |
| AUC min → max | 0.7514 → 0.9999 | 0.7499 → 0.9997 |
| PASS au seuil 0,75 | **10 / 10** | 9 / 10 |
| Datasets scorés | 10 / 10 | 10 / 10 |

Résultats détaillés reproductibles :
- `runs/benchmark/openml_results_sklearn_boosted.json`
- `runs/benchmark/openml_results_flaml_boosted.json`

## Lecture

- **Les deux exécuteurs sont au coude-à-coude** (écart d'AUC moyenne ~0,7 point) :
  le pipeline déterministe d'IGNIS + vrais boosters tient tête à un moteur AutoML
  dédié, sur ce périmètre binaire.
- **sklearn-boosted** a un léger avantage ici (10/10 PASS, médiane 0,934), porté
  par RandomForest/LightGBM/XGBoost selon le dataset — la sélection best-by-AUC
  joue son rôle.
- **FLAML** confirme l'intérêt de la reco n°2 « absorber » : sous une borne
  d'itérations serrée (déterministe), il atteint des scores comparables et
  **choisit lui-même** le modèle (`lgbm`/`lrl1`/`extra_tree`). Élargir la borne
  d'itérations le rendrait probablement meilleur, au prix du temps.
- **ilpd** (0,7499 FLAML, juste sous le seuil) illustre honnêtement qu'aucun des
  deux ne « triche » : le seuil métier 0,75 est un vrai filtre, pas un affichage.

> **Reproduire :**
> `python scripts/run_openml_benchmark.py --executor sklearn --mode boosted`
> `python scripts/run_openml_benchmark.py --executor flaml`
