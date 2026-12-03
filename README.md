# Agent hybride d'orchestration de pipelines ML (architecture PEEM)

L'agent transforme un objectif en langage naturel (« pipeline churn CSV
classification ») en un pipeline ML tabulaire entraîné, évalué et exporté, par
un chemin **déterministe** ; un LLM n'intervient qu'en recours borné (métrique
sous le seuil **et** budget d'appels restant), et chaque décision est tracée
dans `events.jsonl` puis rejouable.

## Architecture PEEM

- **Planner** (`planner/`) : reconnaît l'objectif, choisit un template YAML, produit le plan ; rejette tout objectif hors périmètre.
- **Evaluator** (`evaluator/`) : valide le plan avant toute exécution, calcule les métriques, rend le verdict, détecte la dérive (PSI).
- **Executor** (`executor/`) : exécute le plan avec scikit-learn (prétraitement, entraînement, validation croisée, hold-out, export).
- **Memory** (`memory/`) : trace append-only `events.jsonl`, état `state.json`, rejeu en lecture seule.
- **EventBus** (`bus/`) : seul canal entre les composants (pub/sub en mémoire).

Détails, boucle de correction LLM et glossaire des événements :
[CONTEXTE_PROJET_IGNIS.md](CONTEXTE_PROJET_IGNIS.md) (§3, §4, §9).

## Installation

Prérequis : Linux ou WSL2 (Ubuntu-24.04), Python ≥ 3.11 (vérifié avec 3.12.3)
et scikit-learn ≥ 1.9 (exigé par `requirements.txt`, pour `TargetEncoder`).
Les dépendances sont listées dans [requirements.txt](requirements.txt) ;
`xgboost` et `lightgbm` sont facultatifs à l'exécution (repli sur
`HistGradientBoosting` s'ils manquent).

Aucune clé API n'est nécessaire : sans `--llm`, l'agent n'appelle aucun LLM.
Pour l'activer, copier `.env.example` en `.env` et y mettre `OPENAI_API_KEY` ou
`ANTHROPIC_API_KEY`, puis installer le SDK (`pip install openai` ou
`pip install anthropic`).

L'environnement de développement de référence est l'interpréteur WSL décrit au
§0 de [CONTEXTE_PROJET_IGNIS.md](CONTEXTE_PROJET_IGNIS.md).

## Démarrage rapide

Depuis la racine du dépôt, avec l'environnement Python où les dépendances sont
installées (les sorties vont dans `/tmp/agent-demo`) :

```bash
# 1. Jeu de données synthétique (800 lignes, cible binaire Churn)
python runs/act1/make_dataset.py --out /tmp/agent-demo/churn.csv

# 2. Run : plan, validation, entraînement, verdict, export du modèle
python main.py "pipeline churn CSV classification" --data /tmp/agent-demo/churn.csv --store-dir /tmp/agent-demo/binaire

# 3. Prédiction sur un nouveau client
cat > /tmp/agent-demo/client.json <<'EOF'
{"tenure": 2, "MonthlyCharges": 95.4, "SupportTickets": 4, "Contract": "Month-to-month", "InternetService": "Fiber optic"}
EOF
python predict.py --model /tmp/agent-demo/binaire/model.joblib --input /tmp/agent-demo/client.json

# 4. Rejeu de la trace (lecture seule, rien n'est ré-exécuté)
python -c "import json; from memory.replay import replay_pipeline; d='/tmp/agent-demo/binaire'; pid=json.load(open(d+'/model_card.json'))['pipeline_id']; print(replay_pipeline(pid, d).text)"

# 5. Dashboard de trace (lecture seule) : saisir /tmp/agent-demo dans « Répertoire racine »
streamlit run dashboard/app.py
```

Résultat attendu à l'étape 2 : `[PASS] reason=auc_threshold_met`, AUC CV 0.8390,
AUC test 0.8599, 0 appel LLM, code de sortie 0. À l'étape 3 : `P(Yes) = 0.98 → Yes`.

## Trois tâches, choisies par l'objectif

La tâche n'est jamais déduite des données : seuls les mots de l'objectif la
choisissent. Un objectif sans mot de tâche ML, ou qui mélange deux tâches, est
refusé (code 1, rien n'est exécuté).

| Tâche | Mot-clé dans l'objectif | Métrique de décision (seuil du template) | Exemple |
|---|---|---|---|
| Binaire (défaut) | `classification`, `classer`, `prédire`, `binaire`, `csv`, `auc`… | AUC (0.75) | `"pipeline churn CSV classification"` |
| Multi-classes (3 à 10 classes) | `multiclasse`, `multi-classes`, `multiclass`, `plusieurs classes` | AUC one-vs-rest macro (0.75) | `"classification multiclasse cible Categorie"` |
| Régression (cible numérique continue) | `régression`, `regression`, `valeur continue`, `quantitative` | R² (0.5) | `"régression cible Montant"` |

L'objectif peut aussi fixer le seuil (`"AUC minimum 0,8"`, `"R2 minimum 0,6"`) et
la cible (`"cible Fraude"`). Exemples exécutables avec les générateurs fournis :

```bash
python runs/multiclass/make_dataset.py --out /tmp/agent-demo/multi.csv
python main.py "classification multiclasse cible Categorie" --data /tmp/agent-demo/multi.csv --store-dir /tmp/agent-demo/multi

python runs/regression/make_dataset.py --out /tmp/agent-demo/reg.csv
python main.py "régression cible Montant" --data /tmp/agent-demo/reg.csv --store-dir /tmp/agent-demo/reg
```

Règles complètes : [CONTEXTE_PROJET_IGNIS.md](CONTEXTE_PROJET_IGNIS.md) §3.2, §4.2, §4.3.

## Options de `main.py`

Résumé de `python main.py --help` :

| Option | Rôle | Défaut |
|---|---|---|
| `objective` | Objectif en langage naturel (tâche, seuil et cible facultatifs) | — (obligatoire) |
| `--data PATH` | CSV d'entrée | `data.csv` |
| `--store-dir DIR` | Dossier de `events.jsonl`, `state.json`, `model_card.json`, `model.joblib` | dossier courant |
| `--target NAME` | Colonne cible ; priorité `--target` > cible lue dans l'objectif > `Churn` | `Churn` |
| `--llm {off,openai,anthropic}` | Active la boucle de correction bornée avec ce provider (clé et SDK requis ; seules des métriques agrégées sont envoyées, jamais de ligne ni de nom de colonne) | `off` |
| `--positive-label VALUE` | Binaire seulement : valeur de la cible traitée comme classe positive | dernière valeur dans l'ordre alphabétique |
| `--reference PATH` | Contrôle de dérive (PSI) opt-in avant l'entraînement, par rapport à ce CSV ; PSI ≥ 0,2 signalé, le run continue | pas de contrôle |
| `--halt-on-drift` | Avec `--reference` : arrêt avant l'entraînement si le PSI max est ≥ 0,3 | désactivé |

Codes de sortie (`exit_code_for_verdict` et `DRIFT_HALT_EXIT_CODE` dans `main.py`) :

| Code | Signification |
|---|---|
| 0 | `PASS` : métrique de CV au seuil et, si le hold-out est disponible, métrique de test au seuil |
| 1 | `FAIL` (CV sous le seuil) ou erreur : objectif refusé, cible absente, option invalide, référence illisible… |
| 2 | `PASS_WITH_RESERVE` : CV au seuil mais test sous le seuil |
| 3 | Arrêt préventif sur dérive (`--halt-on-drift`, PSI max ≥ 0,3) |

## Sorties d'un run (dans `--store-dir`)

- `model_card.json` : verdict, raison, recommandation, métriques CV et test, cible, classes, seuil, SHA-256 du modèle.
- `model.joblib` : `Pipeline` scikit-learn complet (prétraitement + modèle) ajusté sur le train, relu par `predict.py`.
- `events.jsonl` : trace append-only, un événement JSON par ligne (plan, validation, exécution, évaluation, appels LLM, conclusion).
- `state.json` : état final de chaque pipeline (statut, verdict, métriques CV et test, meilleur modèle).

## Tests

```bash
pytest --ignore=tests/campaign -q   # suite nominale : unit, integration, security
pytest tests/campaign -q            # campagne de faiblesses W1 à W6 (séparée)
```

Mesuré le 2026-12-03 sous WSL2 (Python 3.12.3) : **971 réussites, 0 échec**
pour la suite nominale, **12 réussites, 0 échec** pour la campagne. Détail par fichier :
[CONTEXTE_PROJET_IGNIS.md](CONTEXTE_PROJET_IGNIS.md) §7 et
[docs/RAPPORT_TESTS.md](docs/RAPPORT_TESTS.md).

## Limites principales

- Le coût LLM n'a jamais été mesuré en conditions réelles : sans clé API, la validation utilise un LLM simulé et le coût affiché est une estimation.
- La dérive se mesure seulement par PSI, sur les colonnes numériques à au moins 10 valeurs distinctes, et le CSV de référence est fourni à la main (`--reference`).
- Le périmètre se limite à trois templates tabulaires (binaire, multi-classes, régression) ; tout autre objectif est refusé par conception.
- `model.joblib` est un pickle : ne charger que des fichiers produits par soi-même ou de source sûre.
- Le profilage et l'encodage des étiquettes portent encore sur tout le jeu avant la séparation train/test (aucune variable explicative n'est transformée à ce stade).

Liste complète et perspectives : [LIMITATIONS.md](LIMITATIONS.md).

## Contexte

Projet réalisé dans le cadre d'un stage de Licence Sciences et Techniques,
Génie Informatique, à la Faculté des Sciences et Techniques de Settat
(Université Hassan 1er), sous l'encadrement de M. Mohammed Razzok.
