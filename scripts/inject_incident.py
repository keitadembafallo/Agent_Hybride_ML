"""Injection d'incident isolée — ne touche AUCUN module cœur.

Génère un dataset volontairement cassé en SUPPRIMANT la colonne cible attendue
par le pipeline (``Churn``), puis lance le pipeline dessus vers un dossier dédié
(``runs/incident``). L'échec se produit à l'étape ``clean`` (action
``impute_and_encode``), AVANT tout entraînement : ``SklearnAdapter`` lève
``Target column 'Churn' not found`` → l'Executor publie ``executor.job_failed``
(avec l'étape et la cause), persisté dans ``runs/incident/events.jsonl``.

La trace produite est alors diagnosticable par ``memory.replay.replay_pipeline``.

Usage :  python scripts/inject_incident.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_circles

# Racine du projet sur le path (script de run, pas un module cœur).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bus.event_bus import EventBus  # noqa: E402
from evaluator.evaluator import Evaluator  # noqa: E402
from executor.adapters.sklearn_adapter import SklearnAdapter  # noqa: E402
from executor.executor import Executor  # noqa: E402
from memory.event_store import EventStore  # noqa: E402
from planner.planner import Planner  # noqa: E402

STORE_DIR = ROOT / "runs" / "incident"
DATA = STORE_DIR / "data.csv"
# Le planner réutilise la template LINÉAIRE de l'acte 2 (peu importe le modèle :
# l'échec survient avant l'entraînement, à l'étape de nettoyage).
TEMPLATES_DIR = ROOT / "runs" / "act2" / "templates"
OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

TARGET_COL = "Churn"

# Événements persistés dans la trace de l'incident.
PERSISTED_EVENTS = (
    "planner.plan_created",
    "evaluator.validation_passed",
    "evaluator.validation_failed",
    "executor.job_started",
    "executor.job_completed",
    "executor.job_failed",
    "evaluator.eval_done",
)


@dataclass
class IncidentOutcome:
    pipeline_id: str
    store_dir: Path
    success: bool
    error: str
    dropped_column: str


def make_broken_dataset(path: Path, n: int = 400, seed: int = 11) -> Path:
    """Écrit un CSV de features SANS la colonne cible ``Churn``."""
    X, _y = make_circles(n_samples=n, noise=0.15, factor=0.5, random_state=seed)
    df = pd.DataFrame(
        {
            "UsageIndex": np.round(X[:, 0], 4),
            "EngagementScore": np.round(X[:, 1], 4),
            # NB : la colonne cible "Churn" est volontairement ABSENTE.
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def inject_incident(*, store_dir: Path = STORE_DIR, fresh: bool = True) -> IncidentOutcome:
    """Génère le dataset cassé, lance le pipeline et renvoie l'issue structurée."""
    data_path = store_dir / "data.csv"
    events_path = store_dir / "events.jsonl"

    if fresh and events_path.exists():
        events_path.unlink()

    make_broken_dataset(data_path)

    bus = EventBus()
    store = EventStore(path=events_path)
    for et in PERSISTED_EVENTS:
        bus.subscribe(et, store.append)

    planner = Planner(bus=bus, templates_dir=TEMPLATES_DIR)
    evaluator = Evaluator(bus=bus)
    executor = Executor(
        bus=bus,
        data_path=data_path,
        adapter=SklearnAdapter(target_col=TARGET_COL, cv_folds=5),
    )

    plan = planner.plan(OBJECTIVE)
    evaluator.validate_plan(plan)
    result = executor.run(plan)

    return IncidentOutcome(
        pipeline_id=plan.pipeline_id,
        store_dir=store_dir,
        success=result.success,
        error=result.error,
        dropped_column=TARGET_COL,
    )


def main() -> int:
    # La sortie texte du replay contient des caractères Unicode (cadres, ⛔/✅) ;
    # forcer UTF-8 évite un UnicodeEncodeError sur les consoles Windows (cp1252).
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

    outcome = inject_incident()
    print(f"[incident]  pipeline_id     = {outcome.pipeline_id}")
    print(f"[incident]  colonne supprimée = {outcome.dropped_column!r}")
    print(f"[incident]  success         = {outcome.success}  (attendu : False)")
    print(f"[incident]  error           = {outcome.error}")
    print(f"[incident]  trace           = {outcome.store_dir / 'events.jsonl'}")
    if outcome.success:
        print("[!]  L'incident n'a PAS échoué — vérifier la suppression de la cible.")
        return 1

    # Diagnostic immédiat via le replay (lecture seule).
    from memory.replay import replay_pipeline

    rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
    print()
    print(rr.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
