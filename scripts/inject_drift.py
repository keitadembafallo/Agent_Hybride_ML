"""Injection d'incident de DÉRIVE isolée — ne touche AUCUN module cœur.

Déroulé :
  1. Établit une RÉFÉRENCE nominale : un jeu d'entraînement gaussien, dont on
     persiste le snapshot léger (bin_edges + ref_pct par feature) via la Memory
     (ReferenceStore).
  2. Génère un jeu de données « courant » volontairement DÉCALÉ : on déplace la
     moyenne (et la variance) d'une feature continue par rapport à la référence.
  3. Déclenche le calcul de dérive EN AMONT de l'entraînement
     (Evaluator.detect_drift) → émet ``evaluator.drift_detected``, persisté dans
     ``runs/drift/events.jsonl``.

Politique par défaut : ALERTER & CONTINUER (halt_on_drift=False).

Usage :  python scripts/inject_drift.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Racine du projet sur le path (script de run, pas un module cœur).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bus.event_bus import EventBus  # noqa: E402
from evaluator.evaluator import (  # noqa: E402
    DriftReport,
    Evaluator,
    build_reference_snapshot,
)
from memory.event_store import EventStore  # noqa: E402
from memory.reference_store import ReferenceStore  # noqa: E402
from planner.planner import Planner  # noqa: E402

STORE_DIR = ROOT / "runs" / "drift"
TEMPLATES_DIR = ROOT / "runs" / "act2" / "templates"
OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

REF_KEY = "drift_demo_v1"
CONTINUOUS = ["Feature_A", "Feature_B"]
# Feature décalée et amplitude du décalage (moyenne + variance).
DRIFTED_FEATURE = "Feature_A"

PERSISTED_EVENTS = (
    "planner.plan_created",
    "evaluator.drift_detected",
    "evaluator.drift_halt",
)


def make_reference_dataset(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Jeu d'entraînement nominal (référence)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Feature_A": rng.normal(0.0, 1.0, n),
            "Feature_B": rng.normal(5.0, 2.0, n),
        }
    )


def make_current_dataset(n: int = 2000, seed: int = 21) -> pd.DataFrame:
    """Jeu courant DÉCALÉ : Feature_A déplacée (moyenne +0.7, variance ×1.2).

    Décalage modéré mais franc : les distributions se CHEVAUCHENT encore (≈ 34 %
    des points courants dans le dernier bin de référence, aucun bin vide), ce qui
    donne un PSI ≈ 0,52 — une dérive réaliste, pas deux lois disjointes dominées
    par l'epsilon. Feature_B reste sur la distribution de référence (PSI ≈ 0)
    pour montrer que seule la feature réellement dérivée est signalée.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Feature_A": rng.normal(0.7, 1.2, n),   # ← dérive modérée mais nette
            "Feature_B": rng.normal(5.0, 2.0, n),   # ← stable
        }
    )


@dataclass
class DriftOutcome:
    pipeline_id: str
    store_dir: Path
    report: DriftReport


def inject_drift(
    *,
    store_dir: Path = STORE_DIR,
    fresh: bool = True,
    halt_on_drift: bool = False,
) -> DriftOutcome:
    """Établit la référence, décale les données, déclenche la détection."""
    events_path = store_dir / "events.jsonl"
    if fresh and events_path.exists():
        events_path.unlink()

    # 1. Référence nominale persistée via la Memory.
    ref_df = make_reference_dataset()
    snapshot = build_reference_snapshot(ref_df, continuous_cols=CONTINUOUS)
    ref_store = ReferenceStore(path=store_dir / "reference.json")
    ref_store.save(REF_KEY, snapshot)

    # 2. Jeu courant décalé.
    current_df = make_current_dataset()

    # 3. Détection de dérive EN AMONT de l'entraînement.
    bus = EventBus()
    store = EventStore(path=events_path)
    for et in PERSISTED_EVENTS:
        bus.subscribe(et, store.append)

    planner = Planner(bus=bus, templates_dir=TEMPLATES_DIR)
    evaluator = Evaluator(bus=bus)

    plan = planner.plan(OBJECTIVE)
    reference = ref_store.get(REF_KEY)
    report = evaluator.detect_drift(
        current_df,
        reference,
        plan.pipeline_id,
        continuous_cols=CONTINUOUS,
        halt_on_drift=halt_on_drift,
    )

    return DriftOutcome(pipeline_id=plan.pipeline_id, store_dir=store_dir, report=report)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

    outcome = inject_drift()
    r = outcome.report
    print(f"[drift]  pipeline_id     = {outcome.pipeline_id}")
    print(f"[drift]  feature décalée = {DRIFTED_FEATURE!r}")
    print(f"[drift]  PSI par feature = {r.per_feature}")
    print(f"[drift]  seuil d'alerte  = {r.threshold}")
    print(f"[drift]  features dérivées = {r.drifted_features}")
    print(f"[drift]  max : {r.max_feature} PSI={r.max_psi}")
    print(f"[drift]  trace           = {outcome.store_dir / 'events.jsonl'}")
    if not r.drifted_features:
        print("[!]  Aucune dérive détectée — vérifier le décalage.")
        return 1

    from memory.replay import replay_pipeline

    rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
    print()
    print(rr.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
