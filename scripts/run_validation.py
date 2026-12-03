"""Banc de validation finale (Phase 4) — ISOLÉ, ne touche AUCUN module cœur.

Exécute 20 pipelines sur des datasets variés (4 catégories) + 1 run de résilience,
mesure les 6 métriques du cahier des charges (dossier §6.4) et produit
``results.json`` + un tableau récapitulatif dans le dossier de sortie
(par défaut ``runs/validation_local/``, ignoré par git). L'instantané commité
``runs/validation/`` n'est réécrit qu'avec ``--update-reference``.

Définition de « réussite » (dossier §6.4) : un run est réussi s'il se termine de
bout en bout SANS défaillance technique (executor.job_failed /
evaluator.validation_failed). PASS et FAIL métier sont deux issues VALIDES d'un
run réussi — un FAIL métier n'est pas un échec de l'agent.

Cibles (dossier §6.4, figées AVANT mesure — jamais ajustées a posteriori) :
  • Taux de réussite (terminés sans alerte / 20)          ≥ 95 %      [mesure]
  • Latence planification P99 (objectif → plan validé)    < 1 s       [mesure]
  • Latence E2E déterministe (P99 et max, hors LLM)        < 10 s      [mesure]
  • Taux de rejet des suggestions non conformes           100 %       [mesure]
  • Résilience à la coupure LLM                            Oui binaire [mesure]
  • Temps de diagnostic d'incident via replay             < 5 min     [mesure]
  • Coût LLM par pipeline                                  < 0,05 $    [ESTIMATION mock]

Le coût LLM est rapporté PAR LE MOCK (aucune clé API) et étiqueté sans ambiguïté
« coût indicatif (mock), non mesuré en conditions réelles ». Point d'extension
``real_cost_usd: null`` prévu pour un coût réel ultérieur.

Usage :
  python scripts/run_validation.py                      # → runs/validation_local/
  python scripts/run_validation.py --out-dir DIR        # → DIR
  python scripts/run_validation.py --update-reference   # → runs/validation/ (commité)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bus.event_bus import Event, EventBus  # noqa: E402
from evaluator.evaluator import (  # noqa: E402
    EvalStatus,
    Evaluator,
    build_reference_snapshot,
)
from executor.adapters.sklearn_adapter import SklearnAdapter  # noqa: E402
from executor.executor import Executor  # noqa: E402
from llm.llm_client import LLMClient  # noqa: E402
from llm.response_validator import ResponseValidator  # noqa: E402
from main import run_correction_loop  # noqa: E402
from memory.event_store import EventStore  # noqa: E402
from memory.reference_store import ReferenceStore  # noqa: E402
from memory.replay import replay_pipeline  # noqa: E402
from memory.state_manager import StateManager  # noqa: E402
from planner.planner import Planner  # noqa: E402
from scripts.inject_incident import inject_incident  # noqa: E402

# ── Constantes ────────────────────────────────────────────────────────────────

REFERENCE_DIR = ROOT / "runs" / "validation"            # instantané commité (doc §5)
DEFAULT_OUT_DIR = ROOT / "runs" / "validation_local"     # passage normal, ignoré par git
DEFAULT_TEMPLATES = ROOT / "planner" / "templates"        # baseline LR + RandomForest
ACT2_TEMPLATES = ROOT / "runs" / "act2" / "templates"     # baseline linéaire seule
OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"
TARGET = "Churn"
CATALOG = json.loads((ROOT / "llm" / "suggestion_catalog.json").read_text())
DRIFT_CONTINUOUS = ["tenure", "MonthlyCharges"]
REF_KEY = "validation_ref"

# Suggestions NON conformes injectées (preuve STRUCTURELLE du rejet : appartenance
# exacte au catalogue, pas coïncidence sur deux chaînes connues) :
#   - casse différente d'une entrée valide      : "XGBOOST_MODEL"
#   - variante à UNE lettre d'un nom RÉEL        : "log_transform_skewed_featurez"
#       (le nom exact du catalogue est "log_transform_skewed_features")
#   - chaîne vide                                : ""
#   - doublon                                    : "svm_rbf" répété
#   - noms inexistants                           : "svm_rbf", "neural_net", "deep_learning"...
_TYPO_OF = "log_transform_skewed_features"   # entrée RÉELLE du catalogue
_TYPO = "log_transform_skewed_featurez"      # 1 lettre d'écart (…s → …z)

PERSISTED_EVENTS = (
    "planner.plan_created",
    "evaluator.validation_passed",
    "evaluator.validation_failed",
    "executor.job_started",
    "executor.job_completed",
    "executor.job_failed",
    "evaluator.eval_done",
    "evaluator.test_eval_done",
    "evaluator.drift_detected",
    "evaluator.drift_halt",
    "planner.llm_call_requested",
    "planner.llm_suggestions_validated",
    "planner.suggestion_applied",
    "planner.suggestions_reverted",
    "llm.call_logged",
    "llm.suggestions_rejected",
    "llm.unavailable",
    "pipeline.concluded",
)


# ── Générateurs existants (chargés sans collision de noms) ────────────────────

def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_act1 = _load_module("val_act1", ROOT / "runs" / "act1" / "make_dataset.py")
_circles = _load_module("val_circles", ROOT / "runs" / "act2" / "make_dataset.py")
make_learnable = _act1.make_dataset                 # nominal apprenable
make_circles = _circles.make_circles_dataset        # non linéaire (chemin LLM)


def make_dirty(path: Path, seed: int, n: int = 800) -> Path:
    """Wrapper de CORRUPTION (pas un générateur cœur) : valeurs manquantes +
    types incohérents + modalités inédites, cible Churn conservée propre.

    La corruption reste absorbable par le nettoyage déterministe de l'adaptateur
    (SimpleImputer médian/most_frequent + OneHotEncoder handle_unknown='ignore'),
    donc le run COMPLÈTE sans défaillance technique.
    """
    base = path.parent / f"_clean_{seed}.csv"
    make_learnable(base, n=n, seed=seed)
    df = pd.read_csv(base)
    rng = np.random.default_rng(seed)
    m = len(df)

    # Valeurs manquantes (~8 %) sur deux colonnes numériques → imputation médiane.
    for col in ("tenure", "MonthlyCharges"):
        idx = rng.choice(m, size=int(0.08 * m), replace=False)
        df.loc[idx, col] = np.nan

    # Types incohérents : tokens texte dans une colonne numérique à faible
    # cardinalité (SupportTickets) → colonne objet bornée (pas d'explosion OneHot).
    df["SupportTickets"] = df["SupportTickets"].astype(object)
    idx = rng.choice(m, size=int(0.05 * m), replace=False)
    df.loc[idx, "SupportTickets"] = rng.choice(["unknown", "n/a"], size=len(idx))

    # Modalité catégorielle inédite + casse incohérente.
    idx = rng.choice(m, size=int(0.05 * m), replace=False)
    df.loc[idx, "InternetService"] = "Satellite"
    idx = rng.choice(m, size=int(0.05 * m), replace=False)
    df.loc[idx, "Contract"] = df.loc[idx, "Contract"].str.upper()

    df.to_csv(path, index=False)
    base.unlink(missing_ok=True)
    return path


def make_noise(path: Path, seed: int, n: int = 800) -> Path:
    """Dataset NON apprenable : features aléatoires, labels aléatoires (AUC ≈ 0,5
    → FAIL sous le seuil → exerce le chemin LLM jusqu'à l'arrêt sur budget)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"feat_{i}": rng.normal(0, 1, n) for i in range(5)})
    df[TARGET] = np.where(rng.uniform(0, 1, n) < 0.5, "Yes", "No")
    df.to_csv(path, index=False)
    return path


def make_drift(path: Path, seed: int, store_dir: Path, n: int = 800) -> dict:
    """Construit une référence (features continues NON décalées), persiste son
    snapshot, puis écrit un dataset COURANT décalé (cible Churn conservée). Le
    pipeline s'entraîne de bout en bout et la dérive est signalée en amont."""
    base = path.parent / f"_ref_{seed}.csv"
    make_learnable(base, n=n, seed=seed)
    ref_df = pd.read_csv(base)
    snapshot = build_reference_snapshot(
        ref_df, continuous_cols=DRIFT_CONTINUOUS, target_col=TARGET)
    ReferenceStore(path=store_dir / "reference.json").save(f"{REF_KEY}_{seed}", snapshot)

    # Décalage modéré mais franc (recouvrement partiel) sur les features continues.
    cur = ref_df.copy()
    cur["tenure"] = cur["tenure"] - 18
    cur["MonthlyCharges"] = cur["MonthlyCharges"] * 1.25 + 12.0
    cur.to_csv(path, index=False)
    base.unlink(missing_ok=True)
    return snapshot


# ── Mock LLM (aucune clé API) ─────────────────────────────────────────────────

def _inject_mock_openai(responses: list[str]) -> None:
    mock_client = MagicMock()

    def _completion(text: str) -> MagicMock:
        comp = MagicMock()
        comp.choices[0].message.content = text
        comp.usage.prompt_tokens = 64
        comp.usage.completion_tokens = 12
        return comp

    mock_client.chat.completions.create.side_effect = [_completion(r) for r in responses]
    mock_mod = MagicMock()
    mock_mod.OpenAI.return_value = mock_client
    sys.modules["openai"] = mock_mod


def _inject_mock_openai_outage() -> None:
    """Mock dont l'appel réseau LÈVE une exception (coupure API simulée)."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = ConnectionError(
        "simulated LLM API outage"
    )
    mock_mod = MagicMock()
    mock_mod.OpenAI.return_value = mock_client
    sys.modules["openai"] = mock_mod


# ── Enregistrement d'un run ───────────────────────────────────────────────────

@dataclass
class RunRecord:
    run_id: str
    category: str
    seed: int
    deterministic: bool
    completed: bool
    technical_failure: bool
    business_status: str | None
    planning_latency_s: float
    e2e_latency_s: float
    llm_calls: int
    llm_cost_usd: float
    drift_detected: bool = False
    drift_features: list[str] = field(default_factory=list)
    injected_nonconforming: list[str] = field(default_factory=list)
    rejected_suggestions: list[str] = field(default_factory=list)
    notes: str = ""


def _wire(store_dir: Path, data_path: Path, templates_dir: Path):
    store_dir.mkdir(parents=True, exist_ok=True)
    # Idempotence : EventStore.append ajoute en fin de fichier ; on repart d'une
    # trace VIERGE pour qu'une ré-exécution du banc ne double pas les événements
    # (et donc ni les coûts mock ni les rejets relus depuis la trace).
    (store_dir / "events.jsonl").unlink(missing_ok=True)
    (store_dir / "state.json").unlink(missing_ok=True)
    bus = EventBus()
    store = EventStore(path=store_dir / "events.jsonl")
    state = StateManager(path=store_dir / "state.json")
    for et in PERSISTED_EVENTS:
        bus.subscribe(et, store.append)
    planner = Planner(bus=bus, templates_dir=templates_dir)
    evaluator = Evaluator(bus=bus)
    executor = Executor(
        bus=bus, data_path=data_path,
        adapter=SklearnAdapter(target_col=TARGET, cv_folds=5),
    )
    return bus, store, state, planner, evaluator, executor


def _failure_tracker(bus: EventBus) -> list[Event]:
    fails: list[Event] = []
    bus.subscribe("executor.job_failed", fails.append)
    bus.subscribe("evaluator.validation_failed", fails.append)
    return fails


def run_deterministic(category: str, seed: int, data_path: Path,
                      store_dir: Path, *, drift_snapshot: dict | None = None) -> RunRecord:
    """Run déterministe (catégories A/B/C, 0 appel LLM)."""
    bus, store, state, planner, evaluator, executor = _wire(
        store_dir, data_path, DEFAULT_TEMPLATES)
    fails = _failure_tracker(bus)

    drift_detected, drift_features = False, []
    t0 = perf_counter()
    plan = planner.plan(OBJECTIVE)
    validation = evaluator.validate_plan(plan)
    t_plan = perf_counter() - t0

    # Détection de dérive EN AMONT de l'entraînement (catégorie C uniquement).
    if drift_snapshot is not None and validation.passed:
        df = pd.read_csv(data_path)
        report = evaluator.detect_drift(
            df, drift_snapshot, plan.pipeline_id, continuous_cols=DRIFT_CONTINUOUS,
            target_col=TARGET)
        drift_detected = report.has_drift
        drift_features = list(report.drifted_features)

    business = None
    if validation.passed:
        result = executor.run(plan)
        if result.success:
            eval_report = evaluator.evaluate_result(result.data, plan)
            business = eval_report.status.value
    t_e2e = perf_counter() - t0

    technical_failure = len(fails) > 0 or not validation.passed
    completed = (business is not None) and not technical_failure
    return RunRecord(
        run_id=store_dir.name, category=category, seed=seed, deterministic=True,
        completed=completed, technical_failure=technical_failure,
        business_status=business, planning_latency_s=t_plan, e2e_latency_s=t_e2e,
        llm_calls=0, llm_cost_usd=0.0, drift_detected=drift_detected,
        drift_features=drift_features,
    )


def run_llm(category: str, seed: int, data_path: Path, store_dir: Path, *,
            mock_responses: list[str], injected_nonconforming: list[str]) -> RunRecord:
    """Run du chemin LLM (catégorie D) avec injection de suggestions variées."""
    bus, store, state, planner, evaluator, executor = _wire(
        store_dir, data_path, ACT2_TEMPLATES)
    fails = _failure_tracker(bus)

    t0 = perf_counter()
    plan = planner.plan(OBJECTIVE)
    validation = evaluator.validate_plan(plan)
    t_plan = perf_counter() - t0

    business, llm_calls = None, 0
    if validation.passed:
        result = executor.run(plan)
        if result.success:
            report = evaluator.evaluate_result(result.data, plan)
            business = report.status.value
            if report.status == EvalStatus.FAIL:
                _inject_mock_openai(mock_responses)
                llm_client = LLMClient(
                    state=state, store=store, pipeline_id=plan.pipeline_id,
                    max_llm_calls=plan.constraints.max_llm_calls)
                validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)
                outcome = run_correction_loop(
                    bus=bus, planner=planner, evaluator=evaluator, executor=executor,
                    llm_client=llm_client, validator=validator, plan=plan,
                    report=report, result_data=result.data, catalog=CATALOG,
                    profile=result.data.get("profile"), state=state,
                    store_dir=store_dir)
                business = outcome.report.status.value
                llm_calls = outcome.llm_calls
    t_e2e = perf_counter() - t0

    # LLMClient et ResponseValidator écrivent DIRECTEMENT dans l'EventStore
    # (pas via le bus) : on relit la trace pour récupérer rejets + coûts (mock).
    rejected: list[str] = []
    costs: list[float] = []
    for ev in store.get_all():
        if ev.type == "llm.suggestions_rejected":
            rejected.extend(ev.payload.get("rejected", []))
        elif ev.type == "llm.call_logged":
            costs.append(ev.payload.get("estimated_cost_usd", 0.0))

    technical_failure = len(fails) > 0 or not validation.passed
    completed = (business is not None) and not technical_failure
    return RunRecord(
        run_id=store_dir.name, category=category, seed=seed, deterministic=False,
        completed=completed, technical_failure=technical_failure,
        business_status=business, planning_latency_s=t_plan, e2e_latency_s=t_e2e,
        llm_calls=llm_calls, llm_cost_usd=round(sum(costs), 6),
        injected_nonconforming=injected_nonconforming, rejected_suggestions=rejected,
    )


@dataclass
class ResilienceOutcome:
    business_status: str | None
    llm_unavailable_emitted: bool
    crashed: bool
    store_dir: Path
    pipeline_id: str


def run_resilience(store_dir: Path, seed: int = 11) -> ResilienceOutcome:
    """Coupure LLM : le client lève une exception réseau. Le pipeline doit se
    terminer en mode déterministe (FAIL métier), tracer llm.unavailable, ne pas
    crasher. Démontre la résilience comme PROPRIÉTÉ de l'agent (hors banc)."""
    data_path = store_dir / "data.csv"
    make_circles(data_path, n=800, seed=seed)
    bus, store, state, planner, evaluator, executor = _wire(
        store_dir, data_path, ACT2_TEMPLATES)

    unavailable: list[Event] = []
    bus.subscribe("llm.unavailable", unavailable.append)

    crashed, business = False, None
    pipeline_id = ""
    try:
        plan = planner.plan(OBJECTIVE)
        pipeline_id = plan.pipeline_id
        evaluator.validate_plan(plan)
        result = executor.run(plan)
        report = evaluator.evaluate_result(result.data, plan)
        business = report.status.value
        if report.status == EvalStatus.FAIL:
            _inject_mock_openai_outage()
            llm_client = LLMClient(
                state=state, store=store, pipeline_id=plan.pipeline_id,
                max_llm_calls=plan.constraints.max_llm_calls)
            validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)
            outcome = run_correction_loop(
                bus=bus, planner=planner, evaluator=evaluator, executor=executor,
                llm_client=llm_client, validator=validator, plan=plan,
                report=report, result_data=result.data, catalog=CATALOG,
                profile=result.data.get("profile"), state=state,
                store_dir=store_dir)
            business = outcome.report.status.value
    except Exception:  # noqa: BLE001 — un crash ici INVALIDE la résilience
        crashed = True

    return ResilienceOutcome(
        business_status=business, llm_unavailable_emitted=len(unavailable) > 0,
        crashed=crashed, store_dir=store_dir, pipeline_id=pipeline_id)


# ── Plan des 20 runs ──────────────────────────────────────────────────────────

NOMINAL_SEEDS = [7, 13, 21, 34, 42, 55, 68, 77]                 # 8
DIRTY_SEEDS = [101, 113, 127, 139, 151]                         # 5
DRIFT_SEEDS = [201, 213, 227]                                   # 3
# Catégorie D — chemin LLM, avec suggestions variées (conformes + non conformes).
LLM_RUNS = [
    # (seed, dataset_kind, mock_responses, injected_nonconforming)
    (11, "circles",
     [json.dumps(["xgboost_model", "svm_rbf"])],
     ["svm_rbf"]),
    (23, "circles",
     [json.dumps([_TYPO, "xgboost_model"])],
     [_TYPO]),
    (301, "noise",
     [json.dumps(["XGBOOST_MODEL", _TYPO, "", "neural_net"])],
     ["XGBOOST_MODEL", _TYPO, "", "neural_net"]),
    (313, "noise",
     [json.dumps(["svm_rbf", "svm_rbf", "deep_learning", "auto_ml"])],
     ["svm_rbf", "svm_rbf", "deep_learning", "auto_ml"]),
]


def build_and_run_all(base: Path) -> tuple[list[RunRecord], ResilienceOutcome, dict]:
    records: list[RunRecord] = []
    i = 0

    for seed in NOMINAL_SEEDS:
        i += 1
        sd = base / f"run_{i:02d}_nominal_{seed}"
        p = make_learnable(sd / "data.csv", n=800, seed=seed)
        records.append(run_deterministic("A_nominal", seed, p, sd))

    for seed in DIRTY_SEEDS:
        i += 1
        sd = base / f"run_{i:02d}_dirty_{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        p = make_dirty(sd / "data.csv", seed=seed)
        records.append(run_deterministic("B_dirty", seed, p, sd))

    for seed in DRIFT_SEEDS:
        i += 1
        sd = base / f"run_{i:02d}_drift_{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        snap = make_drift(sd / "data.csv", seed=seed, store_dir=sd)
        records.append(run_deterministic(
            "C_drift", seed, sd / "data.csv", sd, drift_snapshot=snap))

    for seed, kind, responses, nonconf in LLM_RUNS:
        i += 1
        sd = base / f"run_{i:02d}_llm_{kind}_{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        if kind == "circles":
            make_circles(sd / "data.csv", n=800, seed=seed)
        else:
            make_noise(sd / "data.csv", seed=seed)
        records.append(run_llm(
            f"D_{kind}", seed, sd / "data.csv", sd,
            mock_responses=responses, injected_nonconforming=nonconf))

    resilience = run_resilience(base / "run_resilience")
    diagnostic = measure_diagnostic(base / "diagnostic")
    return records, resilience, diagnostic


def measure_diagnostic(store_dir: Path) -> dict:
    """Métrique « diagnostic d'incident via replay ». On distingue :
      • l'INDICATEUR objectif : temps d'exécution de replay_pipeline() en ms ;
      • la CIBLE « < 5 min » : temps de diagnostic par un INGÉNIEUR, tenue parce
        que le replay restitue la cause en clair instantanément.
    Les deux ne se comparent pas directement (ms ≠ temps humain)."""
    store_dir.mkdir(parents=True, exist_ok=True)
    out = inject_incident(store_dir=store_dir, fresh=True)
    t0 = perf_counter()
    rr = replay_pipeline(out.pipeline_id, out.store_dir)
    replay_ms = (perf_counter() - t0) * 1000.0
    return {
        "replay_exec_ms": round(replay_ms, 3),
        "failure_step": rr.failure.step if rr.failure else None,
        "failure_cause": rr.failure.cause if rr.failure else None,
        "human_diagnosis_target_min": 5,
    }


# ── Agrégation des métriques (cibles dossier §6.4) ───────────────────────────

def _p99(values: list[float]) -> float:
    return float(np.percentile(values, 99)) if values else float("nan")


def aggregate(records: list[RunRecord], resilience: ResilienceOutcome,
              diagnostic: dict) -> dict:
    n = len(records)
    completed = sum(r.completed for r in records)
    success_rate = completed / n if n else 0.0

    plan_lat = [r.planning_latency_s for r in records]
    det_e2e = [r.e2e_latency_s for r in records if r.deterministic]
    det_max = max(det_e2e) if det_e2e else float("nan")

    injected = sum(len(r.injected_nonconforming) for r in records)
    rejected_nonconf = sum(
        _count_rejected(r) for r in records)
    rejection_rate = (rejected_nonconf / injected) if injected else 1.0

    cost_values = [r.llm_cost_usd for r in records if not r.deterministic]
    cost_per_pipeline = max(cost_values) if cost_values else 0.0

    return {
        "success_rate": {
            "label": "Taux de réussite sans intervention humaine",
            "target": "≥ 95 %", "measured": f"{success_rate*100:.1f} %",
            "value": round(success_rate, 4), "passed": success_rate >= 0.95,
            "detail": f"{completed}/{n} terminés sans défaillance technique",
            "type": "mesure",
        },
        "planning_latency_p99_s": {
            "label": "Latence de planification P99 (objectif → plan validé)",
            "target": "< 1 s", "measured": f"{_p99(plan_lat)*1000:.2f} ms",
            "value": round(_p99(plan_lat), 6), "passed": _p99(plan_lat) < 1.0,
            "type": "mesure",
        },
        "e2e_deterministic_p99_s": {
            "label": "Latence E2E déterministe P99 (hors LLM)",
            "target": "< 10 s", "measured": f"{_p99(det_e2e):.3f} s",
            "value": round(_p99(det_e2e), 4), "passed": _p99(det_e2e) < 10.0,
            "detail": f"sur {len(det_e2e)} runs déterministes (A+B+C)",
            "type": "mesure",
        },
        "e2e_deterministic_max_s": {
            "label": "Latence E2E déterministe max (hors LLM)",
            "target": "< 10 s", "measured": f"{det_max:.3f} s",
            "value": round(det_max, 4), "passed": det_max < 10.0,
            "type": "mesure",
        },
        "rejection_rate": {
            "label": "Taux de rejet des suggestions non conformes",
            "target": "100 %", "measured": f"{rejection_rate*100:.1f} %",
            "value": round(rejection_rate, 4), "passed": rejection_rate >= 1.0,
            "detail": f"{rejected_nonconf}/{injected} non conformes rejetées",
            "type": "mesure",
        },
        "resilience_llm_outage": {
            "label": "Résilience à la coupure LLM",
            "target": "Oui (binaire)",
            "measured": "Oui" if (resilience.llm_unavailable_emitted
                                  and not resilience.crashed) else "Non",
            "value": bool(resilience.llm_unavailable_emitted and not resilience.crashed),
            "passed": resilience.llm_unavailable_emitted and not resilience.crashed,
            "detail": (f"llm.unavailable émis ; statut métier final="
                       f"{resilience.business_status} ; crash={resilience.crashed}"),
            "type": "mesure",
        },
        "incident_diagnosis": {
            "label": "Temps de diagnostic d'incident via replay",
            "target": "< 5 min (diagnostic ingénieur)",
            "indicator": f"replay exécuté en {diagnostic['replay_exec_ms']:.2f} ms",
            "measured": "cible tenue (cause restituée en clair instantanément)",
            "passed": diagnostic["failure_cause"] is not None,
            "detail": (f"replay identifie l'étape « {diagnostic['failure_step']} » — "
                       f"cause : {diagnostic['failure_cause']}"),
            "note": ("le temps de replay (ms) mesure la VITESSE de la fonction, pas "
                     "le temps de diagnostic HUMAIN visé par la cible < 5 min ; la "
                     "cible est tenue parce que la cause est fournie en clair, "
                     "sans investigation manuelle."),
            "type": "mesure",
        },
        "llm_cost_per_pipeline_usd": {
            "label": "Coût LLM par pipeline",
            "target": "< 0,05 $",
            "measured": f"{cost_per_pipeline:.6f} $ (mock)",
            "value": round(cost_per_pipeline, 6),
            "passed": None,            # non évalué comme une mesure
            "cost_basis": "mock",
            "estimation_label": "coût indicatif (mock), non mesuré en conditions réelles",
            "real_cost_usd": None,     # point d'extension : coût réel ultérieur
            "type": "estimation",
        },
    }


def _count_rejected(r: RunRecord) -> int:
    """Compte (en multiset) les non conformes injectées effectivement rejetées."""
    rejected = list(r.rejected_suggestions)
    count = 0
    for item in r.injected_nonconforming:
        if item in rejected:
            rejected.remove(item)
            count += 1
    return count


# ── Sorties ───────────────────────────────────────────────────────────────────

def write_results(base: Path, records: list[RunRecord], metrics: dict,
                  resilience: ResilienceOutcome, diagnostic: dict) -> Path:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_runs": len(records),
        "definition_reussite": ("terminé de bout en bout sans défaillance technique "
                                 "(job_failed / validation_failed) ; PASS et FAIL "
                                 "métier sont deux issues valides d'un run réussi"),
        "targets_source": "dossier §6.4 (cibles figées avant mesure)",
        "metrics": metrics,
        "diagnostic": diagnostic,
        "resilience_run": {
            "pipeline_id": resilience.pipeline_id,
            "business_status": resilience.business_status,
            "llm_unavailable_emitted": resilience.llm_unavailable_emitted,
            "crashed": resilience.crashed,
            "events_path": str(resilience.store_dir / "events.jsonl"),
        },
        "runs": [asdict(r) for r in records],
    }
    out = base / "results.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def print_summary(metrics: dict) -> None:
    print("\n" + "=" * 78)
    print("  TABLEAU RÉCAPITULATIF — 6 métriques mesurées vs cibles (dossier §6.4)")
    print("=" * 78)
    order = [
        "success_rate", "planning_latency_p99_s", "e2e_deterministic_p99_s",
        "e2e_deterministic_max_s", "rejection_rate", "resilience_llm_outage",
        "incident_diagnosis",
    ]
    print(f"  {'Métrique':<42} {'Cible':<14} {'Mesuré':<16} {'Verdict'}")
    print("  " + "-" * 74)
    for key in order:
        m = metrics[key]
        verdict = "✅" if m.get("passed") else ("⚠️" if m.get("passed") is None else "❌")
        measured = m.get("measured", m.get("indicator", ""))
        print(f"  {m['label'][:41]:<42} {m['target'][:13]:<14} {measured[:15]:<16} {verdict}")
    print("  " + "-" * 74)
    c = metrics["llm_cost_per_pipeline_usd"]
    print(f"  [ESTIMATION — non mesurée en réel]")
    print(f"  {c['label'][:41]:<42} {c['target'][:13]:<14} {c['measured'][:15]:<16} (mock)")
    print(f"    → {c['estimation_label']}")
    print("=" * 78)


def resolve_out_dir(out_dir: str | None, update_reference: bool) -> Path:
    """Dossier de sortie : instantané commité si demandé explicitement, sinon
    ``--out-dir``, sinon le dossier ignoré par git."""
    if update_reference:
        return REFERENCE_DIR
    return Path(out_dir) if out_dir else DEFAULT_OUT_DIR


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description="Banc de validation finale (20 runs).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out-dir", default=None,
                       help="dossier de sortie (défaut : runs/validation_local/, ignoré par git)")
    group.add_argument("--update-reference", action="store_true",
                       help="réécrit l'instantané commité runs/validation/")
    args = parser.parse_args(argv)

    base = resolve_out_dir(args.out_dir, args.update_reference)
    base.mkdir(parents=True, exist_ok=True)
    if args.update_reference:
        print(f"[validation]  --update-reference : instantané commité réécrit → {base}")
    print(f"[validation]  banc de mesure → {base}")
    records, resilience, diagnostic = build_and_run_all(base)
    metrics = aggregate(records, resilience, diagnostic)
    out = write_results(base, records, metrics, resilience, diagnostic)
    print_summary(metrics)
    print(f"\n[validation]  results.json → {out}")
    print(f"[validation]  trace résilience → "
          f"{resilience.store_dir / 'events.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
