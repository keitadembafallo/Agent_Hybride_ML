"""Benchmark public IGNIS sur l'AutoML Benchmark d'OpenML — ISOLÉ, ne touche
AUCUN module cœur.

Objectif (recommandation stratégique n°1 du rapport comparatif) : produire un
**chiffre public reproductible** de la qualité des modèles produits par IGNIS,
pour sortir de « non mesuré ». On mesure l'AUC de validation croisée (5 folds,
seed figé) sur un sous-ensemble BINAIRE de l'AutoML Benchmark d'OpenML /
OpenML-CC18 — le périmètre assumé d'IGNIS (classification tabulaire binaire).

Deux modes, tous deux passant par le pipeline PEEM complet
(Planner → Evaluator.validate_plan → Executor → Evaluator.evaluate_result) :

  • baseline : le plan déterministe du template (LogisticRegression + RandomForest).
  • boosted  : plan ENRICHI des vrais boosters (xgboost_model + lightgbm_model),
               construit via ``planner.build_enriched_plan`` puis **re-validé par
               l'Evaluator** avant exécution — l'architecture n'est jamais
               contournée. Requiert xgboost / lightgbm installés (sinon repli
               HistGradientBoosting, cf. adaptateur) ; le score reste honnête et
               l'étiquette ``booster_backend`` dit lequel a réellement tourné.

Le meilleur modèle est retenu par AUC (comportement natif de l'adaptateur). Le
seuil métier (0,75) sert d'indication PASS/FAIL, pas de filtre : on rapporte
l'AUC mesurée quoi qu'il arrive.

Reproductibilité : liste de datasets figée (IDs OpenML), seeds figés dans
l'adaptateur (random_state=42, cv shuffle=42). Deux exécutions donnent le même
chiffre à la précision flottante près.

Prérequis : ``pip install openml`` et un accès réseau (téléchargement OpenML,
mis en cache localement par openml après le premier appel).

Usage :
    python scripts/run_openml_benchmark.py                 # suite figée, mode boosted
    python scripts/run_openml_benchmark.py --mode baseline
    python scripts/run_openml_benchmark.py --datasets 31,37,1462
    python scripts/run_openml_benchmark.py --max-rows 3000 # borne de temps (échantillon seed=42)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

# LightGBM refit sous cross_val_predict déclenche un UserWarning sklearn cosmétique
# (« X does not have valid feature names ») sans effet sur les scores. On le tait
# pour garder la sortie du benchmark lisible.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)
# FLAML (estimateur lrl1) passe encore n_jobs à LogisticRegression → FutureWarning
# sklearn 1.8, cosmétique et hors de notre contrôle.
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bus.event_bus import Event, EventBus  # noqa: E402
from evaluator.evaluator import EvalStatus, Evaluator  # noqa: E402
from executor.adapters.sklearn_adapter import (  # noqa: E402
    _LIGHTGBM_AVAILABLE,
    _XGBOOST_AVAILABLE,
    SklearnAdapter,
)
from executor.executor import Executor  # noqa: E402
from memory.event_store import EventStore  # noqa: E402
from planner.planner import Planner  # noqa: E402

# ── Constantes ────────────────────────────────────────────────────────────────

STORE_DIR = ROOT / "runs" / "benchmark"
TARGET = "target"                 # colonne cible canonique injectée dans le CSV
OBJECTIVE = "tabular classification pipeline on a CSV dataset (roc auc)"
BOOSTER_ENRICHMENTS = ["xgboost_model", "lightgbm_model"]

PERSISTED_EVENTS = (
    "planner.plan_created",
    "evaluator.validation_passed",
    "evaluator.validation_failed",
    "executor.job_started",
    "executor.job_completed",
    "executor.job_failed",
    "evaluator.eval_done",
    "planner.suggestion_applied",
)

# Sous-ensemble BINAIRE figé de l'AutoML Benchmark d'OpenML / OpenML-CC18.
# (id OpenML, nom lisible) — datasets petits/moyens pour un temps borné en
# mono-thread déterministe. Plusieurs figurent dans l'AutoML Benchmark officiel
# (credit-g, phoneme, blood-transfusion, kr-vs-kp, credit-approval/Australian).
BENCHMARK_SUITE: list[tuple[int, str]] = [
    (31, "credit-g"),
    (37, "diabetes"),
    (29, "credit-approval"),
    (15, "breast-w"),
    (50, "tic-tac-toe"),
    (1462, "banknote-authentication"),
    (1464, "blood-transfusion-service-center"),
    (1480, "ilpd"),
    (1494, "qsar-biodeg"),
    (1489, "phoneme"),
]


# ── Chargement d'un dataset OpenML → CSV binaire ──────────────────────────────

def fetch_openml_binary(dataset_id: int, out_csv: Path, max_rows: int | None) -> dict:
    """Télécharge un dataset OpenML, le réduit à une cible binaire propre et
    l'écrit en CSV avec la colonne cible canonique ``target``.

    Retourne un descriptif (lignes/colonnes/classes). Lève ValueError si la cible
    n'est pas binaire (hors périmètre IGNIS) — le run l'attrape et SKIP le dataset.
    """
    import openml  # import local : dépendance optionnelle du benchmark

    ds = openml.datasets.get_dataset(dataset_id, download_data=True)
    X, y, _cat, _names = ds.get_data(target=ds.default_target_attribute)

    frame = X.copy()
    frame[TARGET] = y
    # Lignes à cible manquante = inutilisables.
    frame = frame.dropna(subset=[TARGET])

    n_classes = frame[TARGET].nunique(dropna=True)
    if n_classes != 2:
        raise ValueError(
            f"cible non binaire ({n_classes} classes) — hors périmètre IGNIS"
        )

    if max_rows is not None and len(frame) > max_rows:
        # Échantillon stratifié déterministe (seed figé) pour borner le temps.
        frac = max_rows / len(frame)
        frame = (
            frame.groupby(TARGET, group_keys=False)
            .apply(lambda g: g.sample(frac=frac, random_state=42))
            .reset_index(drop=True)
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    return {
        "n_rows": int(len(frame)),
        "n_features": int(frame.shape[1] - 1),
        "class_balance": {
            str(k): int(v) for k, v in frame[TARGET].value_counts().items()
        },
    }


# ── Câblage d'un run (isolé, trace vierge par dataset) ────────────────────────

def _make_adapter(engine: str):
    """Fabrique l'adaptateur exécuteur : sklearn (défaut) ou FLAML (reco n°2)."""
    if engine == "flaml":
        from executor.adapters.flaml_adapter import FLAMLAdapter
        return FLAMLAdapter(target_col=TARGET, cv_folds=5)
    return SklearnAdapter(target_col=TARGET, cv_folds=5)


def _wire(store_dir: Path, data_path: Path, engine: str):
    store_dir.mkdir(parents=True, exist_ok=True)
    # Trace vierge : une ré-exécution ne double pas les événements.
    (store_dir / "events.jsonl").unlink(missing_ok=True)
    bus = EventBus()
    store = EventStore(path=store_dir / "events.jsonl")
    for et in PERSISTED_EVENTS:
        bus.subscribe(et, store.append)
    planner = Planner(bus=bus)
    evaluator = Evaluator(bus=bus)
    executor = Executor(
        bus=bus, data_path=data_path, adapter=_make_adapter(engine),
    )
    return bus, store, planner, evaluator, executor


# ── Un run IGNIS sur un dataset ───────────────────────────────────────────────

@dataclass
class BenchRecord:
    dataset_id: int
    name: str
    mode: str
    n_rows: int
    n_features: int
    auc: float | None
    f1: float | None
    log_loss: float | None
    best_model: str | None
    threshold: float | None
    business_status: str | None
    e2e_latency_s: float
    completed: bool
    technical_failure: bool
    skipped: bool = False
    note: str = ""
    class_balance: dict = field(default_factory=dict)


def run_one(dataset_id: int, name: str, mode: str, base: Path,
            max_rows: int | None, engine: str = "sklearn") -> BenchRecord:
    store_dir = base / f"{dataset_id}_{name}_{engine}_{mode}"
    data_path = store_dir / "data.csv"

    try:
        info = fetch_openml_binary(dataset_id, data_path, max_rows)
    except Exception as exc:  # réseau, cible non binaire, parsing OpenML…
        return BenchRecord(
            dataset_id=dataset_id, name=name, mode=mode, n_rows=0, n_features=0,
            auc=None, f1=None, log_loss=None, best_model=None, threshold=None,
            business_status=None, e2e_latency_s=0.0, completed=False,
            technical_failure=True, skipped=True,
            note=f"skip: {type(exc).__name__}: {exc}",
        )

    bus, store, planner, evaluator, executor = _wire(store_dir, data_path, engine)
    fails: list[Event] = []
    bus.subscribe("executor.job_failed", fails.append)
    bus.subscribe("evaluator.validation_failed", fails.append)

    t0 = perf_counter()
    plan = planner.plan(OBJECTIVE)
    validation = evaluator.validate_plan(plan)
    if not validation.passed:
        return BenchRecord(
            dataset_id=dataset_id, name=name, mode=mode, n_rows=info["n_rows"],
            n_features=info["n_features"], auc=None, f1=None, log_loss=None,
            best_model=None, threshold=plan.constraints.min_auc_threshold,
            business_status=None, e2e_latency_s=perf_counter() - t0,
            completed=False, technical_failure=True,
            note="plan validation failed", class_balance=info["class_balance"],
        )

    # Mode boosted (exécuteur sklearn) : plan enrichi des vrais boosters,
    # RE-VALIDÉ par l'Evaluator avant exécution (PEEM jamais contournée).
    # Avec l'exécuteur FLAML, la sélection de modèle est faite par FLAML lui-même
    # → on n'ajoute pas d'enrichissement modèle.
    if mode == "boosted" and engine == "sklearn":
        plan = planner.build_enriched_plan(plan, BOOSTER_ENRICHMENTS)
        rev = evaluator.validate_plan(plan)
        if not rev.passed:
            return BenchRecord(
                dataset_id=dataset_id, name=name, mode=mode, n_rows=info["n_rows"],
                n_features=info["n_features"], auc=None, f1=None, log_loss=None,
                best_model=None, threshold=plan.constraints.min_auc_threshold,
                business_status=None, e2e_latency_s=perf_counter() - t0,
                completed=False, technical_failure=True,
                note="enriched plan re-validation failed",
                class_balance=info["class_balance"],
            )

    result = executor.run(plan)
    if not result.success:
        return BenchRecord(
            dataset_id=dataset_id, name=name, mode=mode, n_rows=info["n_rows"],
            n_features=info["n_features"], auc=None, f1=None, log_loss=None,
            best_model=None, threshold=plan.constraints.min_auc_threshold,
            business_status=None, e2e_latency_s=perf_counter() - t0,
            completed=False, technical_failure=True,
            note=f"execution failed: {result.error}",
            class_balance=info["class_balance"],
        )

    report = evaluator.evaluate_result(result.data, plan)
    t_e2e = perf_counter() - t0

    return BenchRecord(
        dataset_id=dataset_id, name=name, mode=mode, n_rows=info["n_rows"],
        n_features=info["n_features"], auc=round(report.auc, 6),
        f1=round(report.f1, 6), log_loss=round(report.log_loss, 6),
        best_model=result.data.get("best_model"),
        threshold=report.threshold, business_status=report.status.value,
        e2e_latency_s=round(t_e2e, 3),
        completed=(len(fails) == 0), technical_failure=(len(fails) > 0),
        class_balance=info["class_balance"],
    )


# ── Agrégation ────────────────────────────────────────────────────────────────

def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 6) if xs else None


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    m = len(s) // 2
    return round((s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2), 6)


def aggregate(records: list[BenchRecord], mode: str, engine: str) -> dict:
    scored = [r for r in records if r.auc is not None]
    aucs = [r.auc for r in scored]
    passes = sum(
        1 for r in scored if r.business_status == EvalStatus.PASS.value
    )
    booster_backend = (
        "xgboost+lightgbm (réels)"
        if (_XGBOOST_AVAILABLE and _LIGHTGBM_AVAILABLE)
        else "HistGradientBoosting (repli — boosters non installés)"
    )
    if engine == "flaml":
        model_engine = "FLAML (recherche bornée par itérations, seed 42)"
    elif mode == "boosted":
        model_engine = booster_backend
    else:
        model_engine = "n/a (baseline LR+RF)"
    return {
        "mode": mode,
        "executor_engine": engine,
        "booster_backend": model_engine,
        "n_datasets_total": len(records),
        "n_datasets_scored": len(scored),
        "n_datasets_skipped": sum(1 for r in records if r.skipped),
        "mean_auc": _mean(aucs),
        "median_auc": _median(aucs),
        "min_auc": round(min(aucs), 6) if aucs else None,
        "max_auc": round(max(aucs), 6) if aucs else None,
        "pass_at_threshold": {
            "threshold": 0.75,
            "n_pass": passes,
            "rate": round(passes / len(scored), 4) if scored else None,
        },
        "metric": "roc_auc, 5-fold CV out-of-fold, best-model-by-AUC",
    }


# ── Sorties ───────────────────────────────────────────────────────────────────

def write_results(base: Path, records: list[BenchRecord], summary: dict) -> Path:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "OpenML AutoML Benchmark / OpenML-CC18 (sous-ensemble binaire)",
        "scope": "classification tabulaire binaire — périmètre assumé d'IGNIS",
        "reproducibility": (
            "datasets figés (IDs OpenML), seeds figés (random_state=42, "
            "cv shuffle=42), boosters mono-thread déterministes"
        ),
        "summary": summary,
        "datasets": [asdict(r) for r in records],
    }
    out = base / f"openml_results_{summary['executor_engine']}_{summary['mode']}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def print_summary(records: list[BenchRecord], summary: dict) -> None:
    print("\n" + "=" * 82)
    print(f"  BENCHMARK OpenML — exécuteur {summary['executor_engine'].upper()} "
          f"/ mode {summary['mode'].upper()}")
    print(f"  moteur modèle : {summary['booster_backend']}")
    print("=" * 82)
    print(f"  {'Dataset':<34} {'lignes':>7} {'AUC':>8} {'best model':<20} {'PASS'}")
    print("  " + "-" * 78)
    for r in records:
        if r.skipped:
            print(f"  {r.name[:33]:<34} {'—':>7} {'skip':>8}  {r.note[:38]}")
            continue
        if r.auc is None:
            print(f"  {r.name[:33]:<34} {r.n_rows:>7} {'ERR':>8}  {r.note[:38]}")
            continue
        verdict = "✅" if r.business_status == EvalStatus.PASS.value else "—"
        print(f"  {r.name[:33]:<34} {r.n_rows:>7} {r.auc:>8.4f} "
              f"{(r.best_model or '')[:19]:<20} {verdict}")
    print("  " + "-" * 78)
    print(f"  Datasets scorés : {summary['n_datasets_scored']}/"
          f"{summary['n_datasets_total']}"
          f"  (skippés : {summary['n_datasets_skipped']})")
    print(f"  AUC moyenne     : {summary['mean_auc']}   "
          f"médiane : {summary['median_auc']}   "
          f"[min {summary['min_auc']} — max {summary['max_auc']}]")
    p = summary["pass_at_threshold"]
    print(f"  PASS @ {p['threshold']}     : {p['n_pass']}/"
          f"{summary['n_datasets_scored']}  (taux {p['rate']})")
    print("=" * 82)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_openml_benchmark",
        description="Benchmark public d'IGNIS sur l'AutoML Benchmark d'OpenML",
    )
    p.add_argument("--executor", choices=["sklearn", "flaml"], default="sklearn",
                   help="moteur d'entraînement : sklearn (défaut) ou FLAML (reco n°2)")
    p.add_argument("--mode", choices=["baseline", "boosted"], default="boosted",
                   help="baseline = LR+RF ; boosted = + vrais boosters "
                        "(ignoré si --executor flaml : FLAML choisit le modèle)")
    p.add_argument("--datasets", default="",
                   help="IDs OpenML séparés par des virgules (défaut : suite figée)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="borne de lignes (échantillon stratifié seed=42) pour limiter le temps")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

    args = _parse_args(argv)

    if args.datasets.strip():
        ids = [int(x) for x in args.datasets.split(",") if x.strip()]
        by_id = dict(BENCHMARK_SUITE)
        suite = [(i, by_id.get(i, f"openml_{i}")) for i in ids]
    else:
        suite = BENCHMARK_SUITE

    base = STORE_DIR
    base.mkdir(parents=True, exist_ok=True)
    print(f"[benchmark]  executor={args.executor}  mode={args.mode}  "
          f"datasets={len(suite)}  → {base}")
    if args.executor == "sklearn" and args.mode == "boosted" and not (
            _XGBOOST_AVAILABLE and _LIGHTGBM_AVAILABLE):
        print("[benchmark]  ⚠️  xgboost/lightgbm non installés → repli "
              "HistGradientBoosting (le score reste valide mais n'est pas 'vrais boosters')")

    records: list[BenchRecord] = []
    for did, name in suite:
        print(f"[benchmark]  → {name} (id={did}) …", flush=True)
        rec = run_one(did, name, args.mode, base, args.max_rows, engine=args.executor)
        if rec.skipped:
            print(f"[benchmark]    {rec.note}")
        elif rec.auc is not None:
            print(f"[benchmark]    AUC={rec.auc:.4f}  best={rec.best_model}  "
                  f"({rec.e2e_latency_s:.1f}s)")
        else:
            print(f"[benchmark]    {rec.note}")
        records.append(rec)

    summary = aggregate(records, args.mode, args.executor)
    out = write_results(base, records, summary)
    print_summary(records, summary)
    print(f"\n[benchmark]  results → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
