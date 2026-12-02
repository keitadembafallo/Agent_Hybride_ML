from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from bus.event_bus import Event, EventBus
from evaluator.multiclass_metrics import (
    AUC_METRIC as _MULTICLASS_AUC_METRIC,
    multiclass_metrics,
    per_class_by_label,
)
from planner.planner import SUPPORTED_TASKS, TASK_MULTICLASS, Plan, plan_task
from evaluator.regression_metrics import METRIC as _REGRESSION_METRIC
from evaluator.regression_metrics import regression_metrics
from planner.planner import TASK_REGRESSION

_EVENT_VALIDATION_PASSED = "evaluator.validation_passed"
_EVENT_VALIDATION_FAILED = "evaluator.validation_failed"
_EVENT_EVAL_DONE = "evaluator.eval_done"
_EVENT_TEST_EVAL_DONE = "evaluator.test_eval_done"
_EVENT_DRIFT_DETECTED = "evaluator.drift_detected"
_EVENT_DRIFT_HALT = "evaluator.drift_halt"

# ── Seuils de dérive (PSI) ────────────────────────────────────────────────────
# Source unique de vérité : le code n'avait aucun seuil de dérive préexistant
# (les 0.25 du dépôt sont des valeurs de données, pas de la config).
DRIFT_THRESHOLD = 0.2          # seuil d'ALERTE : PSI >= 0.2 → dérive signalée
DRIFT_HALT_THRESHOLD = 0.3     # seuil de SUSPENSION (opt-in), distinct de l'alerte
_DRIFT_EPS = 1e-6              # epsilon appliqué sur les COMPTES (proportions ∑ = 1)
_DEFAULT_N_BINS = 10


# ── Validation ────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)


def _validate_plan_structure(plan: Plan) -> list[str]:
    errors: list[str] = []

    if not plan.pipeline_id or not plan.pipeline_id.strip():
        errors.append("pipeline_id is empty")

    if not plan.steps:
        errors.append("plan has no steps")

    if plan.constraints.max_llm_calls < 0:
        errors.append(
            f"max_llm_calls must be >= 0, got {plan.constraints.max_llm_calls}"
        )

    if not (0.0 <= plan.constraints.min_auc_threshold <= 1.0):
        errors.append(
            f"min_auc_threshold must be in [0, 1], got {plan.constraints.min_auc_threshold}"
        )

    # Default-deny on the declared task: only binary (no ``task`` key, every
    # existing plan) and multiclass are executable.
    task = plan_task(plan)
    if task not in SUPPORTED_TASKS:
        errors.append(f"unknown task '{task}', supported: {list(SUPPORTED_TASKS)}")

    return errors


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvalStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


@dataclass
class EvalReport:
    status: EvalStatus
    auc: float
    f1: float
    log_loss: float
    threshold: float
    pipeline_id: str = ""
    # Multi-class only (defaults keep every binary report unchanged).
    task: str = "binary"
    auc_per_class: dict | None = None
    # Regression only: ``auc`` then carries the decision score (R²), f1 and
    # log_loss are None, and the explicit metrics are below.
    r2: float | None = None
    rmse: float | None = None
    mae: float | None = None


def _compute_metrics(y_true: list, y_pred_proba: list) -> tuple[float, float, float]:
    """Return (auc, f1, log_loss). y_pred_proba are probabilities for the positive class."""
    auc = float(roc_auc_score(y_true, y_pred_proba))
    y_pred_binary = [1 if p >= 0.5 else 0 for p in y_pred_proba]
    f1 = float(f1_score(y_true, y_pred_binary, zero_division=0))
    ll = float(log_loss(y_true, y_pred_proba))
    return auc, f1, ll


# ── Détection de dérive (PSI) ─────────────────────────────────────────────────
#
# PSI = Σ_bin (pct_courant − pct_référence) × ln(pct_courant / pct_référence)
#
# Binning en quantiles calculé SUR LA RÉFÉRENCE, nombre de bins FIXE. Les bins
# vides sont gérés par un epsilon appliqué AVANT division (sur les comptes), de
# sorte que les proportions somment exactement à 1 (pas de plancher post-division
# qui fausserait la somme). Une feature trop dégénérée pour être binnée sur
# n_bins (moins de n_bins valeurs distinctes, ou bornes de quantiles non
# strictement croissantes) est EXCLUE du calcul et signalée — jamais binnée sur
# un nombre de bins réduit, ce qui rendrait le PSI incomparable au seuil.


def _quantile_edges(reference: np.ndarray, n_bins: int) -> np.ndarray:
    """Bornes de bins = quantiles de la référence (n_bins+1 bornes finies)."""
    ref = np.asarray(reference, dtype=float)
    ref = ref[~np.isnan(ref)]
    return np.percentile(ref, np.linspace(0.0, 100.0, n_bins + 1))


def _capped_edges(edges: np.ndarray) -> np.ndarray:
    """Ouvre les bornes extrêmes (±inf) pour capter les valeurs hors plage."""
    e = np.array(edges, dtype=float)
    e[0], e[-1] = -np.inf, np.inf
    return e


def _edges_strictly_increasing(edges: np.ndarray) -> bool:
    return bool(np.all(np.diff(_capped_edges(edges)) > 0))


def _proportions(values: np.ndarray, edges: np.ndarray, n_bins: int) -> np.ndarray:
    """Proportions par bin avec epsilon sur les comptes → somme exacte = 1."""
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    counts, _ = np.histogram(vals, bins=_capped_edges(edges))
    total = counts.sum()
    # (counts + eps) / (total + eps × n_bins) : la somme vaut exactement 1.
    return (counts + _DRIFT_EPS) / (total + _DRIFT_EPS * n_bins)


def _psi_core(ref_pct: np.ndarray, cur_pct: np.ndarray) -> float:
    ref_pct = np.asarray(ref_pct, dtype=float)
    cur_pct = np.asarray(cur_pct, dtype=float)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_psi(reference, current, n_bins: int = _DEFAULT_N_BINS) -> float:
    """Population Stability Index entre deux distributions 1-D (primitif scalaire).

    Binning en quantiles calculé sur *reference*, nombre de bins fixe. Lève
    ``ValueError`` si une distribution est vide ou si la référence est trop
    dégénérée pour produire n_bins bins strictement croissants.
    """
    ref = np.asarray(reference, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = np.asarray(current, dtype=float)
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("compute_psi: distribution de référence ou courante vide")

    edges = _quantile_edges(ref, n_bins)
    if not _edges_strictly_increasing(edges):
        raise ValueError(
            "compute_psi: référence trop dégénérée pour n_bins bins fixes "
            "(bornes de quantiles non strictement croissantes)"
        )

    ref_pct = _proportions(ref, edges, n_bins)
    cur_pct = _proportions(cur, edges, n_bins)
    return _psi_core(ref_pct, cur_pct)


def _without_target(
    cols: list[str], target_col: str | None, *, explicit: bool, where: str
) -> list[str]:
    """Retire la colonne cible de la liste surveillée par le drift.

    Avertissement (sans exception) seulement si l'appelant l'avait demandée
    explicitement ; un retrait implicite (sélection numérique, ancien snapshot)
    est silencieux.
    """
    cols = list(cols)
    if target_col is None or target_col not in cols:
        return cols
    if explicit:
        warnings.warn(
            f"{where} : la colonne cible {target_col!r} est retirée de la "
            "surveillance de dérive",
            UserWarning,
            stacklevel=3,
        )
    return [c for c in cols if c != target_col]


def build_reference_snapshot(
    df: pd.DataFrame,
    continuous_cols: list[str] | None = None,
    n_bins: int = _DEFAULT_N_BINS,
    *,
    target_col: str | None = None,
) -> dict[str, Any]:
    """Construit un snapshot de référence léger : bin_edges + ref_pct par feature.

    Aucune donnée brute n'est conservée. Les features trop dégénérées (moins de
    n_bins valeurs distinctes, ou bornes non strictement croissantes) sont
    exclues et listées dans ``excluded_features``. ``target_col`` (la cible du
    run) n'est jamais snapshotée.
    """
    explicit = continuous_cols is not None
    if continuous_cols is None:
        continuous_cols = df.select_dtypes(include=["number"]).columns.tolist()
    continuous_cols = _without_target(
        continuous_cols, target_col, explicit=explicit,
        where="build_reference_snapshot",
    )

    features: dict[str, Any] = {}
    excluded: list[str] = []
    for col in continuous_cols:
        series = df[col].dropna().astype(float)
        values = series.to_numpy()
        if series.nunique() < n_bins:
            excluded.append(col)
            continue
        edges = _quantile_edges(values, n_bins)
        if not _edges_strictly_increasing(edges):
            excluded.append(col)
            continue
        ref_pct = _proportions(values, edges, n_bins)
        features[col] = {
            "bin_edges": edges.tolist(),
            "ref_pct": ref_pct.tolist(),
        }

    return {
        "n_bins": n_bins,
        "n_rows": int(len(df)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "features": features,
        "excluded_features": excluded,
    }


@dataclass
class DriftReport:
    pipeline_id: str
    computed: bool
    threshold: float
    per_feature: dict[str, float] = field(default_factory=dict)
    drifted_features: list[str] = field(default_factory=list)
    excluded_features: list[str] = field(default_factory=list)
    missing_features: list[str] = field(default_factory=list)
    max_psi: float | None = None
    max_feature: str | None = None
    halted: bool = False
    reason: str = ""

    @property
    def has_drift(self) -> bool:
        return bool(self.drifted_features)


# ── Evaluator ─────────────────────────────────────────────────────────────────

class Evaluator:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    def validate_plan(self, plan: Plan) -> ValidationResult:
        errors = _validate_plan_structure(plan)
        passed = len(errors) == 0
        result = ValidationResult(passed=passed, errors=errors)

        event_type = _EVENT_VALIDATION_PASSED if passed else _EVENT_VALIDATION_FAILED
        self._bus.publish(
            Event(
                type=event_type,
                source="evaluator",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "passed": passed,
                    "errors": errors,
                },
            )
        )
        return result

    def detect_drift(
        self,
        current: pd.DataFrame,
        reference_snapshot: dict[str, Any] | None,
        pipeline_id: str,
        *,
        continuous_cols: list[str] | None = None,
        halt_on_drift: bool = False,
        halt_threshold: float = DRIFT_HALT_THRESHOLD,
        target_col: str | None = None,
    ) -> DriftReport:
        """Détecte une dérive des DONNÉES entrantes vs la référence persistée.

        À appeler EN AMONT de l'entraînement (phase de validation des données),
        pas après ``evaluate_result``. Politique par défaut : ALERTER & CONTINUER
        (``halt_on_drift=False``) — émet ``evaluator.drift_detected`` si au moins
        une feature dépasse le seuil d'alerte (0.2), et le pipeline poursuit.

        Si ``halt_on_drift=True`` et qu'une feature dépasse ``halt_threshold``,
        un événement DISTINCT ``evaluator.drift_halt`` est émis : c'est un arrêt
        préventif (succès du garde-fou), pas une défaillance technique.

        Premier run / référence absente : ne crashe pas, ne fabrique aucun PSI —
        renvoie ``computed=False`` (reason="no_reference"), aucun événement, le
        pipeline continue normalement.

        ``target_col`` (la cible du run) n'est jamais comparée, même si elle
        figure dans le snapshot ou dans ``continuous_cols`` (avertissement dans
        ce dernier cas).
        """
        if not reference_snapshot or not reference_snapshot.get("features"):
            # Pas de référence disponible → dérive non calculée, on continue.
            return DriftReport(
                pipeline_id=pipeline_id,
                computed=False,
                threshold=DRIFT_THRESHOLD,
                reason="no_reference",
            )

        n_bins = int(reference_snapshot.get("n_bins", _DEFAULT_N_BINS))
        ref_features = reference_snapshot["features"]
        cols = list(ref_features) if continuous_cols is None else continuous_cols
        cols = _without_target(
            cols, target_col, explicit=continuous_cols is not None,
            where="detect_drift",
        )

        per_feature: dict[str, float] = {}
        excluded = list(reference_snapshot.get("excluded_features", []))
        missing: list[str] = []

        for col in cols:
            if col not in ref_features:
                excluded.append(col)
                continue
            if col not in current.columns:
                missing.append(col)
                continue
            cur_vals = current[col].dropna().astype(float).to_numpy()
            if cur_vals.size == 0:
                missing.append(col)
                continue
            edges = np.array(ref_features[col]["bin_edges"], dtype=float)
            ref_pct = np.array(ref_features[col]["ref_pct"], dtype=float)
            cur_pct = _proportions(cur_vals, edges, n_bins)
            per_feature[col] = round(_psi_core(ref_pct, cur_pct), 6)

        drifted = sorted(f for f, v in per_feature.items() if v >= DRIFT_THRESHOLD)
        max_feature = max(per_feature, key=per_feature.get) if per_feature else None
        max_psi = per_feature[max_feature] if max_feature is not None else None

        report = DriftReport(
            pipeline_id=pipeline_id,
            computed=True,
            threshold=DRIFT_THRESHOLD,
            per_feature=per_feature,
            drifted_features=drifted,
            excluded_features=excluded,
            missing_features=missing,
            max_psi=max_psi,
            max_feature=max_feature,
        )

        if drifted:
            self._bus.publish(Event(
                type=_EVENT_DRIFT_DETECTED,
                source="evaluator",
                payload={
                    "pipeline_id": pipeline_id,
                    "features": drifted,
                    "psi": {f: per_feature[f] for f in drifted},
                    "threshold": DRIFT_THRESHOLD,
                    "max_feature": max_feature,
                    "max_psi": max_psi,
                },
            ))
            if halt_on_drift and max_psi is not None and max_psi >= halt_threshold:
                report.halted = True
                report.reason = "drift_halt"
                self._bus.publish(Event(
                    type=_EVENT_DRIFT_HALT,
                    source="evaluator",
                    payload={
                        "pipeline_id": pipeline_id,
                        "features": drifted,
                        "psi": {f: per_feature[f] for f in drifted},
                        "halt_threshold": halt_threshold,
                        "max_feature": max_feature,
                        "max_psi": max_psi,
                    },
                ))

        return report

    def evaluate_result(self, result: dict[str, Any], plan: Plan) -> EvalReport:
        """
        Compute metrics from result and compare against plan's min_auc_threshold.

        Expected keys in result:
            y_true       : list of ground-truth binary labels (0/1)
            y_pred_proba : list of predicted probabilities for the positive class
        """
        # Regression plans are decided on R² from ``y_pred`` (no probabilities).
        if plan_task(plan) == TASK_REGRESSION:
            return self._evaluate_regression(result, plan)
        y_true = result["y_true"]
        y_pred_proba = result["y_pred_proba"]

        # The task comes from the validated PLAN, never from the result: the
        # result must match it.
        if plan_task(plan) == TASK_MULTICLASS:
            return self._evaluate_multiclass(result, plan, y_true, y_pred_proba)

        # Garde-fous d'entrée AVANT sklearn : messages explicites plutôt que
        # des ValueError internes à scikit-learn.
        if len(y_true) != len(y_pred_proba):
            raise ValueError(
                "evaluate_result: y_true et y_pred_proba ont des longueurs "
                f"différentes ({len(y_true)} vs {len(y_pred_proba)})."
            )
        labels = set(y_true)
        if len(labels) < 2:
            raise ValueError(
                "evaluate_result: y_true ne contient qu'une seule classe "
                f"({sorted(labels) if labels else 'aucune'}) ; la cible doit "
                "être binaire."
            )

        auc, f1, ll = _compute_metrics(y_true, y_pred_proba)
        threshold = plan.constraints.min_auc_threshold
        status = EvalStatus.PASS if auc >= threshold else EvalStatus.FAIL

        report = EvalReport(
            status=status,
            auc=auc,
            f1=f1,
            log_loss=ll,
            threshold=threshold,
            pipeline_id=plan.pipeline_id,
        )

        self._bus.publish(
            Event(
                type=_EVENT_EVAL_DONE,
                source="evaluator",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "target": result.get("target"),
                    "target_classes": result.get("target_classes"),
                    "status": status.value,
                    "auc": auc,
                    "f1": f1,
                    "log_loss": ll,
                    "threshold": threshold,
                },
            )
        )
        return report

    def _evaluate_regression(self, result: dict[str, Any], plan: Plan) -> EvalReport:
        """Regression decision: R² against the plan threshold (min_auc_threshold
        holds the R² threshold).  Same PASS/FAIL rule and same eval_done event;
        ``auc`` carries R² for existing readers, with ``metric: r2`` and the
        explicit ``r2``/``rmse``/``mae``.  f1 and log_loss are None."""
        if "y_pred" not in result:
            raise ValueError(
                "evaluate_result: le plan est une régression mais le résultat ne "
                "contient pas de prédictions numériques (y_pred)."
            )
        y_true, y_pred = result["y_true"], result["y_pred"]
        if len(y_true) != len(y_pred):
            raise ValueError(
                "evaluate_result: y_true et y_pred ont des longueurs "
                f"différentes ({len(y_true)} vs {len(y_pred)})."
            )
        if len(y_true) < 2 or len(set(y_true)) < 2:
            raise ValueError(
                "evaluate_result: cible constante ou trop courte ; le R² n'est "
                "pas défini."
            )
        metrics = regression_metrics(y_true, y_pred)
        threshold = plan.constraints.min_auc_threshold
        status = EvalStatus.PASS if metrics["r2"] >= threshold else EvalStatus.FAIL
        report = EvalReport(
            status=status,
            auc=metrics["r2"],
            f1=None,
            log_loss=None,
            threshold=threshold,
            pipeline_id=plan.pipeline_id,
            task=TASK_REGRESSION,
            r2=metrics["r2"],
            rmse=metrics["rmse"],
            mae=metrics["mae"],
        )
        self._bus.publish(Event(
            type=_EVENT_EVAL_DONE,
            source="evaluator",
            payload={
                "pipeline_id": plan.pipeline_id,
                "target": result.get("target"),
                "target_classes": None,
                "status": status.value,
                "auc": report.auc,
                "f1": None,
                "log_loss": None,
                "threshold": threshold,
                "task": TASK_REGRESSION,
                "metric": _REGRESSION_METRIC,
                "r2": metrics["r2"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
            },
        ))
        return report

    def _evaluate_multiclass(
        self, result: dict[str, Any], plan: Plan, y_true: list, y_pred_proba: list
    ) -> EvalReport:
        """Multi-class decision: one-vs-rest macro AUC against the same threshold.

        Same PASS/FAIL rule and same eval_done event as the binary path, plus
        ``task``, ``auc_metric`` and ``auc_per_class`` in the payload.
        """
        if len(y_true) != len(y_pred_proba):
            raise ValueError(
                "evaluate_result: y_true et y_pred_proba ont des longueurs "
                f"différentes ({len(y_true)} vs {len(y_pred_proba)})."
            )
        labels = set(y_true)
        if len(labels) < 2:
            raise ValueError(
                "evaluate_result: y_true ne contient qu'une seule classe "
                f"({sorted(labels) if labels else 'aucune'}) ; une cible "
                "multi-classes en exige au moins trois."
            )
        target_classes = result.get("target_classes") or {}
        expected_k = len(target_classes) if target_classes else None
        widths = {
            len(row) if isinstance(row, (list, tuple, np.ndarray)) else None
            for row in y_pred_proba
        }
        if None in widths or len(widths) != 1:
            raise ValueError(
                "evaluate_result: le plan est multi-classes mais y_pred_proba "
                "n'est pas une matrice (une ligne de probabilités par exemple)."
            )
        width = widths.pop()
        if width < 3 or (expected_k is not None and width != expected_k):
            raise ValueError(
                "evaluate_result: nombre de colonnes de probabilités incohérent "
                f"({width}) avec les classes de la cible ({expected_k})."
            )

        metrics = multiclass_metrics(y_true, y_pred_proba)
        auc_per_class = per_class_by_label(metrics["auc_per_class"], target_classes)
        threshold = plan.constraints.min_auc_threshold
        status = EvalStatus.PASS if metrics["auc"] >= threshold else EvalStatus.FAIL
        report = EvalReport(
            status=status,
            auc=metrics["auc"],
            f1=metrics["f1"],
            log_loss=metrics["log_loss"],
            threshold=threshold,
            pipeline_id=plan.pipeline_id,
            task=TASK_MULTICLASS,
            auc_per_class=auc_per_class,
        )
        self._bus.publish(Event(
            type=_EVENT_EVAL_DONE,
            source="evaluator",
            payload={
                "pipeline_id": plan.pipeline_id,
                "target": result.get("target"),
                "target_classes": result.get("target_classes"),
                "status": status.value,
                "auc": report.auc,
                "f1": report.f1,
                "log_loss": report.log_loss,
                "threshold": threshold,
                "task": TASK_MULTICLASS,
                "auc_metric": _MULTICLASS_AUC_METRIC,
                "auc_per_class": auc_per_class,
            },
        ))
        return report

    def publish_holdout_evaluation(
        self, holdout: dict[str, Any], report: EvalReport
    ) -> dict[str, Any]:
        """Publish the single final test measurement without affecting CV status."""
        payload = {
            "pipeline_id": report.pipeline_id,
            "auc_cv": report.auc,
            "auc_test": holdout.get("auc_test"),
            "f1_test": holdout.get("f1_test"),
            "logloss_test": holdout.get("logloss_test"),
            "train_size": holdout.get("train_size"),
            "test_size": holdout.get("test_size"),
            "holdout_skipped": bool(holdout.get("holdout_skipped")),
            "holdout_reason": holdout.get("holdout_reason", ""),
            "gap": (
                None if holdout.get("auc_test") is None
                else report.auc - holdout["auc_test"]
            ),
        }
        # Multi-class only (the binary hold-out dict never carries these keys).
        if report.task == TASK_MULTICLASS:
            payload["task"] = TASK_MULTICLASS
            payload["auc_metric"] = _MULTICLASS_AUC_METRIC
            payload["auc_per_class_test"] = holdout.get("auc_per_class_test")
        # Regression only: auc_cv/auc_test/gap carry R²; explicit metrics added.
        if report.task == TASK_REGRESSION:
            payload.update({
                "task": TASK_REGRESSION,
                "metric": _REGRESSION_METRIC,
                "r2_cv": report.r2,
                "r2_test": holdout.get("r2_test"),
                "rmse_cv": report.rmse,
                "rmse_test": holdout.get("rmse_test"),
                "mae_cv": report.mae,
                "mae_test": holdout.get("mae_test"),
            })
        self._bus.publish(Event(
            type=_EVENT_TEST_EVAL_DONE, source="evaluator", payload=payload
        ))
        return payload
