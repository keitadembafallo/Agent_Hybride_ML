"""Regression — unit level.

Objective keywords and ambiguity, logistic-regression neutralisation, R²
threshold, plan task, Evaluator (R² decision), verdict floor, adapter target
checks and catalog compatibility, LLM prompt, replay/dashboard labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import main as ignis_main
from bus.event_bus import EventBus
from dashboard.app import _payload_summary as dashboard_summary
from dashboard.app import build_pipeline_view, short_label
from evaluator.evaluator import EvalReport, EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import (
    MIN_REGRESSION_ROWS,
    SklearnAdapter,
    SklearnAdapterError,
)
from memory.replay import _payload_summary as replay_summary
from memory.replay import replay_pipeline
from planner.objective import ObjectiveError, parse_objective
from planner.planner import (
    TASK_BINARY,
    TASK_REGRESSION,
    Plan,
    Planner,
    PlannerException,
    plan_task,
)
from planner.template_loader import PipelineConstraints, PipelineStep, load_template

CATALOG = [
    "log_transform_skewed_features", "polynomial_features_degree_2",
    "target_encoding_high_cardinality", "binning_continuous_features",
    "xgboost_model", "lightgbm_model",
]


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def created(bus):
    events: list = []
    bus.subscribe("planner.plan_created", events.append)
    return events


@pytest.fixture
def evaluated(bus):
    events: list = []
    bus.subscribe("evaluator.eval_done", events.append)
    return events


def _plan(task: str | None = TASK_REGRESSION, threshold: float = 0.5) -> Plan:
    extra = {} if task is None else {"task": task}
    return Plan(
        pipeline_id="p-reg",
        steps=[
            PipelineStep(id="clean", tool="sklearn", action="impute_and_encode", extra=extra),
            PipelineStep(id="evaluate", tool="sklearn", action="cross_validate"),
        ],
        constraints=PipelineConstraints(max_llm_calls=2, min_auc_threshold=threshold),
    )


# ── Objective parsing ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("objective", [
    "régression cible Montant",
    "regression on the CSV",
    "régresser le montant",
    "prédire une valeur continue",
    "variable quantitative à prédire",
    "random forest regressor",
])
def test_regression_keywords_are_recognised(objective):
    spec = parse_objective(objective)
    assert spec.regression_matched and spec.task_matched
    assert not spec.regression_ambiguous


@pytest.mark.parametrize("objective", [
    "régression binaire",
    "classification ou régression ?",
    "régression multiclasse",
    "regression with AUC 0.8",
    "régression, classer les clients",
])
def test_regression_plus_explicit_classification_is_ambiguous(objective):
    spec = parse_objective(objective)
    assert spec.regression_matched and spec.regression_ambiguous


def test_generic_predict_word_with_regression_is_regression():
    spec = parse_objective("prédire le prix, régression")
    assert spec.regression_matched and not spec.regression_ambiguous
    assert spec.keywords == ["predire", "regression"]


def test_generic_predict_word_alone_stays_binary(bus):
    assert not parse_objective("prédire le churn").regression_matched
    plan = Planner(bus=bus).plan("prédire le churn")
    assert plan.metadata["template"] == "tabular_classification_v1"


@pytest.mark.parametrize("objective, keywords", [
    ("logistic regression on csv", ["logistic", "csv"]),
    ("régression logistique sur le CSV", ["csv"]),
])
def test_logistic_regression_phrases_are_not_regression(objective, keywords):
    spec = parse_objective(objective)
    assert not spec.regression_matched and not spec.regression_ambiguous
    assert spec.keywords == keywords and spec.threshold is None


def test_logistic_regression_en_keeps_binary_plan(bus, created):
    plan = Planner(bus=bus).plan("logistic regression on csv")
    assert plan.metadata["template"] == "tabular_classification_v1"
    assert plan_task(plan) == TASK_BINARY
    payload = created[-1].payload
    assert "metric" not in payload
    assert payload["matched_keywords"] == ["logistic", "csv"]
    assert payload["constraints"] == {"max_llm_calls": 2, "min_auc_threshold": 0.75}
    assert payload["threshold"] == {"value": 0.75, "source": "template"}
    assert payload["steps"] == ["load_data", "profile", "clean", "train_baseline", "evaluate", "report"]


def test_logistic_regression_fr_keeps_binary_plan(bus, created):
    plan = Planner(bus=bus).plan("régression logistique sur le CSV")
    assert plan.metadata["template"] == "tabular_classification_v1"
    assert plan_task(plan) == TASK_BINARY
    payload = created[-1].payload
    assert "metric" not in payload
    assert payload["matched_keywords"] == ["csv"]
    assert payload["constraints"] == {"max_llm_calls": 2, "min_auc_threshold": 0.75}
    assert payload["threshold"] == {"value": 0.75, "source": "template"}


@pytest.mark.parametrize("objective, value", [
    ("régression R2 minimum 0,6", 0.6),
    ("régression R² >= 0.7", 0.7),
    ("régression seuil 0.3", 0.3),
    ("regression threshold: 1", 1.0),
])
def test_r2_threshold_read_in_regression(objective, value):
    assert parse_objective(objective).threshold == value


@pytest.mark.parametrize("objective", [
    "régression R2 minimum 0",
    "régression R2 minimum -0.2",
    "régression seuil 1.5",
    "régression R2 0.6 seuil 0.7",
])
def test_invalid_r2_threshold_is_rejected(objective):
    with pytest.raises(ObjectiveError, match="R²"):
        parse_objective(objective)


def test_auc_bounds_unchanged_without_regression_word():
    with pytest.raises(ObjectiveError, match="AUC"):
        parse_objective("classification seuil 0.3")


@pytest.mark.parametrize("objective, target", [
    ("régression cible Montant", "Montant"),
    ("régression, cible continue", None),
    ("régression target: Prix", "Prix"),
])
def test_regression_target_extraction(objective, target):
    assert parse_objective(objective).target == target


# ── Planner ───────────────────────────────────────────────────────────────────

def test_regression_objective_selects_regression_template(bus, created):
    plan = Planner(bus=bus).plan("régression cible Montant")
    assert plan.metadata["template"] == "tabular_regression_v1"
    assert plan_task(plan) == TASK_REGRESSION
    assert plan.constraints.min_auc_threshold == 0.5
    payload = created[-1].payload
    assert payload["metric"] == "r2" and payload["target"]["value"] == "Montant"


def test_lower_r2_threshold_warns(bus, created):
    plan = Planner(bus=bus).plan("régression seuil 0.3")
    assert plan.constraints.min_auc_threshold == 0.3
    assert created[-1].payload["threshold_warning"] == (
        "seuil abaissé par l'objectif (0.30 au lieu de 0.50)"
    )


def test_ambiguous_regression_objective_is_rejected(bus, created):
    with pytest.raises(PlannerException, match="(?i)ambig"):
        Planner(bus=bus).plan("régression binaire")
    assert created == []


def test_regression_template_declares_task():
    template = load_template("tabular_regression_v1")
    clean = next(s for s in template.steps if s.id == "clean")
    assert clean.extra["task"] == TASK_REGRESSION
    train = next(s for s in template.steps if s.id == "train_baseline")
    assert train.extra["models"] == ["Ridge", "RandomForestRegressor"]
    assert template.constraints.min_auc_threshold == 0.5


def test_regression_prompt_names_r2_without_auc_or_columns(bus):
    report = EvalReport(EvalStatus.FAIL, 0.2, None, None, 0.5, "p",
                        task=TASK_REGRESSION, r2=0.2, rmse=3.0, mae=2.0)
    prompt = Planner(bus=bus)._build_llm_prompt(
        _plan(), report, CATALOG, {"shape": (100, 4), "null_counts": {"SECRET_COL": 2}}
    )
    assert "R² (coefficient of determination): 0.2000" in prompt
    assert "RMSE" in prompt and "MAE" in prompt
    assert "AUC" not in prompt and "SECRET_COL" not in prompt
    assert "total missing values: 2" in prompt


# ── validate_plan / adapter accept regression (task is now supported) ─────────

def test_validate_plan_accepts_regression(bus):
    assert Evaluator(bus).validate_plan(_plan()).passed


def test_adapter_accepts_regression_task(tmp_path):
    data = _write(tmp_path / "d.csv", n=120)
    result = SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)
    assert result["task"] == TASK_REGRESSION


# ── Evaluator ─────────────────────────────────────────────────────────────────

def test_evaluator_regression_pass_and_payload(bus, evaluated):
    rng = np.random.default_rng(0)
    y = rng.normal(100, 10, 200)
    pred = y + rng.normal(0, 3, 200)
    report = Evaluator(bus).evaluate_result(
        {"y_true": y.tolist(), "y_pred": pred.tolist(), "target": "Montant"}, _plan()
    )
    assert report.status == EvalStatus.PASS and report.task == TASK_REGRESSION
    assert report.auc == report.r2 and report.f1 is None and report.log_loss is None
    payload = evaluated[-1].payload
    assert payload["metric"] == "r2" and payload["auc"] == payload["r2"] == report.r2
    assert payload["rmse"] == report.rmse and payload["mae"] == report.mae
    assert payload["task"] == TASK_REGRESSION


def test_evaluator_regression_fail_below_threshold(bus):
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    report = Evaluator(bus).evaluate_result(
        {"y_true": y.tolist(), "y_pred": rng.normal(size=200).tolist()}, _plan()
    )
    assert report.status == EvalStatus.FAIL and report.r2 < 0


def test_evaluator_regression_requires_numeric_predictions(bus):
    with pytest.raises(ValueError, match="y_pred"):
        Evaluator(bus).evaluate_result({"y_true": [1.0, 2.0], "y_pred_proba": [0.1, 0.9]}, _plan())


def test_evaluator_regression_constant_target(bus):
    with pytest.raises(ValueError, match="constante"):
        Evaluator(bus).evaluate_result({"y_true": [3.0] * 5, "y_pred": [3.0] * 5}, _plan())


def test_classification_eval_payload_unchanged(bus, evaluated):
    Evaluator(bus).evaluate_result(
        {"y_true": [0, 1] * 20, "y_pred_proba": [0.2, 0.8] * 20}, _plan(task=None)
    )
    assert "metric" not in evaluated[-1].payload


# ── Verdict floor (R² <= 0 → non_exploitable) ─────────────────────────────────

def _reg_report(r2, threshold=0.5):
    status = EvalStatus.PASS if r2 >= threshold else EvalStatus.FAIL
    return EvalReport(status, r2, None, None, threshold, "p",
                      task=TASK_REGRESSION, r2=r2, rmse=1.0, mae=1.0)


@pytest.mark.parametrize("r2_cv, holdout, verdict, recommendation", [
    (0.8, {"holdout_skipped": False, "auc_test": 0.7}, "PASS", "utilisable"),
    (0.8, {"holdout_skipped": False, "auc_test": 0.3}, "PASS_WITH_RESERVE", "prudence"),
    (0.8, {"holdout_skipped": False, "auc_test": 0.0}, "PASS_WITH_RESERVE", "non_exploitable"),
    (0.3, {"holdout_skipped": False, "auc_test": 0.25}, "FAIL", "prudence"),
    (-0.1, {"holdout_skipped": False, "auc_test": -0.2}, "FAIL", "non_exploitable"),
    (0.0, {"holdout_skipped": True}, "FAIL", "non_exploitable"),
    (0.55, {"holdout_skipped": True}, "PASS", "utilisable"),
])
def test_regression_verdict_and_floor(r2_cv, holdout, verdict, recommendation):
    final = ignis_main._final_verdict(_reg_report(r2_cv), holdout)
    assert (final.verdict, final.recommendation) == (verdict, recommendation)
    assert final.reason in ("auc_threshold_met", "test_threshold_not_met", "no_correction_attempted")


def test_classification_floor_unchanged():
    report = EvalReport(EvalStatus.PASS, 0.8, 0.7, 0.5, 0.75, "p")
    final = ignis_main._final_verdict(report, {"holdout_skipped": False, "auc_test": 0.55})
    assert final.recommendation == "non_exploitable"  # AUC < 0.6, as before


# ── Adapter: target checks, split, catalog ────────────────────────────────────

def _steps():
    return load_template("tabular_regression_v1").steps


def _write(path, n=200, distinct=None, seed=0, target=None):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = 3 * x[:, 0] - 2 * x[:, 1] + rng.normal(0, 0.5, n)
    if distinct is not None:
        y = np.arange(n) % distinct
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["zone"] = [f"z{i % 25}" for i in range(n)]
    frame["Cible"] = y if target is None else target
    frame.to_csv(path, index=False)
    return path


def test_non_numeric_target_is_refused(tmp_path):
    data = _write(tmp_path / "d.csv", target=np.repeat(["bas", "haut"], 100))
    with pytest.raises(SklearnAdapterError, match="not numeric.*classification"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


def test_boolean_target_is_refused(tmp_path):
    data = tmp_path / "d.csv"
    pd.DataFrame({"a": range(100), "Cible": [True, False] * 50}).to_csv(data, index=False)
    with pytest.raises(SklearnAdapterError, match="not numeric"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


def test_missing_target_values_are_refused(tmp_path):
    data = _write(tmp_path / "d.csv")
    frame = pd.read_csv(data)
    frame.loc[:2, "Cible"] = np.nan
    frame.to_csv(data, index=False)
    with pytest.raises(SklearnAdapterError, match="3 missing or infinite"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


@pytest.mark.parametrize("distinct", [2, 5, 10])
def test_few_distinct_values_are_refused(tmp_path, distinct):
    data = _write(tmp_path / "d.csv", distinct=distinct)
    with pytest.raises(SklearnAdapterError, match=f"only {distinct} distinct values.*classification"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


def test_eleven_distinct_values_are_accepted(tmp_path):
    data = _write(tmp_path / "d.csv", distinct=11)
    result = SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)
    assert result["task"] == TASK_REGRESSION


def test_too_few_rows_are_refused(tmp_path):
    data = _write(tmp_path / "d.csv", n=MIN_REGRESSION_ROWS - 1)
    with pytest.raises(SklearnAdapterError, match="Only 49 rows.*at least 50"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


@pytest.mark.parametrize("n, skipped", [(50, True), (116, True), (117, False), (200, False)])
def test_holdout_needs_30_test_rows(tmp_path, n, skipped):
    data = _write(tmp_path / "d.csv", n=n)
    adapter = SklearnAdapter(target_col="Cible")
    result = adapter.run_pipeline(_steps(), data)
    assert result["holdout_skipped"] is skipped
    holdout = adapter.evaluate_holdout()
    if skipped:
        assert "test_rows_below_30" in result["holdout_reason"]
        assert holdout["r2_test"] is None and holdout["auc_test"] is None
    else:
        assert holdout["test_size"] >= 30 and holdout["auc_test"] == holdout["r2_test"]


def test_regression_result_is_deterministic_and_exported_fields(tmp_path):
    data = _write(tmp_path / "d.csv")
    a, b = SklearnAdapter(target_col="Cible"), SklearnAdapter(target_col="Cible")
    ra, rb = a.run_pipeline(_steps(), data), b.run_pipeline(_steps(), data)
    assert ra["models"]["Ridge"]["r2"] == rb["models"]["Ridge"]["r2"]
    assert ra["best_model"] in ("Ridge", "RandomForestRegressor")
    assert ra["best_model"] == max(ra["models"], key=lambda m: ra["models"][m]["r2"])
    assert a.positive_class() is None
    stats = a.target_stats()
    assert stats["min"] <= stats["mean"] <= stats["max"]


@pytest.mark.parametrize("suggestion", CATALOG)
def test_every_catalog_suggestion_runs_in_regression(tmp_path, suggestion):
    data = _write(tmp_path / "d.csv")
    adapter = SklearnAdapter(target_col="Cible")
    result = adapter.run_pipeline(_steps(), data, enrichments=[suggestion])
    assert np.isfinite(result["models"][result["best_model"]]["r2"])
    assert adapter.evaluate_holdout()["r2_test"] is not None


def test_target_encoder_is_continuous_in_regression(tmp_path):
    data = _write(tmp_path / "d.csv")
    adapter = SklearnAdapter(target_col="Cible")
    adapter.run_pipeline(_steps(), data, enrichments=["target_encoding_high_cardinality"])
    encoder = adapter.final_estimator().named_steps["preprocessor"].named_transformers_["cat"][
        "target_encoding_high_cardinality"
    ]
    assert encoder.target_type_ == "continuous"


def test_booster_suggestions_map_to_regressors(tmp_path):
    data = _write(tmp_path / "d.csv")
    adapter = SklearnAdapter(target_col="Cible")
    result = adapter.run_pipeline(_steps(), data, enrichments=["xgboost_model", "lightgbm_model"])
    extra = set(result["models"]) - {"Ridge", "RandomForestRegressor"}
    assert extra and all("Regressor" in name for name in extra)


def test_flaml_adapter_refuses_regression():
    from executor.adapters.flaml_adapter import FLAMLAdapter

    adapter = FLAMLAdapter(target_col="Cible")
    adapter._ctx = {"_task": TASK_REGRESSION}
    with pytest.raises(SklearnAdapterError, match="regression template"):
        adapter._train({})


# ── Replay / dashboard labels (payload["metric"], "AUC" by default) ───────────

def test_replay_and_dashboard_label_r2_only_with_metric():
    reg = {"status": "PASS", "auc": 0.81, "f1": None, "threshold": 0.5, "metric": "r2"}
    cls = {"status": "PASS", "auc": 0.81, "f1": 0.7, "threshold": 0.75}
    assert replay_summary("evaluator.eval_done", reg).startswith("status=PASS, r2=0.8100")
    assert replay_summary("evaluator.eval_done", cls).startswith("status=PASS, auc=0.8100")
    assert dashboard_summary({"type": "evaluator.eval_done", "payload": reg}) == "PASS · R²=0.8100 · seuil=0.5"
    assert dashboard_summary({"type": "evaluator.eval_done", "payload": cls}) == "PASS · AUC=0.8100 · seuil=0.75"


def test_replay_final_line_and_dashboard_label_for_regression_trace(tmp_path):
    events = [
        {"type": "planner.plan_created", "source": "planner", "timestamp": "2026-12-02T10:00:00",
         "payload": {"pipeline_id": "r", "template": "tabular_regression_v1", "steps": [],
                     "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.5}, "metric": "r2"}},
        {"type": "evaluator.eval_done", "source": "evaluator", "timestamp": "2026-12-02T10:00:01",
         "payload": {"pipeline_id": "r", "status": "PASS", "auc": 0.83, "threshold": 0.5,
                     "metric": "r2", "r2": 0.83}},
    ]

    import json

    (tmp_path / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events), encoding="utf-8"
    )
    text = replay_pipeline("r", tmp_path).text
    assert "R² finale = 0.8300" in text and "AUC finale" not in text
    assert "min_r2=0.5" in text
    view = build_pipeline_view("r", events, {})
    assert short_label(view).startswith("PASS · R² 0.8300")
