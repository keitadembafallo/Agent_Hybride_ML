"""Multi-class classification — unit level.

Objective keywords, template selection and ambiguity, plan task, Evaluator
metrics (one-vs-rest macro AUC) and shape guards, weak-class detection, the
multi-class adapter bounds (TargetEncoder included) and the binary invariants.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from bus.event_bus import EventBus
from evaluator.evaluator import EvalReport, EvalStatus, Evaluator
from evaluator.multiclass_metrics import (
    AUC_METRIC,
    multiclass_metrics,
    per_class_by_label,
    weak_classes,
)
from executor.adapters.sklearn_adapter import (
    MAX_CLASSES,
    MIN_CLASS_COUNT,
    SklearnAdapter,
    SklearnAdapterError,
)
from planner.objective import MULTICLASS_KEYWORDS, parse_objective
from planner.planner import (
    TASK_BINARY,
    TASK_MULTICLASS,
    Plan,
    Planner,
    PlannerException,
    plan_task,
)
from planner.template_loader import PipelineConstraints, PipelineStep, load_template

import main as ignis_main

TEMPLATES = Path(__file__).resolve().parents[2] / "planner" / "templates"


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


def _plan(task: str | None = TASK_MULTICLASS, threshold: float = 0.75) -> Plan:
    extra = {} if task is None else {"task": task}
    return Plan(
        pipeline_id="p-multi",
        steps=[
            PipelineStep(id="clean", tool="sklearn", action="impute_and_encode", extra=extra),
            PipelineStep(id="evaluate", tool="sklearn", action="cross_validate"),
        ],
        constraints=PipelineConstraints(max_llm_calls=2, min_auc_threshold=threshold),
    )


def _separable_three_classes(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1, 2], n // 3)
    proba = np.full((len(y), 3), 0.1)
    proba[np.arange(len(y)), y] = 0.8
    proba += rng.uniform(0, 0.05, proba.shape)
    proba /= proba.sum(axis=1, keepdims=True)
    return y.tolist(), proba.tolist()


# ── Objective parsing ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("objective", [
    "classification multiclasse",
    "Classification MULTI-CLASSES du segment",
    "multiclass classification",
    "multi-class pipeline",
    "prédire parmi plusieurs classes",
    "régression multinomiale sur le CSV",
    "multiclasses",
])
def test_multiclass_keywords_are_recognised_alone(objective):
    spec = parse_objective(objective)
    assert spec.multiclass_matched and spec.task_matched
    assert not spec.multiclass_ambiguous


@pytest.mark.parametrize("objective", [
    "pipeline churn CSV classification",
    "tabular classification pipeline on a CSV dataset",
    "prédire la fraude, binaire",
    "classe les clients",
])
def test_binary_objectives_never_become_multiclass(objective):
    spec = parse_objective(objective)
    assert not spec.multiclass_matched
    assert not any(kw in spec.keywords for kw in MULTICLASS_KEYWORDS)


def test_binary_keyword_list_is_unchanged():
    assert parse_objective("pipeline churn CSV classification").keywords == [
        "classification", "csv", "churn",
    ]


@pytest.mark.parametrize("objective", [
    "classification multiclasse binaire",
    "multiclass binary classifier",
    "multi-classes oui/non",
])
def test_multiclass_plus_binary_is_ambiguous(objective):
    assert parse_objective(objective).multiclass_ambiguous


@pytest.mark.parametrize("objective", [
    "classification cible multiclasse",
    "target: multiclass classification",
    "classification cible multi-classes",
])
def test_multiclass_words_are_never_taken_as_target(objective):
    assert parse_objective(objective).target is None


def test_target_and_threshold_still_read_with_multiclass():
    spec = parse_objective("classification multiclasse cible Categorie, AUC minimum 0,8")
    assert spec.target == "Categorie" and spec.threshold == 0.8


# ── Planner ───────────────────────────────────────────────────────────────────

def test_multiclass_objective_selects_multiclass_template(bus, created):
    plan = Planner(bus=bus).plan("classification multiclasse cible Categorie")
    assert plan.metadata["template"] == "tabular_multiclass_v1"
    assert plan_task(plan) == TASK_MULTICLASS
    assert plan.constraints.min_auc_threshold == 0.75
    assert created[-1].payload["template"] == "tabular_multiclass_v1"
    assert created[-1].payload["target"]["value"] == "Categorie"


def test_binary_objective_keeps_binary_template_and_payload(bus, created):
    plan = Planner(bus=bus).plan("pipeline churn CSV classification")
    assert plan.metadata["template"] == "tabular_classification_v1"
    assert plan_task(plan) == TASK_BINARY
    assert "task" not in created[-1].payload


def test_ambiguous_objective_is_rejected_before_any_plan(bus, created):
    with pytest.raises(PlannerException, match="(?i)ambig"):
        Planner(bus=bus).plan("classification multiclasse binaire")
    assert created == []


def test_objective_threshold_applies_to_multiclass_template(bus):
    plan = Planner(bus=bus).plan("classification multiclasse AUC minimum 0,85")
    assert plan.constraints.min_auc_threshold == 0.85


def test_multiclass_without_template_is_rejected(bus, tmp_path):
    tdir = tmp_path / "templates"
    tdir.mkdir()
    shutil.copy(TEMPLATES / "tabular_classification_v1.yaml", tdir)
    with pytest.raises(PlannerException, match="tabular_multiclass_v1"):
        Planner(bus=bus, templates_dir=tdir).plan("classification multiclasse")


def test_multiclass_template_declares_task_on_clean_step():
    template = load_template("tabular_multiclass_v1")
    clean = next(s for s in template.steps if s.id == "clean")
    assert clean.extra["task"] == TASK_MULTICLASS
    binary = load_template("tabular_classification_v1")
    assert all("task" not in s.extra for s in binary.steps)


def test_llm_prompt_names_metric_only_in_multiclass(bus):
    planner = Planner(bus=bus)
    report = EvalReport(EvalStatus.FAIL, 0.6, 0.5, 0.9, 0.75, "p")
    multi = planner._build_llm_prompt(_plan(), report, ["xgboost_model"], None)
    binary = planner._build_llm_prompt(_plan(task=None), report, ["xgboost_model"], None)
    assert "one-vs-rest macro" in multi
    assert "one-vs-rest" not in binary
    assert "  AUC      : 0.6000  (minimum required: 0.7500)" in binary


# ── plan_task / validate_plan ─────────────────────────────────────────────────

def test_plan_task_defaults_to_binary_and_ignores_non_dict_extra():
    assert plan_task(_plan(task=None)) == TASK_BINARY
    weird = Plan(pipeline_id="x", steps=None, constraints=PipelineConstraints(2, 0.75))
    assert plan_task(weird) == TASK_BINARY


def test_validate_plan_rejects_unknown_task(bus):
    result = Evaluator(bus).validate_plan(_plan(task="regression"))
    assert not result.passed
    assert any("unknown task 'regression'" in e for e in result.errors)


@pytest.mark.parametrize("task", [None, TASK_MULTICLASS])
def test_validate_plan_accepts_supported_tasks(bus, task):
    assert Evaluator(bus).validate_plan(_plan(task=task)).passed


# ── Metrics ───────────────────────────────────────────────────────────────────

def test_multiclass_metrics_match_sklearn():
    y, proba = _separable_three_classes()
    m = multiclass_metrics(y, proba)
    p = np.asarray(proba)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    assert m["auc"] == pytest.approx(np.mean(m["auc_per_class"]))
    assert m["f1"] == pytest.approx(f1_score(y, p.argmax(axis=1), average="macro"))
    assert m["log_loss"] == pytest.approx(log_loss(y, p))
    assert len(m["auc_per_class"]) == 3


def test_per_class_mapping_and_weak_classes():
    by_label = per_class_by_label([0.9, 0.55, 0.8], {"A": 0, "B": 1, "C": 2})
    assert by_label == {"A": 0.9, "B": 0.55, "C": 0.8}
    assert weak_classes(by_label, 0.6) == [{"classe": "B", "auc": 0.55}]
    assert weak_classes(by_label, 0.5) == []


def test_evaluator_multiclass_pass_and_payload(bus, evaluated):
    y, proba = _separable_three_classes()
    result = {"y_true": y, "y_pred_proba": proba, "target": "Cat",
              "target_classes": {"A": 0, "B": 1, "C": 2}}
    report = Evaluator(bus).evaluate_result(result, _plan())
    assert report.status == EvalStatus.PASS and report.task == TASK_MULTICLASS
    assert set(report.auc_per_class) == {"A", "B", "C"}
    payload = evaluated[-1].payload
    assert payload["task"] == TASK_MULTICLASS and payload["auc_metric"] == AUC_METRIC
    assert payload["auc"] == report.auc and payload["auc_per_class"] == report.auc_per_class


def test_evaluator_multiclass_fail_under_threshold(bus):
    rng = np.random.default_rng(3)
    y = np.tile([0, 1, 2], 100).tolist()
    proba = rng.dirichlet([1, 1, 1], size=300).tolist()
    report = Evaluator(bus).evaluate_result(
        {"y_true": y, "y_pred_proba": proba}, _plan()
    )
    assert report.status == EvalStatus.FAIL and report.auc < 0.75


def test_binary_eval_payload_has_no_multiclass_fields(bus, evaluated):
    y = [0, 1] * 20
    proba = [0.2, 0.8] * 20
    report = Evaluator(bus).evaluate_result({"y_true": y, "y_pred_proba": proba}, _plan(task=None))
    assert report.task == TASK_BINARY and report.auc_per_class is None
    assert set(evaluated[-1].payload) == {
        "pipeline_id", "target", "target_classes", "status", "auc", "f1",
        "log_loss", "threshold",
    }


def test_multiclass_plan_with_vector_probabilities_is_refused(bus):
    with pytest.raises(ValueError, match="matrice"):
        Evaluator(bus).evaluate_result(
            {"y_true": [0, 1, 2] * 5, "y_pred_proba": [0.3] * 15}, _plan()
        )


def test_multiclass_width_must_match_target_classes(bus):
    y, proba = _separable_three_classes(n=30)
    with pytest.raises(ValueError, match="incohérent"):
        Evaluator(bus).evaluate_result(
            {"y_true": y, "y_pred_proba": proba,
             "target_classes": {"A": 0, "B": 1, "C": 2, "D": 3}},
            _plan(),
        )


def test_multiclass_single_class_guard_message(bus):
    with pytest.raises(ValueError, match="une seule classe"):
        Evaluator(bus).evaluate_result(
            {"y_true": [1] * 6, "y_pred_proba": [[0.2, 0.5, 0.3]] * 6}, _plan()
        )


# ── Verdict: weak classes (informative only) ──────────────────────────────────

def _multi_report(auc, per_class, threshold=0.75):
    status = EvalStatus.PASS if auc >= threshold else EvalStatus.FAIL
    return EvalReport(status, auc, 0.7, 0.6, threshold, "p",
                      task=TASK_MULTICLASS, auc_per_class=per_class)


def test_weak_class_uses_test_auc_when_measured_and_keeps_verdict():
    report = _multi_report(0.82, {"A": 0.95, "B": 0.95, "C": 0.56})
    holdout = {"holdout_skipped": False, "auc_test": 0.80,
               "auc_per_class_test": {"A": 0.93, "B": 0.92, "C": 0.55}}
    final = ignis_main._final_verdict(report, holdout)
    assert final.verdict == "PASS" and final.recommendation == "utilisable"
    assert final.weak_classes == ({"classe": "C", "auc": 0.55},)
    assert ignis_main._weak_class_messages(final) == [
        "classe C peu discriminée (AUC 0.55 < 0.6) malgré une AUC macro de 0.80"
    ]


def test_weak_class_falls_back_to_cv_when_holdout_skipped():
    report = _multi_report(0.82, {"A": 0.95, "B": 0.95, "C": 0.55})
    final = ignis_main._final_verdict(report, {"holdout_skipped": True})
    assert final.weak_classes == ({"classe": "C", "auc": 0.55},)
    assert ignis_main._weak_class_messages(final) == [
        "classe C peu discriminée (AUC 0.55 < 0.6) malgré une AUC macro de 0.82"
    ]


def test_binary_verdict_has_no_weak_classes():
    report = EvalReport(EvalStatus.PASS, 0.8, 0.7, 0.5, 0.75, "p")
    final = ignis_main._final_verdict(report, {"holdout_skipped": False, "auc_test": 0.79})
    assert final.weak_classes == () and ignis_main._weak_class_messages(final) == []


# ── Adapter bounds and TargetEncoder in multi-class ───────────────────────────

def _steps(task=TASK_MULTICLASS):
    template = load_template("tabular_multiclass_v1")
    if task is None:
        template = load_template("tabular_classification_v1")
    return template.steps


def _write(path, labels, n_features=3, seed=0, high_card=False):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    codes = pd.factorize(labels, sort=True)[0]
    frame = pd.DataFrame(
        rng.normal(size=(len(labels), n_features)) + codes[:, None],
        columns=[f"x{i}" for i in range(n_features)],
    )
    if high_card:
        frame["Zone"] = [f"z{(c * 7 + int(rng.integers(0, 3))) % 30}" for c in codes]
    frame["Cible"] = labels
    frame.to_csv(path, index=False)
    return path


def test_adapter_multiclass_full_matrix_and_no_positive_class(tmp_path):
    labels = np.repeat(["a", "b", "c"], 60)
    data = _write(tmp_path / "d.csv", labels)
    adapter = SklearnAdapter(target_col="Cible", cv_folds=5)
    result = adapter.run_pipeline(_steps(), data)
    assert result["task"] == TASK_MULTICLASS
    assert np.asarray(result["y_pred_proba"]).shape == (135, 3)
    assert set(result["models"]["LogisticRegression"]["auc_per_class"]) == {"a", "b", "c"}
    assert adapter.positive_class() is None
    assert adapter.classes() == ["a", "b", "c"]
    holdout = adapter.evaluate_holdout()
    assert holdout["test_size"] == 45 and set(holdout["auc_per_class_test"]) == {"a", "b", "c"}


def test_target_encoding_works_in_multiclass(tmp_path):
    labels = np.repeat(["a", "b", "c"], 60)
    data = _write(tmp_path / "d.csv", labels, high_card=True)
    adapter = SklearnAdapter(target_col="Cible", cv_folds=5)
    result = adapter.run_pipeline(
        _steps(), data, enrichments=["target_encoding_high_cardinality"]
    )
    pipe = adapter.final_estimator()
    encoder = pipe.named_steps["preprocessor"].named_transformers_["cat"][
        "target_encoding_high_cardinality"
    ]
    assert encoder.target_type_ == "multiclass"
    # one column per (categorical feature x class)
    assert encoder.transform(np.array([["z1"], ["z2"]], dtype=object)).shape == (2, 3)
    assert 0.5 < result["models"]["LogisticRegression"]["auc"] <= 1.0


def test_two_classes_with_multiclass_template_are_refused(tmp_path):
    data = _write(tmp_path / "d.csv", np.repeat(["a", "b"], 60))
    with pytest.raises(SklearnAdapterError, match="remove the keyword 'multiclasse'"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


def test_too_many_classes_are_refused(tmp_path):
    n = MAX_CLASSES + 2
    data = _write(tmp_path / "d.csv", np.repeat([f"k{i:02d}" for i in range(n)], 15))
    with pytest.raises(SklearnAdapterError, match=f"{n} classes; at most {MAX_CLASSES}"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


def test_rare_class_is_refused_with_counts(tmp_path):
    labels = np.concatenate([np.repeat(["a", "b"], 60), ["c"] * (MIN_CLASS_COUNT - 1)])
    data = _write(tmp_path / "d.csv", labels)
    with pytest.raises(SklearnAdapterError, match=r"\{'c': 9\}.*Class counts"):
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(), data)


def test_small_class_skips_holdout_but_runs_cv(tmp_path):
    labels = np.concatenate([np.repeat(["a", "b"], 60), ["c"] * 20])
    data = _write(tmp_path / "d.csv", labels)
    adapter = SklearnAdapter(target_col="Cible", cv_folds=5)
    result = adapter.run_pipeline(_steps(), data)
    assert result["holdout_skipped"] is True
    assert "test_class_count_below_10" in result["holdout_reason"]
    assert adapter.evaluate_holdout()["auc_test"] is None


def test_three_classes_with_binary_template_hint_multiclass(tmp_path):
    data = _write(tmp_path / "d.csv", np.repeat(["a", "b", "c"], 60))
    with pytest.raises(SklearnAdapterError) as exc:
        SklearnAdapter(target_col="Cible").run_pipeline(_steps(task=None), data)
    message = str(exc.value)
    assert "found 3 classes" in message
    assert "Only binary classification is supported" in message
    assert "multiclasse" in message


def test_unknown_task_in_step_is_refused_by_adapter(tmp_path):
    data = _write(tmp_path / "d.csv", np.repeat(["a", "b", "c"], 60))
    steps = [
        PipelineStep(id=s.id, tool=s.tool, action=s.action,
                     extra={**s.extra, "task": "regression"} if s.id == "clean" else s.extra)
        for s in _steps()
    ]
    with pytest.raises(SklearnAdapterError, match="Unknown task 'regression'"):
        SklearnAdapter(target_col="Cible").run_pipeline(steps, data)


def test_flaml_adapter_refuses_multiclass_explicitly():
    from executor.adapters.flaml_adapter import FLAMLAdapter

    adapter = FLAMLAdapter(target_col="Cible")
    adapter._ctx = {"_task": TASK_MULTICLASS}
    with pytest.raises(SklearnAdapterError, match="binary classification only"):
        adapter._train({})
