"""Hold-out isolation and final-verdict contract tests."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from bus.event_bus import EventBus
from evaluator.evaluator import EvalReport, EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from main import _conclude_with_holdout, _final_verdict, _final_warning, exit_code_for_verdict
from memory.state_manager import StateManager
from planner.planner import Plan
from planner.template_loader import PipelineConstraints, PipelineStep


def _steps():
    return [
        PipelineStep("load", "pandas", "read_csv"),
        PipelineStep("clean", "sklearn", "impute_and_encode"),
        PipelineStep("train", "sklearn", "train", {"models": ["LogisticRegression"]}),
        PipelineStep("cv", "sklearn", "cross_validate", {"metric": "roc_auc"}),
    ]


def _data(path, n=160):
    rng = np.random.default_rng(13)
    y = np.tile([0, 1], n // 2)
    pd.DataFrame({"x": rng.normal(size=n), "Churn": y}).to_csv(path, index=False)


def test_holdout_split_is_reproducible_stratified_and_disjoint(tmp_path):
    path = tmp_path / "data.csv"
    _data(path)
    a, b = SklearnAdapter(target_col="Churn"), SklearnAdapter(target_col="Churn")
    ra, rb = a.run_pipeline(_steps(), path), b.run_pipeline(_steps(), path)

    assert ra["train_indices"] == rb["train_indices"]
    assert ra["test_indices"] == rb["test_indices"]
    assert not (set(ra["train_indices"]) & set(ra["test_indices"]))
    assert len(ra["train_indices"]) == 120
    assert len(ra["test_indices"]) == 40


def test_preprocessor_is_not_fitted_on_all_data_and_holdout_is_one_shot(tmp_path):
    path = tmp_path / "data.csv"
    _data(path)
    adapter = SklearnAdapter(target_col="Churn")
    result = adapter.run_pipeline(_steps(), path)

    # cross_val_predict clones the pipeline, so the stored template never sees
    # either all rows or the hold-out.  The extreme test value therefore cannot
    # affect its imputer/encoder.
    assert not hasattr(adapter._ctx["_preprocessor"], "transformers_")
    first = adapter.evaluate_holdout()
    assert not hasattr(adapter._ctx["_preprocessor"], "transformers_")
    assert first["test_size"] == result["test_size"]


def test_small_dataset_skips_holdout_without_crashing(tmp_path):
    path = tmp_path / "small.csv"
    _data(path, n=40)  # 5 examples/class in a 25% test partition
    result = SklearnAdapter(target_col="Churn").run_pipeline(_steps(), path)
    assert result["holdout_skipped"] is True
    assert result["test_size"] == 0


def test_supervised_target_encoder_is_fitted_only_in_train_cv_folds(tmp_path, monkeypatch):
    pytest.importorskip("sklearn.preprocessing").TargetEncoder
    path = tmp_path / "categorical.csv"
    n = 160
    y = np.tile([0, 1], n // 2)
    pd.DataFrame({
        "high_card": [f"customer_{i % 40}" for i in range(n)],
        "Churn": y,
    }).to_csv(path, index=False)

    fitted_indices = []
    original = ColumnTransformer.fit_transform

    def spy(self, X, y=None, **kwargs):
        fitted_indices.append(set(X.index))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", spy)
    adapter = SklearnAdapter(target_col="Churn")
    result = adapter.run_pipeline(
        _steps(), path, enrichments=["target_encoding_high_cardinality"]
    )

    train = set(result["train_indices"])
    test = set(result["test_indices"])
    assert len(fitted_indices) == 5
    assert all(indices <= train for indices in fitted_indices)
    assert all(not (indices & test) for indices in fitted_indices)
    assert all(len(indices) < len(train) for indices in fitted_indices)


@pytest.mark.parametrize(
    ("cv", "test", "outage", "attempted", "verdict", "reason"),
    [
        (0.80, 0.80, False, False, "PASS", "auc_threshold_met"),
        (0.80, 0.70, False, False, "PASS_WITH_RESERVE", "test_threshold_not_met"),
        (0.70, 0.80, False, False, "FAIL", "no_correction_attempted"),
        (0.70, 0.80, False, True, "FAIL", "correction_loop_exhausted"),
        (0.70, 0.80, True, True, "FAIL", "llm_unavailable_fallback"),
    ],
)
def test_final_verdict_matrix(cv, test, outage, attempted, verdict, reason):
    report = EvalReport(
        EvalStatus.PASS if cv >= .75 else EvalStatus.FAIL, cv, .0, .0, .75, "p"
    )
    final = _final_verdict(
        report, {"auc_test": test, "holdout_skipped": False},
        llm_outage=outage, correction_attempted=attempted,
    )
    assert (final.verdict, final.reason) == (verdict, reason)


def test_auc_floor_and_model_card_and_test_event(tmp_path):
    bus = EventBus()
    events = []
    bus.subscribe("evaluator.test_eval_done", events.append)
    evaluator = Evaluator(bus)
    executor = MagicMock()
    executor.evaluate_holdout.return_value = {
        "holdout_skipped": False, "auc_test": .55, "f1_test": .4,
        "logloss_test": .8, "train_size": 120, "test_size": 40,
    }
    plan = Plan("p", [], PipelineConstraints(0, .75), {})
    report = EvalReport(EvalStatus.PASS, .80, .7, .5, .75, "p")
    final = _conclude_with_holdout(
        bus=bus, evaluator=evaluator, executor=executor,
        state=StateManager(tmp_path / "state.json"), plan=plan, report=report,
        result_data={"best_model": "LogisticRegression"}, llm_calls=0,
        applied=[], store_dir=tmp_path,
    )
    assert executor.evaluate_holdout.call_count == 1
    assert final.recommendation == "non_exploitable"
    assert events[0].payload["gap"] == pytest.approx(.25)
    card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
    assert card["auc_test"] == .55
    assert card["holdout_skipped"] is False


@pytest.mark.parametrize(
    ("cv", "test", "verdict", "recommendation", "required_text"),
    [
        (.80, .55, "PASS_WITH_RESERVE", "non_exploitable", "Ne pas utiliser ce modèle malgré le mot PASS"),
        (.70, .80, "FAIL", "prudence", "recommendation=prudence"),
    ],
)
def test_final_warning_displays_recommendation_and_pass_contradiction(
    cv, test, verdict, recommendation, required_text,
):
    report = EvalReport(
        EvalStatus.PASS if cv >= .75 else EvalStatus.FAIL, cv, .0, .0, .75, "p"
    )
    final = _final_verdict(
        report, {"auc_test": test, "holdout_skipped": False},
        correction_attempted=True,
    )
    assert final.verdict == verdict
    assert final.recommendation == recommendation
    warning = _final_warning(final)
    assert f"recommendation={recommendation}" in warning
    assert required_text in warning


@pytest.mark.parametrize("verdict, expected", [
    ("PASS", 0), ("PASS_WITH_RESERVE", 2), ("FAIL", 1),
])
def test_exit_codes(verdict, expected):
    assert exit_code_for_verdict(verdict) == expected
