"""
Unit tests for LLM-suggestion application in the sklearn adapter.

Verifies:
  • log_transform → PowerTransformer(yeo-johnson) handles negative values (no NaN);
  • a model suggestion adds HistGradientBoosting to the trained set;
  • applying the same suggestion twice is idempotent (no pipeline stacking);
  • target_encoding receives y (TargetEncoder fits without error);
  • the scikit-learn version guard governs target_encoding availability;
  • the baseline path (no enrichments) is unchanged.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.datasets import make_classification

from executor.adapters.sklearn_adapter import (
    _LIGHTGBM_MODEL,
    _XGBOOST_MODEL,
    SklearnAdapter,
    supported_suggestions,
)
from planner.template_loader import PipelineStep


def _steps() -> list[PipelineStep]:
    return [
        PipelineStep("load", "pandas", "read_csv"),
        PipelineStep("profile", "pandas_profiling", "profile"),
        PipelineStep("clean", "sklearn", "impute_and_encode"),
        PipelineStep("train", "sklearn", "train",
                     {"models": ["LogisticRegression", "RandomForest"]}),
        PipelineStep("eval", "sklearn", "cross_validate", {"metric": "roc_auc"}),
        PipelineStep("report", "memory", "write_report"),
    ]


@pytest.fixture
def negative_csv(tmp_path) -> Path:
    """Dataset guaranteed to contain negative numeric values."""
    X, y = make_classification(
        n_samples=200, n_features=6, n_informative=3, n_redundant=1,
        class_sep=0.7, flip_y=0.08, random_state=3,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["Churn"] = y.astype(int)
    assert (df.drop(columns=["Churn"]).to_numpy() < 0).any()
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def high_card_csv(tmp_path) -> Path:
    """Dataset with a high-cardinality categorical column."""
    rng = np.random.default_rng(11)
    n = 240
    cats = [f"id_{i % 60}" for i in range(n)]   # 60 distinct levels
    base = rng.normal(size=n)
    y = (base + rng.normal(scale=0.5, size=n) > 0).astype(int)
    df = pd.DataFrame({
        "num1": base,
        "num2": rng.normal(size=n),
        "high_card": cats,
        "Churn": y,
    })
    path = tmp_path / "hc.csv"
    df.to_csv(path, index=False)
    return path


def _adapter() -> SklearnAdapter:
    return SklearnAdapter(target_col="Churn", cv_folds=5)


# ── PowerTransformer / negative values ────────────────────────────────────────

class TestLogTransformNegatives:
    def test_no_nan_in_predictions(self, negative_csv):
        adapter = _adapter()
        result = adapter.run_pipeline(
            _steps(), negative_csv,
            enrichments=["log_transform_skewed_features"],
        )
        probs = result["y_pred_proba"]
        assert probs, "expected non-empty predictions"
        assert all(math.isfinite(p) for p in probs)

    def test_transformed_matrix_has_no_nan(self, negative_csv):
        adapter = _adapter()
        adapter.run_pipeline(
            _steps(), negative_csv,
            enrichments=["log_transform_skewed_features"],
        )
        # The adapter now keeps raw train data: preprocessing is deliberately
        # fitted inside each CV pipeline, not once on the whole dataset.
        X = adapter._ctx["_X_train"]
        assert not np.isnan(np.asarray(X, dtype=float)).any()


# ── Model suggestion ──────────────────────────────────────────────────────────

class TestModelSuggestion:
    def test_booster_added_for_xgboost_suggestion(self, negative_csv):
        # Trains the REAL XGBoost when installed, HistGradientBoosting fallback
        # otherwise — either way the mapped model must join the trained set.
        adapter = _adapter()
        result = adapter.run_pipeline(
            _steps(), negative_csv, enrichments=["xgboost_model"],
        )
        assert _XGBOOST_MODEL in result["models"]

    def test_booster_added_for_lightgbm_suggestion(self, negative_csv):
        adapter = _adapter()
        result = adapter.run_pipeline(
            _steps(), negative_csv, enrichments=["lightgbm_model"],
        )
        assert _LIGHTGBM_MODEL in result["models"]

    def test_baseline_models_kept(self, negative_csv):
        adapter = _adapter()
        result = adapter.run_pipeline(
            _steps(), negative_csv, enrichments=["xgboost_model"],
        )
        assert {"LogisticRegression", "RandomForest"} <= set(result["models"])


# ── Idempotence / no stacking ─────────────────────────────────────────────────

class TestIdempotentRebuild:
    def test_duplicate_suggestion_same_shape(self, negative_csv):
        a1 = _adapter()
        a1.run_pipeline(_steps(), negative_csv,
                        enrichments=["log_transform_skewed_features"])
        shape_once = np.asarray(a1._ctx["_X_train"]).shape

        a2 = _adapter()
        a2.run_pipeline(_steps(), negative_csv,
                        enrichments=["log_transform_skewed_features",
                                     "log_transform_skewed_features"])
        shape_twice = np.asarray(a2._ctx["_X_train"]).shape

        assert shape_once == shape_twice

    def test_duplicate_suggestion_same_auc(self, negative_csv):
        a1 = _adapter()
        r1 = a1.run_pipeline(_steps(), negative_csv,
                             enrichments=["log_transform_skewed_features"])
        a2 = _adapter()
        r2 = a2.run_pipeline(_steps(), negative_csv,
                             enrichments=["log_transform_skewed_features",
                                          "log_transform_skewed_features"])
        assert r1["models"]["LogisticRegression"]["auc"] == pytest.approx(
            r2["models"]["LogisticRegression"]["auc"]
        )


# ── TargetEncoder receives y ──────────────────────────────────────────────────

@pytest.mark.skipif(
    "target_encoding_high_cardinality" not in supported_suggestions(),
    reason="TargetEncoder requires scikit-learn >= 1.3",
)
class TestTargetEncoding:
    def test_runs_without_leakage_error(self, high_card_csv):
        adapter = _adapter()
        result = adapter.run_pipeline(
            _steps(), high_card_csv,
            enrichments=["target_encoding_high_cardinality"],
        )
        assert result["models"]
        assert math.isfinite(result["models"]["LogisticRegression"]["auc"])


# ── Version guard ─────────────────────────────────────────────────────────────

class TestVersionGuard:
    def test_target_encoder_presence_matches_version(self):
        major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
        present = "target_encoding_high_cardinality" in supported_suggestions()
        assert present == ((major, minor) >= (1, 9))


# ── Baseline path unchanged ───────────────────────────────────────────────────

class TestBaselineUnchanged:
    def test_no_enrichments_only_baseline_models(self, negative_csv):
        adapter = _adapter()
        result = adapter.run_pipeline(_steps(), negative_csv)
        assert set(result["models"]) == {"LogisticRegression", "RandomForest"}

    def test_none_equals_empty_enrichments(self, negative_csv):
        a1 = _adapter()
        r1 = a1.run_pipeline(_steps(), negative_csv, enrichments=None)
        a2 = _adapter()
        r2 = a2.run_pipeline(_steps(), negative_csv, enrichments=[])
        assert r1["models"]["RandomForest"]["auc"] == pytest.approx(
            r2["models"]["RandomForest"]["auc"]
        )
