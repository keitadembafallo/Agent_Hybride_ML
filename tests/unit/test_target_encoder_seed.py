"""The TargetEncoder of ``target_encoding_high_cardinality`` is seeded.

Its internal cross-fitting shuffles the rows: without ``random_state`` two
identical runs gave different encoded values, metrics and model bytes.  Two
identical runs must now be identical in binary, multi-class and regression.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold

from executor.adapters.sklearn_adapter import (
    RANDOM_STATE,
    SklearnAdapter,
    supported_suggestions,
)
from planner.template_loader import PipelineStep

SUGGESTION = "target_encoding_high_cardinality"

pytestmark = pytest.mark.skipif(
    SUGGESTION not in supported_suggestions(),
    reason="TargetEncoder with a seeded cv splitter requires scikit-learn >= 1.9",
)


def _steps(task: str, models: list[str]) -> list[PipelineStep]:
    extra = {} if task == "binary" else {"task": task}
    return [
        PipelineStep("load", "pandas", "read_csv"),
        PipelineStep("profile", "pandas_profiling", "profile"),
        PipelineStep("clean", "sklearn", "impute_and_encode", extra),
        PipelineStep("train", "sklearn", "train", {"models": models}),
        PipelineStep("eval", "sklearn", "cross_validate", {"metric": "roc_auc"}),
        PipelineStep("report", "memory", "write_report"),
    ]


def _binary(path: Path) -> Path:
    rng = np.random.default_rng(11)
    n = 240
    base = rng.normal(size=n)
    pd.DataFrame({
        "num1": base,
        "num2": rng.normal(size=n),
        "high_card": [f"id_{i % 60}" for i in range(n)],
        "Churn": (base + rng.normal(scale=0.5, size=n) > 0).astype(int),
    }).to_csv(path, index=False)
    return path


def _multiclass(path: Path) -> Path:
    rng = np.random.default_rng(13)
    n = 600
    ring = np.tile([0, 1, 2], n // 3)
    radius = 1.0 + ring + rng.normal(0, 0.18, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    zone = np.where(rng.uniform(size=n) < 0.3, ring * 10 + rng.integers(0, 10, n),
                    rng.integers(0, 30, n))
    pd.DataFrame({
        "x1": (radius * np.cos(angle)).round(4),
        "x2": (radius * np.sin(angle)).round(4),
        "Zone": [f"Z{z:02d}" for z in zone],
        "Categorie": np.array(["Interne", "Milieu", "Externe"])[ring],
    }).to_csv(path, index=False)
    return path


def _regression(path: Path) -> Path:
    rng = np.random.default_rng(21)
    n = 400
    x = rng.normal(size=(n, 2))
    pd.DataFrame({
        "x1": x[:, 0].round(4),
        "x2": x[:, 1].round(4),
        "Zone": [f"Z{i:02d}" for i in rng.integers(0, 25, n)],
        "Montant": (x[:, 0] ** 2 + x[:, 1] ** 2 + rng.normal(0, 0.2, n)).round(4),
    }).to_csv(path, index=False)
    return path


CASES = {
    "binary": (_binary, "Churn", ["LogisticRegression", "RandomForest"], "auc"),
    "multiclass": (_multiclass, "Categorie", ["LogisticRegression", "RandomForest"], "auc"),
    "regression": (_regression, "Montant", ["Ridge", "RandomForestRegressor"], "r2"),
}


def _run(task: str, data: Path, out: Path) -> dict:
    _, target, models, metric = CASES[task]
    adapter = SklearnAdapter(target_col=target, cv_folds=5)
    result = adapter.run_pipeline(_steps(task, models), data, enrichments=[SUGGESTION])
    # Cross-fitted training encodings, exactly as a CV fold or the final fit sees them.
    encoded = clone(adapter._ctx["_preprocessor"]).fit_transform(
        adapter._ctx["_X_train"], adapter._ctx["_y_train"]
    )
    holdout = adapter.evaluate_holdout()
    final = adapter.final_estimator()
    joblib.dump(final, out)
    encoder = final.named_steps["preprocessor"].named_transformers_["cat"][SUGGESTION]
    return {
        "encoded": encoded,
        "cv": {name: m[metric] for name, m in result["models"].items()},
        "best_model": result["best_model"],
        "holdout": holdout,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "encoder_cv": encoder.cv,
    }


@pytest.mark.parametrize("task", list(CASES))
def test_two_identical_runs_with_target_encoding_are_identical(tmp_path, task):
    data = CASES[task][0](tmp_path / f"{task}.csv")
    first = _run(task, data, tmp_path / "model_1.joblib")
    second = _run(task, data, tmp_path / "model_2.joblib")

    # Seeded splitter passed as cv= (KFold for a continuous target), 5 folds.
    cv = first["encoder_cv"]
    assert type(cv) is (KFold if task == "regression" else StratifiedKFold)
    assert (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, RANDOM_STATE)
    assert np.array_equal(first["encoded"], second["encoded"])
    assert first["cv"] == second["cv"]
    assert first["best_model"] == second["best_model"]
    assert first["holdout"] == second["holdout"]
    assert first["sha256"] == second["sha256"]
