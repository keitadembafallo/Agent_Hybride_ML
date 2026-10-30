"""Tests unitaires de l'adaptateur FLAML (exécuteur sous gouvernance PEEM).

Vérifie que FLAML se comporte comme un DROP-IN de SklearnAdapter :
  • même contrat de résultat (y_true / y_pred_proba / best_model / models) ;
  • le meilleur modèle est nommé FLAML[...] (recherche réellement déléguée) ;
  • l'AUC OOF est produite par le cross_val_predict HÉRITÉ (chiffre comparable) ;
  • les enrichissements de PRÉTRAITEMENT restent honorés (héritage inchangé) ;
  • déterminisme : deux runs identiques donnent le même AUC (borne par itérations).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

pytest.importorskip("flaml")  # l'adaptateur est optionnel : skip si FLAML absent

from executor.adapters.flaml_adapter import FLAMLAdapter  # noqa: E402
from planner.template_loader import PipelineStep  # noqa: E402


def _steps() -> list[PipelineStep]:
    return [
        PipelineStep("load", "pandas", "read_csv"),
        PipelineStep("profile", "pandas_profiling", "profile"),
        PipelineStep("clean", "sklearn", "impute_and_encode"),
        PipelineStep("train", "sklearn", "train"),
        PipelineStep("eval", "sklearn", "cross_validate", {"metric": "roc_auc"}),
        PipelineStep("report", "memory", "write_report"),
    ]


@pytest.fixture
def learnable_csv(tmp_path) -> Path:
    X, y = make_classification(
        n_samples=300, n_features=8, n_informative=4, n_redundant=1,
        class_sep=0.9, flip_y=0.05, random_state=7,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["target"] = y.astype(int)
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _adapter(max_iter: int = 8) -> FLAMLAdapter:
    return FLAMLAdapter(target_col="target", cv_folds=5, max_iter=max_iter)


class TestFlamlDropIn:
    def test_result_contract(self, learnable_csv):
        result = _adapter().run_pipeline(_steps(), learnable_csv)
        assert set(["y_true", "y_pred_proba", "best_model", "models"]) <= set(result)
        assert result["y_pred_proba"], "expected non-empty OOF predictions"
        assert all(math.isfinite(p) for p in result["y_pred_proba"])

    def test_best_model_is_flaml(self, learnable_csv):
        result = _adapter().run_pipeline(_steps(), learnable_csv)
        assert result["best_model"].startswith("FLAML[")
        # Un seul modèle entraîné : celui retenu par la recherche FLAML.
        assert len(result["models"]) == 1

    def test_oof_auc_is_sane(self, learnable_csv):
        result = _adapter().run_pipeline(_steps(), learnable_csv)
        auc = result["models"][result["best_model"]]["auc"]
        assert 0.0 <= auc <= 1.0
        assert auc > 0.7  # dataset apprenable → nettement mieux que le hasard

    def test_preprocessing_enrichment_still_applied(self, learnable_csv):
        # Un enrichissement de prétraitement (log-transform) doit passer par le
        # chemin hérité sans erreur et rester sans NaN.
        adapter = _adapter()
        adapter.run_pipeline(
            _steps(), learnable_csv,
            enrichments=["log_transform_skewed_features"],
        )
        X = adapter._ctx["_X"]
        assert not np.isnan(np.asarray(X, dtype=float)).any()

    def test_deterministic_across_runs(self, learnable_csv):
        a1 = _adapter().run_pipeline(_steps(), learnable_csv)
        a2 = _adapter().run_pipeline(_steps(), learnable_csv)
        # Recherche bornée par itérations + seed figé → AUC identique.
        assert a1["best_model"] == a2["best_model"]
        auc1 = a1["models"][a1["best_model"]]["auc"]
        auc2 = a2["models"][a2["best_model"]]["auc"]
        assert auc1 == pytest.approx(auc2, abs=1e-9)

    def test_uses_the_same_train_only_holdout_contract(self, learnable_csv):
        """FLAML inherits the split and one-shot final evaluation unchanged."""
        adapter = _adapter()
        result = adapter.run_pipeline(_steps(), learnable_csv)
        assert result["holdout_skipped"] is False
        assert result["train_size"] == 225
        assert result["test_size"] == 75
        assert not (set(result["train_indices"]) & set(result["test_indices"]))
        holdout = adapter.evaluate_holdout()
        assert holdout["train_size"] == 225
        assert holdout["test_size"] == 75
        assert 0.0 <= holdout["auc_test"] <= 1.0
