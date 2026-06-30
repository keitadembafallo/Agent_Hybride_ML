from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Map action names from templates to methods of this adapter
_ACTION_REGISTRY: dict[str, str] = {
    "read_csv": "_read_csv",
    "profile": "_profile",
    "impute_and_encode": "_impute_and_encode",
    "train": "_train",
    "cross_validate": "_cross_validate",
    "write_report": "_write_report",
}

# Map template model names to sklearn classes
_MODEL_REGISTRY: dict[str, Any] = {
    "LogisticRegression": LogisticRegression,
    "RandomForest": RandomForestClassifier,
}

_DEFAULT_TARGET = "target"
_CV_FOLDS = 5


class SklearnAdapterError(RuntimeError):
    """Raised when the adapter encounters an unrecoverable error."""


class SklearnAdapter:
    """
    Executes the actions defined in a pipeline template using scikit-learn.

    State flows through a context dict across steps:
        _df          : raw DataFrame after load
        _X, _y       : features and target after preprocessing
        _preprocessor: fitted ColumnTransformer (reused for predictions)
        _models      : dict[model_name → trained sklearn estimator]
        _cv_results  : dict[model_name → {auc, log_loss, y_true, y_pred_proba}]
    """

    def __init__(self, target_col: str = _DEFAULT_TARGET, cv_folds: int = _CV_FOLDS) -> None:
        self._target_col = target_col
        self._cv_folds = cv_folds
        self._ctx: dict[str, Any] = {}

    # ── Public entry point ────────────────────────────────────────────────────

    def run_pipeline(
        self,
        steps: list,           # list[PipelineStep]
        data_path: str | Path,
    ) -> dict:
        """
        Execute each step in order and return a result dict containing:
            y_true        : labels from the best model's CV fold
            y_pred_proba  : OOF predicted probabilities (positive class)
            models        : dict of per-model CV metrics
        """
        self._ctx = {"data_path": Path(data_path)}

        for step in steps:
            action = step.action
            method_name = _ACTION_REGISTRY.get(action)
            if method_name is None:
                raise SklearnAdapterError(
                    f"Unknown action '{action}' for step '{step.id}'. "
                    f"Supported: {list(_ACTION_REGISTRY)}"
                )
            method = getattr(self, method_name)
            # Pass extra step config (e.g. models list, metric name)
            method(step.extra)

        return self._build_result()

    # ── Step implementations ──────────────────────────────────────────────────

    def _read_csv(self, extra: dict) -> None:
        path: Path = self._ctx["data_path"]
        if not path.exists():
            raise SklearnAdapterError(f"Data file not found: {path}")
        self._ctx["_df"] = pd.read_csv(path)

    def _profile(self, extra: dict) -> None:
        df: pd.DataFrame = self._ctx["_df"]
        self._ctx["_profile"] = {
            "shape": df.shape,
            "dtypes": df.dtypes.astype(str).to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "n_unique": df.nunique().to_dict(),
        }

    def _impute_and_encode(self, extra: dict) -> None:
        df: pd.DataFrame = self._ctx["_df"]

        if self._target_col not in df.columns:
            raise SklearnAdapterError(
                f"Target column '{self._target_col}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        X = df.drop(columns=[self._target_col])
        y = df[self._target_col]

        # Always use LabelEncoder: guarantees a numpy int64 array regardless of
        # the original dtype (str "Yes"/"No", bool, int 0/1, etc.).
        # For already-integer 0/1 labels it is idempotent (sorted → 0, 1).
        le = LabelEncoder()
        y_encoded = le.fit_transform(y.astype(str))  # cast to str first → safe for all dtypes
        if len(le.classes_) != 2:
            raise SklearnAdapterError(
                f"Target must be binary, found {len(le.classes_)} unique values."
            )

        num_cols = X.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        transformers = []
        if num_cols:
            transformers.append(("num", num_pipeline, num_cols))
        if cat_cols:
            transformers.append(("cat", cat_pipeline, cat_cols))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        X_transformed = preprocessor.fit_transform(X)

        self._ctx["_X"] = X_transformed
        self._ctx["_y"] = y_encoded
        self._ctx["_preprocessor"] = preprocessor

    def _train(self, extra: dict) -> None:
        X = self._ctx["_X"]
        y = self._ctx["_y"]
        model_names: list[str] = extra.get("models", list(_MODEL_REGISTRY.keys()))

        models: dict[str, Any] = {}
        for name in model_names:
            cls = _MODEL_REGISTRY.get(name)
            if cls is None:
                raise SklearnAdapterError(
                    f"Unknown model '{name}'. Supported: {list(_MODEL_REGISTRY)}"
                )
            clf = cls(random_state=42, max_iter=1000) if name == "LogisticRegression" \
                else cls(random_state=42, n_estimators=100)
            clf.fit(X, y)
            models[name] = clf

        self._ctx["_models"] = models

    def _cross_validate(self, extra: dict) -> None:
        X = self._ctx["_X"]
        y = self._ctx["_y"]
        models: dict[str, Any] = self._ctx["_models"]
        cv = StratifiedKFold(n_splits=self._cv_folds, shuffle=True, random_state=42)

        cv_results: dict[str, dict] = {}
        for name, clf in models.items():
            probas = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
            auc = float(roc_auc_score(y, probas))
            ll = float(log_loss(y, probas))
            cv_results[name] = {
                "auc": auc,
                "log_loss": ll,
                "y_true": y.tolist(),
                "y_pred_proba": probas.tolist(),
            }

        self._ctx["_cv_results"] = cv_results

    def _write_report(self, extra: dict) -> None:
        # Placeholder — actual persistence is handled by memory module
        self._ctx["_report_written"] = True

    # ── Result builder ────────────────────────────────────────────────────────

    def _build_result(self) -> dict:
        cv_results: dict = self._ctx.get("_cv_results", {})

        # Pick the best model by AUC
        if cv_results:
            best_name = max(cv_results, key=lambda n: cv_results[n]["auc"])
            best = cv_results[best_name]
            y_true = best["y_true"]
            y_pred_proba = best["y_pred_proba"]
        else:
            y_true, y_pred_proba = [], []

        return {
            "y_true": y_true,
            "y_pred_proba": y_pred_proba,
            "best_model": best_name if cv_results else None,
            "models": cv_results,
            "profile": self._ctx.get("_profile"),
        }
