from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    LabelEncoder,
    OneHotEncoder,
    PolynomialFeatures,
    PowerTransformer,
    StandardScaler,
)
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

# Optional REAL gradient boosters. Mirror the TargetEncoder guard below: when the
# library is installed we use the real booster; otherwise we fall back to the
# in-stack HistGradientBoosting so the deterministic path never breaks and the
# tests keep passing on a stack without xgboost/lightgbm.
try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the install
    _XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    _LIGHTGBM_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the install
    _LIGHTGBM_AVAILABLE = False

# Map template/suggestion model names to sklearn (or booster) classes.
# xgboost_model / lightgbm_model resolve to the REAL booster when installed, and
# fall back to HistGradientBoosting otherwise (see _XGBOOST_MODEL below).
_MODEL_REGISTRY: dict[str, Any] = {
    "LogisticRegression": LogisticRegression,
    "RandomForest": RandomForestClassifier,
    "HistGradientBoosting": HistGradientBoostingClassifier,
}
if _XGBOOST_AVAILABLE:
    _MODEL_REGISTRY["XGBoost"] = XGBClassifier
if _LIGHTGBM_AVAILABLE:
    _MODEL_REGISTRY["LightGBM"] = LGBMClassifier

# Concrete model key each booster suggestion trains. Real booster when present,
# HistGradientBoosting fallback otherwise — the suggestion always stays supported.
_XGBOOST_MODEL = "XGBoost" if _XGBOOST_AVAILABLE else "HistGradientBoosting"
_LIGHTGBM_MODEL = "LightGBM" if _LIGHTGBM_AVAILABLE else "HistGradientBoosting"

_DEFAULT_TARGET = "target"
_CV_FOLDS = 5

# ── LLM-suggestion → concrete sklearn operation registry ──────────────────────
#
# Each catalog name maps to (kind, factory) where kind is one of:
#   "num_transform" → a transformer appended to the numeric sub-pipeline
#   "cat_transform" → a transformer that replaces the categorical encoder
#   "model"         → a model-registry key trained in addition to the baseline
#
# The whole ColumnTransformer is rebuilt from scratch on every run from the
# CUMULATIVE set of enrichments, so applying the same suggestion twice can never
# stack (e.g. two PowerTransformers): the build is idempotent by construction.

_KIND_NUM = "num_transform"
_KIND_CAT = "cat_transform"
_KIND_MODEL = "model"


def _sklearn_at_least(major: int, minor: int) -> bool:
    """True when the installed scikit-learn is >= major.minor."""
    parts = sklearn.__version__.split(".")
    try:
        installed = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):
        return False
    return installed >= (major, minor)


# TargetEncoder (cross-fitting, no leakage) only exists from scikit-learn 1.3.
# If the installed version is older we DROP the suggestion from the registry
# rather than silently upgrading sklearn — the orchestrator can detect this and
# warn. (Here sklearn is 1.9.0, so it is present.)
_TARGET_ENCODER_AVAILABLE = _sklearn_at_least(1, 3)

_SUGGESTION_REGISTRY: dict[str, tuple[str, Any]] = {
    "log_transform_skewed_features": (
        _KIND_NUM,
        # yeo-johnson handles negative values natively (no NaN, unlike np.log).
        lambda: PowerTransformer(method="yeo-johnson"),
    ),
    "polynomial_features_degree_2": (
        _KIND_NUM,
        lambda: PolynomialFeatures(degree=2, include_bias=False),
    ),
    "binning_continuous_features": (
        _KIND_NUM,
        lambda: KBinsDiscretizer(
            n_bins=5, encode="ordinal", strategy="quantile",
            quantile_method="averaged_inverted_cdf",
        ),
    ),
    "xgboost_model": (_KIND_MODEL, _XGBOOST_MODEL),
    "lightgbm_model": (_KIND_MODEL, _LIGHTGBM_MODEL),
}

if _TARGET_ENCODER_AVAILABLE:
    from sklearn.preprocessing import TargetEncoder

    _SUGGESTION_REGISTRY["target_encoding_high_cardinality"] = (
        _KIND_CAT,
        # TargetEncoder cross-fits internally → no target leakage.
        lambda: TargetEncoder(),
    )

# Canonical application order for numeric transforms (deterministic regardless of
# the order in which the LLM proposed them).
_NUM_TRANSFORM_ORDER = [
    "polynomial_features_degree_2",
    "log_transform_skewed_features",
    "binning_continuous_features",
]


def supported_suggestions() -> set[str]:
    """Catalog names this adapter can actually apply (respects the sklearn guard)."""
    return set(_SUGGESTION_REGISTRY)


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
        enrichments: list[str] | None = None,
    ) -> dict:
        """
        Execute each step in order and return a result dict containing:
            y_true        : labels from the best model's CV fold
            y_pred_proba  : OOF predicted probabilities (positive class)
            models        : dict of per-model CV metrics

        *enrichments* is the cumulative set of validated LLM suggestions to apply.
        The preprocessing pipeline and model set are rebuilt from this set on
        every call (idempotent — no stacking of already-applied transforms).
        """
        self._ctx = {
            "data_path": Path(data_path),
            "_enrichments": list(enrichments or []),
        }

        for step in steps:
            action = step.action
            # Annotate any exception raised while running this step with the
            # failing step id/action, so the Executor can publish them in the
            # executor.job_failed payload and the replay can pinpoint the step.
            try:
                method_name = _ACTION_REGISTRY.get(action)
                if method_name is None:
                    raise SklearnAdapterError(
                        f"Unknown action '{action}' for step '{step.id}'. "
                        f"Supported: {list(_ACTION_REGISTRY)}"
                    )
                method = getattr(self, method_name)
                # Pass extra step config (e.g. models list, metric name)
                method(step.extra)
            except Exception as exc:
                setattr(exc, "step_id", getattr(step, "id", None))
                setattr(exc, "step_action", action)
                raise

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

        # Resolve cumulative enrichments into concrete transformers. The pipelines
        # below are constructed fresh every call from the dedup'd set, so a
        # suggestion present at turn 1 AND turn 2 is inserted exactly once.
        num_extra, use_target_encoder = self._resolve_preprocessing_enrichments()

        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        for name, transformer in num_extra:
            num_steps.append((name, transformer))
        num_steps.append(("scaler", StandardScaler()))
        num_pipeline = Pipeline(num_steps)

        if use_target_encoder:
            # TargetEncoder cross-fits internally → no leakage. It needs y at fit.
            cat_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("target_encoding_high_cardinality", _SUGGESTION_REGISTRY
                 ["target_encoding_high_cardinality"][1]()),
            ])
        else:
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
        # Pass y only when a supervised transformer (TargetEncoder) is in play, so
        # the baseline path stays byte-for-byte identical to before.
        if use_target_encoder:
            X_transformed = preprocessor.fit_transform(X, y_encoded)
        else:
            X_transformed = preprocessor.fit_transform(X)

        self._ctx["_X"] = X_transformed
        self._ctx["_y"] = y_encoded
        self._ctx["_preprocessor"] = preprocessor

    def _resolve_preprocessing_enrichments(self) -> tuple[list[tuple[str, Any]], bool]:
        """
        Turn the cumulative enrichment set into (numeric_transformers, use_target_encoder).

        Numeric transformers are emitted in a fixed canonical order so the rebuilt
        pipeline is deterministic regardless of LLM suggestion ordering.
        """
        enrichments = set(self._ctx.get("_enrichments", []))

        num_extra: list[tuple[str, Any]] = []
        for name in _NUM_TRANSFORM_ORDER:
            if name in enrichments and _SUGGESTION_REGISTRY.get(name, (None,))[0] == _KIND_NUM:
                _, factory = _SUGGESTION_REGISTRY[name]
                num_extra.append((name, factory()))

        use_target_encoder = (
            "target_encoding_high_cardinality" in enrichments
            and "target_encoding_high_cardinality" in _SUGGESTION_REGISTRY
        )
        return num_extra, use_target_encoder

    def _train(self, extra: dict) -> None:
        X = self._ctx["_X"]
        y = self._ctx["_y"]
        model_names: list[str] = list(
            extra.get("models", list(_MODEL_REGISTRY.keys()))
        )

        # A model suggestion (xgboost_model / lightgbm_model) adds its mapped
        # estimator — the REAL booster when installed, HistGradientBoosting
        # otherwise — to the trained set; best-by-AUC picks it if it wins.
        # Baseline models are kept so we never regress.
        enrichments = set(self._ctx.get("_enrichments", []))
        for s in enrichments:
            kind, target = _SUGGESTION_REGISTRY.get(s, (None, None))
            if kind == _KIND_MODEL and target not in model_names:
                model_names.append(target)

        models: dict[str, Any] = {}
        for name in model_names:
            clf = self._make_estimator(name)
            clf.fit(X, y)
            models[name] = clf

        self._ctx["_models"] = models

    @staticmethod
    def _make_estimator(name: str) -> Any:
        cls = _MODEL_REGISTRY.get(name)
        if cls is None:
            raise SklearnAdapterError(
                f"Unknown model '{name}'. Supported: {list(_MODEL_REGISTRY)}"
            )
        if name == "LogisticRegression":
            return cls(random_state=42, max_iter=1000)
        if name == "RandomForest":
            return cls(random_state=42, n_estimators=100)
        # Real boosters: force SINGLE-THREADED, deterministic settings. IGNIS's
        # whole thesis is reproducibility, so we trade parallel speed for a
        # bit-for-bit stable result (histogram summation order is stable at
        # n_jobs=1; lightgbm needs deterministic + a forced tree layout).
        if name == "XGBoost":
            return cls(
                random_state=42, n_jobs=1, tree_method="hist",
                eval_metric="logloss",
            )
        if name == "LightGBM":
            return cls(
                random_state=42, n_jobs=1, deterministic=True,
                force_row_wise=True, verbose=-1,
            )
        # HistGradientBoosting and any future model: sensible defaults.
        return cls(random_state=42)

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
