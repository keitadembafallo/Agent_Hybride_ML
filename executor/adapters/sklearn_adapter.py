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
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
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
from sklearn.base import clone

from evaluator.multiclass_metrics import multiclass_metrics, per_class_by_label
from evaluator.regression_metrics import regression_metrics, target_stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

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
RANDOM_STATE = 42
HOLDOUT_TEST_SIZE = 0.25
MIN_TEST_PER_CLASS = 10

# Multi-class mode (template tabular_multiclass_v1, step ``clean`` carries
# ``task: multiclass``).  None of these bounds applies to the binary path.
TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"
MIN_MULTICLASS = 3
MAX_CLASSES = 10
# Smallest class size accepted at all: StratifiedKFold(5) needs every class in
# every fold, i.e. >= 5 train examples; 10 = 2 x 5 folds keeps a margin.  A class
# between 10 and ~40 examples is accepted but the hold-out is skipped (fewer
# than MIN_TEST_PER_CLASS in the 25 % test) — same rule as the binary path.
MIN_CLASS_COUNT = 10

# Regression mode (template tabular_regression_v1, step ``clean`` carries
# ``task: regression``).  None of these rules applies to classification.
TASK_REGRESSION = "regression"
MIN_REGRESSION_ROWS = 50          # 5 folds x 10 rows
MIN_TEST_ROWS = 30                # below: hold-out skipped, CV-only verdict
# A numeric target with this many distinct values or fewer is a classification
# target (2 → binary, 3..MAX_CLASSES → multi-class): refused in regression.
MAX_DISTINCT_FOR_CLASSIFICATION = MAX_CLASSES

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - depends on the install
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover - depends on the install
    LGBMRegressor = None

_REGRESSION_MODEL_REGISTRY: dict[str, Any] = {
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
}
if XGBRegressor is not None:
    _REGRESSION_MODEL_REGISTRY["XGBRegressor"] = XGBRegressor
if LGBMRegressor is not None:
    _REGRESSION_MODEL_REGISTRY["LGBMRegressor"] = LGBMRegressor
# Booster suggestions in regression: real booster when installed, otherwise the
# in-stack HistGradientBoostingRegressor (same fallback rule as classification).
_REGRESSION_BOOSTERS: dict[str, str] = {
    "xgboost_model": "XGBRegressor" if XGBRegressor is not None else "HistGradientBoostingRegressor",
    "lightgbm_model": "LGBMRegressor" if LGBMRegressor is not None else "HistGradientBoostingRegressor",
}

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


# TargetEncoder (cross-fitting, no leakage) exists from scikit-learn 1.3, but it
# accepts a seeded CV splitter as ``cv`` (used below for reproducibility) only
# from 1.9.  If the installed version is older we DROP the suggestion from the
# registry rather than silently upgrading sklearn — the orchestrator can detect
# this and warn. (Here sklearn is 1.9.1, so it is present.)
_TARGET_ENCODER_AVAILABLE = _sklearn_at_least(1, 9)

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
        # TargetEncoder cross-fits internally → no target leakage.  Seeded
        # splitter, as built by its default cv=5 (KFold for a continuous target).
        lambda regression=False: TargetEncoder(cv=(KFold if regression else StratifiedKFold)(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE,
        )),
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
        _X_train, _y_train : raw train features and encoded labels
        _X_test, _y_test   : untouched hold-out, when it is viable
        _models      : dict[model_name → trained sklearn estimator]
        _cv_results  : dict[model_name → {auc, log_loss, y_true, y_pred_proba}]
    """

    def __init__(
        self,
        target_col: str = _DEFAULT_TARGET,
        cv_folds: int = _CV_FOLDS,
        positive_label: str | None = None,
    ) -> None:
        self._target_col = target_col
        self._cv_folds = cv_folds
        # Binary only: target value to encode as 1 (--positive-label).  None
        # keeps the LabelEncoder (alphabetical) choice, unchanged.
        self._positive_label = positive_label
        self._ctx: dict[str, Any] = {}

    @property
    def target_col(self) -> str:
        """Configured target name, exposed for trace metadata only."""
        return self._target_col

    @property
    def positive_label(self) -> str | None:
        """Positive class requested with --positive-label (None: default)."""
        return self._positive_label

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

        task = extra.get("task", TASK_BINARY)
        if self._positive_label is not None and task != TASK_BINARY:
            raise SklearnAdapterError(
                f"--positive-label is only supported for binary classification "
                f"(task: {task}); remove the option."
            )
        if task == TASK_REGRESSION:
            self._ctx["_task"] = task
            self._impute_and_encode_regression(df)
            return
        if task not in (TASK_BINARY, TASK_MULTICLASS):
            raise SklearnAdapterError(
                f"Unknown task '{task}' in step extra. "
                f"Supported: {[TASK_BINARY, TASK_MULTICLASS]}"
            )
        self._ctx["_task"] = task

        X = df.drop(columns=[self._target_col])
        y = df[self._target_col]

        # Always use LabelEncoder: guarantees a numpy int64 array regardless of
        # the original dtype (str "Yes"/"No", bool, int 0/1, etc.).
        # For already-integer 0/1 labels it is idempotent (sorted → 0, 1).
        le = LabelEncoder()
        y_encoded = le.fit_transform(y.astype(str))  # cast to str first → safe for all dtypes
        if task == TASK_MULTICLASS:
            self._check_multiclass_target(le, y_encoded)
        elif len(le.classes_) != 2:
            raise SklearnAdapterError(
                f"Target column '{self._target_col}' must be binary; found "
                f"{len(le.classes_)} classes. Only binary classification is supported "
                "by this template. For a target with 3 or more classes, add the "
                "keyword 'multiclasse' (or 'multiclass') to the objective."
            )
        # LabelEncoder assigns codes in sorted class order.  Persisting this
        # mapping makes the positive class (the one encoded as 1) explicit.
        target_classes = {
            str(label): int(code)
            for code, label in enumerate(le.classes_.tolist())
        }
        # --positive-label (binary): when the requested value is the one
        # LabelEncoder encoded 0, swap the codes.  The split below still
        # stratifies on the alphabetical codes, so the same rows land in train
        # and test.  Without the option, y_model is y_encoded (unchanged path).
        y_model = y_encoded
        if self._positive_label is not None:
            observed = [str(label) for label in le.classes_.tolist()]
            if self._positive_label not in observed:
                raise SklearnAdapterError(
                    f"--positive-label '{self._positive_label}' is not a value of "
                    f"target column '{self._target_col}'; observed values: {observed}."
                )
            if self._positive_label == observed[0]:
                y_model = 1 - y_encoded
                target_classes = {label: 1 - code for label, code in target_classes.items()}

        # The hold-out is split before *any* feature preprocessing.  A small
        # test partition is statistically unhelpful and can make metrics
        # undefined, so fall back to CV-only with a traceable reason.
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_model,
                test_size=HOLDOUT_TEST_SIZE,
                stratify=y_encoded,
                random_state=RANDOM_STATE,
            )
            test_counts = pd.Series(y_test).value_counts()
            expected_classes = 2 if task == TASK_BINARY else len(le.classes_)
            if (len(test_counts) != expected_classes
                    or int(test_counts.min()) < MIN_TEST_PER_CLASS):
                raise ValueError(
                    f"test_class_count_below_{MIN_TEST_PER_CLASS}: "
                    f"{test_counts.to_dict()}"
                )
            holdout_skipped = False
            holdout_reason = ""
        except ValueError as exc:
            X_train, y_train = X, y_model
            X_test, y_test = None, None
            holdout_skipped = True
            holdout_reason = str(exc)

        self._store_split(X_train, X_test, y_train, y_test,
                          holdout_skipped, holdout_reason, target_classes)

    def _store_split(self, X_train, X_test, y_train, y_test,
                     holdout_skipped, holdout_reason, target_classes) -> None:
        """Build the (unfitted) preprocessor and store the split in the context.

        Shared tail of the classification and regression preparations: the
        lines below are the former end of ``_impute_and_encode``, unchanged.
        """
        num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()
        # Input schema of the fitted Pipeline, exposed for model export/predict.
        # It is derived from the feature frame only (target already dropped).
        self._ctx["_feature_columns"] = (
            [{"name": c, "kind": "numeric"} for c in num_cols]
            + [{"name": c, "kind": "categorical"} for c in cat_cols]
        )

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
                 ["target_encoding_high_cardinality"][1](
                     self._ctx.get("_task") == TASK_REGRESSION)),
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

        # This remains an unfitted template.  It is placed inside the model
        # Pipeline below, so sklearn fits it independently inside every CV fold
        # and only on the 75% train set for the final hold-out measurement.
        self._ctx["_preprocessor"] = ColumnTransformer(
            transformers=transformers, remainder="drop"
        )
        self._ctx["_X_train"] = X_train
        self._ctx["_y_train"] = y_train
        self._ctx["_X_test"] = X_test
        self._ctx["_y_test"] = y_test
        self._ctx["_holdout_skipped"] = holdout_skipped
        self._ctx["_holdout_reason"] = holdout_reason
        self._ctx["_train_indices"] = X_train.index.tolist()
        self._ctx["_test_indices"] = [] if X_test is None else X_test.index.tolist()
        self._ctx["_target_classes"] = target_classes

    def _impute_and_encode_regression(self, df: pd.DataFrame) -> None:
        """Regression preparation: numeric-target checks, random (non-stratified)
        75/25 split, then the shared preprocessing tail (``_store_split``)."""
        X = df.drop(columns=[self._target_col])
        y = df[self._target_col]
        name = self._target_col
        if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
            raise SklearnAdapterError(
                f"Target column '{name}' is not numeric (dtype {y.dtype}); "
                "regression needs a continuous numeric target. For categories, "
                "use classification: remove the word 'régression' from the "
                "objective (add 'multiclasse' for 3 to 10 classes)."
            )
        values = y.to_numpy(dtype=float)
        bad = int((~np.isfinite(values)).sum())
        if bad:
            raise SklearnAdapterError(
                f"Target column '{name}' has {bad} missing or infinite value(s); "
                "regression needs a finite value on every row. Drop or fill "
                "these rows first."
            )
        distinct = int(y.nunique())
        if distinct <= MAX_DISTINCT_FOR_CLASSIFICATION:
            raise SklearnAdapterError(
                f"Target column '{name}' has only {distinct} distinct values "
                f"(<= {MAX_DISTINCT_FOR_CLASSIFICATION}): this is a classification "
                "target. Remove the word 'régression' from the objective (binary "
                "for 2 values, 'multiclasse' for 3 to 10)."
            )
        if len(df) < MIN_REGRESSION_ROWS:
            raise SklearnAdapterError(
                f"Only {len(df)} rows; regression needs at least "
                f"{MIN_REGRESSION_ROWS} ({self._cv_folds}-fold CV)."
            )

        # Random hold-out (no stratification on a continuous target), split
        # before any preprocessing, fixed seed.
        X_train, X_test, y_train, y_test = train_test_split(
            X, values, test_size=HOLDOUT_TEST_SIZE, random_state=RANDOM_STATE,
        )
        holdout_skipped, holdout_reason = False, ""
        if len(y_test) < MIN_TEST_ROWS:
            X_train, y_train = X, values
            X_test, y_test = None, None
            holdout_skipped = True
            holdout_reason = (
                f"test_rows_below_{MIN_TEST_ROWS}: "
                f"{int(np.ceil(len(df) * HOLDOUT_TEST_SIZE))}"
            )
        self._ctx["_target_stats"] = target_stats(y_train)
        self._store_split(X_train, X_test, y_train, y_test,
                          holdout_skipped, holdout_reason, None)

    def _check_multiclass_target(self, le: LabelEncoder, y_encoded: np.ndarray) -> None:
        """Bounds of the multi-class mode: 3..MAX_CLASSES classes, each with at
        least MIN_CLASS_COUNT examples.  Raises SklearnAdapterError otherwise
        (→ executor.job_failed, CLI exit code 1)."""
        n_classes = len(le.classes_)
        if n_classes == 2:
            raise SklearnAdapterError(
                f"Target column '{self._target_col}' has 2 classes, but the "
                "multi-class template needs 3 to "
                f"{MAX_CLASSES}. For a binary target, remove the keyword "
                "'multiclasse' from the objective."
            )
        if n_classes < MIN_MULTICLASS:
            raise SklearnAdapterError(
                f"Target column '{self._target_col}' has {n_classes} class(es); "
                f"multi-class classification needs {MIN_MULTICLASS} to {MAX_CLASSES}."
            )
        if n_classes > MAX_CLASSES:
            raise SklearnAdapterError(
                f"Target column '{self._target_col}' has {n_classes} classes; "
                f"at most {MAX_CLASSES} are supported. Group rare classes or "
                "choose another target."
            )
        counts = {
            str(label): int(count)
            for label, count in zip(le.classes_, np.bincount(y_encoded, minlength=n_classes))
        }
        rare = {label: c for label, c in counts.items() if c < MIN_CLASS_COUNT}
        if rare:
            raise SklearnAdapterError(
                f"Target column '{self._target_col}': class(es) {rare} have fewer "
                f"than {MIN_CLASS_COUNT} examples (needed for a {self._cv_folds}-fold "
                f"stratified CV). Class counts: {counts}. Group rare classes or "
                "add data."
            )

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
        if self._ctx.get("_task") == TASK_REGRESSION:
            self._train_regression(extra)
            return
        X = self._ctx["_X_train"]
        y = self._ctx["_y_train"]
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
            models[name] = clf

        self._ctx["_models"] = models

    def _train_regression(self, extra: dict) -> None:
        """Regression baseline (template models) plus booster suggestions mapped
        to their regressor; the best is picked by CV R²."""
        model_names: list[str] = list(extra.get("models", ["Ridge", "RandomForestRegressor"]))
        for s in sorted(set(self._ctx.get("_enrichments", []))):
            target = _REGRESSION_BOOSTERS.get(s)
            if target is not None and target not in model_names:
                model_names.append(target)
        self._ctx["_models"] = {
            name: self._make_regression_estimator(name) for name in model_names
        }

    @staticmethod
    def _make_regression_estimator(name: str) -> Any:
        cls = _REGRESSION_MODEL_REGISTRY.get(name)
        if cls is None:
            raise SklearnAdapterError(
                f"Unknown regression model '{name}'. "
                f"Supported: {list(_REGRESSION_MODEL_REGISTRY)}"
            )
        if name == "Ridge":
            return cls(alpha=1.0)
        if name == "RandomForestRegressor":
            return cls(random_state=42, n_estimators=100)
        # Same single-threaded, deterministic settings as the classifiers.
        if name == "XGBRegressor":
            return cls(random_state=42, n_jobs=1, tree_method="hist")
        if name == "LGBMRegressor":
            return cls(random_state=42, n_jobs=1, deterministic=True,
                       force_row_wise=True, verbose=-1)
        return cls(random_state=42)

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
        if self._ctx.get("_task") == TASK_REGRESSION:
            self._cross_validate_regression()
            return
        X = self._ctx["_X_train"]
        y = self._ctx["_y_train"]
        models: dict[str, Any] = self._ctx["_models"]
        cv = StratifiedKFold(n_splits=self._cv_folds, shuffle=True, random_state=42)

        cv_results: dict[str, dict] = {}
        for name, clf in models.items():
            model_pipeline = Pipeline([
                ("preprocessor", self._ctx["_preprocessor"]),
                ("model", clf),
            ])
            if self._ctx.get("_task") == TASK_MULTICLASS:
                # Full (n, K) probability matrix; one-vs-rest macro AUC.
                matrix = cross_val_predict(
                    model_pipeline, X, y, cv=cv, method="predict_proba"
                )
                metrics = multiclass_metrics(y, matrix)
                cv_results[name] = {
                    "auc": metrics["auc"],
                    "log_loss": metrics["log_loss"],
                    "auc_per_class": per_class_by_label(
                        metrics["auc_per_class"], self._ctx.get("_target_classes")
                    ),
                    "y_true": y.tolist(),
                    "y_pred_proba": matrix.tolist(),
                }
                continue
            probas = cross_val_predict(
                model_pipeline, X, y, cv=cv, method="predict_proba"
            )[:, 1]
            auc = float(roc_auc_score(y, probas))
            ll = float(log_loss(y, probas))
            cv_results[name] = {
                "auc": auc,
                "log_loss": ll,
                "y_true": y.tolist(),
                "y_pred_proba": probas.tolist(),
            }

        self._ctx["_cv_results"] = cv_results

    def _cross_validate_regression(self) -> None:
        """Shuffled KFold (fixed seed) out-of-fold predictions; R², RMSE, MAE."""
        X = self._ctx["_X_train"]
        y = self._ctx["_y_train"]
        cv = KFold(n_splits=self._cv_folds, shuffle=True, random_state=42)
        cv_results: dict[str, dict] = {}
        for name, model in self._ctx["_models"].items():
            model_pipeline = Pipeline([
                ("preprocessor", self._ctx["_preprocessor"]),
                ("model", model),
            ])
            preds = cross_val_predict(model_pipeline, X, y, cv=cv)
            cv_results[name] = {
                **regression_metrics(y, preds),
                "y_true": np.asarray(y).tolist(),
                "y_pred": preds.tolist(),
            }
        self._ctx["_cv_results"] = cv_results

    def _write_report(self, extra: dict) -> None:
        # Placeholder — actual persistence is handled by memory module
        self._ctx["_report_written"] = True

    def evaluate_holdout(self) -> dict:
        """Fit the selected CV winner once on train, then score untouched test.

        This method deliberately is not called by ``run_pipeline``: correction
        iterations may run many times, while the test set must be seen exactly
        once after the final CV-only decision.
        """
        if self._ctx.get("_task") == TASK_REGRESSION:
            return self._evaluate_holdout_regression()
        if self._ctx.get("_holdout_skipped"):
            return {
                "holdout_skipped": True,
                "holdout_reason": self._ctx.get("_holdout_reason", ""),
                "auc_test": None,
                "f1_test": None,
                "logloss_test": None,
                "train_size": int(len(self._ctx["_y_train"])),
                "test_size": 0,
            }

        final_pipeline = self.final_estimator()
        if self._ctx.get("_task") == TASK_MULTICLASS:
            y_test = self._ctx["_y_test"]
            matrix = final_pipeline.predict_proba(self._ctx["_X_test"])
            metrics = multiclass_metrics(y_test, matrix)
            return {
                "holdout_skipped": False,
                "holdout_reason": "",
                "auc_test": metrics["auc"],
                "f1_test": metrics["f1"],
                "logloss_test": metrics["log_loss"],
                "auc_per_class_test": per_class_by_label(
                    metrics["auc_per_class"], self._ctx.get("_target_classes")
                ),
                "train_size": int(len(self._ctx["_y_train"])),
                "test_size": int(len(y_test)),
            }
        probas = final_pipeline.predict_proba(self._ctx["_X_test"])[:, 1]
        y_test = self._ctx["_y_test"]
        return {
            "holdout_skipped": False,
            "holdout_reason": "",
            "auc_test": float(roc_auc_score(y_test, probas)),
            "f1_test": float(f1_score(y_test, probas >= 0.5, zero_division=0)),
            "logloss_test": float(log_loss(y_test, probas)),
            "train_size": int(len(self._ctx["_y_train"])),
            "test_size": int(len(y_test)),
        }

    def _evaluate_holdout_regression(self) -> dict:
        """Regression hold-out: ``auc_test`` carries the decision score (R²) so
        the shared verdict code works unchanged; explicit r2/rmse/mae are added."""
        common = {
            "metric": "r2",
            "f1_test": None,
            "logloss_test": None,
            "train_size": int(len(self._ctx["_y_train"])),
        }
        if self._ctx.get("_holdout_skipped"):
            return {
                "holdout_skipped": True,
                "holdout_reason": self._ctx.get("_holdout_reason", ""),
                "auc_test": None, "r2_test": None, "rmse_test": None, "mae_test": None,
                "test_size": 0,
                **common,
            }
        y_test = self._ctx["_y_test"]
        preds = self.final_estimator().predict(self._ctx["_X_test"])
        metrics = regression_metrics(y_test, preds)
        return {
            "holdout_skipped": False,
            "holdout_reason": "",
            "auc_test": metrics["r2"],
            "r2_test": metrics["r2"],
            "rmse_test": metrics["rmse"],
            "mae_test": metrics["mae"],
            "test_size": int(len(y_test)),
            **common,
        }

    def target_stats(self) -> dict | None:
        """Regression only: min/max/mean/std of the training target."""
        return self._ctx.get("_target_stats")

    # ── Final fitted model (export) ───────────────────────────────────────────

    def final_estimator(self) -> Pipeline:
        """Return the final fitted Pipeline (preprocessing + best model).

        It is fitted once on the train partition and cached in the context, so
        the exported artifact is exactly the one measured on the hold-out. When
        the hold-out was skipped, the "train" partition is the whole dataset
        (see ``_impute_and_encode``), and the model is fitted on it here.
        """
        cached = self._ctx.get("_final_pipeline")
        if cached is not None:
            return cached
        best_name = self._build_result()["best_model"]
        if best_name is None:
            raise SklearnAdapterError("No trained model available for export.")
        pipeline = Pipeline([
            ("preprocessor", clone(self._ctx["_preprocessor"])),
            ("model", clone(self._ctx["_models"][best_name])),
        ])
        pipeline.fit(self._ctx["_X_train"], self._ctx["_y_train"])
        self._ctx["_final_pipeline"] = pipeline
        return pipeline

    def feature_columns(self) -> list[dict[str, str]]:
        """Input schema of the fitted Pipeline: ``[{name, kind}]``."""
        return list(self._ctx.get("_feature_columns", []))

    @property
    def task(self) -> str:
        """``binary`` or ``multiclass``, as declared by the executed plan."""
        return self._ctx.get("_task", TASK_BINARY)

    def classes(self) -> list[str]:
        """Original labels in encoded order = column order of ``predict_proba``."""
        mapping = self._ctx.get("_target_classes") or {}
        return [label for label, _code in sorted(mapping.items(), key=lambda kv: kv[1])]

    def positive_class(self) -> str | None:
        """Original label encoded as 1 (LabelEncoder sorted order, or the
        value given with --positive-label).

        ``None`` in multi-class mode: there is no positive class.
        """
        if self._ctx.get("_task") == TASK_MULTICLASS:
            return None
        if self._ctx.get("_task") == TASK_REGRESSION:
            return None
        for label, code in (self._ctx.get("_target_classes") or {}).items():
            if code == 1:
                return label
        return None

    # ── Result builder ────────────────────────────────────────────────────────

    def _build_result(self) -> dict:
        if self._ctx.get("_task") == TASK_REGRESSION:
            return self._build_result_regression()
        cv_results: dict = self._ctx.get("_cv_results", {})

        # Pick the best model by AUC
        if cv_results:
            best_name = max(cv_results, key=lambda n: cv_results[n]["auc"])
            best = cv_results[best_name]
            y_true = best["y_true"]
            y_pred_proba = best["y_pred_proba"]
        else:
            y_true, y_pred_proba = [], []

        result = {
            "target": self._target_col,
            "target_classes": self._ctx.get("_target_classes"),
            "y_true": y_true,
            "y_pred_proba": y_pred_proba,
            "best_model": best_name if cv_results else None,
            "models": cv_results,
            "profile": self._ctx.get("_profile"),
            "holdout_skipped": self._ctx.get("_holdout_skipped", False),
            "holdout_reason": self._ctx.get("_holdout_reason", ""),
            "train_size": int(len(self._ctx.get("_y_train", []))),
            "test_size": int(
                0 if self._ctx.get("_y_test") is None else len(self._ctx["_y_test"])
            ),
            "train_indices": self._ctx.get("_train_indices", []),
            "test_indices": self._ctx.get("_test_indices", []),
        }
        # Multi-class only: the binary result dict keeps exactly its keys.
        if self._ctx.get("_task") == TASK_MULTICLASS:
            result["task"] = TASK_MULTICLASS
        return result

    def _build_result_regression(self) -> dict:
        """Regression result: best model by CV R²; predictions in ``y_pred``."""
        cv_results: dict = self._ctx.get("_cv_results", {})
        best_name = max(cv_results, key=lambda n: cv_results[n]["r2"]) if cv_results else None
        best = cv_results.get(best_name, {}) if best_name else {}
        return {
            "task": TASK_REGRESSION,
            "target": self._target_col,
            "target_classes": None,
            "target_stats": self._ctx.get("_target_stats"),
            "y_true": best.get("y_true", []),
            "y_pred": best.get("y_pred", []),
            "best_model": best_name,
            "models": cv_results,
            "profile": self._ctx.get("_profile"),
            "holdout_skipped": self._ctx.get("_holdout_skipped", False),
            "holdout_reason": self._ctx.get("_holdout_reason", ""),
            "train_size": int(len(self._ctx.get("_y_train", []))),
            "test_size": int(
                0 if self._ctx.get("_y_test") is None else len(self._ctx["_y_test"])
            ),
            "train_indices": self._ctx.get("_train_indices", []),
            "test_indices": self._ctx.get("_test_indices", []),
        }
