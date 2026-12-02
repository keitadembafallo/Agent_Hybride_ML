"""--positive-label (binary classification only) — end to end.

Without the option nothing changes (alphabetical LabelEncoder order).  With
the option on the alphabetically-first class, the codes are swapped right
after LabelEncoder: same train/test rows, AUC unchanged, probabilities equal
to 1 - the default ones.  Invalid values, multi-class and regression are
refused with exit code 1 before any training.  Synthetic data only, no LLM.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

import main as ignis_main
import predict as predict_cli
from bus.event_bus import EventBus
from executor.adapters import sklearn_adapter as sa
from main import _parse_args, run_pipeline
from planner.planner import Planner

ROOT = Path(__file__).resolve().parents[2]
OBJECTIVE = "classification cible Fraude"
FEATURES = ["amount", "hour", "country", "channel"]

# Tolerance on |p_option - (1 - p_default)| and on the log-loss.  Measured on
# this dataset (2026-12-02): LR 2.2e-16, RF 1.1e-16, LightGBM 2.2e-16,
# XGBoost 1.79e-07.  XGBoost computes in float32 (epsilon ~ 1.19e-7), so its
# complement is exact only to float32 precision: 1e-6 for XGBoost only.
STRICT_TOL = 1e-9
FLOAT32_TOL = 1e-6
# AUC is mathematically identical after the inversion, but roc_auc_score sums
# the ROC trapezoids in a different order.  Measured (2026-12-02): 1 ulp
# (1.1e-16) for LogisticRegression (CV and test) and XGBoost (test), 0 for
# RandomForest and LightGBM.  Same tolerance for every model.
AUC_TOL = 1e-15


def _tolerance(model_name: str) -> float:
    return FLOAT32_TOL if model_name == "XGBoost" else STRICT_TOL


@pytest.fixture
def bus():
    """Required by the integration suite's shared persistence fixture."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fraud_frame(n: int = 600, seed: int = 3) -> pd.DataFrame:
    """Synthetic, imperfectly separable fraud data; target Fraude/Normal."""
    rng = np.random.default_rng(seed)
    amount = rng.gamma(2.0, 50.0, n)
    hour = rng.integers(0, 24, n)
    country = rng.choice(["FR", "DE", "ES", "IT"], n)
    channel = rng.choice(["web", "app", "pos"], n)
    logit = (0.012 * (amount - 100) + 0.8 * (np.abs(hour - 3) < 3)
             - 0.6 + (channel == "web") * 0.8)
    fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "amount": amount, "hour": hour, "country": country, "channel": channel,
        "Fraude": np.where(fraud, "Fraude", "Normal"),
    })


def _card(store: Path) -> dict:
    return json.loads((store / "model_card.json").read_text(encoding="utf-8"))


def _events(store: Path) -> list[dict]:
    lines = (store / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="module")
def fraud_runs(tmp_path_factory):
    """Same CSV run three times: default, --positive-label Fraude, --positive-label Normal."""
    base = tmp_path_factory.mktemp("positive_label")
    data = base / "data.csv"
    _fraud_frame().to_csv(data, index=False)
    runs = {}
    for name, label in (("default", None), ("fraude", "Fraude"), ("normal", "Normal")):
        store = base / name
        code = run_pipeline(OBJECTIVE, data, store, target="Fraude", positive_label=label)
        runs[name] = (code, store)
    return data, runs


# ── 1. Without the option: unchanged ─────────────────────────────────────────

def test_default_card_alphabetical_and_no_source_field(fraud_runs):
    _, runs = fraud_runs
    code, store = runs["default"]
    assert code in (0, 1, 2)
    card = _card(store)
    assert card["positive_class"] == "Normal"
    assert card["target_classes"] == {"Fraude": 0, "Normal": 1}
    assert "positive_class_source" not in card
    assert list(card)[-1] == "positive_class"


def test_default_console_has_no_positive_class_line(tmp_path, capsys):
    data = tmp_path / "data.csv"
    _fraud_frame(n=300).to_csv(data, index=False)
    run_pipeline(OBJECTIVE, data, tmp_path / "run", target="Fraude")
    out = capsys.readouterr().out
    assert "Positive class" not in out
    assert "Classe positive" not in out


# ── 2. Option equal to the default class: same model ─────────────────────────

def test_option_on_default_class_gives_identical_model_and_card(fraud_runs):
    _, runs = fraud_runs
    default, normal = _card(runs["default"][1]), _card(runs["normal"][1])
    assert normal["model_sha256"] == default["model_sha256"]
    assert normal.pop("positive_class_source") == "cli"
    for card in (default, normal):
        card.pop("pipeline_id")
    assert normal == default


# ── 3. Option on the alphabetically-first class: inverted ────────────────────

def test_option_inverts_positive_class_and_card(fraud_runs):
    _, runs = fraud_runs
    default, fraude = _card(runs["default"][1]), _card(runs["fraude"][1])
    assert fraude["positive_class"] == "Fraude"
    assert fraude["positive_class_source"] == "cli"
    assert fraude["target_classes"] == {"Fraude": 1, "Normal": 0}
    assert (fraude["train_size"], fraude["test_size"]) == (
        default["train_size"], default["test_size"])
    assert fraude["best_model"] == default["best_model"]
    assert fraude["verdict"] == default["verdict"]
    # AUC identical within AUC_TOL; log-loss within the model tolerance.
    assert fraude["auc_cv"] == pytest.approx(default["auc_cv"], abs=AUC_TOL)
    assert fraude["auc_test"] == pytest.approx(default["auc_test"], abs=AUC_TOL)
    tol = _tolerance(default["best_model"])
    assert fraude["logloss_test"] == pytest.approx(default["logloss_test"], abs=tol)


def test_option_mapping_is_traced_in_events(fraud_runs):
    _, runs = fraud_runs
    events = _events(runs["fraude"][1])
    for kind in ("executor.job_completed", "evaluator.eval_done", "pipeline.concluded"):
        payload = next(e["payload"] for e in events if e["type"] == kind)
        assert payload["target_classes"] == {"Fraude": 1, "Normal": 0}


def test_exported_probabilities_are_complement_on_same_rows(fraud_runs):
    data, runs = fraud_runs
    X = pd.read_csv(data)[FEATURES]
    p_default = joblib.load(runs["default"][1] / "model.joblib").predict_proba(X)[:, 1]
    p_fraude = joblib.load(runs["fraude"][1] / "model.joblib").predict_proba(X)[:, 1]
    tol = _tolerance(_card(runs["default"][1])["best_model"])
    assert np.max(np.abs(p_fraude - (1 - p_default))) <= tol


def test_predict_names_chosen_class_and_prints_complement(fraud_runs, tmp_path, capsys):
    data, runs = fraud_runs
    rows = tmp_path / "rows.csv"
    pd.read_csv(data)[FEATURES].head(20).to_csv(rows, index=False)

    def _scores(store, label):
        code = predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(rows)])
        out = capsys.readouterr().out
        assert code == 0
        return out, [float(v) for v in re.findall(rf"P\({label}\) = (\d\.\d{{2}})", out)]

    out_default, normal = _scores(runs["default"][1], "Normal")
    out_fraude, fraude = _scores(runs["fraude"][1], "Fraude")
    assert len(normal) == len(fraude) == 20
    assert "Classe positive" not in out_default
    assert "Classe positive : Fraude (source : option --positive-label)" in out_fraude
    # Each printed value is rounded to 0.01: the complement holds within 0.01.
    for p_f, p_n in zip(fraude, normal):
        assert abs(p_f - (1 - p_n)) <= 0.01 + 1e-9


@pytest.fixture(scope="module")
def per_model_probabilities(tmp_path_factory):
    """Every model, boosters included (via their enrichment, no LLM), fitted on
    the same train partition with and without the inversion."""
    base = tmp_path_factory.mktemp("per_model")
    data = base / "data.csv"
    _fraud_frame().to_csv(data, index=False)
    plan = Planner(bus=EventBus()).plan(OBJECTIVE, target="Fraude")
    X = pd.read_csv(data)[FEATURES]
    out = {}
    for label in (None, "Fraude"):
        adapter = sa.SklearnAdapter(target_col="Fraude", cv_folds=5, positive_label=label)
        result = adapter.run_pipeline(
            plan.steps, data, enrichments=["xgboost_model", "lightgbm_model"]
        )
        ctx = adapter._ctx
        probas, test_probas = {}, {}
        for name, estimator in ctx["_models"].items():
            pipe = Pipeline([("preprocessor", clone(ctx["_preprocessor"])),
                             ("model", clone(estimator))])
            pipe.fit(ctx["_X_train"], ctx["_y_train"])
            probas[name] = pipe.predict_proba(X)[:, 1]
            test_probas[name] = pipe.predict_proba(ctx["_X_test"])[:, 1]
        out[label] = {
            "probas": probas, "test_probas": test_probas, "y_test": ctx["_y_test"],
            "cv": result["models"], "train": ctx["_train_indices"],
            "test": ctx["_test_indices"],
        }
    return out


def test_same_train_and_test_rows_with_inversion(per_model_probabilities):
    default, fraude = per_model_probabilities[None], per_model_probabilities["Fraude"]
    assert fraude["train"] == default["train"]
    assert fraude["test"] == default["test"]


@pytest.mark.parametrize("model", ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"])
def test_each_model_probability_complement_auc_and_logloss(per_model_probabilities, model):
    default, fraude = per_model_probabilities[None], per_model_probabilities["Fraude"]
    name = {"XGBoost": sa._XGBOOST_MODEL, "LightGBM": sa._LIGHTGBM_MODEL}.get(model, model)
    tol = _tolerance(name)
    gap = np.max(np.abs(fraude["probas"][name] - (1 - default["probas"][name])))
    assert gap <= tol, f"{name}: max gap {gap:.3e} > {tol}"
    # AUC identical within AUC_TOL (CV and test); log-loss within the model tolerance.
    assert fraude["cv"][name]["auc"] == pytest.approx(default["cv"][name]["auc"], abs=AUC_TOL)
    auc_d = roc_auc_score(default["y_test"], default["test_probas"][name])
    auc_f = roc_auc_score(fraude["y_test"], fraude["test_probas"][name])
    assert auc_f == pytest.approx(auc_d, abs=AUC_TOL)
    assert fraude["cv"][name]["log_loss"] == pytest.approx(
        default["cv"][name]["log_loss"], abs=tol)
    assert log_loss(fraude["y_test"], fraude["test_probas"][name]) == pytest.approx(
        log_loss(default["y_test"], default["test_probas"][name]), abs=tol)


# ── 4. Value absent from the target ──────────────────────────────────────────

def test_value_absent_exit_1_lists_both_values_before_training(tmp_path, capsys):
    data = tmp_path / "data.csv"
    _fraud_frame(n=300).to_csv(data, index=False)
    store = tmp_path / "run"
    code = run_pipeline(OBJECTIVE, data, store, target="Fraude", positive_label="Fraud")
    err = capsys.readouterr().err
    assert code == 1
    assert "--positive-label 'Fraud'" in err
    assert "['Fraude', 'Normal']" in err
    types = [e["type"] for e in _events(store)]
    assert "executor.job_failed" in types and "executor.job_completed" not in types
    failed = next(e["payload"] for e in _events(store) if e["type"] == "executor.job_failed")
    assert failed["step"] == "clean"
    assert not (store / "model.joblib").exists()
    assert not (store / "model_card.json").exists()


# ── 5. Numeric 0/1 target ─────────────────────────────────────────────────────

def _numeric_frame() -> pd.DataFrame:
    frame = _fraud_frame(n=400)
    frame["Fraude"] = (frame["Fraude"] == "Fraude").astype(int)
    return frame


def test_numeric_target_positive_label_zero(tmp_path, capsys):
    data = tmp_path / "data.csv"
    _numeric_frame().to_csv(data, index=False)
    store = tmp_path / "run"
    code = run_pipeline(OBJECTIVE, data, store, target="Fraude", positive_label="0")
    assert code in (0, 1, 2)
    card = _card(store)
    assert card["positive_class"] == "0"
    assert card["target_classes"] == {"0": 1, "1": 0}
    capsys.readouterr()

    row = tmp_path / "row.csv"
    pd.read_csv(data)[FEATURES].head(1).to_csv(row, index=False)
    assert predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(row)]) == 0
    assert re.search(r"P\(0\) = \d\.\d{2} → (0|1)", capsys.readouterr().out)


def test_numeric_target_unknown_value_lists_zero_and_one(tmp_path, capsys):
    data = tmp_path / "data.csv"
    _numeric_frame().to_csv(data, index=False)
    code = run_pipeline(OBJECTIVE, data, tmp_path / "run", target="Fraude", positive_label="2")
    assert code == 1
    assert "observed values: ['0', '1']" in capsys.readouterr().err


# ── 6. Refused for multi-class and regression ────────────────────────────────

@pytest.mark.parametrize("kind,objective,task", [
    ("multiclass", "classification multiclasse cible Categorie", "multiclass"),
    ("regression", "régression cible Montant", "regression"),
])
def test_option_refused_for_multiclass_and_regression(tmp_path, capsys, kind, objective, task):
    gen = _load_script(f"{kind}_gen_positive_label", ROOT / "runs" / kind / "make_dataset.py")
    data = gen.make_dataset(tmp_path / "data.csv")
    store = tmp_path / "run"
    with pytest.raises(SystemExit) as exited:
        ignis_main.main([objective, "--data", str(data), "--store-dir", str(store),
                         "--positive-label", "X"])
    err = capsys.readouterr().err
    assert exited.value.code == 1
    assert (f"--positive-label is only supported for binary classification "
            f"(task: {task})") in err
    assert not (store / "model.joblib").exists()
    assert "executor.job_completed" not in [e["type"] for e in _events(store)]


# ── 7. Consistency between --target and --positive-label ─────────────────────

def _two_binary_columns(path: Path) -> Path:
    frame = _fraud_frame(n=400)
    frame["Churn"] = np.where(np.random.default_rng(5).random(len(frame)) < 0.5, "Yes", "No")
    frame.to_csv(path, index=False)
    return path


def test_value_checked_on_the_target_column(tmp_path, capsys):
    data = _two_binary_columns(tmp_path / "data.csv")
    code = run_pipeline("pipeline classification CSV", data, tmp_path / "churn",
                        target="Churn", positive_label="Fraude")
    err = capsys.readouterr().err
    assert code == 1
    assert "target column 'Churn'; observed values: ['No', 'Yes']" in err

    store = tmp_path / "fraude"
    code = run_pipeline("pipeline classification CSV", data, store,
                        target="Fraude", positive_label="Fraude")
    assert code in (0, 1, 2)
    assert _card(store)["positive_class"] == "Fraude"


def test_target_read_from_objective_is_used_for_the_check(tmp_path, capsys):
    data = _two_binary_columns(tmp_path / "data.csv")
    store = tmp_path / "run"
    code = run_pipeline("classification cible Fraude", data, store, positive_label="Fraude")
    assert code in (0, 1, 2)
    card = _card(store)
    assert card["target"] == "Fraude" and card["positive_class"] == "Fraude"
    assert "Positive class   : Fraude (source: --positive-label)" in capsys.readouterr().out


# ── 8. CLI wiring ─────────────────────────────────────────────────────────────

def test_cli_default_is_none_and_option_is_parsed():
    assert _parse_args([OBJECTIVE]).positive_label is None
    assert _parse_args([OBJECTIVE, "--positive-label", "1"]).positive_label == "1"


def test_cli_main_with_option(tmp_path):
    data = tmp_path / "data.csv"
    _fraud_frame(n=300).to_csv(data, index=False)
    store = tmp_path / "run"
    with pytest.raises(SystemExit) as exited:
        ignis_main.main([OBJECTIVE, "--data", str(data), "--store-dir", str(store),
                         "--positive-label", "Fraude"])
    assert exited.value.code in (0, 1, 2)
    assert _card(store)["positive_class"] == "Fraude"
