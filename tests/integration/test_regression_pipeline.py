"""Regression — end to end through the real CLI orchestrator.

Plan → validation → KFold CV → single hold-out → verdict → export → predict.py,
the console wording (R², never AUC), the refusals (non-numeric target, few
distinct values, too few rows, ambiguous objective), a lowered R² threshold,
R² <= 0, and the bounded LLM loop with a simulated client (no real call).
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main as ignis_main
import predict as predict_cli
from bus.event_bus import EventBus
from llm.llm_client import LLMClient
from main import run_pipeline
from planner.planner import Planner

ROOT = Path(__file__).resolve().parents[2]
OBJECTIVE = "régression cible Montant"

REGRESSION_CARD_KEYS = [
    "pipeline_id", "verdict", "target", "reason", "recommendation",
    "train_size", "test_size", "holdout_skipped", "best_model", "llm_calls",
    "suggestions_appliquees", "drift_detected", "seuil", "random_state",
    "objective_resolution", "model_file", "model_sha256", "sklearn_version",
    "feature_columns", "task", "metric", "r2_cv", "r2_test", "rmse_cv",
    "rmse_test", "mae_cv", "mae_test", "r2_floor_non_exploitable", "target_stats",
]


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


_GEN = _load_script("regression_make_dataset", ROOT / "runs" / "regression" / "make_dataset.py")


def _events(store: Path) -> list[dict]:
    lines = (store / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _card(store: Path) -> dict:
    return json.loads((store / "model_card.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def regression_run(tmp_path_factory):
    import contextlib
    import io

    base = tmp_path_factory.mktemp("regression")
    data = _GEN.make_dataset(base / "data.csv")
    store = base / "run"
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = run_pipeline(OBJECTIVE, data, store)
    return code, store, out.getvalue() + err.getvalue()


# ── End to end ────────────────────────────────────────────────────────────────

def test_regression_run_passes_on_r2(regression_run):
    code, store, _ = regression_run
    card = _card(store)
    assert code == 0 and card["verdict"] == "PASS" and card["reason"] == "auc_threshold_met"
    assert card["recommendation"] == "utilisable" and card["seuil"] == 0.5
    assert card["r2_cv"] >= 0.5 and card["r2_test"] >= 0.5
    assert card["holdout_skipped"] is False and card["test_size"] == 200
    assert card["rmse_test"] > 0 and card["mae_test"] > 0


def test_regression_card_has_explicit_keys_only(regression_run):
    _, store, _ = regression_run
    card = _card(store)
    assert list(card) == REGRESSION_CARD_KEYS
    for absent in ("auc_cv", "auc_test", "f1_test", "logloss_test", "target_classes",
                   "positive_class", "classes"):
        assert absent not in card
    stats = card["target_stats"]
    assert stats["min"] < stats["mean"] < stats["max"]
    assert card["task"] == "regression" and card["metric"] == "r2"


def test_regression_trace_shape_and_metric_on_every_event(regression_run):
    _, store, _ = regression_run
    events = _events(store)
    assert [e["type"] for e in events] == [
        "planner.plan_created", "evaluator.validation_passed",
        "executor.job_started", "executor.job_completed", "evaluator.eval_done",
        "executor.model_exported", "evaluator.test_eval_done", "pipeline.concluded",
    ]
    assert events[0]["payload"]["template"] == "tabular_regression_v1"
    for event in events:
        p = event["payload"]
        if any(k.startswith("auc") for k in p) or "models" in p:
            assert p["metric"] == "r2", event["type"]
            assert any(k == "r2" or k.startswith("r2_") for k in p) or "models" in p
    eval_done = events[4]["payload"]
    assert eval_done["auc"] == eval_done["r2"] and eval_done["f1"] is None
    assert set(events[3]["payload"]["models"]["Ridge"]) == {"r2", "rmse", "mae"}
    test_eval = events[6]["payload"]
    assert test_eval["auc_test"] == test_eval["r2_test"]
    concluded = events[7]["payload"]
    assert concluded["auc_cv"] == concluded["r2_cv"] and concluded["task"] == "regression"


def test_regression_console_never_says_auc(regression_run):
    _, _, console = regression_run
    assert "AUC" not in console
    assert "reason=auc_threshold_met (métrique de décision : R²)" in console
    assert "Min R² threshold: 0.5" in console
    assert re.search(r"R² CV\s+: 0\.\d{4}", console)
    assert "RMSE CV / test" in console and "MAE  CV / test" in console


def test_predict_two_rows_and_out_of_range_warning(regression_run, tmp_path, capsys):
    _, store, _ = regression_run
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([
        {"Revenu": 2500, "Anciennete": 24, "Visites": 5, "Canal": "Web", "Region": "Nord"},
        {"Revenu": 4000, "Anciennete": 60, "Visites": 8, "Canal": "Agence", "Region": "Sud"},
    ]), encoding="utf-8")
    capsys.readouterr()
    assert predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(rows)]) == 0
    captured = capsys.readouterr()
    values = re.findall(r"ligne \d : valeur prédite = (-?\d+\.\d\d)", captured.out)
    assert len(values) == 2
    assert "R² CV / test" in captured.out and "AUC" not in captured.out
    assert "hors de la plage" not in captured.err

    extreme = tmp_path / "extreme.json"
    extreme.write_text(json.dumps(
        {"Revenu": 60000, "Anciennete": 24, "Visites": 40, "Canal": "Agence", "Region": "Nord"}
    ), encoding="utf-8")
    assert predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(extreme)]) == 0
    captured = capsys.readouterr()
    value = float(re.search(r"valeur prédite = (-?\d+\.\d\d)", captured.out).group(1))
    card = _card(store)
    assert value > card["target_stats"]["max"]
    assert "[AVERTISSEMENT] valeur prédite" in captured.err
    assert "hors de la plage observée à l'entraînement" in captured.err


# ── Refusals and edge cases ───────────────────────────────────────────────────

def _frame(n=200, seed=0, target=None):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    frame = pd.DataFrame(x, columns=["a", "b"])
    frame["seg"] = rng.choice(["x", "y"], n)
    frame["Montant"] = (5 * x[:, 0] + rng.normal(0, 1, n)) if target is None else target
    return frame


def _run_frame(tmp_path, frame, objective=OBJECTIVE, name="run"):
    data = tmp_path / f"{name}.csv"
    frame.to_csv(data, index=False)
    store = tmp_path / name
    return run_pipeline(objective, data, store), store


def test_non_numeric_target_exit_1(tmp_path, capsys):
    code, store = _run_frame(tmp_path, _frame(target=np.repeat(["bas", "haut"], 100)))
    err = capsys.readouterr().err
    assert code == 1 and "is not numeric" in err and "use classification" in err
    failed = [e for e in _events(store) if e["type"] == "executor.job_failed"][-1]
    assert failed["payload"]["step"] == "clean"


def test_ten_distinct_values_exit_1(tmp_path, capsys):
    code, _ = _run_frame(tmp_path, _frame(target=np.arange(200) % 10))
    err = capsys.readouterr().err
    assert code == 1 and "only 10 distinct values" in err and "'multiclasse'" in err


def test_too_few_rows_exit_1(tmp_path, capsys):
    code, _ = _run_frame(tmp_path, _frame(n=40))
    assert code == 1 and "Only 40 rows; regression needs at least 50" in capsys.readouterr().err


def test_ambiguous_regression_binary_exit_1_nothing_runs(tmp_path, capsys):
    code, store = _run_frame(tmp_path, _frame(), objective="régression binaire")
    assert code == 1 and "Ambiguous objective" in capsys.readouterr().err
    assert not (store / "events.jsonl").exists() or _events(store) == []


def test_lowered_r2_threshold_accepted_with_warning(tmp_path, capsys):
    code, store = _run_frame(tmp_path, _frame(), objective="régression seuil 0.3 cible Montant")
    err = capsys.readouterr().err
    assert code == 0
    assert "WARNING: seuil abaissé par l'objectif (0.30 au lieu de 0.50)" in err
    card = _card(store)
    assert card["seuil"] == 0.3
    assert card["objective_resolution"]["threshold_warning"].startswith("seuil abaissé")


def test_r2_not_better_than_mean_is_fail_non_exploitable(tmp_path, capsys):
    rng = np.random.default_rng(9)
    code, store = _run_frame(tmp_path, _frame(target=rng.normal(100, 10, 200)))
    card = _card(store)
    assert code == 1 and card["verdict"] == "FAIL"
    assert card["r2_test"] <= 0 and card["recommendation"] == "non_exploitable"
    assert "Ne pas utiliser ce modèle" in capsys.readouterr().err


def test_small_dataset_skips_holdout(tmp_path, capsys):
    code, store = _run_frame(tmp_path, _frame(n=80))
    card = _card(store)
    assert card["holdout_skipped"] is True and card["r2_test"] is None
    assert code == ignis_main.exit_code_for_verdict(card["verdict"])
    assert "hold-out ignoré" in capsys.readouterr().err


# ── Bounded LLM correction loop, simulated client (no real call) ──────────────

_RIDGE_ONLY_REGRESSION = """\
name: tabular_regression_v1
steps:
  - id: load_data
    tool: pandas
    action: read_csv
  - id: profile
    tool: pandas_profiling
    action: profile
  - id: clean
    tool: sklearn
    action: impute_and_encode
    task: regression
  - id: train_baseline
    tool: sklearn
    action: train
    models: [Ridge]
  - id: evaluate
    tool: sklearn
    action: cross_validate
    metric: r2
  - id: report
    tool: memory
    action: write_report
constraints:
  max_llm_calls: 2
  min_auc_threshold: 0.5
"""


class _ScriptedLLM(LLMClient):
    def __init__(self, *args, responses: list[object], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._responses = iter(responses)
        self.prompts: list[str] = []

    def _call_openai(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        self.prompts.append(prompt)
        return str(next(self._responses)), 12, 4


class _ScriptedFactory:
    def __init__(self, responses: list[object]) -> None:
        self._responses = responses
        self.clients: list[_ScriptedLLM] = []

    def __call__(self, **kwargs) -> _ScriptedLLM:
        client = _ScriptedLLM(**kwargs, responses=self._responses)
        self.clients.append(client)
        return client


@pytest.fixture
def ridge_only_regression(tmp_path, monkeypatch):
    """Real CLI, but a linear-only regression baseline so a quadratic target fails."""
    tdir = tmp_path / "templates"
    tdir.mkdir()
    (tdir / "tabular_regression_v1.yaml").write_text(_RIDGE_ONLY_REGRESSION, encoding="utf-8")
    original = ignis_main._build_components

    def build(data_path, store_dir, target="Churn"):
        bus, store, state, _planner, evaluator, executor = original(data_path, store_dir, target)
        return bus, store, state, Planner(bus=bus, templates_dir=tdir), evaluator, executor

    monkeypatch.setattr(ignis_main, "_build_components", build)


def _write_quadratic(path: Path) -> Path:
    """Montant = x1² + x2² (+ noise): a linear model scores R² ≈ 0; polynomial
    features of degree 2 recover it. 'Zone' is a 25-level categorical (noise)."""
    rng = np.random.default_rng(21)
    n = 400
    x = rng.normal(size=(n, 2))
    pd.DataFrame({
        "x1": x[:, 0].round(4), "x2": x[:, 1].round(4),
        "Zone": [f"Z{i:02d}" for i in rng.integers(0, 25, n)],
        "RAW_ROW_SECRET": "RAW_ROW_SECRET_VALUE_7",
        "Montant": (x[:, 0] ** 2 + x[:, 1] ** 2 + rng.normal(0, 0.2, n)).round(4),
    }).to_csv(path, index=False)
    return path


def test_llm_loop_regression_target_encoding_then_polynomial(tmp_path, ridge_only_regression, capsys):
    data = _write_quadratic(tmp_path / "quad.csv")
    store = tmp_path / "loop"
    factory = _ScriptedFactory([
        json.dumps(["target_encoding_high_cardinality", "not_in_catalog"]),
        json.dumps(["polynomial_features_degree_2"]),
    ])
    with pytest.raises(SystemExit) as exited:
        ignis_main.main([OBJECTIVE, "--data", str(data), "--store-dir", str(store),
                         "--llm", "openai"], llm_client=factory)
    console = capsys.readouterr()
    assert "AUC" not in console.out + console.err

    events = _events(store)
    types = [e["type"] for e in events]
    evals = [e["payload"] for e in events if e["type"] == "evaluator.eval_done"]
    assert evals[0]["status"] == "FAIL" and evals[0]["metric"] == "r2"
    assert evals[-1]["status"] == "PASS"

    assert "llm.suggestions_rejected" in types
    applied = [e["payload"] for e in events if e["type"] == "planner.suggestion_applied"]
    assert [a["applied_now"] for a in applied] == [
        ["target_encoding_high_cardinality"], ["polynomial_features_degree_2"],
    ]
    for a in applied:
        assert a["metric"] == "r2" and a["r2_after"] == a["auc_after"]
    requested = [e["payload"] for e in events if e["type"] == "planner.llm_call_requested"]
    assert all(r["metric"] == "r2" and r["r2"] == r["auc"] for r in requested)

    # Every re-training follows a passed re-validation of the enriched plan.
    starts = [i for i, t in enumerate(types) if t == "executor.job_started"]
    assert len(starts) == 3
    for start in starts[1:]:
        assert types[start - 1] == "evaluator.validation_passed"

    # One hold-out, after the last CV evaluation, then the conclusion.
    assert types.count("evaluator.test_eval_done") == 1
    last_eval = max(i for i, t in enumerate(types) if t == "evaluator.eval_done")
    assert types.index("evaluator.test_eval_done") > last_eval
    assert types[-2:] == ["evaluator.test_eval_done", "pipeline.concluded"]

    card = _card(store)
    assert exited.value.code == 0 and card["verdict"] == "PASS"
    assert card["llm_calls"] == 2
    assert card["suggestions_appliquees"] == [
        "polynomial_features_degree_2", "target_encoding_high_cardinality",
    ]
    for prompt in factory.clients[0].prompts:
        assert "R² (coefficient of determination)" in prompt and "AUC" not in prompt
        assert "RAW_ROW_SECRET" not in prompt and "Zone" not in prompt and "x1" not in prompt
