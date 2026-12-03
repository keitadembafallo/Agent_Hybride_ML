"""Multi-class classification — end to end through the real CLI orchestrator.

Plan → validation → CV → single hold-out → verdict → export → predict.py, the
refusal cases (rare class, too many classes, wrong template, ambiguous
objective), the weak-class warning, the bounded LLM correction loop with a
simulated client (no real call), and the binary non-regression invariants.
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
OBJECTIVE = "classification multiclasse cible Categorie"
BINARY_OBJECTIVE = "pipeline churn CSV classification"
CLASSES = ["Basique", "Confort", "Premium"]

# Model-card keys of a binary run with export, in order (HEAD before multi-class).
BINARY_CARD_KEYS = [
    "pipeline_id", "verdict", "target", "target_classes", "reason",
    "recommendation", "auc_cv", "auc_test", "f1_test", "logloss_test",
    "train_size", "test_size", "holdout_skipped", "best_model", "llm_calls",
    "suggestions_appliquees", "drift_detected", "seuil", "random_state",
    "objective_resolution", "model_file", "model_sha256", "sklearn_version",
    "feature_columns", "positive_class",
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


_GEN = _load_script("multiclass_make_dataset", ROOT / "runs" / "multiclass" / "make_dataset.py")
_ACT1 = _load_script("act1_make_dataset", ROOT / "runs" / "act1" / "make_dataset.py")


def _events(store: Path) -> list[dict]:
    lines = (store / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _card(store: Path) -> dict:
    return json.loads((store / "model_card.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def multiclass_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("multiclass")
    data = _GEN.make_dataset(base / "data.csv")
    store = base / "run"
    code = run_pipeline(OBJECTIVE, data, store)
    return code, store, data


# ── End to end ────────────────────────────────────────────────────────────────

def test_multiclass_run_passes_with_ovr_macro_auc(multiclass_run):
    code, store, _ = multiclass_run
    card = _card(store)
    assert code == 0 and card["verdict"] == "PASS"
    assert card["reason"] == "auc_threshold_met" and card["recommendation"] == "utilisable"
    assert card["auc_cv"] >= 0.75 and card["auc_test"] >= 0.75
    assert card["holdout_skipped"] is False and card["test_size"] == 225


def test_multiclass_trace_has_same_shape_as_binary(multiclass_run):
    _, store, _ = multiclass_run
    types = [e["type"] for e in _events(store)]
    assert types == [
        "planner.plan_created", "evaluator.validation_passed",
        "executor.job_started", "executor.job_completed", "evaluator.eval_done",
        "executor.model_exported", "evaluator.test_eval_done", "pipeline.concluded",
    ]
    events = _events(store)
    assert events[0]["payload"]["template"] == "tabular_multiclass_v1"
    eval_done = events[4]["payload"]
    assert eval_done["task"] == "multiclass" and eval_done["auc_metric"] == "roc_auc_ovr_macro"
    assert set(eval_done["auc_per_class"]) == set(CLASSES)
    test_eval = events[6]["payload"]
    assert set(test_eval["auc_per_class_test"]) == set(CLASSES)
    concluded = events[7]["payload"]
    assert concluded["task"] == "multiclass" and concluded["weak_classes"] == []


def test_multiclass_card_fields(multiclass_run):
    _, store, _ = multiclass_run
    card = _card(store)
    assert "positive_class" not in card
    assert card["task"] == "multiclass_classification"
    assert card["classes"] == CLASSES
    assert card["target_classes"] == {"Basique": 0, "Confort": 1, "Premium": 2}
    assert card["auc_metric"] == "roc_auc_ovr_macro"
    assert set(card["auc_per_class_cv"]) == set(card["auc_per_class_test"]) == set(CLASSES)
    assert card["auc_cv"] == pytest.approx(np.mean(list(card["auc_per_class_cv"].values())))
    assert card["weak_classes"] == [] and card["weak_classes_floor"] == 0.6
    assert card["model_file"] == "model.joblib"


def test_predict_two_clients_gives_probability_per_class(multiclass_run, tmp_path, capsys):
    _, store, _ = multiclass_run
    clients = tmp_path / "clients.json"
    clients.write_text(json.dumps([
        {"Revenu": 1500, "Age": 25, "CommandesMois": 1, "Canal": "Web", "Region": "Nord"},
        {"Revenu": 7000, "Age": 65, "CommandesMois": 2, "Canal": "Agence", "Region": "Sud"},
    ]), encoding="utf-8")
    capsys.readouterr()
    assert predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(clients)]) == 0
    out = capsys.readouterr().out
    assert "AUC CV (OvR macro)" in out and "multi-classes (Basique, Confort, Premium)" in out
    lines = [l for l in out.splitlines() if l.startswith("ligne ")]
    assert len(lines) == 2
    for line in lines:
        probas = [float(p) for p in re.findall(r"P\(\w+\) = (\d\.\d\d)", line)]
        assert len(probas) == 3 and sum(probas) == pytest.approx(1.0, abs=0.02)
        predicted = line.rsplit("→ ", 1)[1]
        assert predicted == CLASSES[int(np.argmax(probas))]
    assert lines[0].endswith("→ Basique") and lines[1].endswith("→ Premium")


def test_predict_refuses_card_without_classes(multiclass_run, tmp_path, capsys):
    _, store, _ = multiclass_run
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "model.joblib").write_bytes((store / "model.joblib").read_bytes())
    card = _card(store)
    card["classes"] = []
    (copy / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    client = tmp_path / "c.json"
    client.write_text(json.dumps({"Revenu": 1, "Age": 2, "CommandesMois": 3,
                                  "Canal": "Web", "Region": "Nord"}), encoding="utf-8")
    assert predict_cli.main(["--model", str(copy / "model.joblib"), "--input", str(client)]) == 1
    assert "classes" in capsys.readouterr().err


# ── Refusals and edge cases ───────────────────────────────────────────────────

def _labels_frame(labels, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    codes = pd.factorize(labels, sort=True)[0]
    frame = pd.DataFrame({
        "a": rng.normal(size=len(labels)) + codes,
        "b": rng.normal(size=len(labels)) - codes,
        "seg": rng.choice(["x", "y"], len(labels)),
    })
    frame["Categorie"] = labels
    return frame


def _run_frame(tmp_path, frame, objective=OBJECTIVE, name="run"):
    data = tmp_path / f"{name}.csv"
    frame.to_csv(data, index=False)
    store = tmp_path / name
    return run_pipeline(objective, data, store), store


def test_rare_class_exit_1_with_counts(tmp_path, capsys):
    labels = np.concatenate([np.repeat(["A", "B"], 80), ["C"] * 6])
    code, store = _run_frame(tmp_path, _labels_frame(labels))
    err = capsys.readouterr().err
    assert code == 1 and "{'C': 6}" in err and "Group rare classes" in err
    failed = [e for e in _events(store) if e["type"] == "executor.job_failed"][-1]
    assert failed["payload"]["step"] == "clean"
    assert not (store / "model_card.json").exists()


def test_too_many_classes_exit_1(tmp_path, capsys):
    labels = np.repeat([f"K{i}" for i in range(11)], 20)
    code, _ = _run_frame(tmp_path, _labels_frame(labels))
    assert code == 1 and "11 classes; at most 10" in capsys.readouterr().err


def test_two_classes_with_multiclass_keyword_exit_1(tmp_path, capsys):
    code, _ = _run_frame(tmp_path, _labels_frame(np.repeat(["A", "B"], 80)))
    assert code == 1 and "remove the keyword 'multiclasse'" in capsys.readouterr().err


def test_three_classes_with_binary_template_suggests_keyword(tmp_path, capsys):
    frame = _labels_frame(np.repeat(["A", "B", "C"], 60))
    code, _ = _run_frame(tmp_path, frame, objective="classification cible Categorie")
    err = capsys.readouterr().err
    assert code == 1 and "found 3 classes" in err
    assert "Only binary classification is supported" in err and "'multiclasse'" in err


def test_ambiguous_objective_exit_1_and_nothing_runs(tmp_path, capsys):
    frame = _labels_frame(np.repeat(["A", "B", "C"], 60))
    code, store = _run_frame(
        tmp_path, frame, objective="classification multiclasse binaire cible Categorie"
    )
    assert code == 1 and "Ambiguous objective" in capsys.readouterr().err
    events = _events(store) if (store / "events.jsonl").exists() else []
    assert [e["type"] for e in events] == []


def test_small_class_holdout_skipped_verdict_on_cv(tmp_path, capsys):
    labels = np.concatenate([np.repeat(["A", "B"], 80), ["C"] * 24])
    code, store = _run_frame(tmp_path, _labels_frame(labels))
    card = _card(store)
    assert card["holdout_skipped"] is True and card["auc_test"] is None
    assert card["auc_per_class_test"] is None
    assert code == ignis_main.exit_code_for_verdict(card["verdict"])
    assert "hold-out ignoré" in capsys.readouterr().err


def test_weak_class_warning_console_card_and_predict(tmp_path, capsys):
    # A and B are separated by x; C is drawn independently of every feature.
    rng = np.random.default_rng(5)
    n = 900
    x = rng.normal(size=n)
    is_c = rng.uniform(size=n) < 1 / 3
    labels = np.where(is_c, "C", np.where(x > 0, "A", "B"))
    frame = pd.DataFrame({"x": x, "bruit": rng.normal(size=n), "Categorie": labels})
    code, store = _run_frame(tmp_path, frame)
    err = capsys.readouterr().err
    card = _card(store)
    weak = {w["classe"]: w["auc"] for w in card["weak_classes"]}
    assert set(weak) == {"C"} and weak["C"] < 0.6
    assert card["auc_per_class_test"]["C"] == weak["C"]
    # Verdict unchanged by the warning: it follows the macro AUC rule only.
    assert code == ignis_main.exit_code_for_verdict(card["verdict"])
    expected = (f"classe C peu discriminée (AUC {weak['C']:.2f} < 0.6) "
                f"malgré une AUC macro de {card['auc_test']:.2f}")
    assert expected in err

    client = tmp_path / "c.json"
    client.write_text(json.dumps({"x": 1.0, "bruit": 0.0}), encoding="utf-8")
    assert predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(client)]) == 0
    captured = capsys.readouterr()
    assert f"[AVERTISSEMENT] {expected}" in captured.err
    assert "→" in captured.out


# ── Binary non-regression ─────────────────────────────────────────────────────

def test_binary_run_is_unchanged(tmp_path):
    data = _ACT1.make_dataset(tmp_path / "churn.csv")
    store = tmp_path / "bin"
    assert run_pipeline(BINARY_OBJECTIVE, data, store) == 0
    card = _card(store)
    assert list(card) == BINARY_CARD_KEYS
    assert card["positive_class"] == "Yes" and card["verdict"] == "PASS"
    events = _events(store)
    assert events[0]["payload"]["template"] == "tabular_classification_v1"
    for event in events:
        assert "task" not in event["payload"]
        assert "auc_per_class" not in event["payload"]
    eval_done = next(e for e in events if e["type"] == "evaluator.eval_done")
    assert set(eval_done["payload"]) == {
        "pipeline_id", "target", "target_classes", "status", "auc", "f1",
        "log_loss", "threshold",
    }


# ── Bounded LLM correction loop, simulated client (no real call) ──────────────

_LR_ONLY_MULTICLASS = """\
name: tabular_multiclass_v1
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
    task: multiclass
  - id: train_baseline
    tool: sklearn
    action: train
    models: [LogisticRegression]
  - id: evaluate
    tool: sklearn
    action: cross_validate
    metric: roc_auc_ovr_macro
  - id: report
    tool: memory
    action: write_report
constraints:
  max_llm_calls: 2
  min_auc_threshold: 0.75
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
def lr_only_multiclass(tmp_path, monkeypatch):
    """Real CLI, but a linear-only multi-class baseline so non-linear data fails."""
    tdir = tmp_path / "templates"
    tdir.mkdir()
    (tdir / "tabular_multiclass_v1.yaml").write_text(_LR_ONLY_MULTICLASS, encoding="utf-8")
    original = ignis_main._build_components

    def build(data_path, store_dir, target="Churn"):
        bus, store, state, _planner, evaluator, executor = original(data_path, store_dir, target)
        return bus, store, state, Planner(bus=bus, templates_dir=tdir), evaluator, executor

    monkeypatch.setattr(ignis_main, "_build_components", build)


def _write_rings(path: Path) -> Path:
    """Three concentric rings (non-linear) + a 30-level categorical 'Zone'
    weakly tied to the ring; a linear model cannot separate the rings."""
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
        "RAW_ROW_SECRET": "RAW_ROW_SECRET_VALUE_42",
        "Categorie": np.array(["Interne", "Milieu", "Externe"])[ring],
    }).to_csv(path, index=False)
    return path


def test_llm_loop_multiclass_target_encoding_then_booster(tmp_path, lr_only_multiclass):
    data = _write_rings(tmp_path / "rings.csv")
    store = tmp_path / "loop"
    factory = _ScriptedFactory([
        json.dumps(["target_encoding_high_cardinality", "not_in_catalog"]),
        json.dumps(["xgboost_model"]),
    ])
    with pytest.raises(SystemExit) as exited:
        ignis_main.main([OBJECTIVE, "--data", str(data), "--store-dir", str(store),
                         "--llm", "openai"], llm_client=factory)

    events = _events(store)
    types = [e["type"] for e in events]
    evals = [e["payload"] for e in events if e["type"] == "evaluator.eval_done"]
    # The deterministic multi-class baseline fails first.
    assert evals[0]["status"] == "FAIL" and evals[0]["task"] == "multiclass"

    # Suggestions are filtered by the catalog: the unknown one is rejected.
    assert "llm.suggestions_rejected" in types
    validated = [e["payload"]["suggestions"] for e in events
                 if e["type"] == "planner.llm_suggestions_validated"]
    assert validated[0] == ["target_encoding_high_cardinality"]
    applied = [e["payload"] for e in events if e["type"] == "planner.suggestion_applied"]
    assert applied[0]["applied_now"] == ["target_encoding_high_cardinality"]

    # Every re-training is preceded by a passed re-validation of the enriched plan.
    starts = [i for i, t in enumerate(types) if t == "executor.job_started"]
    assert len(starts) == len(applied) + 1
    for start in starts[1:]:
        assert types[start - 1] == "evaluator.validation_passed"

    # Exactly one hold-out measurement, after the LAST CV evaluation.
    assert types.count("evaluator.test_eval_done") == 1
    last_eval = max(i for i, t in enumerate(types) if t == "evaluator.eval_done")
    assert types.index("evaluator.test_eval_done") > last_eval
    assert types[-1] == "pipeline.concluded"

    card = _card(store)
    assert card["llm_calls"] == len(factory.clients[0].prompts)
    # Real degradation case (OvR macro AUC 0.6466 -> 0.6406): the target
    # encoding is cancelled; xgboost, applied from the base configuration, is kept.
    assert card["suggestions_appliquees"] == ["xgboost_model"]
    assert card["suggestions_annulees"] == ["target_encoding_high_cardinality"]
    reverted = [e["payload"] for e in events if e["type"] == "planner.suggestions_reverted"]
    assert len(reverted) == 1
    assert reverted[0]["reverted"] == ["target_encoding_high_cardinality"]
    assert reverted[0]["score_after"] < reverted[0]["best_score"] == reverted[0]["score_before"]
    assert reverted[0]["applied_cumulative"] == []
    assert card["task"] == "multiclass_classification"
    assert exited.value.code == ignis_main.exit_code_for_verdict(card["verdict"])

    prompt = factory.clients[0].prompts[0]
    assert "one-vs-rest macro" in prompt
    assert "RAW_ROW_SECRET" not in prompt and "Zone" not in prompt


def test_llm_loop_multiclass_booster_recovers_rings(tmp_path, lr_only_multiclass):
    data = _write_rings(tmp_path / "rings.csv")
    store = tmp_path / "boost"
    factory = _ScriptedFactory([json.dumps(["xgboost_model"])])
    with pytest.raises(SystemExit) as exited:
        ignis_main.main([OBJECTIVE, "--data", str(data), "--store-dir", str(store),
                         "--llm", "openai"], llm_client=factory)
    card = _card(store)
    assert exited.value.code == 0 and card["verdict"] == "PASS"
    assert card["llm_calls"] == 1 and card["suggestions_appliquees"] == ["xgboost_model"]
    events = _events(store)
    applied = next(e["payload"] for e in events if e["type"] == "planner.suggestion_applied")
    assert applied["auc_before"] < 0.75 <= applied["auc_after"]
