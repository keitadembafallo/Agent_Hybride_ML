"""Degradation rule of the correction loop (simulated LLM client, no network).

After each re-training, if the CV decision score (AUC, OvR macro AUC or R²) is
strictly below the best score reached so far, the suggestions of that turn are
cancelled: planner.suggestions_reverted is traced, the card lists only the kept
suggestions (+ ``suggestions_annulees``), and the exported model and the single
hold-out are those of the best configuration. A tie is not a degradation.

Scenarios measured with the default templates (threshold forced by the
objective so the loop runs), all deterministic (random_state=42):
  binary     base 0.8279 · log 0.8291 · log+binning 0.8248 · binning 0.8248 · TE 0.8279 (tie)
  multiclass base 0.8945 · poly 0.8969 · poly+binning 0.8933 · binning 0.8907 · TE 0.8945 (tie)
  regression base 0.6220 · poly 0.7995 · poly+binning 0.4558 · binning 0.2195 · TE tie
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

import main as ignis_main
from bus.event_bus import EventBus
from llm.llm_client import LLMClient

REVERTED = "planner.suggestions_reverted"
BINNING = "binning_continuous_features"
TE = "target_encoding_high_cardinality"


@pytest.fixture
def bus() -> EventBus:
    """Required by the integration suite's shared persistence fixture."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return tmp_path / "autostore"


class _ScriptedLLM(LLMClient):
    def __init__(self, *args, responses: list[str], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._responses = iter(responses)
        self.prompts: list[str] = []

    def _call_openai(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        self.prompts.append(prompt)
        return next(self._responses), 12, 4


class _ScriptedFactory:
    def __init__(self, *responses: list[str]) -> None:
        self._responses = [json.dumps(r) for r in responses]
        self.clients: list[_ScriptedLLM] = []

    def __call__(self, **kwargs) -> _ScriptedLLM:
        client = _ScriptedLLM(**kwargs, responses=self._responses)
        self.clients.append(client)
        return client


# ── Synthetic data (one generator per task) ───────────────────────────────────

def _binary(path: Path) -> None:
    x, y = make_classification(
        n_samples=300, n_features=8, n_informative=4, n_redundant=1,
        class_sep=0.6, flip_y=0.10, random_state=7,
    )
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(8)])
    frame["Churn"] = y
    frame.to_csv(path, index=False)


def _multiclass(path: Path) -> None:
    x, y = make_classification(
        n_samples=600, n_features=8, n_informative=4, n_classes=3,
        n_clusters_per_class=1, class_sep=0.7, flip_y=0.1, random_state=13,
    )
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(8)])
    frame["Categorie"] = np.array(["A", "B", "C"])[y]
    frame.to_csv(path, index=False)


def _regression(path: Path) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 4))
    frame = pd.DataFrame(x.round(4), columns=[f"x{i}" for i in range(4)])
    frame["Montant"] = (x[:, 0] ** 2 + x[:, 1] ** 2 + rng.normal(0, 1.0, 400)).round(4)
    frame.to_csv(path, index=False)


# task → (generator, objective, improving suggestion, CV key, hold-out key)
TASKS = {
    "binary": (_binary, "pipeline churn CSV classification AUC minimum 0,99",
               "log_transform_skewed_features", "auc_cv", "auc_test"),
    "multiclass": (_multiclass, "classification multiclasse cible Categorie AUC minimum 0,99",
                   "polynomial_features_degree_2", "auc_cv", "auc_test"),
    "regression": (_regression, "régression cible Montant R2 minimum 0,99",
                   "polynomial_features_degree_2", "r2_cv", "r2_test"),
}


def _run(tmp_path: Path, task: str, name: str, factory=None) -> dict:
    gen, objective, *_ = TASKS[task]
    data = tmp_path / f"{task}.csv"
    if not data.exists():
        gen(data)
    store = tmp_path / name
    argv = [objective, "--data", str(data), "--store-dir", str(store)]
    if factory is not None:
        argv += ["--llm", "openai"]
    with pytest.raises(SystemExit) as exited:
        ignis_main.main(argv, llm_client=factory)
    events = [json.loads(line) for line in
              (store / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    return {"code": exited.value.code, "events": events, "card": card,
            "types": [e["type"] for e in events]}


def _scores(run: dict) -> list[float]:
    return [e["payload"]["auc"] for e in run["events"] if e["type"] == "evaluator.eval_done"]


def _assert_best_config_validated_before_each_training(run: dict) -> None:
    types = run["types"]
    starts = [i for i, t in enumerate(types) if t == "executor.job_started"]
    for start in starts[1:]:
        assert types[start - 1] == "evaluator.validation_passed"
    # Single hold-out, after the last CV evaluation (that of the best config).
    assert types.count("evaluator.test_eval_done") == 1
    last_eval = max(i for i, t in enumerate(types) if t == "evaluator.eval_done")
    assert types.index("evaluator.test_eval_done") > last_eval
    assert types[-1] == "pipeline.concluded"


# ── 1. Improvement then degradation → the 2nd suggestion is cancelled ─────────

@pytest.mark.parametrize("task", list(TASKS))
def test_improve_then_degrade_reverts_second(tmp_path, task, capsys):
    _, _, good, cv_key, test_key = TASKS[task]
    run = _run(tmp_path, task, "degrade", _ScriptedFactory([good], [BINNING]))
    console = capsys.readouterr().out
    control = _run(tmp_path, task, "control", _ScriptedFactory([good], []))

    card = run["card"]
    assert card["llm_calls"] == 2
    assert card["suggestions_appliquees"] == [good]
    assert card["suggestions_annulees"] == [BINNING]
    # Final model, CV score and hold-out are those of the first suggestion.
    for key in (cv_key, test_key, "model_sha256", "verdict", "best_model"):
        assert card[key] == control["card"][key], key
    assert run["code"] == control["code"]

    reverted = [e["payload"] for e in run["events"] if e["type"] == REVERTED]
    assert len(reverted) == 1
    payload = reverted[0]
    base, best, degraded = _scores(run)[:3]
    assert payload["reverted"] == [BINNING]
    assert payload["applied_cumulative"] == [good]
    assert payload["score_before"] == payload["best_score"] == best > base
    assert payload["score_after"] == degraded < best
    # The best configuration was re-executed (after validation) before the hold-out.
    assert _scores(run)[-1] == best
    assert run["types"].count("executor.job_started") == 4
    _assert_best_config_validated_before_each_training(run)
    if task == "regression":
        assert payload["metric"] == "r2"
    assert "suggestions annulées" in console


# ── 2. Degradation at the first turn → back to the base configuration ────────

@pytest.mark.parametrize("task", list(TASKS))
def test_degrade_first_turn_restores_base(tmp_path, task):
    _, _, _, cv_key, test_key = TASKS[task]
    factory = _ScriptedFactory([BINNING], [BINNING])
    run = _run(tmp_path, task, "degrade_first", factory)
    base = _run(tmp_path, task, "no_llm")

    card = run["card"]
    assert card["suggestions_appliquees"] == []
    assert card["suggestions_annulees"] == [BINNING]
    for key in (cv_key, test_key, "model_sha256", "best_model"):
        assert card[key] == base["card"][key], key

    # The cancelled suggestion is not proposed to the LLM again.
    prompts = factory.clients[0].prompts
    assert len(prompts) == 2 and card["llm_calls"] == 2
    assert BINNING in prompts[0] and BINNING not in prompts[1]

    reverted = [e["payload"] for e in run["events"] if e["type"] == REVERTED]
    assert [p["reverted"] for p in reverted] == [[BINNING]]
    assert reverted[0]["applied_cumulative"] == []
    assert _scores(run)[-1] == _scores(base)[0]
    _assert_best_config_validated_before_each_training(run)


# ── 3. Equal score → the suggestion is kept ───────────────────────────────────

@pytest.mark.parametrize("task", list(TASKS))
def test_tie_keeps_suggestion(tmp_path, task):
    run = _run(tmp_path, task, "tie", _ScriptedFactory([TE], []))
    scores = _scores(run)
    assert scores[1] == scores[0]  # exact tie (no categorical column)
    assert run["card"]["suggestions_appliquees"] == [TE]
    assert "suggestions_annulees" not in run["card"]
    assert REVERTED not in run["types"]
    assert run["types"].count("executor.job_started") == 2


# ── 4. No degradation → card and trace as before the rule ────────────────────

# Frozen from HEAD before the rule (binary, improving suggestion then nothing new).
_HEAD_TYPES_NO_DEGRADATION = [
    "planner.plan_created", "evaluator.validation_passed", "executor.job_started",
    "executor.job_completed", "evaluator.eval_done", "planner.llm_call_requested",
    "llm.call_attempted", "llm.call_logged", "planner.llm_suggestions_validated",
    "evaluator.validation_passed", "executor.job_started", "executor.job_completed",
    "evaluator.eval_done", "planner.suggestion_applied", "planner.llm_call_requested",
    "llm.call_attempted", "llm.call_logged", "planner.llm_suggestions_validated",
    "executor.model_exported", "evaluator.test_eval_done", "pipeline.concluded",
]
_HEAD_CARD_KEYS = [
    "pipeline_id", "verdict", "target", "target_classes", "reason", "recommendation",
    "auc_cv", "auc_test", "f1_test", "logloss_test", "train_size", "test_size",
    "holdout_skipped", "best_model", "llm_calls", "suggestions_appliquees",
    "drift_detected", "seuil", "random_state", "objective_resolution", "model_file",
    "model_sha256", "sklearn_version", "feature_columns", "positive_class",
]


def test_no_degradation_trace_and_card_unchanged(tmp_path):
    run = _run(tmp_path, "binary", "no_degradation",
               _ScriptedFactory(["log_transform_skewed_features"], []))
    assert run["types"] == _HEAD_TYPES_NO_DEGRADATION
    assert list(run["card"]) == _HEAD_CARD_KEYS
    assert run["card"]["suggestions_appliquees"] == ["log_transform_skewed_features"]
