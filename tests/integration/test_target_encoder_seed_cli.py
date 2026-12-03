"""Two identical CLI runs applying ``target_encoding_high_cardinality`` (simulated
LLM client, no real call) give the same AUC and the same ``model_sha256``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_circles

import main as ignis_main
from bus.event_bus import EventBus
from executor.adapters.sklearn_adapter import supported_suggestions
from llm.llm_client import LLMClient
from planner.planner import Planner

OBJECTIVE = "tabular classification pipeline on a CSV dataset"
SUGGESTION = "target_encoding_high_cardinality"
_ACT2_TEMPLATES = Path(__file__).resolve().parents[2] / "runs" / "act2" / "templates"

pytestmark = pytest.mark.skipif(
    SUGGESTION not in supported_suggestions(),
    reason="TargetEncoder with a seeded cv splitter requires scikit-learn >= 1.9",
)


@pytest.fixture
def bus() -> EventBus:
    """Required by the integration suite's shared persistence fixture."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return tmp_path


class _ScriptedLLM(LLMClient):
    def __init__(self, *args, responses: list[object], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._responses = iter(responses)

    def _call_openai(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        return str(next(self._responses)), 12, 4


def _factory(**kwargs) -> _ScriptedLLM:
    return _ScriptedLLM(**kwargs, responses=[
        json.dumps([SUGGESTION]), json.dumps(["xgboost_model"]),
    ])


@pytest.fixture
def act2_components(monkeypatch):
    """Real CLI with the Acte 2 LR-only template, so circles fail first."""
    original = ignis_main._build_components

    def build(data_path: Path, store_dir: Path, target: str = "Churn"):
        bus, store, state, _planner, evaluator, executor = original(data_path, store_dir, target)
        return bus, store, state, Planner(bus=bus, templates_dir=_ACT2_TEMPLATES), evaluator, executor

    monkeypatch.setattr(ignis_main, "_build_components", build)


def _write_circles_with_category(path: Path) -> Path:
    x, y = make_circles(n_samples=320, factor=0.35, noise=0.08, random_state=11)
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(x, columns=["x1", "x2"])
    frame["Segment"] = [f"s{(int(t) * 7 + int(rng.integers(0, 40))) % 60:02d}" for t in y]
    frame["Churn"] = y
    frame.to_csv(path, index=False)
    return path


def _run(data: Path, store: Path) -> tuple[dict, list[float]]:
    with pytest.raises(SystemExit):
        ignis_main.main([OBJECTIVE, "--data", str(data), "--store-dir", str(store),
                         "--llm", "openai"], llm_client=_factory)
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in
              (store / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    aucs = [e["payload"]["auc"] for e in events if e["type"] == "evaluator.eval_done"]
    return card, aucs


def test_two_identical_cli_runs_with_target_encoding_are_identical(tmp_path, act2_components):
    data = _write_circles_with_category(tmp_path / "data.csv")
    card_1, aucs_1 = _run(data, tmp_path / "run_1")
    card_2, aucs_2 = _run(data, tmp_path / "run_2")

    assert SUGGESTION in card_1["suggestions_appliquees"]
    assert aucs_1 == aucs_2
    for field in ("verdict", "best_model", "auc_cv", "auc_test", "f1_test",
                  "logloss_test", "suggestions_appliquees", "model_sha256"):
        assert card_1[field] == card_2[field], field
