"""Model export contract: model.joblib, model_card fields, model_exported event."""
from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from bus.event_bus import EventBus
from evaluator.evaluator import EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from main import _conclude_with_holdout, run_correction_loop, run_pipeline
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Plan, Planner
from planner.template_loader import PipelineConstraints, PipelineStep

OBJECTIVE = "pipeline churn CSV classification"


@pytest.fixture
def bus() -> EventBus:
    """Required by the integration suite's shared persistence fixture."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _steps() -> list[PipelineStep]:
    return [
        PipelineStep("load", "pandas", "read_csv"),
        PipelineStep("profile", "pandas_profiling", "profile"),
        PipelineStep("clean", "sklearn", "impute_and_encode"),
        PipelineStep("train", "sklearn", "train", {"models": ["LogisticRegression"]}),
        PipelineStep("evaluate", "sklearn", "cross_validate"),
        PipelineStep("report", "memory", "write_report"),
    ]


def _write_dataset(path, *, n=200, labels=("No", "Yes")):
    """Separable binary dataset with numeric and categorical features."""
    rng = np.random.default_rng(11)
    encoded = np.tile([0, 1], n // 2)
    rng.shuffle(encoded)
    pd.DataFrame({
        "tenure": encoded * 10.0 + rng.normal(0, 0.2, n),
        "MonthlyCharges": rng.normal(70, 10, n),
        "SupportTickets": rng.integers(0, 6, n),
        "Contract": np.where(encoded == 1, "Month-to-month", "Two year"),
        "InternetService": np.where(encoded == 1, "Fiber optic", "DSL"),
        "Churn": np.where(encoded == 1, labels[1], labels[0]),
    }).to_csv(path, index=False)
    return path


def _write_noise(path, n=320):
    """Independent target: no learnable signal (expected FAIL)."""
    rng = np.random.default_rng(31)
    frame = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"x{i}" for i in range(6)])
    frame["Churn"] = rng.integers(0, 2, size=n)
    frame.to_csv(path, index=False)
    return path


def _write_skewed(path, n=320):
    """Log-normal features, target driven by their logarithm: the log transform
    improves the CV AUC deterministically (0.8198 -> 0.8494, measured)."""
    rng = np.random.default_rng(31)
    z = rng.normal(size=(n, 3))
    frame = pd.DataFrame(np.exp(2 * z).round(6), columns=[f"x{i}" for i in range(3)])
    frame["Churn"] = (z[:, 0] + z[:, 1] + rng.normal(0, 1.0, n) > 0).astype(int)
    frame.to_csv(path, index=False)
    return path


def _events(store_dir) -> list[dict]:
    return [
        json.loads(line)
        for line in (store_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def _card(store_dir) -> dict:
    return json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))


# ── 1. Deterministic run: reloadable model, same probabilities ────────────────

def test_deterministic_run_exports_reloadable_model(tmp_path, bus, store_dir):
    data = _write_dataset(tmp_path / "data.csv")
    assert run_pipeline(OBJECTIVE, data, store_dir) == 0

    model_path = store_dir / "model.joblib"
    assert model_path.exists()
    model = joblib.load(model_path)

    frame = pd.read_csv(data)
    X = frame.drop(columns=["Churn"]).iloc[:20]
    exported = model.predict_proba(X)[:, 1]

    # Same deterministic pipeline rebuilt in memory (same seed, same split).
    adapter = SklearnAdapter(target_col="Churn")
    adapter.run_pipeline(_steps(), data)
    adapter.evaluate_holdout()
    in_memory = adapter.final_estimator().predict_proba(X)[:, 1]
    assert np.allclose(exported, in_memory)


# ── 2. Raw client: unknown categories and missing values ──────────────────────

def test_exported_model_accepts_raw_client_with_unknown_and_missing(tmp_path, bus, store_dir):
    data = _write_dataset(tmp_path / "data.csv")
    assert run_pipeline(OBJECTIVE, data, store_dir) == 0
    model = joblib.load(store_dir / "model.joblib")

    raw = pd.DataFrame([{
        "tenure": np.nan,
        "MonthlyCharges": 80.0,
        "SupportTickets": 3,
        "Contract": "categorie_jamais_vue",
        "InternetService": np.nan,
    }])
    probability = model.predict_proba(raw)[:, 1]
    assert probability.shape == (1,)
    assert 0.0 <= float(probability[0]) <= 1.0


# ── 3. Card fields coherent with the file ─────────────────────────────────────

def test_model_card_fields_match_the_exported_file(tmp_path, bus, store_dir):
    data = _write_dataset(tmp_path / "data.csv")
    assert run_pipeline(OBJECTIVE, data, store_dir) == 0
    card = _card(store_dir)
    model_path = store_dir / "model.joblib"

    assert card["model_file"] == "model.joblib"
    assert card["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert card["sklearn_version"] == sklearn.__version__
    assert {c["name"] for c in card["feature_columns"]} == {
        "tenure", "MonthlyCharges", "SupportTickets", "Contract", "InternetService",
    }
    kinds = {c["name"]: c["kind"] for c in card["feature_columns"]}
    assert kinds["tenure"] == "numeric"
    assert kinds["Contract"] == "categorical"
    assert card["positive_class"] == "Yes"


# ── 4. Event persisted before pipeline.concluded ──────────────────────────────

def test_model_exported_event_is_persisted_before_conclusion(tmp_path, bus, store_dir):
    data = _write_dataset(tmp_path / "data.csv")
    assert run_pipeline(OBJECTIVE, data, store_dir) == 0
    card = _card(store_dir)
    events = _events(store_dir)
    types = [event["type"] for event in events]

    assert "executor.model_exported" in types
    assert types.index("executor.model_exported") < types.index("pipeline.concluded")
    payload = events[types.index("executor.model_exported")]["payload"]
    assert payload["sha256"] == card["model_sha256"]
    assert payload["size_bytes"] == (store_dir / "model.joblib").stat().st_size
    assert payload["model_file"].endswith("model.joblib")


# ── 5. Hybrid loop: the exported model carries the applied enrichment ─────────

class _ScriptedLLM(LLMClient):
    def __init__(self, *args, response: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._response = response

    def _call_openai(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        return self._response, 10, 3


def test_hybrid_run_exports_enriched_model(tmp_path, bus, store_dir):
    # The log transform improves the CV here, so it is kept (degradation rule);
    # the forced 0.999 threshold still keeps the AUC below the threshold.
    data = _write_skewed(tmp_path / "skewed.csv")
    store = EventStore(path=store_dir / "events.jsonl")
    state = StateManager(path=store_dir / "state.json")
    planner = Planner(bus=bus)
    evaluator = Evaluator(bus=bus)
    executor = Executor(
        bus=bus, data_path=data, adapter=SklearnAdapter(target_col="Churn")
    )

    base = planner.plan(OBJECTIVE)
    plan = Plan(
        base.pipeline_id, base.steps,
        PipelineConstraints(max_llm_calls=1, min_auc_threshold=0.999),
        base.metadata,
    )
    assert evaluator.validate_plan(plan).passed
    result = executor.run(plan)
    report = evaluator.evaluate_result(result.data, plan)
    assert report.status == EvalStatus.FAIL  # threshold forces the hybrid path

    llm = _ScriptedLLM(
        state=state, store=store, pipeline_id=plan.pipeline_id,
        max_llm_calls=1, response='["log_transform_skewed_features"]',
    )
    outcome = run_correction_loop(
        bus=bus, planner=planner, evaluator=evaluator, executor=executor,
        llm_client=llm,
        validator=ResponseValidator(store=store, pipeline_id=plan.pipeline_id),
        plan=plan, report=report, result_data=result.data,
        catalog=["log_transform_skewed_features"], state=state, store_dir=store_dir,
    )

    assert outcome.applied == ["log_transform_skewed_features"]
    card = _card(store_dir)
    assert card["suggestions_appliquees"] == ["log_transform_skewed_features"]
    model = joblib.load(store_dir / "model.joblib")
    num_pipeline = model.named_steps["preprocessor"].named_transformers_["num"]
    assert "log_transform_skewed_features" in num_pipeline.named_steps


# ── 6. FAIL and PASS_WITH_RESERVE still export ────────────────────────────────

def test_failed_run_still_exports_model(tmp_path, bus, store_dir):
    data = _write_noise(tmp_path / "noise.csv")
    assert run_pipeline(OBJECTIVE, data, store_dir) == 1

    card = _card(store_dir)
    assert card["verdict"] == "FAIL"
    assert card["recommendation"] in {"non_exploitable", "prudence"}
    assert (store_dir / "model.joblib").exists()


def test_pass_with_reserve_still_exports_model(tmp_path, bus, store_dir):
    data = _write_dataset(tmp_path / "data.csv")
    evaluator = Evaluator(bus=bus)
    adapter = SklearnAdapter(target_col="Churn")
    executor = Executor(bus=bus, data_path=data, adapter=adapter)
    plan = Planner(bus=bus).plan(OBJECTIVE)
    assert evaluator.validate_plan(plan).passed
    result = executor.run(plan)
    report = evaluator.evaluate_result(result.data, plan)
    assert report.status == EvalStatus.PASS

    # Force a below-threshold hold-out to obtain PASS_WITH_RESERVE.
    adapter.evaluate_holdout = lambda: {
        "holdout_skipped": False, "holdout_reason": "", "auc_test": 0.40,
        "f1_test": 0.20, "logloss_test": 0.90, "train_size": 150, "test_size": 50,
    }
    final = _conclude_with_holdout(
        bus=bus, evaluator=evaluator, executor=executor,
        state=StateManager(path=store_dir / "state.json"), plan=plan,
        report=report, result_data=result.data, llm_calls=0, applied=[],
        store_dir=store_dir,
    )
    assert final.verdict == "PASS_WITH_RESERVE"
    card = _card(store_dir)
    assert card["recommendation"] == "non_exploitable"
    assert (store_dir / "model.joblib").exists()


# ── 7. job_failed: no model, no card ──────────────────────────────────────────

def test_job_failed_exports_nothing(tmp_path, bus, store_dir):
    data = _write_dataset(tmp_path / "data.csv")
    assert run_pipeline(OBJECTIVE, data, store_dir, target="Absent") == 1
    assert not (store_dir / "model.joblib").exists()
    assert not (store_dir / "model_card.json").exists()
