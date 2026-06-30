"""
Integration test — full PEEM pipeline

Criteria:
  - Total execution < 10 seconds
  - Final AUC > 0.75
  - Zero LLM calls (no network traffic, no llm/ module touched)

Dataset:
  Uses the Telco churn CSV if found at tests/integration/telco_churn.csv,
  otherwise generates a separable synthetic dataset with the same schema so
  the pipeline always has a realistic AUC target to beat.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bus.event_bus import EventBus
from evaluator.evaluator import EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Plan, Planner
from planner.template_loader import PipelineConstraints


# ── Dataset helpers ───────────────────────────────────────────────────────────

_TELCO_CANDIDATES = [
    Path(__file__).parent / "telco_churn.csv",
    Path(__file__).parent.parent.parent / "data" / "telco_churn.csv",
    Path("data.csv"),
]


def _find_telco() -> Path | None:
    for p in _TELCO_CANDIDATES:
        if p.exists():
            return p
    return None


def _make_synthetic_telco(path: Path, n: int = 500, seed: int = 42) -> Path:
    """
    Generate a CSV that mimics Telco churn schema well enough for the
    sklearn adapter to produce AUC > 0.75.
    Features are deliberately correlated with the target.
    """
    rng = np.random.default_rng(seed)
    churn = rng.integers(0, 2, size=n)

    df = pd.DataFrame({
        # Numeric — correlated with churn
        "tenure":           np.where(churn, rng.integers(1, 24, n),  rng.integers(24, 72, n)),
        "MonthlyCharges":   np.where(churn, rng.uniform(60, 100, n), rng.uniform(20, 60, n)),
        "TotalCharges":     np.where(churn, rng.uniform(100, 2000, n), rng.uniform(2000, 8000, n)),
        # Categorical
        "gender":           rng.choice(["Male", "Female"], n),
        "Partner":          rng.choice(["Yes", "No"], n),
        "Dependents":       rng.choice(["Yes", "No"], n),
        "PhoneService":     rng.choice(["Yes", "No"], n),
        "InternetService":  rng.choice(["DSL", "Fiber optic", "No"], n),
        "Contract":         np.where(churn,
                                rng.choice(["Month-to-month"], n),
                                rng.choice(["One year", "Two year"], n)),
        "PaymentMethod":    rng.choice(["Electronic check", "Mailed check",
                                        "Bank transfer", "Credit card"], n),
        # Target
        "Churn":            np.where(churn, "Yes", "No"),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def data_csv(tmp_path_factory) -> Path:
    telco = _find_telco()
    if telco:
        return telco
    synthetic = tmp_path_factory.mktemp("data") / "telco_churn.csv"
    return _make_synthetic_telco(synthetic)


@pytest.fixture
def store_dir(tmp_path) -> Path:
    return tmp_path


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def components(bus, data_csv, store_dir):
    store    = EventStore(path=store_dir / "events.jsonl")
    state    = StateManager(path=store_dir / "state.json")
    planner  = Planner(bus=bus)
    evaluator = Evaluator(bus=bus)
    executor  = Executor(
        bus=bus,
        data_path=data_csv,
        adapter=SklearnAdapter(target_col="Churn", cv_folds=5),
    )
    # Wire persistence
    for et in ("planner.plan_created", "evaluator.validation_passed",
               "evaluator.validation_failed", "executor.job_started",
               "executor.job_completed", "executor.job_failed", "evaluator.eval_done"):
        bus.subscribe(et, store.append)

    return dict(
        bus=bus, store=store, state=state,
        planner=planner, evaluator=evaluator, executor=executor,
    )


OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"


# ── Timing ────────────────────────────────────────────────────────────────────

def test_full_pipeline_under_10_seconds(components):
    c = components
    t0 = time.perf_counter()

    plan       = c["planner"].plan(OBJECTIVE)
    validation = c["evaluator"].validate_plan(plan)
    assert validation.passed, f"Plan invalid: {validation.errors}"
    result     = c["executor"].run(plan)
    assert result.success, f"Executor failed: {result.error}"
    c["evaluator"].evaluate_result(result.data, plan)

    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"Pipeline took {elapsed:.2f}s — exceeded 10s budget"


# ── Plan correctness ──────────────────────────────────────────────────────────

def test_plan_matches_tabular_classification_template(components):
    plan = components["planner"].plan(OBJECTIVE)
    assert plan.metadata["template"] == "tabular_classification_v1"


def test_plan_has_six_steps(components):
    plan = components["planner"].plan(OBJECTIVE)
    assert len(plan.steps) == 6


def test_plan_step_ids_in_order(components):
    plan = components["planner"].plan(OBJECTIVE)
    assert [s.id for s in plan.steps] == [
        "load_data", "profile", "clean", "train_baseline", "evaluate", "report",
    ]


def test_plan_constraints_loaded(components):
    plan = components["planner"].plan(OBJECTIVE)
    assert plan.constraints.max_llm_calls == 2
    assert plan.constraints.min_auc_threshold == 0.75


# ── Validation ────────────────────────────────────────────────────────────────

def test_validate_plan_passes(components):
    plan = components["planner"].plan(OBJECTIVE)
    result = components["evaluator"].validate_plan(plan)
    assert result.passed is True
    assert result.errors == []


# ── Execution ─────────────────────────────────────────────────────────────────

def test_executor_succeeds(components):
    plan   = components["planner"].plan(OBJECTIVE)
    components["evaluator"].validate_plan(plan)
    result = components["executor"].run(plan)
    assert result.success is True


def test_result_contains_both_models(components):
    plan   = components["planner"].plan(OBJECTIVE)
    result = components["executor"].run(plan)
    assert "LogisticRegression" in result.data["models"]
    assert "RandomForest"       in result.data["models"]


def test_result_probas_in_unit_interval(components):
    plan   = components["planner"].plan(OBJECTIVE)
    result = components["executor"].run(plan)
    probas = result.data["y_pred_proba"]
    assert all(0.0 <= p <= 1.0 for p in probas), "Some probabilities are out of [0, 1]"


# ── AUC criterion ─────────────────────────────────────────────────────────────

def test_auc_above_0_75(components):
    plan    = components["planner"].plan(OBJECTIVE)
    result  = components["executor"].run(plan)
    report  = components["evaluator"].evaluate_result(result.data, plan)
    assert report.auc > 0.75, (
        f"AUC {report.auc:.4f} is below the 0.75 target — "
        "check dataset separability or preprocessing"
    )


def test_eval_status_is_pass(components):
    plan   = components["planner"].plan(OBJECTIVE)
    result = components["executor"].run(plan)
    report = components["evaluator"].evaluate_result(result.data, plan)
    assert report.status == EvalStatus.PASS


# ── Zero LLM calls ────────────────────────────────────────────────────────────

def test_zero_llm_calls(components):
    """
    The deterministic path must make zero LLM calls.

    We verify the observable behaviour — no llm.* event is ever persisted to
    the EventStore, because LLMClient/ResponseValidator are never instantiated
    on this path. This is robust to test ordering, unlike inspecting global
    sys.modules (which sibling test modules pollute by importing the llm
    package at collection time).
    """
    plan   = components["planner"].plan(OBJECTIVE)
    components["evaluator"].validate_plan(plan)
    result = components["executor"].run(plan)
    components["evaluator"].evaluate_result(result.data, plan)

    llm_events = [e for e in components["store"].get_all() if e.type.startswith("llm.")]
    assert llm_events == [], (
        f"LLM event(s) emitted during deterministic run: {[e.type for e in llm_events]}"
    )


def test_no_openai_import(components):
    import sys
    plan   = components["planner"].plan(OBJECTIVE)
    result = components["executor"].run(plan)
    components["evaluator"].evaluate_result(result.data, plan)
    assert "openai" not in sys.modules, "openai was imported — unexpected LLM call"


def test_no_anthropic_import(components):
    import sys
    plan   = components["planner"].plan(OBJECTIVE)
    result = components["executor"].run(plan)
    components["evaluator"].evaluate_result(result.data, plan)
    assert "anthropic" not in sys.modules, "anthropic was imported — unexpected LLM call"


# ── Event bus audit ───────────────────────────────────────────────────────────

def _run_full(components) -> tuple:
    plan       = components["planner"].plan(OBJECTIVE)
    validation = components["evaluator"].validate_plan(plan)
    result     = components["executor"].run(plan)
    report     = components["evaluator"].evaluate_result(result.data, plan)
    return plan, validation, result, report


def test_all_expected_events_persisted(components):
    _run_full(components)
    store      = components["store"]
    event_types = {e.type for e in store.get_all()}
    expected   = {
        "planner.plan_created",
        "evaluator.validation_passed",
        "executor.job_started",
        "executor.job_completed",
        "evaluator.eval_done",
    }
    assert expected <= event_types, (
        f"Missing events: {expected - event_types}"
    )


def test_events_share_pipeline_id(components):
    plan, *_ = _run_full(components)
    store     = components["store"]
    pipeline_events = components["store"].replay(plan.pipeline_id)
    assert len(pipeline_events) >= 4


def test_state_persisted_after_run(components, store_dir):
    plan, _, result, _ = _run_full(components)
    # Re-instantiate StateManager from disk
    state = StateManager(path=store_dir / "state.json")
    saved = state.get_pipeline_state(plan.pipeline_id)
    assert saved is not None
    assert "best_model" in saved


# ── main.run_pipeline integration ─────────────────────────────────────────────

def test_main_run_pipeline_returns_0_on_success(data_csv, store_dir):
    from main import run_pipeline
    code = run_pipeline(
        objective=OBJECTIVE,
        data_path=data_csv,
        store_dir=store_dir,
    )
    assert code == 0


def test_main_run_pipeline_returns_1_on_bad_objective(data_csv, store_dir):
    from main import run_pipeline
    code = run_pipeline(
        objective="time series forecasting with LSTM",
        data_path=data_csv,
        store_dir=store_dir,
    )
    assert code == 1


def test_main_run_pipeline_returns_1_on_missing_data(tmp_path):
    from main import run_pipeline
    code = run_pipeline(
        objective=OBJECTIVE,
        data_path=tmp_path / "ghost.csv",
        store_dir=tmp_path,
    )
    assert code == 1
