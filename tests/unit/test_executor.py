"""
Tests for Executor and SklearnAdapter.

All tests use a synthetic binary classification CSV written to tmp_path,
so no external dataset is required.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from bus.event_bus import Event, EventBus
from executor.adapters.sklearn_adapter import SklearnAdapter, SklearnAdapterError
from executor.executor import Executor, ExecutorError, Result
from planner.planner import Plan
from planner.template_loader import PipelineConstraints, PipelineStep


# ── Fixtures & helpers ────────────────────────────────────────────────────────

def make_step(step_id: str, tool: str, action: str, **extra) -> PipelineStep:
    return PipelineStep(id=step_id, tool=tool, action=action, extra=extra)


def make_constraints(max_llm_calls: int = 2, min_auc: float = 0.75) -> PipelineConstraints:
    return PipelineConstraints(max_llm_calls=max_llm_calls, min_auc_threshold=min_auc)


def full_plan(pipeline_id: str = "pipe-1") -> Plan:
    """Plan that mirrors tabular_classification_v1 steps."""
    return Plan(
        pipeline_id=pipeline_id,
        steps=[
            make_step("load_data",      "pandas",          "read_csv"),
            make_step("profile",        "pandas_profiling","profile"),
            make_step("clean",          "sklearn",         "impute_and_encode"),
            make_step("train_baseline", "sklearn",         "train",
                      models=["LogisticRegression", "RandomForest"]),
            make_step("evaluate",       "sklearn",         "cross_validate", metric="roc_auc"),
            make_step("report",         "memory",          "write_report"),
        ],
        constraints=make_constraints(),
        metadata={"template": "tabular_classification_v1"},
    )


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


def synthetic_csv(path: Path, n: int = 120, seed: int = 0) -> Path:
    """Write a small synthetic binary classification CSV."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age":      rng.integers(20, 70, size=n).astype(float),
        "income":   rng.normal(50_000, 15_000, size=n),
        "category": rng.choice(["A", "B", "C"], size=n),
        "score":    rng.uniform(0, 1, size=n),
        "target":   rng.integers(0, 2, size=n),
    })
    csv_path = path / "data.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def data_path(tmp_path) -> Path:
    return synthetic_csv(tmp_path)


@pytest.fixture
def adapter() -> SklearnAdapter:
    return SklearnAdapter(target_col="target", cv_folds=3)


@pytest.fixture
def executor(bus, data_path) -> Executor:
    return Executor(bus=bus, data_path=data_path, adapter=SklearnAdapter(cv_folds=3))


def collect(bus: EventBus, *event_types: str) -> list[Event]:
    received: list[Event] = []
    for et in event_types:
        bus.subscribe(et, received.append)
    return received


# ── SklearnAdapter: run_pipeline ──────────────────────────────────────────────

class TestSklearnAdapterHappyPath:
    def test_returns_dict(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert isinstance(result, dict)

    def test_has_y_true(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert "y_true" in result
        assert len(result["y_true"]) > 0

    def test_has_y_pred_proba(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert "y_pred_proba" in result
        assert len(result["y_pred_proba"]) == len(result["y_true"])

    def test_probas_in_range(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        probas = result["y_pred_proba"]
        assert all(0.0 <= p <= 1.0 for p in probas)

    def test_both_models_in_results(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert "LogisticRegression" in result["models"]
        assert "RandomForest" in result["models"]

    def test_each_model_has_auc(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        for name, metrics in result["models"].items():
            assert "auc" in metrics, f"{name} missing auc"
            assert 0.0 <= metrics["auc"] <= 1.0

    def test_each_model_has_log_loss(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        for metrics in result["models"].values():
            assert "log_loss" in metrics
            assert metrics["log_loss"] >= 0.0

    def test_best_model_is_one_of_requested(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert result["best_model"] in ("LogisticRegression", "RandomForest")

    def test_profile_is_included(self, adapter, data_path):
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert result["profile"] is not None
        assert "shape" in result["profile"]

    def test_profile_shape_matches_csv(self, adapter, data_path, tmp_path):
        df = pd.read_csv(data_path)
        result = adapter.run_pipeline(full_plan().steps, data_path)
        assert result["profile"]["shape"] == df.shape


class TestSklearnAdapterErrorHandling:
    def test_missing_file_raises(self, adapter, tmp_path):
        with pytest.raises(SklearnAdapterError, match="not found"):
            adapter.run_pipeline(full_plan().steps, tmp_path / "missing.csv")

    def test_unknown_action_raises(self, adapter, data_path):
        steps = [make_step("bad", "sklearn", "nonexistent_action")]
        with pytest.raises(SklearnAdapterError, match="Unknown action"):
            adapter.run_pipeline(steps, data_path)

    def test_missing_target_column_raises(self, tmp_path):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})   # no "target"
        csv = tmp_path / "notarget.csv"
        df.to_csv(csv, index=False)
        adapter = SklearnAdapter(target_col="target", cv_folds=2)
        steps = [
            make_step("load", "pandas", "read_csv"),
            make_step("clean", "sklearn", "impute_and_encode"),
        ]
        with pytest.raises(SklearnAdapterError, match="Target column"):
            adapter.run_pipeline(steps, csv)

    def test_unknown_model_raises(self, adapter, data_path):
        steps = [
            make_step("load",  "pandas",  "read_csv"),
            make_step("clean", "sklearn", "impute_and_encode"),
            make_step("train", "sklearn", "train", models=["GradientBoosting"]),
        ]
        with pytest.raises(SklearnAdapterError, match="Unknown model"):
            adapter.run_pipeline(steps, data_path)

    def test_binary_string_target_is_handled(self, tmp_path):
        """Target column with string labels 'Yes'/'No' must be encoded."""
        rng = np.random.default_rng(1)
        n = 60
        df = pd.DataFrame({
            "x": rng.normal(size=n),
            "target": rng.choice(["Yes", "No"], size=n),
        })
        csv = tmp_path / "str_target.csv"
        df.to_csv(csv, index=False)
        adapter = SklearnAdapter(target_col="target", cv_folds=2)
        steps = [
            make_step("load",  "pandas",  "read_csv"),
            make_step("clean", "sklearn", "impute_and_encode"),
            make_step("train", "sklearn", "train", models=["LogisticRegression"]),
            make_step("cv",    "sklearn", "cross_validate", metric="roc_auc"),
            make_step("rep",   "memory",  "write_report"),
        ]
        result = adapter.run_pipeline(steps, csv)
        assert "y_true" in result


# ── Executor: happy path ──────────────────────────────────────────────────────

class TestExecutorHappyPath:
    def test_returns_result(self, executor):
        result = executor.run(full_plan())
        assert isinstance(result, Result)

    def test_success_true(self, executor):
        assert executor.run(full_plan()).success is True

    def test_pipeline_id_matches(self, executor):
        plan = full_plan(pipeline_id="pipe-xyz")
        assert executor.run(plan).pipeline_id == "pipe-xyz"

    def test_data_contains_y_true(self, executor):
        result = executor.run(full_plan())
        assert "y_true" in result.data

    def test_data_contains_y_pred_proba(self, executor):
        result = executor.run(full_plan())
        assert "y_pred_proba" in result.data

    def test_no_error_on_success(self, executor):
        assert executor.run(full_plan()).error == ""


# ── Executor: events ──────────────────────────────────────────────────────────

class TestExecutorEvents:
    def test_publishes_job_started(self, bus, executor):
        events = collect(bus, "executor.job_started")
        executor.run(full_plan())
        assert len(events) == 1

    def test_job_started_source(self, bus, executor):
        events = collect(bus, "executor.job_started")
        executor.run(full_plan())
        assert events[0].source == "executor"

    def test_job_started_before_completed(self, bus, executor):
        order = []
        bus.subscribe("executor.job_started",   lambda e: order.append("started"))
        bus.subscribe("executor.job_completed", lambda e: order.append("completed"))
        executor.run(full_plan())
        assert order == ["started", "completed"]

    def test_publishes_job_completed(self, bus, executor):
        events = collect(bus, "executor.job_completed")
        executor.run(full_plan())
        assert len(events) == 1

    def test_completed_payload_has_best_model(self, bus, executor):
        events = collect(bus, "executor.job_completed")
        executor.run(full_plan())
        assert "best_model" in events[0].payload

    def test_completed_payload_has_models(self, bus, executor):
        events = collect(bus, "executor.job_completed")
        executor.run(full_plan())
        assert "models" in events[0].payload

    def test_no_job_failed_on_success(self, bus, executor):
        events = collect(bus, "executor.job_failed")
        executor.run(full_plan())
        assert events == []


# ── Executor: failure path ────────────────────────────────────────────────────

class TestExecutorFailure:
    def test_missing_data_file_returns_failure(self, bus, tmp_path):
        executor = Executor(bus=bus, data_path=tmp_path / "ghost.csv")
        result = executor.run(full_plan())
        assert result.success is False

    def test_failure_result_has_error_message(self, bus, tmp_path):
        executor = Executor(bus=bus, data_path=tmp_path / "ghost.csv")
        result = executor.run(full_plan())
        assert result.error != ""

    def test_publishes_job_failed_on_error(self, bus, tmp_path):
        events = collect(bus, "executor.job_failed")
        executor = Executor(bus=bus, data_path=tmp_path / "ghost.csv")
        executor.run(full_plan())
        assert len(events) == 1

    def test_failed_event_has_error_payload(self, bus, tmp_path):
        events = collect(bus, "executor.job_failed")
        executor = Executor(bus=bus, data_path=tmp_path / "ghost.csv")
        executor.run(full_plan())
        assert "error" in events[0].payload
        assert events[0].payload["error"] != ""

    def test_no_completed_event_on_failure(self, bus, tmp_path):
        events = collect(bus, "executor.job_completed")
        executor = Executor(bus=bus, data_path=tmp_path / "ghost.csv")
        executor.run(full_plan())
        assert events == []

    def test_job_started_still_fires_before_failure(self, bus, tmp_path):
        events = collect(bus, "executor.job_started")
        executor = Executor(bus=bus, data_path=tmp_path / "ghost.csv")
        executor.run(full_plan())
        assert len(events) == 1

    def test_unsupported_tool_raises_via_executor(self, bus, data_path):
        plan = Plan(
            pipeline_id="pipe-bad",
            steps=[make_step("exotic", "spark", "run_job")],
            constraints=make_constraints(),
            metadata={},
        )
        result = Executor(bus=bus, data_path=data_path).run(plan)
        assert result.success is False
        assert "spark" in result.error

    def test_adapter_injected_is_called(self, bus, data_path):
        mock_adapter = MagicMock(spec=SklearnAdapter)
        mock_adapter.run_pipeline.return_value = {
            "y_true": [0, 1], "y_pred_proba": [0.2, 0.8],
            "best_model": "LogisticRegression", "models": {}, "profile": None,
        }
        executor = Executor(bus=bus, data_path=data_path, adapter=mock_adapter)
        executor.run(full_plan())
        mock_adapter.run_pipeline.assert_called_once()
