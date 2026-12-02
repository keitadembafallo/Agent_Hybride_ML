from __future__ import annotations

import hashlib
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import sklearn

from bus.event_bus import Event, EventBus
from executor.adapters.sklearn_adapter import SklearnAdapter
from planner.planner import Plan

_EVENT_JOB_STARTED = "executor.job_started"
_EVENT_JOB_COMPLETED = "executor.job_completed"
_EVENT_JOB_FAILED = "executor.job_failed"
_EVENT_MODEL_EXPORTED = "executor.model_exported"

# Tools that are handled by the sklearn adapter
_SKLEARN_TOOLS = {"sklearn", "pandas", "pandas_profiling", "memory"}


@dataclass
class Result:
    pipeline_id: str
    success: bool
    data: dict = field(default_factory=dict)
    error: str = ""


class ExecutorError(RuntimeError):
    """Raised when no adapter can handle the plan's tools."""


class Executor:
    def __init__(
        self,
        bus: EventBus,
        data_path: str | Path = "data.csv",
        adapter: SklearnAdapter | None = None,
    ) -> None:
        self._bus = bus
        self._data_path = Path(data_path)
        self._adapter = adapter or SklearnAdapter()

    @property
    def target_col(self) -> str | None:
        """Configured target name, when the selected adapter exposes one."""
        return getattr(self._adapter, "target_col", None)

    def run(self, plan: Plan) -> Result:
        self._bus.publish(Event(
            type=_EVENT_JOB_STARTED,
            source="executor",
            payload={
                "pipeline_id": plan.pipeline_id,
                "target": self.target_col,
            },
        ))

        try:
            raw = self._dispatch(plan)
            result = Result(pipeline_id=plan.pipeline_id, success=True, data=raw)
            if raw.get("task") == "regression":
                # Regression: per-model R²/RMSE/MAE (no AUC, no log-loss).
                self._bus.publish(Event(
                    type=_EVENT_JOB_COMPLETED,
                    source="executor",
                    payload={
                        "pipeline_id": plan.pipeline_id,
                        "target": raw.get("target", self.target_col),
                        "target_classes": None,
                        "best_model": raw.get("best_model"),
                        "metric": "r2",
                        "models": {
                            name: {"r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"]}
                            for name, m in (raw.get("models") or {}).items()
                        },
                    },
                ))
                return result
            self._bus.publish(Event(
                type=_EVENT_JOB_COMPLETED,
                source="executor",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "target": raw.get("target", self.target_col),
                    "target_classes": raw.get("target_classes"),
                    "best_model": raw.get("best_model"),
                    "models": {
                        name: {"auc": m["auc"], "log_loss": m["log_loss"]}
                        for name, m in (raw.get("models") or {}).items()
                    },
                },
            ))
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            result = Result(pipeline_id=plan.pipeline_id, success=False, error=error_msg)
            # step/action are annotated by the adapter on the exception when a
            # concrete step fails; they stay None for failures raised before the
            # step loop (e.g. unsupported tool in _dispatch).
            self._bus.publish(Event(
                type=_EVENT_JOB_FAILED,
                source="executor",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "target": self.target_col,
                    "target_classes": None,
                    "step": getattr(exc, "step_id", None),
                    "action": getattr(exc, "step_action", None),
                    "error": error_msg,
                },
            ))

        return result

    def evaluate_holdout(self) -> dict:
        """Delegate the one final hold-out measurement to the selected adapter."""
        return self._adapter.evaluate_holdout()

    def export_model(self, pipeline_id: str, dest_dir: str | Path) -> dict:
        """Persist the fitted final Pipeline as ``model.joblib`` and trace it.

        Returns the model-card fields describing the artifact (file name, hash,
        size, sklearn version, input schema, positive class). The event carries
        the persisted path; it is published here — before ``pipeline.concluded``
        — so the export is part of the run trace.
        """
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        model_path = dest / "model.joblib"

        final_pipeline = self._adapter.final_estimator()
        joblib.dump(final_pipeline, model_path)

        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        size_bytes = model_path.stat().st_size
        self._bus.publish(Event(
            type=_EVENT_MODEL_EXPORTED,
            source="executor",
            payload={
                "pipeline_id": pipeline_id,
                "model_file": str(model_path),
                "sha256": digest,
                "size_bytes": size_bytes,
            },
        ))
        fields = {
            "model_file": model_path.name,
            "model_sha256": digest,
            "size_bytes": size_bytes,
            "sklearn_version": sklearn.__version__,
            "feature_columns": self._adapter.feature_columns(),
        }
        if getattr(self._adapter, "task", "binary") == "regression":
            # Neither positive class nor classes: training-target statistics.
            fields["target_stats"] = self._adapter.target_stats()
            return fields
        if getattr(self._adapter, "task", "binary") == "multiclass":
            # No positive class in multi-class: the card lists every class in
            # predict_proba column order instead.
            fields["classes"] = self._adapter.classes()
        else:
            fields["positive_class"] = self._adapter.positive_class()
            if getattr(self._adapter, "positive_label", None) is not None:
                # Only when --positive-label was given; absent = default order.
                fields["positive_class_source"] = "cli"
        return fields

    def _dispatch(self, plan: Plan) -> dict:
        tools_used = {step.tool for step in plan.steps}
        if tools_used <= _SKLEARN_TOOLS:
            return self._adapter.run_pipeline(
                plan.steps,
                self._data_path,
                enrichments=plan.metadata.get("enrichments", []),
            )
        unsupported = tools_used - _SKLEARN_TOOLS
        raise ExecutorError(f"No adapter for tools: {unsupported}")
