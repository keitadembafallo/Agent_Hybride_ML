from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from sklearn.metrics import f1_score, log_loss, roc_auc_score

from bus.event_bus import Event, EventBus
from planner.planner import Plan

_EVENT_VALIDATION_PASSED = "evaluator.validation_passed"
_EVENT_VALIDATION_FAILED = "evaluator.validation_failed"
_EVENT_EVAL_DONE = "evaluator.eval_done"


# ── Validation ────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)


def _validate_plan_structure(plan: Plan) -> list[str]:
    errors: list[str] = []

    if not plan.pipeline_id or not plan.pipeline_id.strip():
        errors.append("pipeline_id is empty")

    if not plan.steps:
        errors.append("plan has no steps")

    if plan.constraints.max_llm_calls < 0:
        errors.append(
            f"max_llm_calls must be >= 0, got {plan.constraints.max_llm_calls}"
        )

    if not (0.0 <= plan.constraints.min_auc_threshold <= 1.0):
        errors.append(
            f"min_auc_threshold must be in [0, 1], got {plan.constraints.min_auc_threshold}"
        )

    return errors


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvalStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


@dataclass
class EvalReport:
    status: EvalStatus
    auc: float
    f1: float
    log_loss: float
    threshold: float
    pipeline_id: str = ""


def _compute_metrics(y_true: list, y_pred_proba: list) -> tuple[float, float, float]:
    """Return (auc, f1, log_loss). y_pred_proba are probabilities for the positive class."""
    auc = float(roc_auc_score(y_true, y_pred_proba))
    y_pred_binary = [1 if p >= 0.5 else 0 for p in y_pred_proba]
    f1 = float(f1_score(y_true, y_pred_binary, zero_division=0))
    ll = float(log_loss(y_true, y_pred_proba))
    return auc, f1, ll


# ── Evaluator ─────────────────────────────────────────────────────────────────

class Evaluator:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    def validate_plan(self, plan: Plan) -> ValidationResult:
        errors = _validate_plan_structure(plan)
        passed = len(errors) == 0
        result = ValidationResult(passed=passed, errors=errors)

        event_type = _EVENT_VALIDATION_PASSED if passed else _EVENT_VALIDATION_FAILED
        self._bus.publish(
            Event(
                type=event_type,
                source="evaluator",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "passed": passed,
                    "errors": errors,
                },
            )
        )
        return result

    def evaluate_result(self, result: dict[str, Any], plan: Plan) -> EvalReport:
        """
        Compute metrics from result and compare against plan's min_auc_threshold.

        Expected keys in result:
            y_true       : list of ground-truth binary labels (0/1)
            y_pred_proba : list of predicted probabilities for the positive class
        """
        y_true = result["y_true"]
        y_pred_proba = result["y_pred_proba"]

        auc, f1, ll = _compute_metrics(y_true, y_pred_proba)
        threshold = plan.constraints.min_auc_threshold
        status = EvalStatus.PASS if auc >= threshold else EvalStatus.FAIL

        report = EvalReport(
            status=status,
            auc=auc,
            f1=f1,
            log_loss=ll,
            threshold=threshold,
            pipeline_id=plan.pipeline_id,
        )

        self._bus.publish(
            Event(
                type=_EVENT_EVAL_DONE,
                source="evaluator",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "status": status.value,
                    "auc": auc,
                    "f1": f1,
                    "log_loss": ll,
                    "threshold": threshold,
                },
            )
        )
        return report
