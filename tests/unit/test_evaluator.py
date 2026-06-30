import pytest

from bus.event_bus import Event, EventBus
from evaluator.evaluator import EvalReport, EvalStatus, Evaluator, ValidationResult
from planner.planner import Plan
from planner.template_loader import PipelineConstraints, PipelineStep


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_constraints(max_llm_calls: int = 2, min_auc_threshold: float = 0.75) -> PipelineConstraints:
    return PipelineConstraints(max_llm_calls=max_llm_calls, min_auc_threshold=min_auc_threshold)


def make_step(step_id: str = "train") -> PipelineStep:
    return PipelineStep(id=step_id, tool="sklearn", action="train")


def make_plan(
    pipeline_id: str = "pipe-1",
    steps: list | None = None,
    max_llm_calls: int = 2,
    min_auc_threshold: float = 0.75,
) -> Plan:
    return Plan(
        pipeline_id=pipeline_id,
        steps=steps if steps is not None else [make_step()],
        constraints=make_constraints(max_llm_calls, min_auc_threshold),
        metadata={},
    )


# Perfect separation: AUC=1, F1=1
PERFECT_RESULT = {
    "y_true":       [0, 0, 0, 1, 1, 1],
    "y_pred_proba": [0.1, 0.1, 0.1, 0.9, 0.9, 0.9],
}

# Inverted predictions: AUC=0, F1=0
FAILING_RESULT = {
    "y_true":       [0, 0, 0, 1, 1, 1],
    "y_pred_proba": [0.9, 0.9, 0.9, 0.1, 0.1, 0.1],
}

# AUC ~0.78, above 0.75 threshold but below 0.99
# One negative (proba=0.8) outscores one positive (proba=0.6): 7/9 pairs correct → AUC≈0.778
MARGINAL_PASS_RESULT = {
    "y_true":       [0, 0, 1, 1, 1, 0],
    "y_pred_proba": [0.2, 0.3, 0.6, 0.7, 0.9, 0.8],
}


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def evaluator(bus) -> Evaluator:
    return Evaluator(bus=bus)


def collect(bus: EventBus, *event_types: str) -> list[Event]:
    received: list[Event] = []
    for et in event_types:
        bus.subscribe(et, received.append)
    return received


# ── validate_plan: valid plan ─────────────────────────────────────────────────

class TestValidatePlanPassing:
    def test_returns_validation_result(self, evaluator):
        assert isinstance(evaluator.validate_plan(make_plan()), ValidationResult)

    def test_passed_is_true(self, evaluator):
        assert evaluator.validate_plan(make_plan()).passed is True

    def test_no_errors(self, evaluator):
        assert evaluator.validate_plan(make_plan()).errors == []

    def test_publishes_validation_passed_event(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_passed")
        evaluator.validate_plan(make_plan())
        assert len(events) == 1

    def test_event_source(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_passed")
        evaluator.validate_plan(make_plan())
        assert events[0].source == "evaluator"

    def test_event_payload_pipeline_id(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_passed")
        evaluator.validate_plan(make_plan(pipeline_id="pipe-42"))
        assert events[0].payload["pipeline_id"] == "pipe-42"

    def test_event_payload_passed_true(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_passed")
        evaluator.validate_plan(make_plan())
        assert events[0].payload["passed"] is True

    def test_no_validation_failed_event_on_success(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_failed")
        evaluator.validate_plan(make_plan())
        assert events == []


# ── validate_plan: invalid plans ─────────────────────────────────────────────

class TestValidatePlanFailing:
    def test_empty_steps_fails(self, evaluator):
        result = evaluator.validate_plan(make_plan(steps=[]))
        assert result.passed is False
        assert any("steps" in e for e in result.errors)

    def test_empty_pipeline_id_fails(self, evaluator):
        plan = make_plan(pipeline_id="   ")
        result = evaluator.validate_plan(plan)
        assert result.passed is False
        assert any("pipeline_id" in e for e in result.errors)

    def test_negative_max_llm_calls_fails(self, evaluator):
        result = evaluator.validate_plan(make_plan(max_llm_calls=-1))
        assert result.passed is False
        assert any("max_llm_calls" in e for e in result.errors)

    def test_auc_threshold_above_1_fails(self, evaluator):
        result = evaluator.validate_plan(make_plan(min_auc_threshold=1.5))
        assert result.passed is False
        assert any("min_auc_threshold" in e for e in result.errors)

    def test_auc_threshold_below_0_fails(self, evaluator):
        result = evaluator.validate_plan(make_plan(min_auc_threshold=-0.1))
        assert result.passed is False
        assert any("min_auc_threshold" in e for e in result.errors)

    def test_multiple_errors_all_reported(self, evaluator):
        plan = make_plan(steps=[], max_llm_calls=-1)
        result = evaluator.validate_plan(plan)
        assert len(result.errors) >= 2

    def test_publishes_validation_failed_event(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_failed")
        evaluator.validate_plan(make_plan(steps=[]))
        assert len(events) == 1

    def test_failed_event_payload_has_errors(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_failed")
        evaluator.validate_plan(make_plan(steps=[]))
        assert len(events[0].payload["errors"]) > 0

    def test_no_passed_event_on_failure(self, bus, evaluator):
        events = collect(bus, "evaluator.validation_passed")
        evaluator.validate_plan(make_plan(steps=[]))
        assert events == []

    # Boundary: exactly valid values
    def test_max_llm_calls_zero_is_valid(self, evaluator):
        assert evaluator.validate_plan(make_plan(max_llm_calls=0)).passed is True

    def test_auc_threshold_zero_is_valid(self, evaluator):
        assert evaluator.validate_plan(make_plan(min_auc_threshold=0.0)).passed is True

    def test_auc_threshold_one_is_valid(self, evaluator):
        assert evaluator.validate_plan(make_plan(min_auc_threshold=1.0)).passed is True


# ── evaluate_result: metrics ──────────────────────────────────────────────────

class TestEvaluateResultMetrics:
    def test_returns_eval_report(self, evaluator):
        assert isinstance(evaluator.evaluate_result(PERFECT_RESULT, make_plan()), EvalReport)

    def test_perfect_auc(self, evaluator):
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert report.auc == pytest.approx(1.0)

    def test_perfect_f1(self, evaluator):
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert report.f1 == pytest.approx(1.0)

    def test_perfect_log_loss_is_low(self, evaluator):
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert report.log_loss < 0.5

    def test_failing_auc_is_zero(self, evaluator):
        report = evaluator.evaluate_result(FAILING_RESULT, make_plan())
        assert report.auc == pytest.approx(0.0)

    def test_report_carries_pipeline_id(self, evaluator):
        plan = make_plan(pipeline_id="pipe-99")
        report = evaluator.evaluate_result(PERFECT_RESULT, plan)
        assert report.pipeline_id == "pipe-99"

    def test_report_carries_threshold(self, evaluator):
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan(min_auc_threshold=0.75))
        assert report.threshold == 0.75


# ── evaluate_result: PASS / FAIL status ──────────────────────────────────────

class TestEvaluateResultStatus:
    def test_perfect_result_is_pass(self, evaluator):
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan(min_auc_threshold=0.75))
        assert report.status == EvalStatus.PASS

    def test_failing_result_is_fail(self, evaluator):
        report = evaluator.evaluate_result(FAILING_RESULT, make_plan(min_auc_threshold=0.75))
        assert report.status == EvalStatus.FAIL

    def test_marginal_above_threshold_is_pass(self, evaluator):
        report = evaluator.evaluate_result(MARGINAL_PASS_RESULT, make_plan(min_auc_threshold=0.75))
        assert report.status == EvalStatus.PASS

    def test_auc_exactly_at_threshold_is_pass(self, evaluator):
        # AUC == threshold should pass (>=)
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan(min_auc_threshold=1.0))
        assert report.status == EvalStatus.PASS

    def test_high_threshold_makes_good_result_fail(self, evaluator):
        report = evaluator.evaluate_result(MARGINAL_PASS_RESULT, make_plan(min_auc_threshold=0.99))
        assert report.status == EvalStatus.FAIL


# ── evaluate_result: events ───────────────────────────────────────────────────

class TestEvaluateResultEvents:
    def test_publishes_eval_done(self, bus, evaluator):
        events = collect(bus, "evaluator.eval_done")
        evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert len(events) == 1

    def test_event_source(self, bus, evaluator):
        events = collect(bus, "evaluator.eval_done")
        evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert events[0].source == "evaluator"

    def test_event_payload_status_pass(self, bus, evaluator):
        events = collect(bus, "evaluator.eval_done")
        evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert events[0].payload["status"] == "PASS"

    def test_event_payload_status_fail(self, bus, evaluator):
        events = collect(bus, "evaluator.eval_done")
        evaluator.evaluate_result(FAILING_RESULT, make_plan())
        assert events[0].payload["status"] == "FAIL"

    def test_event_payload_contains_metrics(self, bus, evaluator):
        events = collect(bus, "evaluator.eval_done")
        evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        payload = events[0].payload
        assert "auc" in payload
        assert "f1" in payload
        assert "log_loss" in payload

    def test_event_payload_auc_matches_report(self, bus, evaluator):
        events = collect(bus, "evaluator.eval_done")
        report = evaluator.evaluate_result(PERFECT_RESULT, make_plan())
        assert events[0].payload["auc"] == pytest.approx(report.auc)
