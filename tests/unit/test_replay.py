"""
Unit tests for memory/replay.py — replay_pipeline().

Events are injected directly into an EventStore (no real pipeline execution),
keeping tests fast and deterministic. Two main scenarios:
  - Nominal  : full happy-path run, AUC above threshold, no FAIL.
  - Failed   : AUC below threshold, FAIL detected, LLM recovery attempted.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from bus.event_bus import Event
from memory.event_store import EventStore
from memory.replay import (
    MARKER_FAIL,
    MARKER_FAIL_DETECTED,
    MARKER_LAST_BEFORE_FAIL,
    MARKER_NO_FAIL,
    MARKER_PROMPT_END,
    MARKER_PROMPT_START,
    MARKER_RESPONSE_END,
    MARKER_RESPONSE_START,
    replay_pipeline,
)

# ── Fixtures helpers ──────────────────────────────────────────────────────────

_BASE_TS = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)

NOMINAL_ID = "pipe-nominal-replay"
FAIL_ID = "pipe-fail-replay"


def _ts(offset: int) -> datetime:
    return _BASE_TS + timedelta(seconds=offset)


def _ev(
    pipe_id: str,
    type_: str,
    source: str,
    payload: dict,
    offset: int,
) -> Event:
    e = Event(
        type=type_,
        source=source,
        payload={"pipeline_id": pipe_id, **payload},
    )
    e.timestamp = _ts(offset)
    return e


# ── Nominal events ────────────────────────────────────────────────────────────

def _nominal_events() -> list[Event]:
    pid = NOMINAL_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "tabular_classification_v1",
            "objective": "churn classification",
            "steps": ["load_data", "profile", "clean", "train_baseline", "evaluate", "report"],
            "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.validation_passed", "evaluator",
            {"passed": True, "errors": []}, 1),
        _ev(pid, "executor.job_started", "executor", {}, 2),
        _ev(pid, "executor.job_completed", "executor", {
            "best_model": "RandomForest",
            "models": {
                "LogisticRegression": {"auc": 0.82, "log_loss": 0.40},
                "RandomForest": {"auc": 0.88, "log_loss": 0.31},
            },
        }, 3),
        _ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "PASS",
            "auc": 0.88,
            "f1": 0.84,
            "log_loss": 0.31,
            "threshold": 0.75,
        }, 4),
    ]


# ── Failed-pipeline events (AUC below threshold → LLM recovery) ───────────────

_FULL_PROMPT = (
    "You are an ML pipeline optimizer.\n"
    "AUC: 0.6500 (minimum required: 0.7500)\n"
    "Select transformations to improve AUC."
)
_FULL_RESPONSE = '["xgboost_model", "lightgbm_model"]'


def _fail_events() -> list[Event]:
    pid = FAIL_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "tabular_classification_v1",
            "objective": "churn classification",
            "steps": ["load_data", "profile", "clean", "train_baseline", "evaluate", "report"],
            "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.validation_passed", "evaluator",
            {"passed": True, "errors": []}, 1),
        _ev(pid, "executor.job_started", "executor", {}, 2),
        # Index 3 — this is the LAST event before the FAIL
        _ev(pid, "executor.job_completed", "executor", {
            "best_model": "LogisticRegression",
            "models": {
                "LogisticRegression": {"auc": 0.65, "log_loss": 0.58},
                "RandomForest": {"auc": 0.62, "log_loss": 0.61},
            },
        }, 3),
        # Index 4 — FAIL event
        _ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "FAIL",
            "auc": 0.65,
            "f1": 0.60,
            "log_loss": 0.58,
            "threshold": 0.75,
        }, 4),
        _ev(pid, "planner.llm_call_requested", "planner", {
            "auc": 0.65,
            "threshold": 0.75,
            "remaining_calls": 2,
        }, 5),
        _ev(pid, "llm.call_logged", "llm", {
            "provider": "openai",
            "prompt": _FULL_PROMPT,
            "response": _FULL_RESPONSE,
            "input_tokens": 80,
            "output_tokens": 10,
            "estimated_cost_usd": 0.000550,
        }, 6),
        _ev(pid, "planner.llm_suggestions_validated", "planner", {
            "suggestions": ["xgboost_model", "lightgbm_model"],
        }, 7),
    ]


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def nominal_store(tmp_path) -> EventStore:
    store = EventStore(path=tmp_path / "nominal.jsonl")
    for ev in _nominal_events():
        store.append(ev)
    return store


@pytest.fixture
def fail_store(tmp_path) -> EventStore:
    store = EventStore(path=tmp_path / "fail.jsonl")
    for ev in _fail_events():
        store.append(ev)
    return store


@pytest.fixture
def nominal_output(nominal_store) -> str:
    return replay_pipeline(NOMINAL_ID, nominal_store)


@pytest.fixture
def fail_output(fail_store) -> str:
    return replay_pipeline(FAIL_ID, fail_store)


# ═══════════════════════════════════════════════════════════════════════════════
# Nominal pipeline — happy path, no failures
# ═══════════════════════════════════════════════════════════════════════════════

class TestReplayNominalPipeline:
    def test_returns_string(self, nominal_output):
        assert isinstance(nominal_output, str)

    def test_output_not_empty(self, nominal_output):
        assert len(nominal_output) > 0

    def test_header_contains_pipeline_id(self, nominal_output):
        assert NOMINAL_ID in nominal_output

    def test_header_shows_event_count(self, nominal_output):
        assert "5 event(s)" in nominal_output

    def test_header_shows_no_failures(self, nominal_output):
        assert MARKER_NO_FAIL in nominal_output

    def test_all_event_types_present(self, nominal_output):
        for event_type in [
            "planner.plan_created",
            "evaluator.validation_passed",
            "executor.job_started",
            "executor.job_completed",
            "evaluator.eval_done",
        ]:
            assert event_type in nominal_output, f"Missing: {event_type}"

    def test_all_source_components_present(self, nominal_output):
        for source in ["planner", "evaluator", "executor"]:
            assert source in nominal_output

    def test_timestamp_present(self, nominal_output):
        assert "2024-06-01T10:00:00" in nominal_output

    def test_events_in_chronological_order(self, nominal_output):
        idx_plan = nominal_output.index("planner.plan_created")
        idx_exec = nominal_output.index("executor.job_completed")
        idx_eval = nominal_output.index("evaluator.eval_done")
        assert idx_plan < idx_exec < idx_eval

    def test_template_name_in_summary(self, nominal_output):
        assert "tabular_classification_v1" in nominal_output

    def test_auc_value_in_eval_summary(self, nominal_output):
        assert "0.8800" in nominal_output

    def test_pass_status_in_eval_summary(self, nominal_output):
        assert "status=PASS" in nominal_output

    def test_best_model_in_executor_summary(self, nominal_output):
        assert "RandomForest" in nominal_output

    def test_no_fail_marker(self, nominal_output):
        assert MARKER_FAIL not in nominal_output

    def test_no_last_before_fail_marker(self, nominal_output):
        assert MARKER_LAST_BEFORE_FAIL not in nominal_output

    def test_no_fail_detected_in_header(self, nominal_output):
        assert MARKER_FAIL_DETECTED not in nominal_output

    def test_no_llm_block(self, nominal_output):
        assert MARKER_PROMPT_START not in nominal_output
        assert MARKER_RESPONSE_START not in nominal_output


# ═══════════════════════════════════════════════════════════════════════════════
# Failed pipeline — FAIL detection and pre-fail highlighting
# ═══════════════════════════════════════════════════════════════════════════════

class TestReplayFailedPipeline:
    def test_header_shows_fail_detected(self, fail_output):
        assert MARKER_FAIL_DETECTED in fail_output

    def test_header_shows_correct_event_count(self, fail_output):
        assert "8 event(s)" in fail_output

    def test_fail_marker_present(self, fail_output):
        assert MARKER_FAIL in fail_output

    def test_last_before_fail_marker_present(self, fail_output):
        assert MARKER_LAST_BEFORE_FAIL in fail_output

    def test_fail_marker_on_eval_done_line(self, fail_output):
        # The FAIL marker must appear on the same line as evaluator.eval_done
        for line in fail_output.splitlines():
            if "evaluator.eval_done" in line:
                assert MARKER_FAIL in line
                break
        else:
            pytest.fail("evaluator.eval_done not found in output")

    def test_last_before_fail_on_executor_completed_line(self, fail_output):
        # executor.job_completed (index 3) is the event before evaluator.eval_done (index 4)
        for line in fail_output.splitlines():
            if "executor.job_completed" in line:
                assert MARKER_LAST_BEFORE_FAIL in line
                break
        else:
            pytest.fail("executor.job_completed not found in output")

    def test_plan_created_not_highlighted_as_pre_fail(self, fail_output):
        for line in fail_output.splitlines():
            if "planner.plan_created" in line:
                assert MARKER_LAST_BEFORE_FAIL not in line
                break

    def test_pre_fail_marker_before_fail_marker_in_text(self, fail_output):
        pre_pos = fail_output.index(MARKER_LAST_BEFORE_FAIL)
        fail_pos = fail_output.index(MARKER_FAIL)
        assert pre_pos < fail_pos

    def test_fail_auc_in_summary(self, fail_output):
        assert "0.6500" in fail_output

    def test_status_fail_in_summary(self, fail_output):
        assert "status=FAIL" in fail_output

    def test_all_event_types_still_present(self, fail_output):
        for event_type in [
            "planner.plan_created",
            "evaluator.validation_passed",
            "executor.job_started",
            "executor.job_completed",
            "evaluator.eval_done",
            "planner.llm_call_requested",
            "llm.call_logged",
            "planner.llm_suggestions_validated",
        ]:
            assert event_type in fail_output, f"Missing: {event_type}"

    def test_events_in_chronological_order(self, fail_output):
        idx_plan = fail_output.index("planner.plan_created")
        idx_exec = fail_output.index("executor.job_completed")
        idx_eval = fail_output.index("evaluator.eval_done")
        idx_llm = fail_output.index("llm.call_logged")
        assert idx_plan < idx_exec < idx_eval < idx_llm

    def test_pipeline_id_in_header(self, fail_output):
        assert FAIL_ID in fail_output


# ═══════════════════════════════════════════════════════════════════════════════
# LLM event display — full prompt and response shown
# ═══════════════════════════════════════════════════════════════════════════════

class TestReplayLLMEvents:
    def test_prompt_start_marker_present(self, fail_output):
        assert MARKER_PROMPT_START in fail_output

    def test_prompt_end_marker_present(self, fail_output):
        assert MARKER_PROMPT_END in fail_output

    def test_response_start_marker_present(self, fail_output):
        assert MARKER_RESPONSE_START in fail_output

    def test_response_end_marker_present(self, fail_output):
        assert MARKER_RESPONSE_END in fail_output

    def test_full_prompt_content_present(self, fail_output):
        for line in _FULL_PROMPT.splitlines():
            assert line in fail_output, f"Prompt line missing: {line!r}"

    def test_full_response_content_present(self, fail_output):
        assert _FULL_RESPONSE in fail_output

    def test_prompt_before_response_in_output(self, fail_output):
        assert fail_output.index(MARKER_PROMPT_START) < fail_output.index(MARKER_RESPONSE_START)

    def test_llm_cost_in_summary(self, fail_output):
        assert "0.000550" in fail_output

    def test_llm_provider_in_summary(self, fail_output):
        assert "provider=openai" in fail_output

    def test_llm_token_counts_in_summary(self, fail_output):
        assert "in=80 tok" in fail_output
        assert "out=10 tok" in fail_output

    def test_suggestions_in_validated_summary(self, fail_output):
        assert "xgboost_model" in fail_output
        assert "lightgbm_model" in fail_output


# ═══════════════════════════════════════════════════════════════════════════════
# Validation failure — evaluator.validation_failed as the FAIL event
# ═══════════════════════════════════════════════════════════════════════════════

class TestReplayValidationFailed:
    @pytest.fixture
    def val_fail_store(self, tmp_path) -> EventStore:
        pid = "pipe-valfail"
        store = EventStore(path=tmp_path / "valfail.jsonl")
        # plan_created at index 0 → last before FAIL
        # validation_failed at index 1 → FAIL
        store.append(_ev(pid, "planner.plan_created", "planner", {
            "template": "tabular_classification_v1",
            "steps": [],
            "constraints": {"max_llm_calls": 0, "min_auc_threshold": 0.75},
        }, 0))
        store.append(_ev(pid, "evaluator.validation_failed", "evaluator", {
            "passed": False,
            "errors": ["plan has no steps"],
        }, 1))
        return store

    def test_validation_failed_marked_as_fail(self, val_fail_store):
        out = replay_pipeline("pipe-valfail", val_fail_store)
        for line in out.splitlines():
            if "evaluator.validation_failed" in line:
                assert MARKER_FAIL in line
                break
        else:
            pytest.fail("evaluator.validation_failed not found")

    def test_plan_created_is_last_before_fail(self, val_fail_store):
        out = replay_pipeline("pipe-valfail", val_fail_store)
        for line in out.splitlines():
            if "planner.plan_created" in line:
                assert MARKER_LAST_BEFORE_FAIL in line
                break

    def test_errors_shown_in_summary(self, val_fail_store):
        out = replay_pipeline("pipe-valfail", val_fail_store)
        assert "no steps" in out


# ═══════════════════════════════════════════════════════════════════════════════
# Executor failure — executor.job_failed as the FAIL event
# ═══════════════════════════════════════════════════════════════════════════════

class TestReplayExecutorFailed:
    @pytest.fixture
    def exec_fail_store(self, tmp_path) -> EventStore:
        pid = "pipe-execfail"
        store = EventStore(path=tmp_path / "execfail.jsonl")
        store.append(_ev(pid, "executor.job_started", "executor", {}, 0))
        # job_started at index 0 → last before FAIL
        store.append(_ev(pid, "executor.job_failed", "executor", {
            "error": "FileNotFoundError: data.csv not found",
        }, 1))
        return store

    def test_executor_failed_marked_as_fail(self, exec_fail_store):
        out = replay_pipeline("pipe-execfail", exec_fail_store)
        for line in out.splitlines():
            if "executor.job_failed" in line:
                assert MARKER_FAIL in line
                break
        else:
            pytest.fail("executor.job_failed not found")

    def test_job_started_is_last_before_fail(self, exec_fail_store):
        out = replay_pipeline("pipe-execfail", exec_fail_store)
        for line in out.splitlines():
            if "executor.job_started" in line:
                assert MARKER_LAST_BEFORE_FAIL in line
                break

    def test_error_message_in_summary(self, exec_fail_store):
        out = replay_pipeline("pipe-execfail", exec_fail_store)
        assert "FileNotFoundError" in out


# ═══════════════════════════════════════════════════════════════════════════════
# Edge cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestReplayEdgeCases:
    def test_unknown_pipeline_id_returns_no_events_message(self, nominal_store):
        out = replay_pipeline("does-not-exist", nominal_store)
        assert "No events found" in out
        assert "does-not-exist" in out

    def test_empty_store_returns_no_events_message(self, tmp_path):
        store = EventStore(path=tmp_path / "empty.jsonl")
        out = replay_pipeline("any-id", store)
        assert "No events found" in out

    def test_fail_is_first_event_no_pre_fail_marker(self, tmp_path):
        """When the very first event is a FAIL, no pre-fail highlight exists."""
        pid = "pipe-first-fail"
        store = EventStore(path=tmp_path / "firstfail.jsonl")
        store.append(_ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "FAIL", "auc": 0.5, "f1": 0.4,
            "log_loss": 0.8, "threshold": 0.75,
        }, 0))
        out = replay_pipeline(pid, store)
        assert MARKER_FAIL in out
        assert MARKER_LAST_BEFORE_FAIL not in out

    def test_out_of_order_events_sorted_by_timestamp(self, tmp_path):
        """Events inserted in wrong order must appear sorted in the output."""
        pid = "pipe-out-of-order"
        store = EventStore(path=tmp_path / "outoforder.jsonl")
        # Insert in reverse order
        store.append(_ev(pid, "executor.job_completed", "executor", {
            "best_model": "RF", "models": {},
        }, 3))
        store.append(_ev(pid, "evaluator.validation_passed", "evaluator",
                         {"passed": True, "errors": []}, 1))
        store.append(_ev(pid, "planner.plan_created", "planner", {
            "template": "t", "steps": [], "constraints": {},
        }, 0))
        store.append(_ev(pid, "executor.job_started", "executor", {}, 2))
        out = replay_pipeline(pid, store)
        idx_plan = out.index("planner.plan_created")
        idx_started = out.index("executor.job_started")
        idx_completed = out.index("executor.job_completed")
        assert idx_plan < idx_started < idx_completed

    def test_multiple_fail_events_only_first_highlighted(self, tmp_path):
        """Only the first FAIL event triggers pre-fail highlighting."""
        pid = "pipe-double-fail"
        store = EventStore(path=tmp_path / "doublefail.jsonl")
        store.append(_ev(pid, "executor.job_started", "executor", {}, 0))
        store.append(_ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "FAIL", "auc": 0.5, "f1": 0.4,
            "log_loss": 0.8, "threshold": 0.75,
        }, 1))
        store.append(_ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "FAIL", "auc": 0.55, "f1": 0.45,
            "log_loss": 0.75, "threshold": 0.75,
        }, 2))
        out = replay_pipeline(pid, store)
        # job_started (index 0) is last before the FIRST fail (index 1)
        assert out.count(MARKER_LAST_BEFORE_FAIL) == 1
