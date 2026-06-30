"""Tests unitaires pour memory/replay.py — replay_pipeline().

API : ``replay_pipeline(pipeline_id, source) -> ReplayResult`` où *source* est
un EventStore OU un répertoire. On vérifie l'objet structuré (champs) ET la
sortie texte (``.text``).

Sémantique clé testée : une défaillance TECHNIQUE (executor.job_failed /
evaluator.validation_failed) est distinguée du STATUT MÉTIER (eval_done
PASS/FAIL). Un pipeline corrigé (FAIL puis PASS) n'a donc aucune défaillance
technique.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from bus.event_bus import Event
from memory.event_store import EventStore
from memory.replay import (
    MARKER_DRIFT,
    MARKER_FAILURE_POINT,
    MARKER_NO_TECH_FAIL,
    MARKER_PREVENTIVE_HALT,
    MARKER_PROMPT_START,
    MARKER_RESPONSE_START,
    DriftInfo,
    FailurePoint,
    ReplayResult,
    replay_pipeline,
)

_BASE_TS = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)


def _ts(offset: int) -> datetime:
    return _BASE_TS + timedelta(seconds=offset)


def _ev(pipe_id: str, type_: str, source: str, payload: dict, offset: int) -> Event:
    e = Event(type=type_, source=source, payload={"pipeline_id": pipe_id, **payload})
    e.timestamp = _ts(offset)
    return e


def _store(tmp_path, name: str, events: list[Event]) -> EventStore:
    store = EventStore(path=tmp_path / name)
    for ev in events:
        store.append(ev)
    return store


# ── Jeux d'événements ─────────────────────────────────────────────────────────

NOMINAL_ID = "pipe-nominal"
CORRECTED_ID = "pipe-corrected"
EXECFAIL_ID = "pipe-execfail"
VALFAIL_ID = "pipe-valfail"

_PROMPT = "You are an ML pipeline optimizer.\nAUC: 0.4665 (min: 0.7500)\nSelect transforms."
_RESPONSE = '["xgboost_model"]'


def _nominal_events() -> list[Event]:
    pid = NOMINAL_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "tabular_classification_v1",
            "steps": ["load_data", "clean", "train_baseline", "evaluate"],
            "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.validation_passed", "evaluator", {"passed": True, "errors": []}, 1),
        _ev(pid, "executor.job_started", "executor", {}, 2),
        _ev(pid, "executor.job_completed", "executor", {
            "best_model": "RandomForest",
            "models": {"RandomForest": {"auc": 0.88, "log_loss": 0.31}},
        }, 3),
        _ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "PASS", "auc": 0.88, "f1": 0.84, "log_loss": 0.31, "threshold": 0.75,
        }, 4),
    ]


def _corrected_events() -> list[Event]:
    """FAIL métier au tour 1 puis PASS après correction — AUCUNE défaillance technique."""
    pid = CORRECTED_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "t", "steps": ["clean", "train"],
            "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.validation_passed", "evaluator", {"passed": True, "errors": []}, 1),
        _ev(pid, "executor.job_completed", "executor", {
            "best_model": "LogisticRegression",
            "models": {"LogisticRegression": {"auc": 0.4665, "log_loss": 0.69}},
        }, 2),
        _ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "FAIL", "auc": 0.4665, "f1": 0.49, "log_loss": 0.69, "threshold": 0.75,
        }, 3),
        _ev(pid, "llm.call_logged", "llm", {
            "provider": "openai", "prompt": _PROMPT, "response": _RESPONSE,
            "input_tokens": 64, "output_tokens": 12, "estimated_cost_usd": 0.0005,
        }, 4),
        _ev(pid, "planner.llm_suggestions_validated", "planner", {"suggestions": ["xgboost_model"]}, 5),
        _ev(pid, "executor.job_completed", "executor", {
            "best_model": "HistGradientBoosting",
            "models": {"HistGradientBoosting": {"auc": 0.98, "log_loss": 0.24}},
        }, 6),
        _ev(pid, "evaluator.eval_done", "evaluator", {
            "status": "PASS", "auc": 0.98, "f1": 0.93, "log_loss": 0.24, "threshold": 0.75,
        }, 7),
    ]


def _execfail_events() -> list[Event]:
    pid = EXECFAIL_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "t", "steps": ["load_data", "clean"],
            "constraints": {"max_llm_calls": 0, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.validation_passed", "evaluator", {"passed": True, "errors": []}, 1),
        _ev(pid, "executor.job_started", "executor", {}, 2),
        _ev(pid, "executor.job_failed", "executor", {
            "step": "clean",
            "action": "impute_and_encode",
            "error": "SklearnAdapterError: Target column 'Churn' not found. "
                     "Available columns: ['UsageIndex', 'EngagementScore']",
        }, 3),
    ]


def _valfail_events() -> list[Event]:
    pid = VALFAIL_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "t", "steps": [], "constraints": {"max_llm_calls": 0, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.validation_failed", "evaluator", {
            "passed": False, "errors": ["plan has no steps"],
        }, 1),
    ]


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def nominal(tmp_path) -> ReplayResult:
    return replay_pipeline(NOMINAL_ID, _store(tmp_path, "nominal.jsonl", _nominal_events()))


@pytest.fixture
def corrected(tmp_path) -> ReplayResult:
    return replay_pipeline(CORRECTED_ID, _store(tmp_path, "corrected.jsonl", _corrected_events()))


@pytest.fixture
def execfail(tmp_path) -> ReplayResult:
    return replay_pipeline(EXECFAIL_ID, _store(tmp_path, "execfail.jsonl", _execfail_events()))


@pytest.fixture
def valfail(tmp_path) -> ReplayResult:
    return replay_pipeline(VALFAIL_ID, _store(tmp_path, "valfail.jsonl", _valfail_events()))


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline nominal — aucune défaillance, PASS
# ═══════════════════════════════════════════════════════════════════════════

class TestNominal:
    def test_returns_replay_result(self, nominal):
        assert isinstance(nominal, ReplayResult)

    def test_no_technical_failure(self, nominal):
        assert nominal.has_technical_failure is False
        assert nominal.failure is None

    def test_final_business_status_pass(self, nominal):
        assert nominal.final_business_status == "PASS"

    def test_final_auc_and_best_model(self, nominal):
        assert nominal.final_auc == pytest.approx(0.88)
        assert nominal.best_model == "RandomForest"
        assert nominal.threshold == pytest.approx(0.75)

    def test_all_events_reconstructed_in_order(self, nominal):
        types = [e.type for e in nominal.events]
        assert types == [
            "planner.plan_created", "evaluator.validation_passed",
            "executor.job_started", "executor.job_completed", "evaluator.eval_done",
        ]

    def test_text_marks_no_technical_failure(self, nominal):
        assert MARKER_NO_TECH_FAIL in nominal.text
        assert MARKER_FAILURE_POINT not in nominal.text

    def test_text_mentions_final_status(self, nominal):
        assert "PASS" in nominal.text

    def test_no_llm_calls(self, nominal):
        assert nominal.llm_calls == []


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline corrigé — FAIL métier puis PASS, AUCUNE défaillance technique
# ═══════════════════════════════════════════════════════════════════════════

class TestCorrected:
    def test_no_technical_failure_despite_intermediate_fail(self, corrected):
        assert corrected.has_technical_failure is False
        assert corrected.failure is None

    def test_final_status_is_last_eval_pass(self, corrected):
        assert corrected.final_business_status == "PASS"
        assert corrected.final_auc == pytest.approx(0.98)

    def test_best_model_from_last_job(self, corrected):
        assert corrected.best_model == "HistGradientBoosting"

    def test_llm_context_captured(self, corrected):
        assert len(corrected.llm_calls) == 1
        assert corrected.llm_calls[0]["response"] == _RESPONSE

    def test_text_shows_llm_prompt_and_response(self, corrected):
        assert MARKER_PROMPT_START in corrected.text
        assert MARKER_RESPONSE_START in corrected.text
        assert "xgboost_model" in corrected.text

    def test_text_no_failure_point(self, corrected):
        assert MARKER_FAILURE_POINT not in corrected.text
        assert MARKER_NO_TECH_FAIL in corrected.text


# ═══════════════════════════════════════════════════════════════════════════
# Défaillance d'exécution — executor.job_failed avec étape + cause
# ═══════════════════════════════════════════════════════════════════════════

class TestExecutionFailure:
    def test_technical_failure_detected(self, execfail):
        assert execfail.has_technical_failure is True
        assert isinstance(execfail.failure, FailurePoint)

    def test_failure_kind_execution(self, execfail):
        assert execfail.failure.kind == "execution"

    def test_failure_identifies_step_and_action(self, execfail):
        assert execfail.failure.step == "clean"
        assert execfail.failure.action == "impute_and_encode"

    def test_failure_error_type(self, execfail):
        assert execfail.failure.error_type == "SklearnAdapterError"

    def test_failure_cause_is_missing_target(self, execfail):
        assert "Churn" in execfail.failure.cause
        assert "absente" in execfail.failure.cause

    def test_text_shows_failure_point_with_step(self, execfail):
        assert MARKER_FAILURE_POINT in execfail.text
        assert "clean" in execfail.text
        assert "Churn" in execfail.text

    def test_text_does_not_claim_no_failure(self, execfail):
        assert MARKER_NO_TECH_FAIL not in execfail.text


# ═══════════════════════════════════════════════════════════════════════════
# Défaillance de validation — evaluator.validation_failed
# ═══════════════════════════════════════════════════════════════════════════

class TestValidationFailure:
    def test_technical_failure_detected(self, valfail):
        assert valfail.has_technical_failure is True
        assert valfail.failure.kind == "validation"

    def test_cause_from_errors(self, valfail):
        assert "no steps" in valfail.failure.cause

    def test_text_shows_failure_point(self, valfail):
        assert MARKER_FAILURE_POINT in valfail.text


# ═══════════════════════════════════════════════════════════════════════════
# Source = répertoire (scan récursif), en plus de l'EventStore
# ═══════════════════════════════════════════════════════════════════════════

class TestDirectorySource:
    def test_directory_source_equivalent_to_store(self, tmp_path):
        run_dir = tmp_path / "runs" / "x"
        run_dir.mkdir(parents=True)
        _store(run_dir, "events.jsonl", _execfail_events())  # nom canonique events.jsonl
        rr = replay_pipeline(EXECFAIL_ID, run_dir)
        assert rr.has_technical_failure is True
        assert rr.failure.step == "clean"

    def test_directory_scans_recursively(self, tmp_path):
        nested = tmp_path / "runs" / "deep" / "nested"
        nested.mkdir(parents=True)
        _store(nested, "events.jsonl", _nominal_events())
        rr = replay_pipeline(NOMINAL_ID, tmp_path)
        assert rr.final_business_status == "PASS"
        assert len(rr.events) == 5

    def test_malformed_lines_ignored(self, tmp_path):
        run_dir = tmp_path / "runs" / "y"
        run_dir.mkdir(parents=True)
        _store(run_dir, "events.jsonl", _nominal_events())
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write("not json at all\n{ broken\n")
        rr = replay_pipeline(NOMINAL_ID, run_dir)
        assert len(rr.events) == 5  # les lignes cassées sont ignorées


# ═══════════════════════════════════════════════════════════════════════════
# Cas limites
# ═══════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_unknown_pipeline_returns_empty_result(self, tmp_path):
        store = _store(tmp_path, "n.jsonl", _nominal_events())
        rr = replay_pipeline("does-not-exist", store)
        assert rr.events == []
        assert rr.has_technical_failure is False
        assert "Aucun événement" in rr.text

    def test_empty_directory(self, tmp_path):
        rr = replay_pipeline("any", tmp_path)
        assert rr.events == []
        assert "Aucun événement" in rr.text

    def test_events_sorted_by_timestamp(self, tmp_path):
        store = EventStore(path=tmp_path / "ooo.jsonl")
        evs = _nominal_events()
        for ev in reversed(evs):  # insérés à l'envers
            store.append(ev)
        rr = replay_pipeline(NOMINAL_ID, store)
        types = [e.type for e in rr.events]
        assert types[0] == "planner.plan_created"
        assert types[-1] == "evaluator.eval_done"


# ═══════════════════════════════════════════════════════════════════════════
# Dérive (PSI) — catégorie SÉPARÉE des défaillances techniques
# ═══════════════════════════════════════════════════════════════════════════

DRIFT_ID = "pipe-drift"
HALT_ID = "pipe-drift-halt"


def _drift_events() -> list[Event]:
    pid = DRIFT_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "t", "steps": ["clean", "train"],
            "constraints": {"max_llm_calls": 0, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.drift_detected", "evaluator", {
            "features": ["Feature_A"],
            "psi": {"Feature_A": 0.34},
            "threshold": 0.2,
            "max_feature": "Feature_A",
            "max_psi": 0.34,
        }, 1),
    ]


def _halt_events() -> list[Event]:
    pid = HALT_ID
    return [
        _ev(pid, "planner.plan_created", "planner", {
            "template": "t", "steps": ["clean", "train"],
            "constraints": {"max_llm_calls": 0, "min_auc_threshold": 0.75},
        }, 0),
        _ev(pid, "evaluator.drift_detected", "evaluator", {
            "features": ["Feature_A"], "psi": {"Feature_A": 0.51},
            "threshold": 0.2, "max_feature": "Feature_A", "max_psi": 0.51,
        }, 1),
        _ev(pid, "evaluator.drift_halt", "evaluator", {
            "features": ["Feature_A"], "psi": {"Feature_A": 0.51},
            "halt_threshold": 0.3, "max_feature": "Feature_A", "max_psi": 0.51,
        }, 2),
    ]


class TestDriftDetected:
    @pytest.fixture
    def drift(self, tmp_path) -> ReplayResult:
        return replay_pipeline(DRIFT_ID, _store(tmp_path, "drift.jsonl", _drift_events()))

    def test_drift_not_a_technical_failure(self, drift):
        assert drift.has_technical_failure is False
        assert drift.failure is None

    def test_drift_info_populated(self, drift):
        assert isinstance(drift.drift, DriftInfo)
        assert drift.drift.features == ["Feature_A"]
        assert drift.drift.psi["Feature_A"] == pytest.approx(0.34)
        assert drift.drift.threshold == 0.2

    def test_text_flags_drift_with_feature_and_value(self, drift):
        assert MARKER_DRIFT in drift.text
        assert "Feature_A" in drift.text
        assert "0.34" in drift.text
        assert "0.2" in drift.text

    def test_not_preventive_halt(self, drift):
        assert drift.preventive_halt is False


class TestDriftHalt:
    @pytest.fixture
    def halt(self, tmp_path) -> ReplayResult:
        return replay_pipeline(HALT_ID, _store(tmp_path, "halt.jsonl", _halt_events()))

    def test_preventive_halt_flagged(self, halt):
        assert halt.preventive_halt is True
        assert halt.halt_info is not None

    def test_halt_is_not_a_technical_failure(self, halt):
        # Arrêt préventif = succès du garde-fou, pas un point de défaillance.
        assert halt.has_technical_failure is False
        assert halt.failure is None

    def test_text_presents_guard_not_failure(self, halt):
        assert MARKER_PREVENTIVE_HALT in halt.text
        assert MARKER_FAILURE_POINT not in halt.text
