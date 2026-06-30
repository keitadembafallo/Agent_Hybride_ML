"""
Integration tests for the PEEM hybrid mode — Planner.enhance().

Three scenarios:
  1. AUC sufficient (PASS) → LLM never triggered.
  2. AUC insufficient (FAIL), LLM returns valid catalog suggestions → applied.
  3. AUC insufficient (FAIL), LLM returns out-of-catalog suggestions → rejected,
     rejection logged, pipeline continues.

The LLM API is simulated via sys.modules injection (no real network call).
The conftest.py autouse fixture requires 'bus' and 'store_dir' to be defined here.
"""
from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock

import pytest

from bus.event_bus import EventBus
from evaluator.evaluator import EvalReport, EvalStatus
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Plan, Planner

# ── Catalog (mirrors llm/suggestion_catalog.json) ────────────────────────────

CATALOG = [
    "log_transform_skewed_features",
    "polynomial_features_degree_2",
    "target_encoding_high_cardinality",
    "lag_features_time_series",
    "binning_continuous_features",
    "xgboost_model",
    "lightgbm_model",
]

OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

# ── LLM mock helper ──────────────────────────────────────────────────────────

def _inject_openai(response_text: str) -> MagicMock:
    """Inject a mock openai module returning *response_text*; return mock client."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = response_text
    mock_client.chat.completions.create.return_value.usage.prompt_tokens = 60
    mock_client.chat.completions.create.return_value.usage.completion_tokens = 15
    mock_mod = MagicMock()
    mock_mod.OpenAI.return_value = mock_client
    sys.modules["openai"] = mock_mod
    return mock_client


# ── EvalReport factories ──────────────────────────────────────────────────────

def _pass_report(plan: Plan) -> EvalReport:
    return EvalReport(
        status=EvalStatus.PASS,
        auc=0.87,
        f1=0.82,
        log_loss=0.30,
        threshold=plan.constraints.min_auc_threshold,
        pipeline_id=plan.pipeline_id,
    )


def _fail_report(plan: Plan) -> EvalReport:
    return EvalReport(
        status=EvalStatus.FAIL,
        auc=0.61,
        f1=0.54,
        log_loss=0.68,
        threshold=plan.constraints.min_auc_threshold,
        pipeline_id=plan.pipeline_id,
    )


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _purge_api_modules():
    """Remove injected API mocks from sys.modules after each test."""
    yield
    sys.modules.pop("openai", None)
    sys.modules.pop("anthropic", None)


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path


@pytest.fixture
def store(store_dir) -> EventStore:
    return EventStore(path=store_dir / "events.jsonl")


@pytest.fixture
def state(store_dir) -> StateManager:
    return StateManager(path=store_dir / "state.json")


@pytest.fixture
def planner(bus) -> Planner:
    return Planner(bus=bus)


@pytest.fixture
def plan(planner) -> Plan:
    return planner.plan(OBJECTIVE)


@pytest.fixture
def validator(store, plan) -> ResponseValidator:
    return ResponseValidator(store=store, pipeline_id=plan.pipeline_id)


@pytest.fixture
def llm_client(state, store, plan) -> LLMClient:
    return LLMClient(
        state=state,
        store=store,
        pipeline_id=plan.pipeline_id,
        max_llm_calls=plan.constraints.max_llm_calls,
    )


def _collect(bus: EventBus, *event_types: str) -> list:
    received: list = []
    for et in event_types:
        bus.subscribe(et, received.append)
    return received


# ═══════════════════════════════════════════════════════════════════════════════
# Scenario 1 — AUC sufficient: LLM must NOT be triggered
# ═══════════════════════════════════════════════════════════════════════════════

class TestScenario1AUCSufficient:
    def test_returns_plan_with_same_pipeline_id(self, planner, plan, llm_client, validator):
        enhanced = planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert enhanced.pipeline_id == plan.pipeline_id

    def test_no_enrichments_key_in_metadata(self, planner, plan, llm_client, validator):
        enhanced = planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert "enrichments" not in enhanced.metadata

    def test_budget_not_consumed(self, planner, plan, llm_client, validator):
        before = llm_client.remaining_calls()
        planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert llm_client.remaining_calls() == before

    def test_no_llm_call_requested_event(self, bus, planner, plan, llm_client, validator):
        events = _collect(bus, "planner.llm_call_requested")
        planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert events == []

    def test_no_llm_suggestions_validated_event(self, bus, planner, plan, llm_client, validator):
        events = _collect(bus, "planner.llm_suggestions_validated")
        planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert events == []

    def test_openai_not_imported(self, planner, plan, llm_client, validator):
        planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert "openai" not in sys.modules

    def test_no_event_written_to_store(self, planner, plan, llm_client, validator, store):
        planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        # Only planner.plan_created is in store (if subscribed); llm events: none.
        llm_events = [
            e for e in store.get_all()
            if e.type in ("llm.call_logged", "llm.suggestions_rejected")
        ]
        assert llm_events == []

    def test_steps_unchanged(self, planner, plan, llm_client, validator):
        enhanced = planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert [s.id for s in enhanced.steps] == [s.id for s in plan.steps]

    def test_constraints_unchanged(self, planner, plan, llm_client, validator):
        enhanced = planner.enhance(plan, _pass_report(plan), llm_client, validator, CATALOG)
        assert enhanced.constraints.min_auc_threshold == plan.constraints.min_auc_threshold


# ═══════════════════════════════════════════════════════════════════════════════
# Scenario 2 — AUC insufficient: LLM triggered, valid suggestions applied
# ═══════════════════════════════════════════════════════════════════════════════

class TestScenario2AUCInsufficient:
    def test_enrichments_key_present(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert "enrichments" in enhanced.metadata

    def test_valid_suggestion_in_enrichments(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert "xgboost_model" in enhanced.metadata["enrichments"]

    def test_multiple_valid_suggestions_all_present(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model", "lightgbm_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert set(enhanced.metadata["enrichments"]) == {"xgboost_model", "lightgbm_model"}

    def test_budget_decremented_by_one(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        before = llm_client.remaining_calls()
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert llm_client.remaining_calls() == before - 1

    def test_llm_call_requested_event_published(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_call_requested")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert len(events) == 1

    def test_llm_call_requested_event_source(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_call_requested")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert events[0].source == "planner"

    def test_llm_call_requested_payload_pipeline_id(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_call_requested")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert events[0].payload["pipeline_id"] == plan.pipeline_id

    def test_llm_call_requested_payload_has_auc(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_call_requested")
        report = _fail_report(plan)
        planner.enhance(plan, report, llm_client, validator, CATALOG)
        assert events[0].payload["auc"] == pytest.approx(report.auc)

    def test_llm_suggestions_validated_event_published(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_suggestions_validated")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert len(events) == 1

    def test_validated_event_payload_has_suggestions(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_suggestions_validated")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert "xgboost_model" in events[0].payload["suggestions"]

    def test_validated_event_payload_pipeline_id(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        events = _collect(bus, "planner.llm_suggestions_validated")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert events[0].payload["pipeline_id"] == plan.pipeline_id

    def test_pipeline_id_preserved(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert enhanced.pipeline_id == plan.pipeline_id

    def test_steps_preserved(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert [s.id for s in enhanced.steps] == [s.id for s in plan.steps]

    def test_constraints_preserved(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert enhanced.constraints.max_llm_calls == plan.constraints.max_llm_calls

    def test_original_metadata_preserved(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert enhanced.metadata["template"] == plan.metadata["template"]

    def test_no_llm_when_budget_zero(self, planner, plan, state, store, validator):
        _inject_openai(json.dumps(["xgboost_model"]))
        zero_client = LLMClient(
            state=state, store=store,
            pipeline_id=plan.pipeline_id, max_llm_calls=0,
        )
        enhanced = planner.enhance(plan, _fail_report(plan), zero_client, validator, CATALOG)
        assert "enrichments" not in enhanced.metadata

    def test_max_calls_respected_across_invocations(self, planner, plan, state, store, validator):
        """With budget=1, a second enhance() must not fire a second LLM call."""
        _inject_openai(json.dumps(["xgboost_model"]))
        one_shot = LLMClient(
            state=state, store=store,
            pipeline_id=plan.pipeline_id, max_llm_calls=1,
        )
        report = _fail_report(plan)
        enhanced1 = planner.enhance(plan, report, one_shot, validator, CATALOG)
        assert "enrichments" in enhanced1.metadata
        assert one_shot.remaining_calls() == 0
        # Second enhance must not trigger another LLM call (budget already 0).
        calls_before = len([e for e in store.get_all() if e.type == "llm.call_logged"])
        planner.enhance(enhanced1, report, one_shot, validator, CATALOG)
        calls_after = len([e for e in store.get_all() if e.type == "llm.call_logged"])
        assert calls_after == calls_before

    def test_llm_call_logged_to_store(self, planner, plan, llm_client, validator, store):
        _inject_openai(json.dumps(["xgboost_model"]))
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        call_events = [e for e in store.get_all() if e.type == "llm.call_logged"]
        assert len(call_events) == 1

    def test_profile_passed_to_prompt(self, planner, plan, llm_client, validator):
        mock_client = _inject_openai(json.dumps(["xgboost_model"]))
        profile = {"shape": (500, 10), "null_counts": {"a": 5}}
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG, profile=profile)
        prompt_sent = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "500" in prompt_sent


# ═══════════════════════════════════════════════════════════════════════════════
# Scenario 3 — Out-of-catalog suggestion: rejected, pipeline continues
# ═══════════════════════════════════════════════════════════════════════════════

class TestScenario3OutOfCatalogSuggestion:
    def test_out_of_catalog_not_in_enrichments(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["svm_rbf", "neural_network"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        enrichments = enhanced.metadata.get("enrichments", [])
        assert "svm_rbf" not in enrichments
        assert "neural_network" not in enrichments

    def test_mixed_only_valid_kept(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["xgboost_model", "svm_rbf"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert enhanced.metadata["enrichments"] == ["xgboost_model"]

    def test_all_rejected_enrichments_is_empty_list(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["svm_rbf", "lstm_model"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert enhanced.metadata["enrichments"] == []

    def test_rejected_suggestions_logged_to_store(self, planner, plan, llm_client, validator, store):
        _inject_openai(json.dumps(["svm_rbf"]))
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        rejection_events = [e for e in store.get_all() if e.type == "llm.suggestions_rejected"]
        assert len(rejection_events) == 1

    def test_rejected_event_contains_bad_suggestion(self, planner, plan, llm_client, validator, store):
        _inject_openai(json.dumps(["svm_rbf"]))
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        rej = next(e for e in store.get_all() if e.type == "llm.suggestions_rejected")
        assert "svm_rbf" in rej.payload["rejected"]

    def test_pipeline_continues_after_all_rejected(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["svm_rbf"]))
        enhanced = planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert enhanced is not None
        assert enhanced.pipeline_id == plan.pipeline_id

    def test_budget_consumed_even_if_all_rejected(self, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["svm_rbf"]))
        before = llm_client.remaining_calls()
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert llm_client.remaining_calls() == before - 1

    def test_validated_event_suggestions_is_empty(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["svm_rbf"]))
        events = _collect(bus, "planner.llm_suggestions_validated")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert events[0].payload["suggestions"] == []

    def test_llm_call_requested_still_published(self, bus, planner, plan, llm_client, validator):
        _inject_openai(json.dumps(["svm_rbf"]))
        events = _collect(bus, "planner.llm_call_requested")
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        assert len(events) == 1

    def test_accepted_not_in_rejected_log(self, planner, plan, llm_client, validator, store):
        _inject_openai(json.dumps(["xgboost_model", "svm_rbf"]))
        planner.enhance(plan, _fail_report(plan), llm_client, validator, CATALOG)
        rej = next(e for e in store.get_all() if e.type == "llm.suggestions_rejected")
        assert "xgboost_model" not in rej.payload["rejected"]
        assert "svm_rbf" in rej.payload["rejected"]
