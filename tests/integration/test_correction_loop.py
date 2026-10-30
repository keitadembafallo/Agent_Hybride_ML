"""
Integration tests for the Phase-2 closed correction loop (main.run_correction_loop).

Covers, with a mocked LLM (no network):
  • a re-evaluation happens after a suggestion is applied (AUC re-measured);
  • the loop stops at the 2nd LLM call (cap enforced);
  • the enriched plan is RE-VALIDATED (event emitted) before re-training;
  • the loop stops post-call when the LLM proposes nothing new;
  • the 2nd LLM call excludes already-tried suggestions and sees the NEW AUC.

The "nothing new" vs "cap" tests rely on the intentional distinction:
an LLM call is *consumed* before redundancy can be detected, so a 'nothing new'
stop at turn 2 still shows llm_calls_made == 2 but only one re-execution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from bus.event_bus import EventBus
from evaluator.evaluator import EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from main import run_correction_loop
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Plan, Planner
from planner.template_loader import PipelineConstraints

OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

CATALOG = [
    "log_transform_skewed_features",
    "polynomial_features_degree_2",
    "target_encoding_high_cardinality",
    "lag_features_time_series",       # in catalog but NOT adapter-supported
    "binning_continuous_features",
    "xgboost_model",
    "lightgbm_model",
]


# ── Dataset (with negative numeric values) ────────────────────────────────────

def _write_dataset(path: Path) -> None:
    X, y = make_classification(
        n_samples=300, n_features=8, n_informative=4, n_redundant=1,
        class_sep=0.6, flip_y=0.10, random_state=7,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["Churn"] = y.astype(int)
    assert (df.drop(columns=["Churn"]).to_numpy() < 0).any(), "need negatives"
    df.to_csv(path, index=False)


# ── LLM mock ──────────────────────────────────────────────────────────────────

def _inject_openai_sequence(responses: list[str]) -> MagicMock:
    """Mock openai returning *responses* one per call; return the mock client."""
    client = MagicMock()

    def _completion(text: str) -> MagicMock:
        comp = MagicMock()
        comp.choices[0].message.content = text
        comp.usage.prompt_tokens = 60
        comp.usage.completion_tokens = 15
        return comp

    client.chat.completions.create.side_effect = [_completion(r) for r in responses]
    mod = MagicMock()
    mod.OpenAI.return_value = client
    sys.modules["openai"] = mod
    return client


@pytest.fixture(autouse=True)
def _purge_openai():
    yield
    sys.modules.pop("openai", None)


# Required by tests/integration/conftest.py's autouse fixture (it subscribes to a
# 'bus' and writes to 'store_dir'); the _Harness uses its own bus/dir, so these
# exist only to satisfy that fixture and stay otherwise inert.
@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path


# ── Harness ───────────────────────────────────────────────────────────────────

PERSISTED = (
    "planner.plan_created",
    "evaluator.validation_passed",
    "evaluator.validation_failed",
    "executor.job_started",
    "executor.job_completed",
    "executor.job_failed",
    "evaluator.eval_done",
    "planner.llm_call_requested",
    "planner.llm_suggestions_validated",
    "planner.suggestion_applied",
)


class _Harness:
    def __init__(self, tmp_path: Path, threshold: float):
        self.store_dir = tmp_path
        data = tmp_path / "data.csv"
        _write_dataset(data)

        self.bus = EventBus()
        self.store = EventStore(path=tmp_path / "events.jsonl")
        self.state = StateManager(path=tmp_path / "state.json")
        for et in PERSISTED:
            self.bus.subscribe(et, self.store.append)

        self.planner = Planner(bus=self.bus)
        self.evaluator = Evaluator(bus=self.bus)
        self.executor = Executor(
            bus=self.bus, data_path=data,
            adapter=SklearnAdapter(target_col="Churn", cv_folds=5),
        )

        base = self.planner.plan(OBJECTIVE)
        # Override the threshold so we can force the loop to keep failing.
        self.plan = Plan(
            pipeline_id=base.pipeline_id,
            steps=base.steps,
            constraints=PipelineConstraints(max_llm_calls=2, min_auc_threshold=threshold),
            metadata=base.metadata,
        )
        self.evaluator.validate_plan(self.plan)
        result = self.executor.run(self.plan)
        self.result_data = result.data
        self.profile = result.data.get("profile")
        self.report = self.evaluator.evaluate_result(result.data, self.plan)

        self.llm = LLMClient(
            state=self.state, store=self.store,
            pipeline_id=self.plan.pipeline_id, max_llm_calls=2,
        )
        self.validator = ResponseValidator(store=self.store, pipeline_id=self.plan.pipeline_id)

    def run_loop(self):
        return run_correction_loop(
            bus=self.bus, planner=self.planner, evaluator=self.evaluator,
            executor=self.executor, llm_client=self.llm, validator=self.validator,
            plan=self.plan, report=self.report, result_data=self.result_data,
            catalog=CATALOG, profile=self.profile, state=self.state,
            store_dir=self.store_dir,
        )

    def events(self, event_type: str) -> list:
        return [e for e in self.store.get_all() if e.type == event_type]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. A suggestion is applied → a re-evaluation event exists with a re-measured AUC
# ═══════════════════════════════════════════════════════════════════════════════

class TestReEvaluationAfterApply:
    def test_extra_eval_done_after_suggestion(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)   # always FAIL → loop fires
        eval_before = len(h.events("evaluator.eval_done"))  # = 1 (initial)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        outcome = h.run_loop()

        assert outcome.iterations >= 1
        # at least one MORE eval_done than the initial evaluation
        assert len(h.events("evaluator.eval_done")) == eval_before + outcome.iterations

    def test_each_apply_is_backed_by_a_reeval(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()

        types = [e.type for e in h.store.get_all()]
        # suggestion_applied is emitted AFTER the turn's re-evaluation, so each one
        # is preceded by an eval_done (the re-measurement of that iteration).
        for i, t in enumerate(types):
            if t == "planner.suggestion_applied":
                assert "evaluator.eval_done" in types[:i]

    def test_auc_is_recomputed_not_initial(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        initial_auc = h.report.auc
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        outcome = h.run_loop()

        # final AUC is a freshly measured number tied to the enriched plan
        assert outcome.report.auc != initial_auc
        eval_aucs = [e.payload["auc"] for e in h.events("evaluator.eval_done")]
        assert outcome.report.auc == pytest.approx(eval_aucs[-1])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Loop stops at the 2nd LLM call (cap of 2 enforced)
# ═══════════════════════════════════════════════════════════════════════════════

class TestStopsAtSecondCall:
    def test_exactly_two_calls_consumed(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)   # never reaches threshold
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        outcome = h.run_loop()

        assert outcome.llm_calls == 2
        assert h.llm.remaining_calls() == 0
        assert h.state.get_pipeline_state(h.plan.pipeline_id)["llm_calls_made"] == 2

    def test_no_third_llm_call_logged(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()
        assert len(h.events("llm.call_logged")) == 2

    def test_two_iterations_two_reexecutions(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        outcome = h.run_loop()
        # initial run + 2 loop re-trainings = 3 job_started
        assert outcome.iterations == 2
        assert len(h.events("executor.job_started")) == 3


# ═══════════════════════════════════════════════════════════════════════════════
# 3. The enriched plan is RE-VALIDATED before re-training
# ═══════════════════════════════════════════════════════════════════════════════

class TestRevalidationBeforeRetrain:
    def test_one_validation_per_retrain(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()

        types = [e.type for e in h.store.get_all()]
        # one validation_passed for the initial plan + one per loop iteration,
        # matching the number of job_started (initial + each re-train).
        assert types.count("evaluator.validation_passed") == 3
        assert types.count("executor.job_started") == 3

    def test_no_reexecution_bypasses_evaluator(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()
        types = [e.type for e in h.store.get_all()]
        # Each loop job_started (index 1 and 2) must be preceded by a fresh
        # validation_passed since the previous job_started.
        job_idxs = [i for i, t in enumerate(types) if t == "executor.job_started"]
        for prev, cur in zip(job_idxs, job_idxs[1:]):
            assert "evaluator.validation_passed" in types[prev + 1:cur]


# ═══════════════════════════════════════════════════════════════════════════════
# 4a. Stop (post-call) when the LLM proposes nothing new
# ═══════════════════════════════════════════════════════════════════════════════

class TestStopWhenNothingNew:
    def test_repeated_suggestion_stops_after_one_reexec(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        # turn 2 repeats turn 1's suggestion → filtered out of the turn catalog →
        # validated set empty → stop, but the 2nd call was already consumed.
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["xgboost_model"])])
        outcome = h.run_loop()

        assert outcome.iterations == 1            # only one re-execution
        assert outcome.llm_calls == 2             # but the 2nd call WAS consumed
        assert h.state.get_pipeline_state(h.plan.pipeline_id)["llm_calls_made"] == 2
        # one initial + one loop re-train
        assert len(h.events("executor.job_started")) == 2

    def test_empty_suggestion_stops(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps([]), json.dumps([])])
        outcome = h.run_loop()
        assert outcome.iterations == 0
        # first call consumed, returned nothing → immediate stop
        assert outcome.llm_calls == 1


# ═══════════════════════════════════════════════════════════════════════════════
# 4b. 2nd call excludes tried suggestions AND sees the NEW AUC
# ═══════════════════════════════════════════════════════════════════════════════

class TestSecondCallContext:
    def test_second_prompt_excludes_tried_and_uses_new_auc(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        client = _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                          json.dumps(["log_transform_skewed_features"])])
        h.run_loop()

        prompts = [
            c.kwargs["messages"][0]["content"]
            for c in client.chat.completions.create.call_args_list
        ]
        assert len(prompts) == 2
        first, second = prompts

        # tried suggestion is gone from the 2nd catalog
        assert "xgboost_model" in first
        assert "xgboost_model" not in second
        assert "log_transform_skewed_features" in second

        # the 2nd prompt carries the AUC re-measured AFTER turn 1 (the loop's new
        # state), i.e. the 2nd eval_done's value — not a stale/initial constant.
        auc_after_turn1 = h.events("evaluator.eval_done")[1].payload["auc"]
        assert f"{auc_after_turn1:.4f}" in second


# ═══════════════════════════════════════════════════════════════════════════════
# 5. suggestion_applied payload carries the measured effect (auc_after / delta)
# ═══════════════════════════════════════════════════════════════════════════════

class TestSuggestionAppliedPayload:
    def test_payload_carries_before_and_after(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()

        applied = h.events("planner.suggestion_applied")
        assert applied, "expected at least one suggestion_applied event"
        first = applied[0].payload
        assert "xgboost_model" in first["applied_now"]
        assert first["auc_before"] == pytest.approx(h.report.auc)
        assert first["threshold"] == 0.999
        # the measured effect is in the payload itself — no need to chase eval_done
        assert "auc_after" in first
        assert first["delta_auc"] == pytest.approx(first["auc_after"] - first["auc_before"])
        assert first["passed"] == (first["auc_after"] >= first["threshold"])

    def test_auc_after_matches_iteration_eval_done(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()

        # auc_after equals the eval_done measured just before this event
        all_events = h.store.get_all()
        idx = next(i for i, e in enumerate(all_events)
                   if e.type == "planner.suggestion_applied")
        prev_eval = next(e for e in reversed(all_events[:idx])
                         if e.type == "evaluator.eval_done")
        assert all_events[idx].payload["auc_after"] == pytest.approx(prev_eval.payload["auc"])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Final report persisted to state (loop path), preserving llm_calls_made
# ═══════════════════════════════════════════════════════════════════════════════

class TestFinalStatePersisted:
    def test_loop_writes_complete_model_card(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        outcome = h.run_loop()

        card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
        assert {"verdict", "reason", "auc_cv", "auc_test", "llm_calls", "suggestions_appliquees"} <= set(card)
        assert card["auc_cv"] == pytest.approx(outcome.report.auc)
        assert card["llm_calls"] == outcome.llm_calls
        assert card["suggestions_appliquees"] == outcome.applied

    def test_state_has_full_report(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        outcome = h.run_loop()

        st = h.state.get_pipeline_state(h.plan.pipeline_id)
        assert st["status"] == "completed"
        assert st["best_model"] is not None
        assert st["models"], "models dict should be persisted"
        assert st["eval_status"] == outcome.report.status.value
        assert st["auc"] == pytest.approx(outcome.report.auc)
        # budget counter preserved (not clobbered by the report write)
        assert st["llm_calls_made"] == outcome.llm_calls

    def test_models_shape_matches_act1_format(self, tmp_path):
        h = _Harness(tmp_path, threshold=0.999)
        _inject_openai_sequence([json.dumps(["xgboost_model"]),
                                 json.dumps(["log_transform_skewed_features"])])
        h.run_loop()
        st = h.state.get_pipeline_state(h.plan.pipeline_id)
        for name, metrics in st["models"].items():
            assert set(metrics) == {"auc", "log_loss"}
