"""
Campagne de tests adversariale IGNIS — GARDE-FOUS DE NON-RÉGRESSION.

Chaque test correspond à un point faible identifié (W1..W6) et vérifie désormais
le comportement CORRIGÉ. Un retour du bug fait repasser le test au rouge.

Voir docs/RAPPORT_TESTS.md (§ « Statut des correctifs »).

    pytest tests/campaign -v
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bus.event_bus import EventBus
from evaluator.evaluator import Evaluator, EvalReport, EvalStatus
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Planner

OBJ = "tabular classification pipeline on a churn CSV dataset"

CATALOG = [
    "log_transform_skewed_features", "polynomial_features_degree_2",
    "target_encoding_high_cardinality", "lag_features_time_series",
    "binning_continuous_features", "xgboost_model", "lightgbm_model",
]


def _inject_openai(text: str) -> None:
    mc = MagicMock()
    mc.chat.completions.create.return_value.choices[0].message.content = text
    mc.chat.completions.create.return_value.usage.prompt_tokens = 60
    mc.chat.completions.create.return_value.usage.completion_tokens = 15
    mod = MagicMock()
    mod.OpenAI.return_value = mc
    sys.modules["openai"] = mod


@pytest.fixture(autouse=True)
def _purge_openai():
    yield
    sys.modules.pop("openai", None)


def _fail_report(plan):
    return EvalReport(EvalStatus.FAIL, 0.61, 0.54, 0.68,
                      plan.constraints.min_auc_threshold, plan.pipeline_id)


def _collect(bus, *types):
    got = []
    for t in types:
        bus.subscribe(t, got.append)
    return got


# ═══════════════════════════════════════════════════════════════════════════
# W1 (CORRIGÉ) : une réponse LLM valide mais non-JSON (prose) NE crashe PLUS —
# enhance dégrade gracieusement, trace planner.llm_enhance_error, la boucle
# conclut proprement sans ré-exécuter.
# ═══════════════════════════════════════════════════════════════════════════

class TestW1_MalformedLLMResponseIsGraceful:
    def test_prose_response_does_not_raise_and_is_traced(self, tmp_path):
        bus = EventBus()
        store = EventStore(path=tmp_path / "events.jsonl")
        state = StateManager(path=tmp_path / "state.json")
        planner = Planner(bus=bus)
        plan = planner.plan(OBJ)
        validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)
        llm = LLMClient(state=state, store=store, pipeline_id=plan.pipeline_id,
                        max_llm_calls=2)
        errors = _collect(bus, "planner.llm_enhance_error")
        _inject_openai("Sure! I'd recommend xgboost_model and polynomial features.")

        enhanced = planner.enhance(plan, _fail_report(plan), llm, validator, CATALOG)

        # Plan inchangé (pas d'enrichissements) + événement d'erreur tracé.
        assert enhanced.pipeline_id == plan.pipeline_id
        assert enhanced.metadata.get("enrichments", []) == []
        assert len(errors) == 1
        assert errors[0].payload["stage"] == "validate_response"
        assert errors[0].payload["fallback"] == "deterministic"

    def test_prose_response_concludes_loop_without_reexec(self, tmp_path):
        from main import run_correction_loop
        bus = EventBus()
        store = EventStore(path=tmp_path / "events.jsonl")
        state = StateManager(path=tmp_path / "state.json")
        planner = Planner(bus=bus)
        evaluator = Evaluator(bus=bus)
        plan = planner.plan(OBJ)
        validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)
        llm = LLMClient(state=state, store=store, pipeline_id=plan.pipeline_id,
                        max_llm_calls=2)
        errors = _collect(bus, "planner.llm_enhance_error")
        _inject_openai("I'm sorry, I can't help with that.")

        class _NeverExec:
            def run(self, plan):
                raise AssertionError("l'executor ne doit pas être ré-exécuté")

        # Ne crashe plus : conclusion propre, executor jamais atteint.
        outcome = run_correction_loop(
            bus=bus, planner=planner, evaluator=evaluator, executor=_NeverExec(),
            llm_client=llm, validator=validator, plan=plan,
            report=_fail_report(plan),
            result_data={"models": {}, "best_model": None},
            catalog=CATALOG, state=state,
        )
        assert outcome.iterations == 0
        assert outcome.applied == []
        assert len(errors) == 1


# ═══════════════════════════════════════════════════════════════════════════
# W2 (CORRIGÉ) : StateManager est sûr sous concurrence — 30 écritures
# simultanées, aucune perte, aucune corruption.
# ═══════════════════════════════════════════════════════════════════════════

class TestW2_StateManagerConcurrencySafe:
    def test_concurrent_writers_all_survive(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{}", encoding="utf-8")
        sm = StateManager(path=path)
        errors: list[str] = []
        N = 30

        def worker(i):
            try:
                sm.set_pipeline_state(f"pipe_{i}", {"llm_calls_made": i})
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        data = json.loads(path.read_text(encoding="utf-8"))
        assert errors == []
        assert len(data) == N
        assert all(data[f"pipe_{i}"]["llm_calls_made"] == i for i in range(N))


# ═══════════════════════════════════════════════════════════════════════════
# W3 (CORRIGÉ) : une ligne corrompue n'empêche plus de lire la trace.
# ═══════════════════════════════════════════════════════════════════════════

class TestW3_CorruptedTraceTolerated:
    def _write_trace_with_bad_line(self, path: Path) -> None:
        good = json.dumps({
            "id": "1", "type": "planner.plan_created", "source": "planner",
            "payload": {"pipeline_id": "x"},
            "timestamp": "2026-01-01T00:00:00+00:00",
        })
        good2 = json.dumps({
            "id": "3", "type": "evaluator.eval_done", "source": "evaluator",
            "payload": {"pipeline_id": "x", "status": "PASS"},
            "timestamp": "2026-01-01T00:00:02+00:00",
        })
        path.write_text(good + "\n" + '{"id":"2","type":"executor.job' + "\n"
                        + good2 + "\n", encoding="utf-8")

    def test_get_all_skips_bad_line(self, tmp_path):
        path = tmp_path / "events.jsonl"
        self._write_trace_with_bad_line(path)
        events = EventStore(path=path).get_all()
        assert [e.id for e in events] == ["1", "3"]  # ligne 2 ignorée

    def test_directory_replay_still_tolerates(self, tmp_path):
        from memory.replay import replay_pipeline
        path = tmp_path / "events.jsonl"
        self._write_trace_with_bad_line(path)
        assert replay_pipeline("x", tmp_path) is not None


# ═══════════════════════════════════════════════════════════════════════════
# W4 (CORRIGÉ) : state.json corrompu → lecture tolérante (pas de crash).
# ═══════════════════════════════════════════════════════════════════════════

class TestW4_CorruptedStateTolerated:
    def test_corrupted_state_json_returns_none(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('{"pipe": {"llm_calls', encoding="utf-8")  # tronqué
        sm = StateManager(path=path)
        assert sm.get_pipeline_state("pipe") is None

    def test_set_after_corruption_recovers(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('{"pipe": {"llm_calls', encoding="utf-8")
        sm = StateManager(path=path)
        sm.set_pipeline_state("fresh", {"ok": True})
        assert sm.get_pipeline_state("fresh") == {"ok": True}


# ═══════════════════════════════════════════════════════════════════════════
# W5 (CORRIGÉ) : _is_llm_outage classe par TYPE. Un bug interne nommé comme une
# erreur réseau n'est plus pris pour une coupure ; les vraies erreurs réseau le
# restent.
# ═══════════════════════════════════════════════════════════════════════════

class TestW5_OutageClassificationByType:
    def test_internal_bug_named_like_network_not_misclassified(self):
        from main import _is_llm_outage

        class ConnectionParsingTimeoutBug(Exception):
            """Bug de logique interne — PAS une coupure réseau."""

        assert _is_llm_outage(ConnectionParsingTimeoutBug("boom")) is False

    def test_real_network_errors_still_detected(self):
        from main import _is_llm_outage
        assert _is_llm_outage(ConnectionError("down")) is True
        assert _is_llm_outage(TimeoutError("slow")) is True


# ═══════════════════════════════════════════════════════════════════════════
# W6 (CORRIGÉ) : evaluate_result valide ses entrées avec un message clair.
# ═══════════════════════════════════════════════════════════════════════════

class TestW6_EvaluateResultInputGuard:
    def test_single_class_target_clear_message(self):
        ev = Evaluator(bus=EventBus())
        plan = Planner(bus=EventBus()).plan(OBJ)
        with pytest.raises(ValueError, match="une seule classe"):
            ev.evaluate_result({"y_true": [0, 0, 0, 0],
                                "y_pred_proba": [0.1, 0.2, 0.3, 0.4]}, plan)

    def test_length_mismatch_clear_message(self):
        ev = Evaluator(bus=EventBus())
        plan = Planner(bus=EventBus()).plan(OBJ)
        with pytest.raises(ValueError, match="longueurs différentes"):
            ev.evaluate_result({"y_true": [0, 1, 1],
                                "y_pred_proba": [0.2, 0.8]}, plan)


# ═══════════════════════════════════════════════════════════════════════════
# S1 (FORCE) : le chemin déterministe reste parfaitement reproductible.
# ═══════════════════════════════════════════════════════════════════════════

class TestS1_DeterminismHolds:
    def test_two_runs_identical(self, tmp_path):
        import numpy as np
        import pandas as pd
        from executor.executor import Executor
        from executor.adapters.sklearn_adapter import SklearnAdapter

        rng = np.random.RandomState(0)
        n = 300
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        y = (x1 + 0.5 * x2 + rng.normal(scale=0.3, size=n) > 0).astype(int)
        df = pd.DataFrame({"f1": x1, "f2": x2,
                           "cat": rng.choice(list("abc"), size=n), "Churn": y})
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)

        def run_once():
            bus = EventBus()
            seq: list = []
            for et in ("planner.plan_created", "evaluator.validation_passed",
                       "executor.job_started", "executor.job_completed",
                       "evaluator.eval_done"):
                bus.subscribe(et, lambda e: seq.append((e.type, e.source)))
            planner = Planner(bus=bus)
            ev = Evaluator(bus=bus)
            ex = Executor(bus=bus, data_path=csv,
                          adapter=SklearnAdapter(target_col="Churn", cv_folds=5))
            plan = planner.plan(OBJ)
            ev.validate_plan(plan)
            res = ex.run(plan)
            rep = ev.evaluate_result(res.data, plan)
            return (round(rep.auc, 10), round(rep.f1, 10),
                    round(rep.log_loss, 10), res.data["best_model"], tuple(seq))

        assert run_once() == run_once()
