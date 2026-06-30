"""Smoke + agrégation du banc de validation (scripts/run_validation.py).

On ne ré-exécute pas les 20 runs ici (couvert par le run du banc) : on vérifie
que chaque BRIQUE du banc fonctionne et que l'agrégation calcule correctement les
métriques face aux cibles du dossier §6.4.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.run_validation as v


@pytest.fixture
def bus():
    from bus.event_bus import EventBus
    return EventBus()


@pytest.fixture
def store_dir(tmp_path) -> Path:
    return tmp_path


class TestRunBricks:
    def test_nominal_completes_pass(self, tmp_path):
        p = v.make_learnable(tmp_path / "data.csv", n=300, seed=7)
        r = v.run_deterministic("A_nominal", 7, p, tmp_path)
        assert r.completed is True
        assert r.technical_failure is False
        assert r.business_status == "PASS"
        assert r.planning_latency_s > 0 and r.e2e_latency_s > 0

    def test_dirty_completes_without_technical_failure(self, tmp_path):
        p = v.make_dirty(tmp_path / "data.csv", seed=101, n=300)
        r = v.run_deterministic("B_dirty", 101, p, tmp_path)
        assert r.completed is True
        assert r.technical_failure is False
        assert r.business_status in ("PASS", "FAIL")

    def test_drift_run_flags_drift_and_completes(self, tmp_path):
        snap = v.make_drift(tmp_path / "data.csv", seed=201, store_dir=tmp_path, n=300)
        r = v.run_deterministic("C_drift", 201, tmp_path / "data.csv", tmp_path,
                                drift_snapshot=snap)
        assert r.completed is True
        assert r.drift_detected is True
        assert r.drift_features  # au moins une feature dérivée

    def test_llm_circles_rescued_and_rejects_out_of_catalog(self, tmp_path):
        v.make_circles(tmp_path / "data.csv", n=300, seed=11)
        r = v.run_llm("D_circles", 11, tmp_path / "data.csv", tmp_path,
                      mock_responses=[json.dumps(["xgboost_model", "svm_rbf"])],
                      injected_nonconforming=["svm_rbf"])
        assert r.completed is True
        assert r.business_status == "PASS"      # xgboost rattrape les cercles
        assert "svm_rbf" in r.rejected_suggestions
        assert r.llm_cost_usd > 0               # coût (mock) enregistré

    def test_llm_noise_all_rejected_business_fail(self, tmp_path):
        v.make_noise(tmp_path / "data.csv", seed=301)
        nonconf = ["XGBOOST_MODEL", v._TYPO, "", "neural_net"]
        r = v.run_llm("D_noise", 301, tmp_path / "data.csv", tmp_path,
                      mock_responses=[json.dumps(nonconf)], injected_nonconforming=nonconf)
        assert r.completed is True
        assert r.business_status == "FAIL"
        assert v._count_rejected(r) == len(nonconf)   # 100 % rejetées


class TestAggregation:
    def _record(self, **kw):
        base = dict(
            run_id="x", category="A", seed=1, deterministic=True, completed=True,
            technical_failure=False, business_status="PASS",
            planning_latency_s=0.003, e2e_latency_s=1.5, llm_calls=0, llm_cost_usd=0.0,
        )
        base.update(kw)
        return v.RunRecord(**base)

    def test_success_rate_counts_completed_not_pass(self):
        records = [self._record(business_status="PASS"),
                   self._record(business_status="FAIL")]  # FAIL métier = run réussi
        res = v.ResilienceOutcome("FAIL", True, False, Path("."), "p")
        diag = {"replay_exec_ms": 1.0, "failure_step": "clean",
                "failure_cause": "colonne cible absente", "human_diagnosis_target_min": 5}
        m = v.aggregate(records, res, diag)
        assert m["success_rate"]["value"] == 1.0    # 2/2 complétés
        assert m["success_rate"]["passed"] is True

    def test_rejection_rate_100_percent(self):
        records = [self._record(deterministic=False, llm_cost_usd=0.0005,
                                injected_nonconforming=["svm_rbf", "bad"],
                                rejected_suggestions=["svm_rbf", "bad"])]
        res = v.ResilienceOutcome("FAIL", True, False, Path("."), "p")
        diag = {"replay_exec_ms": 1.0, "failure_step": "clean",
                "failure_cause": "x", "human_diagnosis_target_min": 5}
        m = v.aggregate(records, res, diag)
        assert m["rejection_rate"]["value"] == 1.0

    def test_cost_is_labelled_estimation(self):
        records = [self._record(deterministic=False, llm_cost_usd=0.0005)]
        res = v.ResilienceOutcome("FAIL", True, False, Path("."), "p")
        diag = {"replay_exec_ms": 1.0, "failure_step": "s",
                "failure_cause": "c", "human_diagnosis_target_min": 5}
        m = v.aggregate(records, res, diag)
        cost = m["llm_cost_per_pipeline_usd"]
        assert cost["type"] == "estimation"
        assert cost["cost_basis"] == "mock"
        assert cost["real_cost_usd"] is None
        assert cost["passed"] is None     # non comparée comme une mesure
