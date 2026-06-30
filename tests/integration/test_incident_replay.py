"""Tests d'intégration — injection d'incident + diagnostic par replay.

(a) replay sur un pipeline réussi (l'acte 2 réel) reconstruit la séquence
    complète et ne signale AUCUNE défaillance technique ;
(b) replay sur le pipeline d'incident signale le point de défaillance avec la
    bonne étape (clean) et la bonne cause (colonne cible « Churn » absente) ;
(c) l'injection d'incident produit bien un executor.job_failed PERSISTÉ dans la
    trace, avec l'étape et le message d'erreur dans le payload.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory.event_store import EventStore
from memory.replay import replay_pipeline
from scripts.inject_incident import inject_incident

ROOT = Path(__file__).resolve().parents[2]
ACT2_DIR = ROOT / "runs" / "act2"


# conftest.py définit un autouse _auto_persist_state(bus, store_dir) : on fournit
# des fixtures inertes pour satisfaire cette dépendance sans effet de bord.
@pytest.fixture
def bus():
    from bus.event_bus import EventBus

    return EventBus()


@pytest.fixture
def store_dir(tmp_path) -> Path:
    return tmp_path


def _first_pipeline_id(events_path: Path) -> str | None:
    for line in events_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        pid = obj.get("payload", {}).get("pipeline_id")
        if pid:
            return pid
    return None


# ═══════════════════════════════════════════════════════════════════════════
# (a) Pipeline réussi (acte 2 réel) — aucune défaillance technique
# ═══════════════════════════════════════════════════════════════════════════

class TestReplayOnSuccessfulAct2:
    def test_act2_replay_no_technical_failure(self):
        events_path = ACT2_DIR / "events.jsonl"
        if not events_path.exists():
            pytest.skip("runs/act2/events.jsonl absent (lancer run_act2 d'abord)")
        pid = _first_pipeline_id(events_path)
        assert pid is not None

        rr = replay_pipeline(pid, ACT2_DIR)

        # Séquence complète reconstruite, sans défaillance technique.
        assert rr.has_technical_failure is False
        assert rr.failure is None
        assert "aucune défaillance technique" in rr.text
        # Statut métier final PASS (le FAIL initial est une étape, pas une panne).
        assert rr.final_business_status == "PASS"
        assert len(rr.events) >= 5


# ═══════════════════════════════════════════════════════════════════════════
# (b) + (c) Incident « colonne cible manquante »
# ═══════════════════════════════════════════════════════════════════════════

class TestIncidentInjectionAndReplay:
    @pytest.fixture
    def outcome(self, tmp_path):
        return inject_incident(store_dir=tmp_path / "incident", fresh=True)

    # ── (c) executor.job_failed persisté ────────────────────────────────────
    def test_injection_fails(self, outcome):
        assert outcome.success is False
        assert outcome.dropped_column == "Churn"

    def test_job_failed_event_persisted(self, outcome):
        events_path = outcome.store_dir / "events.jsonl"
        assert events_path.exists()
        store = EventStore(path=events_path)
        failed = [e for e in store.replay(outcome.pipeline_id)
                  if e.type == "executor.job_failed"]
        assert len(failed) == 1, "exactly one executor.job_failed expected"

    def test_job_failed_payload_has_step_and_error(self, outcome):
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        failed = next(e for e in store.replay(outcome.pipeline_id)
                      if e.type == "executor.job_failed")
        assert failed.payload["step"] == "clean"
        assert failed.payload["action"] == "impute_and_encode"
        assert "Churn" in failed.payload["error"]

    # ── (b) replay diagnostique le point de défaillance ─────────────────────
    def test_replay_flags_technical_failure(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert rr.has_technical_failure is True
        assert rr.failure is not None

    def test_replay_identifies_correct_step(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert rr.failure.kind == "execution"
        assert rr.failure.step == "clean"
        assert rr.failure.action == "impute_and_encode"

    def test_replay_identifies_correct_cause(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert "Churn" in rr.failure.cause
        assert "absente" in rr.failure.cause
        assert rr.failure.error_type == "SklearnAdapterError"

    def test_replay_text_shows_failure_point(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert "POINT DE DÉFAILLANCE" in rr.text
        assert "clean" in rr.text
        assert "Churn" in rr.text
        assert "aucune défaillance technique" not in rr.text

    def test_replay_business_status_unknown_no_eval(self, outcome):
        # L'échec survient avant l'évaluation → aucun eval_done → statut inconnu.
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert rr.final_business_status == "UNKNOWN"
