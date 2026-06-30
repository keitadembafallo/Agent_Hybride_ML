"""Tests d'intégration — injection de dérive + diagnostic par replay.

(d) l'injection de dérive produit bien un evaluator.drift_detected PERSISTÉ ;
(e) le replay signale la dérive avec la bonne feature et la bonne valeur ;
+   la dérive n'est PAS classée comme défaillance technique.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from memory.event_store import EventStore
from memory.replay import replay_pipeline
from scripts.inject_drift import DRIFTED_FEATURE, inject_drift


# conftest.py définit un autouse _auto_persist_state(bus, store_dir) : fixtures
# inertes pour satisfaire la dépendance sans effet de bord.
@pytest.fixture
def bus():
    from bus.event_bus import EventBus

    return EventBus()


@pytest.fixture
def store_dir(tmp_path) -> Path:
    return tmp_path


class TestDriftInjectionAndReplay:
    @pytest.fixture
    def outcome(self, tmp_path):
        return inject_drift(store_dir=tmp_path / "drift", fresh=True)

    # ── (d) evaluator.drift_detected persisté ───────────────────────────────
    def test_report_flags_drift(self, outcome):
        assert outcome.report.computed is True
        assert outcome.report.drifted_features == [DRIFTED_FEATURE]

    def test_drift_event_persisted(self, outcome):
        events_path = outcome.store_dir / "events.jsonl"
        assert events_path.exists()
        store = EventStore(path=events_path)
        drift = [e for e in store.replay(outcome.pipeline_id)
                 if e.type == "evaluator.drift_detected"]
        assert len(drift) == 1

    def test_drift_event_payload(self, outcome):
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        drift = next(e for e in store.replay(outcome.pipeline_id)
                     if e.type == "evaluator.drift_detected")
        assert drift.payload["features"] == [DRIFTED_FEATURE]
        assert drift.payload["max_psi"] > 0.2

    def test_no_halt_event_by_default(self, outcome):
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        halts = [e for e in store.replay(outcome.pipeline_id)
                 if e.type == "evaluator.drift_halt"]
        assert halts == []

    # ── (e) le replay signale la dérive correctement ────────────────────────
    def test_replay_flags_drift_feature(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert rr.drift is not None
        assert rr.drift.features == [DRIFTED_FEATURE]

    def test_replay_drift_value_matches_report(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        expected = outcome.report.per_feature[DRIFTED_FEATURE]
        assert rr.drift.psi[DRIFTED_FEATURE] == pytest.approx(expected)

    def test_replay_text_shows_drift(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert "DÉRIVE" in rr.text
        assert DRIFTED_FEATURE in rr.text

    def test_drift_not_technical_failure(self, outcome):
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert rr.has_technical_failure is False
        assert rr.failure is None

    # ── Capacité de suspension (opt-in) ─────────────────────────────────────
    def test_halt_on_drift_emits_halt(self, tmp_path):
        outcome = inject_drift(store_dir=tmp_path / "drift_halt", fresh=True,
                               halt_on_drift=True)
        assert outcome.report.halted is True
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        halts = [e for e in store.replay(outcome.pipeline_id)
                 if e.type == "evaluator.drift_halt"]
        assert len(halts) == 1
        # Le replay le présente comme arrêt préventif, pas comme une panne.
        rr = replay_pipeline(outcome.pipeline_id, outcome.store_dir)
        assert rr.preventive_halt is True
        assert rr.has_technical_failure is False
