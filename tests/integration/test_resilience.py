"""Test de résilience — coupure LLM (dossier §6.4 : « Oui, binaire »).

Quand le client LLM lève une exception réseau, le pipeline doit :
  • se terminer en mode déterministe SANS tenter la correction ;
  • conclure proprement (FAIL métier si l'AUC est sous le seuil) ;
  • NE PAS crasher ;
  • émettre un événement traçant l'indisponibilité (llm.unavailable).

La résilience est une PROPRIÉTÉ DE L'AGENT : le garde-fou vit dans
main.run_correction_loop, démontrable hors du banc.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from memory.event_store import EventStore
from scripts.run_validation import run_resilience


@pytest.fixture
def bus():
    from bus.event_bus import EventBus
    return EventBus()


@pytest.fixture
def store_dir(tmp_path) -> Path:
    return tmp_path


class TestResilience:
    @pytest.fixture
    def outcome(self, tmp_path):
        return run_resilience(tmp_path / "resil")

    def test_does_not_crash(self, outcome):
        assert outcome.crashed is False

    def test_concludes_business_fail(self, outcome):
        # AUC sous le seuil + LLM coupé → pas de rattrapage → FAIL métier propre.
        assert outcome.business_status == "FAIL"

    def test_emits_llm_unavailable(self, outcome):
        assert outcome.llm_unavailable_emitted is True

    def test_event_persisted_with_fallback(self, outcome):
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        events = [e for e in store.get_all() if e.type == "llm.unavailable"]
        assert len(events) == 1
        payload = events[0].payload
        assert payload["stage"] == "enhance"
        assert payload["fallback"] == "deterministic"
        assert "ConnectionError" in payload["error"]

    def test_no_correction_attempted(self, outcome):
        # Aucune ré-exécution ni suggestion appliquée après la coupure.
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        applied = [e for e in store.get_all() if e.type == "planner.suggestion_applied"]
        assert applied == []

    def test_closure_event_follows_outage(self, outcome):
        # La trace se TERMINE sur une issue métier (FAIL), pas sur la panne :
        # pipeline.concluded est émis APRÈS llm.unavailable.
        store = EventStore(path=outcome.store_dir / "events.jsonl")
        types = [e.type for e in store.get_all()]
        assert "pipeline.concluded" in types
        assert types.index("pipeline.concluded") > types.index("llm.unavailable")

        concluded = next(e for e in store.get_all() if e.type == "pipeline.concluded")
        assert concluded.payload["business_status"] == "FAIL"
        assert concluded.payload["reason"] == "llm_unavailable_fallback"
