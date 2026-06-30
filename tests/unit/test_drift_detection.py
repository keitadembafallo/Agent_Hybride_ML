"""Tests unitaires de Evaluator.detect_drift (déclenché en amont de l'entraînement).

Politique par défaut : ALERTER & CONTINUER. Capacité optionnelle de SUSPENSION
(halt_on_drift=True) émettant un événement DISTINCT evaluator.drift_halt.
Premier run / référence absente : aucun crash, aucun PSI fabriqué, aucun event.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bus.event_bus import Event, EventBus
from evaluator.evaluator import (
    DRIFT_THRESHOLD,
    Evaluator,
    build_reference_snapshot,
)


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def evaluator(bus) -> Evaluator:
    return Evaluator(bus=bus)


def _collect(bus: EventBus, *types: str) -> list[Event]:
    got: list[Event] = []
    for t in types:
        bus.subscribe(t, got.append)
    return got


@pytest.fixture
def reference() -> dict:
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "Feature_A": rng.normal(0.0, 1.0, 2000),
        "Feature_B": rng.normal(5.0, 2.0, 2000),
    })
    return build_reference_snapshot(df, ["Feature_A", "Feature_B"])


def _stable_df() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "Feature_A": rng.normal(0.0, 1.0, 2000),
        "Feature_B": rng.normal(5.0, 2.0, 2000),
    })


def _drifted_df() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    return pd.DataFrame({
        "Feature_A": rng.normal(2.5, 1.8, 2000),   # dérive nette
        "Feature_B": rng.normal(5.0, 2.0, 2000),   # stable
    })


# ═══════════════════════════════════════════════════════════════════════════
# Référence absente — premier run
# ═══════════════════════════════════════════════════════════════════════════

class TestNoReference:
    def test_none_reference_does_not_crash(self, evaluator):
        report = evaluator.detect_drift(_drifted_df(), None, "pipe-x")
        assert report.computed is False
        assert report.reason == "no_reference"

    def test_empty_reference_no_event(self, bus, evaluator):
        events = _collect(bus, "evaluator.drift_detected", "evaluator.drift_halt")
        evaluator.detect_drift(_drifted_df(), {"features": {}}, "pipe-x")
        assert events == []

    def test_no_psi_fabricated(self, evaluator):
        report = evaluator.detect_drift(_drifted_df(), None, "pipe-x")
        assert report.per_feature == {}
        assert report.max_psi is None


# ═══════════════════════════════════════════════════════════════════════════
# Dérive détectée — alerter & continuer (défaut)
# ═══════════════════════════════════════════════════════════════════════════

class TestDriftAlert:
    def test_drift_event_emitted(self, bus, evaluator, reference):
        events = _collect(bus, "evaluator.drift_detected")
        evaluator.detect_drift(_drifted_df(), reference, "pipe-d",
                               continuous_cols=["Feature_A", "Feature_B"])
        assert len(events) == 1

    def test_only_drifted_feature_flagged(self, evaluator, reference):
        report = evaluator.detect_drift(_drifted_df(), reference, "pipe-d",
                                        continuous_cols=["Feature_A", "Feature_B"])
        assert report.drifted_features == ["Feature_A"]
        assert report.per_feature["Feature_A"] > DRIFT_THRESHOLD
        assert report.per_feature["Feature_B"] < DRIFT_THRESHOLD

    def test_event_payload_contents(self, bus, evaluator, reference):
        events = _collect(bus, "evaluator.drift_detected")
        evaluator.detect_drift(_drifted_df(), reference, "pipe-d",
                               continuous_cols=["Feature_A", "Feature_B"])
        p = events[0].payload
        assert p["pipeline_id"] == "pipe-d"
        assert p["features"] == ["Feature_A"]
        assert p["max_feature"] == "Feature_A"
        assert p["threshold"] == DRIFT_THRESHOLD
        assert p["psi"]["Feature_A"] > DRIFT_THRESHOLD

    def test_no_halt_event_by_default(self, bus, evaluator, reference):
        halts = _collect(bus, "evaluator.drift_halt")
        report = evaluator.detect_drift(_drifted_df(), reference, "pipe-d",
                                        continuous_cols=["Feature_A", "Feature_B"])
        assert halts == []
        assert report.halted is False


class TestNoDrift:
    def test_stable_data_no_event(self, bus, evaluator, reference):
        events = _collect(bus, "evaluator.drift_detected")
        report = evaluator.detect_drift(_stable_df(), reference, "pipe-s",
                                        continuous_cols=["Feature_A", "Feature_B"])
        assert events == []
        assert report.computed is True
        assert report.drifted_features == []
        assert report.max_psi < DRIFT_THRESHOLD


# ═══════════════════════════════════════════════════════════════════════════
# Suspension optionnelle — halt_on_drift=True émet drift_halt (succès garde-fou)
# ═══════════════════════════════════════════════════════════════════════════

class TestHaltOnDrift:
    def test_halt_event_emitted_on_severe_drift(self, bus, evaluator, reference):
        detected = _collect(bus, "evaluator.drift_detected")
        halts = _collect(bus, "evaluator.drift_halt")
        report = evaluator.detect_drift(
            _drifted_df(), reference, "pipe-h",
            continuous_cols=["Feature_A", "Feature_B"],
            halt_on_drift=True, halt_threshold=0.3,
        )
        assert len(detected) == 1     # l'alerte est aussi émise
        assert len(halts) == 1        # + l'arrêt préventif distinct
        assert report.halted is True
        assert report.reason == "drift_halt"

    def test_halt_payload_distinct(self, bus, evaluator, reference):
        halts = _collect(bus, "evaluator.drift_halt")
        evaluator.detect_drift(
            _drifted_df(), reference, "pipe-h",
            continuous_cols=["Feature_A", "Feature_B"],
            halt_on_drift=True, halt_threshold=0.3,
        )
        p = halts[0].payload
        assert p["features"] == ["Feature_A"]
        assert p["halt_threshold"] == 0.3
        assert p["max_psi"] >= 0.3

    def test_no_halt_when_below_halt_threshold(self, bus, evaluator, reference):
        # Seuil de halt très élevé → alerte mais pas d'arrêt.
        halts = _collect(bus, "evaluator.drift_halt")
        report = evaluator.detect_drift(
            _drifted_df(), reference, "pipe-h",
            continuous_cols=["Feature_A", "Feature_B"],
            halt_on_drift=True, halt_threshold=99.0,
        )
        assert halts == []
        assert report.halted is False


# ═══════════════════════════════════════════════════════════════════════════
# Features manquantes / exclues
# ═══════════════════════════════════════════════════════════════════════════

class TestMissingFeatures:
    def test_feature_absent_from_current_is_missing(self, evaluator, reference):
        df = _drifted_df().drop(columns=["Feature_B"])
        report = evaluator.detect_drift(df, reference, "pipe-m",
                                        continuous_cols=["Feature_A", "Feature_B"])
        assert "Feature_B" in report.missing_features
        assert "Feature_A" in report.per_feature
