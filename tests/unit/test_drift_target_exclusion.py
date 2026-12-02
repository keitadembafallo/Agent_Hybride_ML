"""Exclusion de la colonne cible de la détection de dérive (tâche #11).

La cible du run (``target_col``) n'est jamais comparée par le PSI, ni dans la
référence ni dans le jeu courant, quelle que soit la tâche (binaire,
multi-classes, régression) et quel que soit son nom. Passée explicitement dans
la liste surveillée, elle est retirée avec un avertissement, sans plantage.
Les vraies features gardent exactement le même comportement.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from bus.event_bus import Event, EventBus
from evaluator.evaluator import (
    DRIFT_THRESHOLD,
    Evaluator,
    build_reference_snapshot,
)

FEATURES = ["Feature_A", "Feature_B"]
N = 2000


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


def _features(rng: np.random.Generator, *, drifted: bool) -> pd.DataFrame:
    """Feature_A dérive nettement dans le jeu courant, Feature_B reste stable."""
    return pd.DataFrame({
        "Feature_A": rng.normal(2.5, 1.8, N) if drifted else rng.normal(0.0, 1.0, N),
        "Feature_B": rng.normal(5.0, 2.0, N),
    })


def _binary_frames(target: str = "Churn") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cible texte Yes/No : ~10 % de Yes en référence, ~90 % dans le courant."""
    rng = np.random.default_rng(7)
    ref = _features(rng, drifted=False)
    ref[target] = np.where(rng.uniform(0, 1, N) < 0.1, "Yes", "No")
    cur = _features(np.random.default_rng(21), drifted=True)
    cur[target] = np.where(rng.uniform(0, 1, N) < 0.9, "Yes", "No")
    return ref, cur


def _regression_frames(target: str = "Montant") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cible continue fortement décalée (x3 + 500) entre référence et courant."""
    rng = np.random.default_rng(7)
    ref = _features(rng, drifted=False)
    ref[target] = rng.normal(100.0, 20.0, N)
    cur = _features(np.random.default_rng(21), drifted=True)
    cur[target] = rng.normal(100.0, 20.0, N) * 3 + 500
    return ref, cur


def _multiclass_frames(target: str = "Categorie") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cible numérique à 5 classes dont la répartition bascule."""
    rng = np.random.default_rng(7)
    ref = _features(rng, drifted=False)
    ref[target] = rng.choice(5, size=N, p=[0.6, 0.1, 0.1, 0.1, 0.1])
    cur = _features(np.random.default_rng(21), drifted=True)
    cur[target] = rng.choice(5, size=N, p=[0.1, 0.1, 0.1, 0.1, 0.6])
    return ref, cur


def _assert_target_absent(report, events, snapshot, target):
    assert target not in snapshot["features"]
    assert target not in snapshot["excluded_features"]
    assert target not in report.per_feature
    assert target not in report.drifted_features
    assert target not in report.excluded_features
    assert target not in report.missing_features
    assert report.max_feature != target
    for e in events:
        assert target not in e.payload["features"]
        assert target not in e.payload["psi"]


def _assert_feature_still_flagged(report, events):
    assert report.drifted_features == ["Feature_A"]
    assert report.per_feature["Feature_A"] > DRIFT_THRESHOLD
    assert report.per_feature["Feature_B"] < DRIFT_THRESHOLD
    assert len(events) == 1
    assert events[0].payload["features"] == ["Feature_A"]


# ═══════════════════════════════════════════════════════════════════════════
# Cible qui dérive fortement : jamais signalée, la vraie feature l'est toujours
# ═══════════════════════════════════════════════════════════════════════════

class TestTargetNeverCompared:
    def test_regression_target_drift_not_flagged(self, bus, evaluator):
        ref, cur = _regression_frames()
        events = _collect(bus, "evaluator.drift_detected")
        snap = build_reference_snapshot(ref, target_col="Montant")
        report = evaluator.detect_drift(cur, snap, "pipe-r", target_col="Montant")
        _assert_target_absent(report, events, snap, "Montant")
        _assert_feature_still_flagged(report, events)

    def test_regression_control_target_would_be_flagged(self, evaluator):
        # Contrôle : sans target_col, la cible continue serait bien comparée
        # et signalée — le test ci-dessus exerce donc un vrai cas.
        ref, cur = _regression_frames()
        snap = build_reference_snapshot(ref)
        report = evaluator.detect_drift(cur, snap, "pipe-r")
        assert "Montant" in report.drifted_features

    def test_multiclass_target_drift_not_flagged(self, bus, evaluator):
        ref, cur = _multiclass_frames()
        events = _collect(bus, "evaluator.drift_detected")
        snap = build_reference_snapshot(ref, target_col="Categorie")
        report = evaluator.detect_drift(cur, snap, "pipe-m", target_col="Categorie")
        _assert_target_absent(report, events, snap, "Categorie")
        _assert_feature_still_flagged(report, events)

    def test_binary_text_target_drift_not_flagged(self, bus, evaluator):
        ref, cur = _binary_frames()
        events = _collect(bus, "evaluator.drift_detected")
        snap = build_reference_snapshot(ref, target_col="Churn")
        report = evaluator.detect_drift(cur, snap, "pipe-b", target_col="Churn")
        _assert_target_absent(report, events, snap, "Churn")
        _assert_feature_still_flagged(report, events)

    def test_old_snapshot_containing_target_is_filtered_silently(self, bus, evaluator):
        # Snapshot construit SANS target_col : il contient la cible de régression.
        ref, cur = _regression_frames()
        snap = build_reference_snapshot(ref)
        assert "Montant" in snap["features"]
        events = _collect(bus, "evaluator.drift_detected")
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # aucun avertissement attendu
            report = evaluator.detect_drift(cur, snap, "pipe-r", target_col="Montant")
        assert "Montant" not in report.per_feature
        _assert_feature_still_flagged(report, events)


# ═══════════════════════════════════════════════════════════════════════════
# Cible passée explicitement : retirée avec un avertissement, sans plantage
# ═══════════════════════════════════════════════════════════════════════════

class TestExplicitTargetIgnoredWithWarning:
    def test_snapshot_warns_and_drops_text_target(self):
        ref, _ = _binary_frames()
        with pytest.warns(UserWarning, match="cible 'Churn'"):
            snap = build_reference_snapshot(
                ref, continuous_cols=FEATURES + ["Churn"], target_col="Churn")
        assert sorted(snap["features"]) == FEATURES
        assert "Churn" not in snap["excluded_features"]

    def test_detect_drift_warns_and_drops_target(self, bus, evaluator):
        ref, cur = _regression_frames()
        snap = build_reference_snapshot(ref)          # contient Montant
        events = _collect(bus, "evaluator.drift_detected")
        with pytest.warns(UserWarning, match="cible 'Montant'"):
            report = evaluator.detect_drift(
                cur, snap, "pipe-r",
                continuous_cols=FEATURES + ["Montant"], target_col="Montant")
        assert "Montant" not in report.per_feature
        _assert_feature_still_flagged(report, events)

    def test_explicit_text_target_does_not_crash_detect_drift(self, bus, evaluator):
        ref, cur = _binary_frames()
        snap = build_reference_snapshot(ref, continuous_cols=FEATURES)
        events = _collect(bus, "evaluator.drift_detected")
        with pytest.warns(UserWarning, match="cible 'Churn'"):
            report = evaluator.detect_drift(
                cur, snap, "pipe-b",
                continuous_cols=FEATURES + ["Churn"], target_col="Churn")
        assert "Churn" not in report.excluded_features
        _assert_feature_still_flagged(report, events)


# ═══════════════════════════════════════════════════════════════════════════
# Nom de cible personnalisé (équivalent --target Fraude)
# ═══════════════════════════════════════════════════════════════════════════

class TestCustomTargetName:
    def test_custom_target_excluded_and_churn_still_monitored(self, bus, evaluator):
        ref, cur = _regression_frames(target="Fraude")
        # Churn est ici une simple feature numérique : elle reste surveillée.
        ref["Churn"] = np.random.default_rng(3).normal(0.0, 1.0, N)
        cur["Churn"] = np.random.default_rng(4).normal(0.0, 1.0, N)
        events = _collect(bus, "evaluator.drift_detected")
        snap = build_reference_snapshot(ref, target_col="Fraude")
        report = evaluator.detect_drift(cur, snap, "pipe-f", target_col="Fraude")
        _assert_target_absent(report, events, snap, "Fraude")
        assert "Churn" in snap["features"]
        assert "Churn" in report.per_feature
        _assert_feature_still_flagged(report, events)


# ═══════════════════════════════════════════════════════════════════════════
# Features continues : comportement strictement identique
# ═══════════════════════════════════════════════════════════════════════════

class TestFeaturesUnchanged:
    def test_same_psi_and_events_with_or_without_target_col(self):
        ref, cur = _binary_frames()
        outputs = []
        for kwargs in ({}, {"target_col": "Churn"}):
            bus = EventBus()
            events = _collect(bus, "evaluator.drift_detected", "evaluator.drift_halt")
            snap = build_reference_snapshot(ref, continuous_cols=FEATURES, **kwargs)
            report = Evaluator(bus=bus).detect_drift(
                cur, snap, "pipe-x", continuous_cols=FEATURES,
                halt_on_drift=True, **kwargs)
            snap.pop("created_at")
            outputs.append((snap, report, [(e.type, e.payload) for e in events]))
        (snap0, rep0, ev0), (snap1, rep1, ev1) = outputs
        assert snap0 == snap1
        assert rep0 == rep1
        assert ev0 == ev1
