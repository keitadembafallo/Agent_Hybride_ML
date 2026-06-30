"""Tests unitaires du PSI (Population Stability Index) et du snapshot de référence.

Couvre :
  (a) PSI ≈ 0 quand référence et courant sont identiques ;
  (b) PSI > 0,2 sur deux distributions nettement décalées ;
  (c) gestion des bins vides sans erreur (proportions plancher par epsilon) ;
  + epsilon appliqué sur les comptes → proportions sommant exactement à 1 ;
  + nombre de bins fixe : feature dégénérée EXCLUE (jamais binnée sur moins de bins).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluator.evaluator import (
    DRIFT_THRESHOLD,
    _proportions,
    _quantile_edges,
    build_reference_snapshot,
    compute_psi,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# ═══════════════════════════════════════════════════════════════════════════
# compute_psi — primitif scalaire
# ═══════════════════════════════════════════════════════════════════════════

class TestComputePsi:
    def test_a_identical_distributions_psi_zero(self, rng):
        ref = rng.normal(0, 1, 5000)
        assert compute_psi(ref, ref) == pytest.approx(0.0, abs=1e-9)

    def test_a_identical_sample_near_zero(self, rng):
        ref = rng.normal(0, 1, 5000)
        cur = rng.normal(0, 1, 5000)  # même loi, échantillon différent
        assert compute_psi(ref, cur) < 0.1  # pas de dérive

    def test_b_shifted_distributions_above_threshold(self, rng):
        ref = rng.normal(0, 1, 5000)
        cur = rng.normal(3, 1, 5000)
        psi = compute_psi(ref, cur)
        assert psi > DRIFT_THRESHOLD
        assert psi > 1.0  # décalage net → PSI franchement élevé

    def test_c_empty_bins_no_error(self, rng):
        ref = rng.normal(0, 1, 5000)
        # Courant confiné autour de la médiane → plusieurs bins de référence vides.
        cur = rng.normal(0, 0.02, 2000)
        psi = compute_psi(ref, cur)
        assert np.isfinite(psi)
        assert psi > 0.0  # une concentration extrême est une dérive

    def test_empty_input_raises(self, rng):
        with pytest.raises(ValueError):
            compute_psi(np.array([]), rng.normal(0, 1, 10))

    def test_degenerate_reference_raises(self, rng):
        # Référence constante → bornes de quantiles non strictement croissantes.
        with pytest.raises(ValueError):
            compute_psi(np.ones(100), rng.normal(0, 1, 100))

    def test_n_bins_respected(self, rng):
        # 10 bins → 11 bornes ; valeur symétrique non nulle attendue pour un shift.
        ref = rng.normal(0, 1, 4000)
        cur = rng.normal(1, 1, 4000)
        assert compute_psi(ref, cur, n_bins=10) > 0.0


# ═══════════════════════════════════════════════════════════════════════════
# epsilon : proportions sommant exactement à 1
# ═══════════════════════════════════════════════════════════════════════════

class TestProportions:
    def test_sum_to_one_normal(self, rng):
        ref = rng.normal(0, 1, 3000)
        edges = _quantile_edges(ref, 10)
        p = _proportions(ref, edges, 10)
        assert p.sum() == pytest.approx(1.0, abs=1e-12)

    def test_sum_to_one_with_empty_bins(self, rng):
        ref = rng.normal(0, 1, 3000)
        edges = _quantile_edges(ref, 10)
        cur = rng.normal(0, 0.01, 500)  # bins extrêmes vides
        p = _proportions(cur, edges, 10)
        assert p.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(p > 0.0)  # epsilon → aucune proportion nulle

    def test_length_equals_n_bins(self, rng):
        ref = rng.normal(0, 1, 1000)
        edges = _quantile_edges(ref, 10)
        assert _proportions(ref, edges, 10).shape == (10,)


# ═══════════════════════════════════════════════════════════════════════════
# build_reference_snapshot — léger, exclusion des features dégénérées
# ═══════════════════════════════════════════════════════════════════════════

class TestBuildReferenceSnapshot:
    def test_snapshot_structure(self, rng):
        df = pd.DataFrame({"A": rng.normal(0, 1, 500), "B": rng.normal(5, 2, 500)})
        snap = build_reference_snapshot(df, ["A", "B"], n_bins=10)
        assert set(snap["features"]) == {"A", "B"}
        for feat in snap["features"].values():
            assert len(feat["bin_edges"]) == 11   # n_bins + 1
            assert len(feat["ref_pct"]) == 10      # n_bins
            assert sum(feat["ref_pct"]) == pytest.approx(1.0, abs=1e-9)

    def test_no_raw_data_stored(self, rng):
        df = pd.DataFrame({"A": rng.normal(0, 1, 500)})
        snap = build_reference_snapshot(df, ["A"])
        # Seuls bin_edges et ref_pct sont stockés (pas d'échantillon brut).
        assert set(snap["features"]["A"]) == {"bin_edges", "ref_pct"}

    def test_degenerate_feature_excluded(self, rng):
        df = pd.DataFrame({
            "A": rng.normal(0, 1, 500),
            "constant": np.ones(500),       # 1 valeur distincte
        })
        snap = build_reference_snapshot(df, ["A", "constant"], n_bins=10)
        assert "A" in snap["features"]
        assert "constant" not in snap["features"]
        assert "constant" in snap["excluded_features"]

    def test_few_distinct_values_excluded(self, rng):
        df = pd.DataFrame({"few": rng.integers(0, 3, 500).astype(float)})  # 3 < 10
        snap = build_reference_snapshot(df, ["few"], n_bins=10)
        assert "few" in snap["excluded_features"]
        assert snap["features"] == {}
