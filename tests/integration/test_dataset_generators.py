"""CLI paramétrable des générateurs runs/act1 et runs/act2 (--seed, --n-rows, --out).

Les scripts sont exécutés en sous-processus avec cwd=tmp_path : la sortie par
défaut (runs/actX/data.csv, relative au cwd) n'écrit donc jamais dans le dépôt.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]

# (script, sortie par défaut relative au cwd, SHA-256 du CSV par défaut mesuré
# AVANT l'ajout de la CLI, fins de ligne LF)
GENERATORS = {
    "act1": (
        ROOT / "runs" / "act1" / "make_dataset.py",
        Path("runs/act1/data.csv"),
        "c85faf5f63bd3eb12aa885cc2ad30fbe8ae20f46f5b092d73b605d5043188101",
    ),
    "act2": (
        ROOT / "runs" / "act2" / "make_dataset.py",
        Path("runs/act2/data.csv"),
        "30b719ced6330c5e863e534d75d419671cc1f0478975043263184fe29c25331c",
    ),
}


@pytest.fixture
def bus():
    """Required by the integration suite's shared persistence fixture."""
    from bus.event_bus import EventBus

    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _run(name: str, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    script = GENERATORS[name][0]
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd, capture_output=True, text=True, timeout=120,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", sorted(GENERATORS))
@pytest.mark.skipif(os.linesep != "\n", reason="hash de référence mesuré avec des fins de ligne LF")
def test_default_csv_is_byte_identical(name, tmp_path):
    res = _run(name, tmp_path)
    assert res.returncode == 0, res.stderr
    out = tmp_path / GENERATORS[name][1]
    assert _sha256(out) == GENERATORS[name][2]


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_same_seed_same_csv_different_seeds_differ(name, tmp_path):
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    assert _run(name, tmp_path, "--seed", "1", "--out", str(a)).returncode == 0
    assert _run(name, tmp_path, "--seed", "1", "--out", str(b)).returncode == 0
    assert _run(name, tmp_path, "--seed", "2", "--out", str(c)).returncode == 0
    assert _sha256(a) == _sha256(b)
    assert _sha256(a) != _sha256(c)


@pytest.mark.parametrize("name", sorted(GENERATORS))
@pytest.mark.parametrize("n_rows", [200, 1000, 1237])
def test_n_rows_exact_and_binary_target(name, n_rows, tmp_path):
    out = tmp_path / "sub" / "data.csv"
    res = _run(name, tmp_path, "--seed", "3", "--n-rows", str(n_rows), "--out", str(out))
    assert res.returncode == 0, res.stderr
    df = pd.read_csv(out)
    assert len(df) == n_rows
    assert set(df["Churn"]) == {"Yes", "No"}


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_legacy_positional_out_still_works(name, tmp_path):
    out = tmp_path / "legacy.csv"
    res = _run(name, tmp_path, str(out))
    assert res.returncode == 0, res.stderr
    assert len(pd.read_csv(out)) == 800


@pytest.mark.parametrize("name", sorted(GENERATORS))
@pytest.mark.parametrize("args", [
    ["--n-rows", "0"],
    ["--n-rows", "-5"],
    ["--n-rows", "79"],
    ["--n-rows", "abc"],
    ["--seed", "-1"],
    ["--seed", "1.5"],
])
def test_invalid_values_exit_1_and_write_nothing(name, args, tmp_path):
    out = tmp_path / "out" / "data.csv"
    res = _run(name, tmp_path, *args, "--out", str(out))
    assert res.returncode == 1
    assert "erreur" in res.stderr
    assert not out.exists()
    assert not (tmp_path / GENERATORS[name][1]).exists()
    assert list(tmp_path.rglob("*.csv")) == []


def test_act2_accepts_exact_minimum(tmp_path):
    # make_circles répartit les classes à moitié : 80 lignes -> 40/40, la borne.
    out = tmp_path / "x.csv"
    res = _run("act2", tmp_path, "--n-rows", "80", "--out", str(out))
    assert res.returncode == 0, res.stderr
    assert pd.read_csv(out)["Churn"].value_counts().to_dict() == {"Yes": 40, "No": 40}


def test_too_small_message_states_minimum(tmp_path):
    res = _run("act1", tmp_path, "--n-rows", "50", "--out", str(tmp_path / "x.csv"))
    assert res.returncode == 1
    assert "minimum 80" in res.stderr


def test_act1_imbalanced_classes_rejected_before_writing(tmp_path):
    # seed 0, 80 lignes -> {'Yes': 44, 'No': 36} : 36 < 40 exemples par classe.
    out = tmp_path / "x.csv"
    res = _run("act1", tmp_path, "--seed", "0", "--n-rows", "80", "--out", str(out))
    assert res.returncode == 1
    assert "répartition des classes insuffisante" in res.stderr
    assert not out.exists()


def test_python_api_signatures_unchanged(tmp_path):
    """Le banc de validation appelle les fonctions directement (n=300 compris)."""
    import importlib.util

    def load(path: Path):
        spec = importlib.util.spec_from_file_location(f"gen_{path.parent.name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    act1 = load(GENERATORS["act1"][0])
    act2 = load(GENERATORS["act2"][0])
    p1 = act1.make_dataset(tmp_path / "a1.csv", n=300, seed=7)
    p2 = act2.make_circles_dataset(tmp_path / "a2.csv", n=300, seed=11)
    assert len(pd.read_csv(p1)) == 300
    assert len(pd.read_csv(p2)) == 300
