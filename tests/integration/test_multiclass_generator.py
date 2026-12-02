"""CLI of runs/multiclass/make_dataset.py (--seed, --n-rows, --out).

Same rules as the act1/act2 generators (tests/integration/test_dataset_generators.py).
The script runs in a subprocess with cwd=tmp_path, so the default output
(runs/multiclass/data.csv, relative to the cwd) never writes into the repository.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "runs" / "multiclass" / "make_dataset.py"
DEFAULT_OUT = Path("runs/multiclass/data.csv")
CLASSES = {"Basique", "Confort", "Premium"}


@pytest.fixture
def bus():
    """Required by the integration suite's shared persistence fixture."""
    from bus.event_bus import EventBus

    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd, capture_output=True, text=True, timeout=120,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_default_output_three_classes_900_rows(tmp_path):
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    df = pd.read_csv(tmp_path / DEFAULT_OUT)
    assert len(df) == 900 and set(df["Categorie"]) == CLASSES
    assert df["Categorie"].value_counts().min() >= 40
    assert list(df.columns) == ["Revenu", "Age", "CommandesMois", "Canal", "Region", "Categorie"]


def test_same_seed_same_bytes_different_seeds_differ(tmp_path):
    for name, seed in (("a", "3"), ("b", "3"), ("c", "4")):
        assert _run(tmp_path, "--seed", seed, "--out", f"{name}.csv").returncode == 0
    assert _sha256(tmp_path / "a.csv") == _sha256(tmp_path / "b.csv")
    assert _sha256(tmp_path / "a.csv") != _sha256(tmp_path / "c.csv")


@pytest.mark.parametrize("n_rows", [300, 1237])
def test_n_rows_exact(n_rows, tmp_path):
    proc = _run(tmp_path, "--n-rows", str(n_rows), "--out", "d.csv")
    assert proc.returncode == 0, proc.stderr
    df = pd.read_csv(tmp_path / "d.csv")
    assert len(df) == n_rows and set(df["Categorie"]) == CLASSES


def test_positional_out_works(tmp_path):
    assert _run(tmp_path, "pos.csv").returncode == 0
    assert (tmp_path / "pos.csv").exists()


@pytest.mark.parametrize("args", [
    ["--seed", "-1"],
    ["--seed", "abc"],
    ["--n-rows", "0"],
    ["--n-rows", "119"],
    ["a.csv", "--out", "b.csv"],
])
def test_invalid_values_exit_1_and_write_nothing(args, tmp_path):
    proc = _run(tmp_path, *args)
    assert proc.returncode == 1
    assert not any(tmp_path.rglob("*.csv"))


def test_too_small_message_states_minimum(tmp_path):
    proc = _run(tmp_path, "--n-rows", "100")
    assert proc.returncode == 1 and "minimum 120" in proc.stderr
