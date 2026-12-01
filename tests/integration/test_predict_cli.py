"""predict.py contract: JSON/CSV scoring, integrity check, card-driven warnings."""
from __future__ import annotations

import json
import re
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

import predict as predict_cli
from main import run_pipeline

OBJECTIVE = "pipeline churn CSV classification"
EXPECTED = ["tenure", "MonthlyCharges", "SupportTickets", "Contract", "InternetService"]


@pytest.fixture
def bus():
    """Required by the integration suite's shared persistence fixture."""
    from bus.event_bus import EventBus

    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _write_dataset(path, *, n=200, labels=("No", "Yes")):
    rng = np.random.default_rng(11)
    encoded = np.tile([0, 1], n // 2)
    rng.shuffle(encoded)
    pd.DataFrame({
        "tenure": encoded * 10.0 + rng.normal(0, 0.2, n),
        "MonthlyCharges": rng.normal(70, 10, n),
        "SupportTickets": rng.integers(0, 6, n),
        "Contract": np.where(encoded == 1, "Month-to-month", "Two year"),
        "InternetService": np.where(encoded == 1, "Fiber optic", "DSL"),
        "Churn": np.where(encoded == 1, labels[1], labels[0]),
    }).to_csv(path, index=False)
    return path


def _client() -> dict:
    return {
        "tenure": 2, "MonthlyCharges": 95.4, "SupportTickets": 4,
        "Contract": "Month-to-month", "InternetService": "Fiber optic",
    }


def _exported_run(tmp_path, *, labels=("No", "Yes")):
    data = _write_dataset(tmp_path / "data.csv", labels=labels)
    store = tmp_path / "run"
    code = run_pipeline(OBJECTIVE, data, store)
    assert code in (0, 2)
    return store, data


def _predict(model, payload, capsys):
    code = predict_cli.main(["--model", str(model), "--input", str(payload)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ── JSON single client, JSON list, CSV ────────────────────────────────────────

def test_predict_json_single_list_and_csv(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path)
    model = store / "model.joblib"

    single = tmp_path / "client.json"
    single.write_text(json.dumps(_client()), encoding="utf-8")
    code, out, _ = _predict(model, single, capsys)
    assert code == 0
    assert re.search(r"P\(Yes\) = \d\.\d{2} → (Yes|No)", out)

    listing = tmp_path / "clients.json"
    listing.write_text(json.dumps([_client(), {**_client(), "tenure": 60}]), encoding="utf-8")
    code, out, _ = _predict(model, listing, capsys)
    assert code == 0
    assert out.count("P(Yes)") == 2
    assert "ligne 1" in out and "ligne 2" in out

    csv_path = tmp_path / "clients.csv"
    pd.DataFrame([_client(), _client()]).to_csv(csv_path, index=False)
    code, out, _ = _predict(model, csv_path, capsys)
    assert code == 0
    assert out.count("P(Yes)") == 2


# ── Probability consistent with the persisted pipeline ───────────────────────

def test_predict_probability_matches_pipeline(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path)
    payload = tmp_path / "client.json"
    payload.write_text(json.dumps(_client()), encoding="utf-8")

    code, out, _ = _predict(store / "model.joblib", payload, capsys)
    assert code == 0
    printed = float(re.search(r"P\(Yes\) = (\d\.\d{2})", out).group(1))

    model = joblib.load(store / "model.joblib")
    expected = float(model.predict_proba(pd.DataFrame([_client()]))[:, 1][0])
    assert printed == pytest.approx(round(expected, 2))


# ── Positive class label comes from the card (inverted text labels) ──────────

def test_predict_uses_card_positive_class_for_text_labels(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path, labels=("bad", "good"))
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    assert card["positive_class"] == "good"

    payload = tmp_path / "client.json"
    payload.write_text(json.dumps(_client()), encoding="utf-8")
    code, out, _ = _predict(store / "model.joblib", payload, capsys)
    assert code == 0
    assert "P(good) =" in out
    assert re.search(r"→ (good|bad)", out)


# ── Missing columns: clear error, exit 1 ─────────────────────────────────────

def test_predict_missing_column_returns_one(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path)
    incomplete = _client()
    incomplete.pop("Contract")
    payload = tmp_path / "incomplete.json"
    payload.write_text(json.dumps(incomplete), encoding="utf-8")

    code, out, err = _predict(store / "model.joblib", payload, capsys)
    assert code == 1
    assert "Contract" in err
    assert "Colonnes manquantes" in err
    assert "P(" not in out


# ── Modified model file: hash mismatch, no prediction ────────────────────────

def test_predict_hash_mismatch_returns_one_without_prediction(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path)
    copy_dir = tmp_path / "tampered"
    copy_dir.mkdir()
    shutil.copy2(store / "model.joblib", copy_dir / "model.joblib")
    shutil.copy2(store / "model_card.json", copy_dir / "model_card.json")
    raw = bytearray((copy_dir / "model.joblib").read_bytes())
    raw[100] ^= 0xFF
    (copy_dir / "model.joblib").write_bytes(bytes(raw))

    payload = tmp_path / "client.json"
    payload.write_text(json.dumps(_client()), encoding="utf-8")
    code, out, err = _predict(copy_dir / "model.joblib", payload, capsys)
    assert code == 1
    assert "SHA-256" in err
    assert "P(" not in out


# ── Non-exploitable card: visible warning, prediction still produced ─────────

def test_predict_warns_for_non_exploitable_model(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path)
    copy_dir = tmp_path / "reserve"
    copy_dir.mkdir()
    shutil.copy2(store / "model.joblib", copy_dir / "model.joblib")
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    card.update({
        "verdict": "PASS_WITH_RESERVE", "reason": "test_threshold_not_met",
        "recommendation": "non_exploitable", "auc_test": 0.40,
    })
    (copy_dir / "model_card.json").write_text(json.dumps(card), encoding="utf-8")

    payload = tmp_path / "client.json"
    payload.write_text(json.dumps(_client()), encoding="utf-8")
    code, out, err = _predict(copy_dir / "model.joblib", payload, capsys)
    assert code == 0
    assert "modèle non exploitable : ne pas utiliser pour décider" in err
    assert "P(" in out


# ── Different scikit-learn version: warning only ─────────────────────────────

def test_predict_warns_on_sklearn_version_mismatch(tmp_path, bus, store_dir, capsys):
    store, _ = _exported_run(tmp_path)
    copy_dir = tmp_path / "oldsklearn"
    copy_dir.mkdir()
    shutil.copy2(store / "model.joblib", copy_dir / "model.joblib")
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    card["sklearn_version"] = "0.0.1"
    (copy_dir / "model_card.json").write_text(json.dumps(card), encoding="utf-8")

    payload = tmp_path / "client.json"
    payload.write_text(json.dumps(_client()), encoding="utf-8")
    code, out, err = _predict(copy_dir / "model.joblib", payload, capsys)
    assert code == 0
    assert "scikit-learn installé" in err
    assert "P(" in out
