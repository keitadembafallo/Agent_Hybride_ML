"""End-to-end objective recognition: threshold/target from the objective, CLI
priority, traceability in plan_created and model_card.json, explicit rejection."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

import main as ignis_main
from main import run_pipeline
from memory.replay import replay_pipeline

ROOT = Path(__file__).resolve().parents[2]
NOMINAL = "pipeline churn CSV classification"


@pytest.fixture
def bus():
    """Required by the integration suite's shared persistence fixture."""
    from bus.event_bus import EventBus

    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _make_learnable():
    spec = importlib.util.spec_from_file_location(
        "objective_cli_act1", ROOT / "runs" / "act1" / "make_dataset.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_dataset


def _dataset(path: Path, target: str = "Churn") -> Path:
    _make_learnable()(path, n=400, seed=7)
    if target != "Churn":
        pd.read_csv(path).rename(columns={"Churn": target}).to_csv(path, index=False)
    return path


def _events(store: Path) -> list[dict]:
    path = store / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _first(events: list[dict], etype: str) -> dict:
    return next(e for e in events if e["type"] == etype)


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exited:
        ignis_main.main(argv)
    return exited.value.code


def test_nominal_objective_plan_is_unchanged(tmp_path):
    store = tmp_path / "run"
    code = run_pipeline(NOMINAL, _dataset(tmp_path / "d.csv"), store)
    payload = _first(_events(store), "planner.plan_created")["payload"]
    # Pre-existing keys keep their exact values.
    assert payload["template"] == "tabular_classification_v1"
    assert payload["objective"] == NOMINAL
    assert payload["steps"] == [
        "load_data", "profile", "clean", "train_baseline", "evaluate", "report"
    ]
    assert payload["constraints"] == {"max_llm_calls": 2, "min_auc_threshold": 0.75}
    # New traceability fields.
    assert payload["objective_normalized"] == "pipeline churn csv classification"
    assert payload["matched_keywords"] == ["classification", "csv", "churn"]
    assert payload["threshold"] == {"value": 0.75, "source": "template"}
    assert payload["target"] == {"value": "Churn", "source": "defaut", "conflict": None}
    assert _first(_events(store), "executor.job_completed")["payload"]["target"] == "Churn"
    assert code in (0, 2)


def test_threshold_from_objective_reaches_evaluator_and_card(tmp_path):
    store = tmp_path / "run"
    objective = "prédire l'attrition des clients avec une AUC minimum de 0,8"
    run_pipeline(objective, _dataset(tmp_path / "d.csv"), store)
    events = _events(store)
    payload = _first(events, "planner.plan_created")["payload"]
    assert payload["constraints"]["min_auc_threshold"] == 0.8
    assert payload["threshold"] == {"value": 0.8, "source": "objectif"}
    assert _first(events, "evaluator.validation_passed")
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    assert card["seuil"] == 0.8
    resolution = card["objective_resolution"]
    assert resolution["objective_raw"] == objective
    assert resolution["threshold"] == {"value": 0.8, "source": "objectif"}
    assert resolution["target"]["value"] == "Churn"
    assert resolution["target"]["source"] == "defaut"
    assert "predire" in resolution["matched_keywords"]
    assert "attrition" in resolution["matched_keywords"]


def test_target_read_from_objective(tmp_path):
    store = tmp_path / "run"
    code = run_pipeline(
        "classification cible Fraude", _dataset(tmp_path / "d.csv", "Fraude"), store
    )
    events = _events(store)
    assert _first(events, "executor.job_completed")["payload"]["target"] == "Fraude"
    assert _first(events, "planner.plan_created")["payload"]["target"]["source"] == "objectif"
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    assert card["target"] == "Fraude"
    assert card["objective_resolution"]["target"]["source"] == "objectif"
    assert code in (0, 2)


def test_cli_target_wins_with_visible_warning(tmp_path, capsys):
    store = tmp_path / "run"
    data = _dataset(tmp_path / "d.csv", "Label")
    code = _run_cli([
        "classification cible Fraude", "--data", str(data),
        "--store-dir", str(store), "--target", "Label",
    ])
    err = capsys.readouterr().err
    assert "WARNING: --target 'Label' prioritaire sur la cible 'Fraude'" in err
    events = _events(store)
    target = _first(events, "planner.plan_created")["payload"]["target"]
    assert target["value"] == "Label" and target["source"] == "cli" and target["conflict"]
    assert _first(events, "executor.job_completed")["payload"]["target"] == "Label"
    assert code in (0, 2)


def test_explicit_default_named_target_is_cli_source(tmp_path):
    store = tmp_path / "run"
    _run_cli([NOMINAL, "--data", str(_dataset(tmp_path / "d.csv")),
              "--store-dir", str(store), "--target", "Churn"])
    target = _first(_events(store), "planner.plan_created")["payload"]["target"]
    assert target == {"value": "Churn", "source": "cli", "conflict": None}


@pytest.mark.parametrize("objective,expected", [
    ("bonjour comment vas-tu", "Expected keywords"),
    ("classification avec AUC 1.5", "]0.5, 1]"),
    ("classification avec AUC 0.4", "]0.5, 1]"),
    ("broccoli recipe", "Expected keywords"),
    ("classification AUC minimum 0,8 seuil 0.9", "ambigu"),
])
def test_rejected_objective_exit_1_without_execution(objective, expected, tmp_path, capsys):
    store = tmp_path / "run"
    code = _run_cli([objective, "--data", str(_dataset(tmp_path / "d.csv")),
                     "--store-dir", str(store)])
    assert code == 1
    err = capsys.readouterr().err
    assert expected in err
    if expected == "Expected keywords":
        assert "tabular_classification_v1" in err
    types = {e["type"] for e in _events(store)}
    assert "planner.plan_created" not in types
    assert "executor.job_started" not in types
    assert not (store / "model_card.json").exists()


def test_lowered_threshold_warns_in_console_card_and_predict(tmp_path, capsys):
    import predict as predict_cli

    store = tmp_path / "run"
    data = _dataset(tmp_path / "d.csv")
    _run_cli(["classification avec AUC minimum 0,7", "--data", str(data),
              "--store-dir", str(store)])
    warning = "seuil abaissé par l'objectif (0.70 au lieu de 0.75)"
    assert f"WARNING: {warning}" in capsys.readouterr().err
    card = json.loads((store / "model_card.json").read_text(encoding="utf-8"))
    assert card["seuil"] == 0.7
    assert card["objective_resolution"]["threshold_warning"] == warning

    payload = tmp_path / "clients.csv"
    pd.read_csv(data).drop(columns=["Churn"]).head(3).to_csv(payload, index=False)
    code = predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(payload)])
    assert code == 0
    assert f"[AVERTISSEMENT] {warning}" in capsys.readouterr().err


def test_predict_without_lowered_threshold_has_no_warning(tmp_path, capsys):
    import predict as predict_cli

    store = tmp_path / "run"
    data = _dataset(tmp_path / "d.csv")
    run_pipeline(NOMINAL, data, store)
    capsys.readouterr()
    payload = tmp_path / "clients.csv"
    pd.read_csv(data).drop(columns=["Churn"]).head(3).to_csv(payload, index=False)
    assert predict_cli.main(["--model", str(store / "model.joblib"), "--input", str(payload)]) == 0
    assert "seuil abaissé" not in capsys.readouterr().err


def test_replay_and_dashboard_read_enriched_trace(tmp_path):
    store = tmp_path / "run"
    run_pipeline("classification AUC minimum 0,8 cible Fraude",
                 _dataset(tmp_path / "d.csv", "Fraude"), store)
    pipeline_id = _first(_events(store), "planner.plan_created")["payload"]["pipeline_id"]
    result = replay_pipeline(pipeline_id, store)
    assert result.events and not result.has_technical_failure

    pytest.importorskip("streamlit")
    from dashboard.app import build_pipeline_view, load_events

    events = [e for e in load_events(store)
              if e.get("payload", {}).get("pipeline_id") == pipeline_id]
    view = build_pipeline_view(pipeline_id, events, None)
    assert view.threshold == 0.8
