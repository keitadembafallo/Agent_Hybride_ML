"""Integration coverage for the CLI-configured binary target column."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bus.event_bus import EventBus
from executor.adapters.flaml_adapter import FLAMLAdapter
from executor.adapters.sklearn_adapter import SklearnAdapter
from main import _parse_args, run_pipeline
from planner.template_loader import PipelineStep


OBJECTIVE = "pipeline classification fraude CSV"


@pytest.fixture
def bus() -> EventBus:
    """Satisfy the integration suite's state-persistence harness."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Satisfy the integration suite's state-persistence harness."""
    return tmp_path / "autostore"


def _write_binary_csv(tmp_path, target: str, labels=("No", "Yes")):
    """Write a small, intentionally separable binary dataset."""
    rng = np.random.default_rng(73)
    encoded = np.tile([0, 1], 60)
    rng.shuffle(encoded)
    frame = pd.DataFrame({
        "signal": encoded * 8.0 + rng.normal(0, 0.15, len(encoded)),
        "bruit": rng.normal(size=len(encoded)),
        "segment": np.where(encoded == 1, "haut", "bas"),
        target: np.where(encoded == 1, labels[1], labels[0]),
    })
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return path


def _steps():
    return [
        PipelineStep("load", "pandas", "read_csv"),
        PipelineStep("profile", "pandas_profiling", "profile"),
        PipelineStep("clean", "sklearn", "impute_and_encode"),
        PipelineStep("train", "sklearn", "train", {"models": ["LogisticRegression"]}),
        PipelineStep("evaluate", "sklearn", "cross_validate"),
        PipelineStep("report", "memory", "write_report"),
    ]


def _events(store_dir):
    return [json.loads(line) for line in (store_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_target_defaults_to_churn_and_cli_parser_keeps_it(tmp_path):
    data = _write_binary_csv(tmp_path, "Churn")
    assert _parse_args([OBJECTIVE]).target == "Churn"

    code = run_pipeline(OBJECTIVE, data, tmp_path / "default")

    assert code == 0
    card = json.loads((tmp_path / "default" / "model_card.json").read_text(encoding="utf-8"))
    assert card["target"] == "Churn"


def test_other_target_is_used_and_recorded_in_trace_and_model_card(tmp_path):
    data = _write_binary_csv(tmp_path, "Fraude")
    store_dir = tmp_path / "fraude"

    assert run_pipeline(OBJECTIVE, data, store_dir, target="Fraude") == 0

    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["target"] == "Fraude"
    assert card["target_classes"] == {"No": 0, "Yes": 1}
    trace = _events(store_dir)
    traced = [event["payload"] for event in trace if event["type"] == "executor.job_completed"]
    assert traced[-1]["target"] == card["target"]
    assert traced[-1]["target_classes"] == card["target_classes"]


def test_target_name_with_space_and_accent_works(tmp_path):
    target = "Fraude détectée"
    data = _write_binary_csv(tmp_path, target)
    store_dir = tmp_path / "accent"

    assert run_pipeline(OBJECTIVE, data, store_dir, target=target) == 0
    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["target"] == target


def test_missing_target_returns_one_and_traces_available_columns(tmp_path, capsys):
    data = _write_binary_csv(tmp_path, "Autre")
    store_dir = tmp_path / "missing"

    assert run_pipeline(OBJECTIVE, data, store_dir, target="Fraude") == 1
    assert "Target column 'Fraude' not found" in capsys.readouterr().err
    failed = [event for event in _events(store_dir) if event["type"] == "executor.job_failed"][-1]
    assert failed["payload"]["target"] == "Fraude"
    assert "Available columns: ['signal', 'bruit', 'segment', 'Autre']" in failed["payload"]["error"]


def test_three_class_target_is_refused_with_exit_one(tmp_path, capsys):
    data = _write_binary_csv(tmp_path, "Fraude")
    frame = pd.read_csv(data)
    frame.loc[:39, "Fraude"] = "review"
    frame.to_csv(data, index=False)

    assert run_pipeline(OBJECTIVE, data, tmp_path / "multiclass", target="Fraude") == 1
    error = capsys.readouterr().err
    assert "found 3 classes" in error
    assert "Only binary classification is supported" in error


def test_configured_target_never_enters_feature_matrix_even_with_enrichment(tmp_path):
    target = "Fraude détectée"
    data = _write_binary_csv(tmp_path, target)
    adapter = SklearnAdapter(target_col=target, cv_folds=3)

    result = adapter.run_pipeline(
        _steps(), data, enrichments=["polynomial_features_degree_2"]
    )

    assert target not in adapter._ctx["_X_train"].columns
    transformer_columns = [
        column
        for _, _, columns in adapter._ctx["_preprocessor"].transformers
        for column in columns
    ]
    assert target not in transformer_columns
    assert result["target"] == target


def test_label_mapping_makes_encoded_positive_class_explicit(tmp_path):
    data = _write_binary_csv(tmp_path, "Fraude", labels=("good", "bad"))
    store_dir = tmp_path / "mapping"

    assert run_pipeline(OBJECTIVE, data, store_dir, target="Fraude") == 0

    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    # LabelEncoder sorts labels: bad -> 0, good -> 1 (the positive class).
    assert card["target_classes"] == {"bad": 0, "good": 1}
    concluded = [e for e in _events(store_dir) if e["type"] == "pipeline.concluded"][-1]
    assert concluded["payload"]["target_classes"] == card["target_classes"]


def test_numeric_binary_label_mapping_is_preserved(tmp_path):
    data = _write_binary_csv(tmp_path, "Fraude")
    frame = pd.read_csv(data)
    frame["Fraude"] = (frame["signal"] > 0).astype(int)
    frame.to_csv(data, index=False)

    store_dir = tmp_path / "numeric"
    assert run_pipeline(OBJECTIVE, data, store_dir, target="Fraude") == 0

    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["target_classes"] == {"0": 0, "1": 1}


def test_flaml_adapter_uses_its_configured_target(tmp_path):
    # FLAML is not selectable from the current CLI, but its drop-in adapter is
    # directly reachable and inherits the same cleaning/encoding implementation.
    pytest.importorskip("flaml")
    data = _write_binary_csv(tmp_path, "Fraude")
    adapter = FLAMLAdapter(target_col="Fraude", cv_folds=3, max_iter=1)

    result = adapter.run_pipeline(_steps(), data)

    assert adapter.target_col == "Fraude"
    assert result["target"] == "Fraude"
    assert result["target_classes"] == {"No": 0, "Yes": 1}
