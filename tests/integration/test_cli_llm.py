"""CLI coverage for the bounded LLM correction path (all clients simulated)."""
from __future__ import annotations

import builtins
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_circles, make_classification

import main as ignis_main
from bus.event_bus import EventBus
from llm.llm_client import LLMClient
from planner.planner import Planner

OBJECTIVE = "tabular classification pipeline on a CSV dataset"
_ACT2_TEMPLATES = Path(__file__).resolve().parents[2] / "runs" / "act2" / "templates"


@pytest.fixture
def bus() -> EventBus:
    """Required by the integration suite's shared persistence fixture."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return tmp_path


def _write_linear(path: Path) -> None:
    x, y = make_classification(
        n_samples=180, n_features=6, n_informative=5, n_redundant=0,
        class_sep=2.0, random_state=7,
    )
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    frame["Churn"] = y
    frame.to_csv(path, index=False)


def _write_circles(path: Path) -> None:
    x, y = make_circles(n_samples=320, factor=0.35, noise=0.08, random_state=11)
    frame = pd.DataFrame(x, columns=["x1", "x2"])
    # A sentinel makes it easy to prove that no raw CSV value is in the prompt.
    frame["RAW_ROW_SECRET"] = "RAW_ROW_SECRET_VALUE_9f2b"
    frame["Churn"] = y
    frame.to_csv(path, index=False)


class _ScriptedLLM(LLMClient):
    def __init__(self, *args, responses: list[object], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._responses = iter(responses)
        self.prompts: list[str] = []

    def _call_openai(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        self.prompts.append(prompt)
        response = next(self._responses)
        if isinstance(response, Exception):
            raise response
        return str(response), 12, 4


class _ScriptedFactory:
    def __init__(self, responses: list[object]) -> None:
        self._responses = responses
        self.clients: list[_ScriptedLLM] = []

    def __call__(self, **kwargs) -> _ScriptedLLM:
        client = _ScriptedLLM(**kwargs, responses=self._responses)
        self.clients.append(client)
        return client


@pytest.fixture
def act2_components(monkeypatch):
    """Keep the real CLI, but use the Acte 2 LR-only template for circles."""
    original = ignis_main._build_components

    def build(data_path: Path, store_dir: Path, target: str = "Churn"):
        bus, store, state, _planner, evaluator, executor = original(data_path, store_dir, target)
        return bus, store, state, Planner(bus=bus, templates_dir=_ACT2_TEMPLATES), evaluator, executor

    monkeypatch.setattr(ignis_main, "_build_components", build)


def _run_cli(argv: list[str], factory=None) -> int:
    with pytest.raises(SystemExit) as exited:
        ignis_main.main(argv, llm_client=factory)
    return exited.value.code


def _events(store_dir: Path) -> list[dict]:
    path = store_dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_llm_off_is_deterministic_and_never_imports_provider_sdk(tmp_path, monkeypatch):
    data = tmp_path / "data.csv"
    _write_linear(data)
    factory = _ScriptedFactory([json.dumps(["xgboost_model"])])
    sys.modules.pop("openai", None)
    sys.modules.pop("anthropic", None)
    original_import = builtins.__import__

    def no_provider_sdk(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"openai", "anthropic"}:
            raise AssertionError("a provider SDK must not be imported with --llm off")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_provider_sdk)
    implicit = tmp_path / "implicit"
    explicit = tmp_path / "explicit"
    assert _run_cli([OBJECTIVE, "--data", str(data), "--store-dir", str(implicit)], factory) == 0
    assert _run_cli([OBJECTIVE, "--data", str(data), "--store-dir", str(explicit), "--llm", "off"], factory) == 0
    assert factory.clients == []
    assert "openai" not in sys.modules and "anthropic" not in sys.modules
    implicit_card = json.loads((implicit / "model_card.json").read_text())
    explicit_card = json.loads((explicit / "model_card.json").read_text())
    assert implicit_card.pop("pipeline_id") != explicit_card.pop("pipeline_id")
    assert implicit_card == explicit_card


def test_llm_provider_without_key_stops_before_pipeline(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(ignis_main, "_missing_llm_api_key", lambda provider: "OPENAI_API_KEY")
    store_dir = tmp_path / "missing-key"
    assert _run_cli([OBJECTIVE, "--data", str(tmp_path / "never-read.csv"), "--store-dir", str(store_dir), "--llm", "openai"]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    assert not (store_dir / "events.jsonl").exists()


def test_cli_circles_uses_injected_client_and_preserves_terminal_order(tmp_path, act2_components):
    data = tmp_path / "circles.csv"
    store_dir = tmp_path / "circles-run"
    _write_circles(data)
    factory = _ScriptedFactory([json.dumps(["not_in_catalog", "xgboost_model"])])

    assert _run_cli([
        OBJECTIVE, "--data", str(data), "--store-dir", str(store_dir), "--llm", "openai",
    ], factory) == 0

    events = _events(store_dir)
    types = [event["type"] for event in events]
    assert len(factory.clients) == 1 and len(factory.clients[0].prompts) == 1
    assert "RAW_ROW_SECRET_VALUE_9f2b" not in factory.clients[0].prompts[0]
    assert "RAW_ROW_SECRET" not in factory.clients[0].prompts[0]
    assert "llm.suggestions_rejected" in types
    assert events[types.index("planner.suggestion_applied")]["payload"]["applied_now"] == ["xgboost_model"]
    assert types.count("evaluator.test_eval_done") == 1
    test_index = types.index("evaluator.test_eval_done")
    assert types[test_index + 1:] == ["pipeline.concluded"]
    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["llm_calls"] == 1
    assert card["suggestions_appliquees"] == ["xgboost_model"]


def test_cli_noise_exhausts_budget_and_fails(tmp_path, act2_components):
    data = tmp_path / "noise.csv"
    store_dir = tmp_path / "noise-run"
    rng = np.random.default_rng(31)
    x = rng.normal(size=(320, 8))
    # Independent target: the data is intentionally noise.
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    frame["Churn"] = rng.integers(0, 2, size=len(frame))
    frame.to_csv(data, index=False)
    factory = _ScriptedFactory([
        json.dumps(["xgboost_model"]), json.dumps(["polynomial_features_degree_2"]),
    ])

    assert _run_cli([
        OBJECTIVE, "--data", str(data), "--store-dir", str(store_dir), "--llm", "openai",
    ], factory) == 1
    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["reason"] == "correction_loop_exhausted"
    assert card["llm_calls"] == 2
    assert len(factory.clients[0].prompts) <= 2


def test_cli_llm_budget_never_exceeds_plan_cap(tmp_path, act2_components):
    """The loop stops at plan.constraints.max_llm_calls, even if the LLM keeps answering."""
    data = tmp_path / "noise_budget.csv"
    store_dir = tmp_path / "budget-run"
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(320, 8)), columns=[f"x{i}" for i in range(8)])
    frame["Churn"] = rng.integers(0, 2, size=len(frame))
    frame.to_csv(data, index=False)
    factory = _ScriptedFactory([
        json.dumps(["xgboost_model"]),
        json.dumps(["polynomial_features_degree_2"]),
        json.dumps(["binning_continuous_features"]),
        json.dumps(["log_transform_skewed_features"]),
    ])

    assert _run_cli([
        OBJECTIVE, "--data", str(data), "--store-dir", str(store_dir), "--llm", "openai",
    ], factory) == 1

    events = _events(store_dir)
    plan_event = next(e for e in events if e["type"] == "planner.plan_created")
    cap = plan_event["payload"]["constraints"]["max_llm_calls"]
    assert len(factory.clients) == 1
    prompts = factory.clients[0].prompts
    assert cap == 2
    assert len(prompts) == cap
    assert sum(e["type"] == "llm.call_attempted" for e in events) == cap
    assert sum(e["type"] == "llm.call_logged" for e in events) == cap
    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["llm_calls"] == cap
    assert card["reason"] == "correction_loop_exhausted"


def test_missing_key_check_reads_environment(monkeypatch):
    """The real key check reads os.environ; it must name the missing variable."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ignis_main._missing_llm_api_key("openai") == "OPENAI_API_KEY"
    assert ignis_main._missing_llm_api_key("anthropic") == "ANTHROPIC_API_KEY"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-never-used")
    assert ignis_main._missing_llm_api_key("openai") is None
    assert ignis_main._missing_llm_api_key("unknown") == "unknown provider 'unknown'"


def _patch_find_spec(monkeypatch, *, present: set[str], calls: list[str]) -> None:
    """Simulate installed provider SDKs without importing them."""
    real_find_spec = importlib.util.find_spec

    def fake(name, *args, **kwargs):
        calls.append(name)
        if name in present:
            return object()
        if name in {"openai", "anthropic"}:
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(ignis_main.importlib.util, "find_spec", fake)


@pytest.mark.parametrize(
    ("provider", "sdk", "key_env"),
    [
        ("openai", "openai", "OPENAI_API_KEY"),
        ("anthropic", "anthropic", "ANTHROPIC_API_KEY"),
    ],
)
def test_llm_missing_sdk_stops_before_pipeline(
    provider, sdk, key_env, monkeypatch, tmp_path, capsys
):
    """A fake key is present but the provider SDK is not installed."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv(key_env, "dummy-key-never-used")
    calls: list[str] = []
    _patch_find_spec(monkeypatch, present=set(), calls=calls)
    store_dir = tmp_path / "missing-sdk"

    assert _run_cli([
        OBJECTIVE, "--data", str(tmp_path / "never-read.csv"),
        "--store-dir", str(store_dir), "--llm", provider,
    ]) == 1

    err = capsys.readouterr().err
    assert sdk in err
    assert f"pip install {sdk}" in err
    assert not store_dir.exists()
    assert sdk in calls


def test_llm_present_sdk_passes_preflight(tmp_path, act2_components, monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key-never-used")
    calls: list[str] = []
    _patch_find_spec(monkeypatch, present={"openai"}, calls=calls)

    assert ignis_main._missing_llm_sdk("openai") is None
    assert ignis_main._missing_llm_sdk("anthropic") == "anthropic"

    # The real CLI path (no injection) passes the pre-flight and runs normally.
    linear = tmp_path / "linear.csv"
    linear_store = tmp_path / "sdk-present-cli"
    _write_linear(linear)
    assert _run_cli([
        OBJECTIVE, "--data", str(linear), "--store-dir", str(linear_store), "--llm", "openai",
    ]) == 0
    assert "openai" in calls

    # An injected client bypasses the pre-flight, exactly like the key check, so
    # the flow reaches the simulated client without importing any SDK.
    calls.clear()
    data = tmp_path / "circles.csv"
    store_dir = tmp_path / "sdk-present"
    _write_circles(data)
    factory = _ScriptedFactory([json.dumps(["not_in_catalog", "xgboost_model"])])

    assert _run_cli([
        OBJECTIVE, "--data", str(data), "--store-dir", str(store_dir), "--llm", "openai",
    ], factory) == 0
    assert len(factory.clients[0].prompts) == 1
    assert "openai" not in calls


def test_llm_off_never_checks_provider_sdk(tmp_path, monkeypatch):
    real_find_spec = importlib.util.find_spec

    def guard(name, *args, **kwargs):
        if name in {"openai", "anthropic"}:
            raise AssertionError("find_spec must not be called with --llm off")
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(ignis_main.importlib.util, "find_spec", guard)
    data = tmp_path / "data.csv"
    _write_linear(data)

    assert _run_cli([
        OBJECTIVE, "--data", str(data), "--store-dir", str(tmp_path / "off"),
    ]) == 0


def test_cli_llm_outage_falls_back_without_crashing(tmp_path, act2_components):
    data = tmp_path / "outage.csv"
    store_dir = tmp_path / "outage-run"
    _write_circles(data)
    factory = _ScriptedFactory([ConnectionError("simulated outage")])

    assert _run_cli([
        OBJECTIVE, "--data", str(data), "--store-dir", str(store_dir), "--llm", "openai",
    ], factory) == 1
    events = _events(store_dir)
    assert "llm.unavailable" in [event["type"] for event in events]
    card = json.loads((store_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["reason"] == "llm_unavailable_fallback"
