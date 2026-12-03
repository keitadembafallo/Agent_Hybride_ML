"""Opt-in drift check in the CLI (``--reference`` / ``--halt-on-drift``).

PSI of the run data against a reference CSV, computed BEFORE training:
reported (console, events.jsonl, model card) and the run continues, or, with
``--halt-on-drift`` and a max PSI >= 0.3, stopped with exit code 3 and no
model.  Without the option nothing changes.  The resolved target is never
monitored.  Synthetic data only, no LLM.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

import main as ignis_main
from bus.event_bus import EventBus
from main import DRIFT_HALT_EXIT_CODE, run_pipeline

ROOT = Path(__file__).resolve().parents[2]
BINARY_OBJECTIVE = "pipeline churn CSV classification"
MULTICLASS_OBJECTIVE = "classification multiclasse cible Categorie"
REGRESSION_OBJECTIVE = "régression cible Montant"
DRIFT_TYPES = ("evaluator.drift_detected", "evaluator.drift_halt", "pipeline.drift_checked")


@pytest.fixture
def bus():
    """Required by the integration suite's shared persistence fixture."""
    return EventBus()


@pytest.fixture
def store_dir(tmp_path):
    """Required by the integration suite's shared persistence fixture."""
    return tmp_path / "autostore"


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ACT1 = _load_script("drift_act1_make_dataset", ROOT / "runs" / "act1" / "make_dataset.py")
_MULTI = _load_script("drift_multiclass_make_dataset", ROOT / "runs" / "multiclass" / "make_dataset.py")
_REGR = _load_script("drift_regression_make_dataset", ROOT / "runs" / "regression" / "make_dataset.py")


def _strong_shift(df):
    """Same shift as the validation bench (category C): PSI >> 0.3."""
    return df.assign(tenure=df["tenure"] - 18,
                     MonthlyCharges=df["MonthlyCharges"] * 1.25 + 12.0)


def _moderate_shift(df):
    """MonthlyCharges + 8 on seed 7: 0.2 <= PSI < 0.3 (alert, no halt)."""
    return df.assign(MonthlyCharges=df["MonthlyCharges"] + 8.0)


def _write(df, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _run(objective, data, store, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = run_pipeline(objective, data, store, **kwargs)
    return code, out.getvalue(), err.getvalue()


def _events(store: Path) -> list[dict]:
    path = store / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _of(events, etype):
    return [e for e in events if e["type"] == etype]


def _card(store: Path) -> dict:
    return json.loads((store / "model_card.json").read_text(encoding="utf-8"))


def _state(store: Path) -> dict:
    return json.loads((store / "state.json").read_text(encoding="utf-8"))


# ── Shared runs (module scope: each run trains real models) ───────────────────

@pytest.fixture(scope="module")
def binary_data(tmp_path_factory):
    base = tmp_path_factory.mktemp("drift_data")
    ref = _ACT1.build_frame(800, 7)
    return {
        "ref": _write(ref, base / "ref.csv"),
        "same": _write(ref, base / "same.csv"),
        "strong": _write(_strong_shift(ref), base / "strong.csv"),
        "moderate": _write(_moderate_shift(ref), base / "moderate.csv"),
        "other_cols": _write(ref.rename(columns=lambda c: f"x_{c}"), base / "other.csv"),
        "base": base,
    }


@pytest.fixture(scope="module")
def runs(binary_data, tmp_path_factory):
    base = tmp_path_factory.mktemp("drift_runs")
    d = binary_data
    out = {}
    out["plain"] = (_run(BINARY_OBJECTIVE, d["same"], base / "plain"), base / "plain")
    out["same"] = (_run(BINARY_OBJECTIVE, d["same"], base / "same",
                        reference_path=d["ref"]), base / "same")
    out["strong"] = (_run(BINARY_OBJECTIVE, d["strong"], base / "strong",
                          reference_path=d["ref"]), base / "strong")
    out["halt"] = (_run(BINARY_OBJECTIVE, d["strong"], base / "halt",
                        reference_path=d["ref"], halt_on_drift=True), base / "halt")
    out["moderate_halt"] = (_run(BINARY_OBJECTIVE, d["moderate"], base / "moderate",
                                 reference_path=d["ref"], halt_on_drift=True),
                            base / "moderate")
    return out


# ── 1. Without the option: no drift trace, card/state unchanged ───────────────

class TestWithoutOption:
    def test_no_drift_event_card_null_state_without_drift_keys(self, runs):
        (code, out, err), store = runs["plain"]
        assert code == 0
        assert not [e for e in _events(store) if e["type"] in DRIFT_TYPES]
        card = _card(store)
        assert card["drift_detected"] is None
        assert "drift_features" not in card
        for entry in _state(store).values():
            assert not any(k.startswith("drift") for k in entry)
        assert "Step 2b" not in out and "drift" not in (out + err).lower()

    def test_drift_check_does_not_change_training(self, runs):
        # Same data with and without the check: same model and same card,
        # except the pipeline id and the two drift fields.
        (_, _, _), plain = runs["plain"]
        (code, _, _), same = runs["same"]
        assert code == 0
        a, b = _card(plain), _card(same)
        assert a["model_sha256"] == b["model_sha256"]
        for card in (a, b):
            card.pop("pipeline_id")
            card.pop("drift_features", None)
            card.pop("drift_detected")
        assert a == b

    def test_explicit_defaults_are_identical_to_omitted(self, binary_data, tmp_path):
        code, out, _ = _run(BINARY_OBJECTIVE, binary_data["same"], tmp_path / "s",
                            reference_path=None, halt_on_drift=False)
        assert code == 0
        assert _card(tmp_path / "s")["drift_detected"] is None
        assert "Step 2b" not in out


# ── 2. Reference = same data: no drift, traced ────────────────────────────────

class TestNoDrift:
    def test_no_drift_traced_and_in_card(self, runs):
        (code, out, err), store = runs["same"]
        assert code == 0
        events = _events(store)
        checked = _of(events, "pipeline.drift_checked")
        assert len(checked) == 1
        p = checked[0]["payload"]
        assert p["drift_detected"] is False and p["features"] == []
        assert p["monitored"] == ["tenure", "MonthlyCharges"]
        assert all(v == 0.0 for v in p["psi"].values())
        assert not _of(events, "evaluator.drift_detected")
        assert not _of(events, "evaluator.drift_halt")
        card = _card(store)
        assert card["drift_detected"] is False and card["drift_features"] == []
        assert "Step 2b — Evaluator: detect_drift" in out
        assert "No drift" in out and "WARNING: drift" not in err

    def test_check_precedes_training(self, runs):
        (_, _, _), store = runs["same"]
        types = [e["type"] for e in _events(store)]
        assert types.index("evaluator.validation_passed") < types.index(
            "pipeline.drift_checked") < types.index("executor.job_started")


# ── 3. Shifted data: reported, the run continues to its verdict ──────────────

class TestDriftReported:
    def test_drift_reported_everywhere_and_run_concludes(self, runs):
        (code, out, err), store = runs["strong"]
        events = _events(store)
        detected = _of(events, "evaluator.drift_detected")
        assert len(detected) == 1
        assert detected[0]["payload"]["features"] == ["MonthlyCharges", "tenure"]
        assert not _of(events, "evaluator.drift_halt")
        assert _of(events, "pipeline.drift_checked")[0]["payload"]["drift_detected"] is True
        assert "WARNING: drift detected on ['MonthlyCharges', 'tenure']" in err
        assert "run continues" in err
        # The run goes all the way: training, verdict, model, card.
        assert _of(events, "executor.job_completed")
        assert events[-1]["type"] == "pipeline.concluded"
        assert code in (0, 1, 2)
        assert (store / "model.joblib").exists()
        card = _card(store)
        assert card["drift_detected"] is True
        assert card["drift_features"] == ["MonthlyCharges", "tenure"]
        state = _state(store)[card["pipeline_id"]]
        assert state["drift_detected"] is True

    def test_moderate_drift_with_halt_option_does_not_halt(self, runs):
        (code, out, err), store = runs["moderate_halt"]
        events = _events(store)
        detected = _of(events, "evaluator.drift_detected")
        assert len(detected) == 1
        assert 0.2 <= detected[0]["payload"]["max_psi"] < 0.3
        assert not _of(events, "evaluator.drift_halt")
        assert code != DRIFT_HALT_EXIT_CODE
        assert (store / "model.joblib").exists()
        assert _card(store)["drift_features"] == ["MonthlyCharges"]


# ── 4. --halt-on-drift and a strong drift: stop before training ───────────────

class TestDriftHalt:
    def test_halt_before_training(self, runs):
        (code, out, err), store = runs["halt"]
        assert code == DRIFT_HALT_EXIT_CODE == 3
        events = _events(store)
        assert len(_of(events, "evaluator.drift_halt")) == 1
        assert _of(events, "pipeline.drift_checked")[0]["payload"]["halted"] is True
        assert not _of(events, "executor.job_started")
        assert not (store / "model.joblib").exists()
        assert not (store / "model_card.json").exists()
        assert "Drift halt" in err and "exit code 3" in err
        assert "Step 3" not in out
        (entry,) = _state(store).values()
        assert entry == {"status": "drift_halt", "drift_detected": True,
                         "drift_features": ["MonthlyCharges", "tenure"]}


# ── 5. The target is never monitored, even when it drifts ─────────────────────

def _binary_numeric(path_dir: Path):
    df = _ACT1.build_frame(800, 7)
    df["Fraude"] = (df.pop("Churn") == "Yes").astype(int)
    ref = df.assign(Fraude=1 - df["Fraude"])            # target flipped
    return (_write(df, path_dir / "data.csv"), _write(ref, path_dir / "ref.csv"),
            BINARY_OBJECTIVE, {"target": "Fraude"}, "Fraude")


def _multiclass_numeric(path_dir: Path):
    df = _MULTI.build_frame(600, 7)
    df[_MULTI.TARGET] = df[_MULTI.TARGET].map({c: i for i, c in enumerate(_MULTI.CLASSES)})
    ref = df.assign(**{_MULTI.TARGET: df[_MULTI.TARGET] + 5})   # target shifted
    return (_write(df, path_dir / "data.csv"), _write(ref, path_dir / "ref.csv"),
            MULTICLASS_OBJECTIVE, {}, _MULTI.TARGET)


def _regression(path_dir: Path):
    df = _REGR.build_frame(400, 7)
    ref = df.assign(**{_REGR.TARGET: df[_REGR.TARGET] * 3.0})   # target x3
    return (_write(df, path_dir / "data.csv"), _write(ref, path_dir / "ref.csv"),
            REGRESSION_OBJECTIVE, {}, _REGR.TARGET)


@pytest.mark.parametrize("make", [_binary_numeric, _multiclass_numeric, _regression],
                         ids=["binary", "multiclass", "regression"])
def test_target_is_never_monitored(make, tmp_path):
    data, ref, objective, extra, target = make(tmp_path / "in")
    store = tmp_path / "run"
    code, out, err = _run(objective, data, store, reference_path=ref, **extra)
    assert code in (0, 1, 2), err
    events = _events(store)
    (checked,) = _of(events, "pipeline.drift_checked")
    p = checked["payload"]
    assert p["target_col"] == target
    assert p["monitored"], "at least one feature is monitored"
    for key in ("monitored", "excluded", "missing", "features"):
        assert target not in p[key]
    assert target not in p["psi"]
    assert p["drift_detected"] is False
    assert not _of(events, "evaluator.drift_detected")
    card = _card(store)
    assert card["drift_detected"] is False and card["drift_features"] == []
    assert f"target '{target}' excluded" in out


def test_regression_drift_reported_and_run_concludes(tmp_path):
    df = _REGR.build_frame(400, 7)
    ref = _write(df, tmp_path / "ref.csv")
    data = _write(df.assign(Revenu=df["Revenu"] * 1.5 + 500), tmp_path / "data.csv")
    store = tmp_path / "run"
    code, out, err = _run(REGRESSION_OBJECTIVE, data, store, reference_path=ref)
    events = _events(store)
    assert _of(events, "evaluator.drift_detected")[0]["payload"]["features"] == ["Revenu"]
    assert events[-1]["type"] == "pipeline.concluded"
    card = _card(store)
    assert card["task"] == "regression"
    assert card["drift_detected"] is True and card["drift_features"] == ["Revenu"]


# ── 6. Unusable reference: exit code 1 before any training ────────────────────

class TestRefusals:
    def _assert_refused(self, store: Path, code: int):
        assert code == 1
        assert not _of(_events(store), "executor.job_started")
        assert not (store / "model.joblib").exists()
        assert not (store / "model_card.json").exists()

    def test_missing_reference(self, binary_data, tmp_path):
        store = tmp_path / "run"
        code, _, err = _run(BINARY_OBJECTIVE, binary_data["same"], store,
                            reference_path=tmp_path / "absent.csv")
        self._assert_refused(store, code)
        assert "Reference file not found" in err

    @pytest.mark.parametrize("content", [b"", b"\xff\xfe\x00\x81\x9d" * 50],
                             ids=["empty", "binary"])
    def test_unreadable_reference(self, binary_data, tmp_path, content):
        ref = tmp_path / "bad.csv"
        ref.write_bytes(content)
        store = tmp_path / "run"
        code, _, err = _run(BINARY_OBJECTIVE, binary_data["same"], store,
                            reference_path=ref)
        self._assert_refused(store, code)
        assert ("Cannot read reference file" in err
                or "No column in common" in err)

    def test_no_common_column(self, binary_data, tmp_path):
        store = tmp_path / "run"
        code, _, err = _run(BINARY_OBJECTIVE, binary_data["same"], store,
                            reference_path=binary_data["other_cols"])
        self._assert_refused(store, code)
        assert "No column in common" in err

    def test_halt_without_reference(self, binary_data, tmp_path):
        store = tmp_path / "run"
        code, _, err = _run(BINARY_OBJECTIVE, binary_data["same"], store,
                            halt_on_drift=True)
        assert code == 1
        assert "--halt-on-drift requires --reference" in err
        assert not (store / "events.jsonl").exists()


# ── 7. Replay and dashboard show the drift of a CLI run ───────────────────────

class TestReaders:
    def test_replay_shows_drift_and_halt(self, runs):
        from memory.replay import MARKER_DRIFT, MARKER_PREVENTIVE_HALT, replay_pipeline

        (_, _, _), store = runs["strong"]
        pid = _card(store)["pipeline_id"]
        rr = replay_pipeline(pid, store)
        assert rr.drift is not None
        assert rr.drift.features == ["MonthlyCharges", "tenure"]
        assert MARKER_DRIFT in rr.text and "pipeline.drift_checked" in rr.text
        assert not rr.preventive_halt

        (_, _, _), halt_store = runs["halt"]
        (halt_pid,) = _state(halt_store)
        rr = replay_pipeline(halt_pid, halt_store)
        assert rr.preventive_halt and MARKER_PREVENTIVE_HALT in rr.text

    def test_dashboard_shows_drift_and_halt(self, runs):
        from dashboard.app import build_pipeline_view, load_events, load_states

        (_, _, _), store = runs["strong"]
        pid = _card(store)["pipeline_id"]
        events = [e for e in load_events(store)
                  if (e.get("payload") or {}).get("pipeline_id") == pid]
        view = build_pipeline_view(pid, events, load_states(store).get(pid))
        assert view.drift_events and view.drift_events[0]["features"] == [
            "MonthlyCharges", "tenure"]
        assert not view.drift_halts

        (_, _, _), halt_store = runs["halt"]
        (halt_pid,) = _state(halt_store)
        events = [e for e in load_events(halt_store)
                  if (e.get("payload") or {}).get("pipeline_id") == halt_pid]
        view = build_pipeline_view(halt_pid, events, load_states(halt_store).get(halt_pid))
        assert view.drift_halts and view.final_status == "drift_halt"


# ── 8. Command line ───────────────────────────────────────────────────────────

class TestCommandLine:
    def test_cli_exit_codes(self, binary_data, tmp_path):
        d = binary_data
        with pytest.raises(SystemExit) as exc, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            ignis_main.main([BINARY_OBJECTIVE, "--data", str(d["same"]),
                             "--store-dir", str(tmp_path / "ok"),
                             "--reference", str(d["ref"])])
        assert exc.value.code == 0
        with pytest.raises(SystemExit) as exc, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            ignis_main.main([BINARY_OBJECTIVE, "--data", str(d["strong"]),
                             "--store-dir", str(tmp_path / "halt"),
                             "--reference", str(d["ref"]), "--halt-on-drift"])
        assert exc.value.code == 3

    def test_help_documents_options(self, capsys):
        with pytest.raises(SystemExit):
            ignis_main._parse_args(["--help"])
        text = " ".join(capsys.readouterr().out.split())
        assert "--reference PATH" in text and "--halt-on-drift" in text
        assert "exit code 3" in text and "never the target" in text
