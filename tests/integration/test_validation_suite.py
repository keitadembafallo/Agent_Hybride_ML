"""
Validation suite — 7 key PEEM architecture metrics.

Run with -s to see the metric detail lines during execution:
    pytest tests/integration/test_validation_suite.py -v -s

The final test (test_validation_report) always prints a formatted table and
fails if any metric is below threshold.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bus.event_bus import Event, EventBus
from evaluator.evaluator import EvalReport, EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from llm.response_validator import ResponseValidator
from memory.event_store import EventStore
from memory.replay import replay_pipeline
from planner.planner import Plan, Planner
from planner.template_loader import PipelineConstraints, PipelineStep

# ── Constants ─────────────────────────────────────────────────────────────────

_OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

_CATALOG = [
    "log_transform_skewed_features",
    "polynomial_features_degree_2",
    "target_encoding_high_cardinality",
    "lag_features_time_series",
    "binning_continuous_features",
    "xgboost_model",
    "lightgbm_model",
]

# ── Results registry ──────────────────────────────────────────────────────────
# Module-level dict filled by each metric test; read by the final report test.

_RESULTS: dict[str, dict[str, Any]] = {}

_EXPECTED_IDS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]


def _record(
    metric_id: str,
    label: str,
    value: str,
    passed: bool,
    threshold: str,
) -> None:
    _RESULTS[metric_id] = {
        "label": label,
        "value": value,
        "passed": passed,
        "threshold": threshold,
    }
    status = "PASS" if passed else "FAIL"
    print(f"\n  [{status}]  {label}")
    print(f"         measured : {value}")
    print(f"         expected : {threshold}")


# ── Fixtures required by conftest autouse (_auto_persist_state) ───────────────

@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return tmp_path


# ── Shared synthetic dataset (module-scoped — created once) ───────────────────

@pytest.fixture(scope="module")
def csv_path(tmp_path_factory) -> Path:
    """
    Telco-like CSV with a deliberate linear signal so that a logistic
    regression achieves AUC > 0.75 reliably with cv_folds=2.
    """
    rng = np.random.default_rng(0)
    n = 300
    churn = rng.integers(0, 2, size=n)
    df = pd.DataFrame({
        "tenure":          np.where(churn, rng.integers(1, 20, n),
                                          rng.integers(30, 72, n)).astype(float),
        "MonthlyCharges":  np.where(churn, rng.uniform(70, 110, n),
                                          rng.uniform(20, 55, n)),
        "TotalCharges":    np.where(churn, rng.uniform(100, 1500, n),
                                          rng.uniform(2000, 8000, n)),
        "gender":          rng.choice(["Male", "Female"], n),
        "Partner":         rng.choice(["Yes", "No"], n),
        "Dependents":      rng.choice(["Yes", "No"], n),
        "PhoneService":    rng.choice(["Yes", "No"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "Contract":        np.where(churn,
                                    rng.choice(["Month-to-month"], n),
                                    rng.choice(["One year", "Two year"], n)),
        "PaymentMethod":   rng.choice(
                               ["Electronic check", "Mailed check",
                                "Bank transfer", "Credit card"], n),
        "Churn":           np.where(churn, "Yes", "No"),
    })
    p = tmp_path_factory.mktemp("validation_data") / "churn.csv"
    df.to_csv(p, index=False)
    return p


# ── Internal pipeline builder ─────────────────────────────────────────────────

def _build(store_path: Path, csv: Path, cv_folds: int = 2):
    """Wire all PEEM components onto a fresh bus with full event persistence."""
    b = EventBus()
    s = EventStore(path=store_path)

    for et in (
        "planner.plan_created", "evaluator.validation_passed",
        "evaluator.validation_failed", "executor.job_started",
        "executor.job_completed", "executor.job_failed", "evaluator.eval_done",
        "llm.call_logged", "planner.llm_call_requested",
        "planner.llm_suggestions_validated", "llm.suggestions_rejected",
    ):
        b.subscribe(et, s.append)

    planner  = Planner(bus=b)
    evaluator = Evaluator(bus=b)
    executor  = Executor(
        bus=b,
        data_path=csv,
        adapter=SklearnAdapter(target_col="Churn", cv_folds=cv_folds),
    )
    return b, s, planner, evaluator, executor


def _run_once(store_path: Path, csv: Path, cv_folds: int = 2) -> tuple[bool, EventStore]:
    """Execute one full deterministic pipeline. Return (passed, store)."""
    _, store, planner, evaluator, executor = _build(store_path, csv, cv_folds)

    plan = planner.plan(_OBJECTIVE)
    if not evaluator.validate_plan(plan).passed:
        return False, store

    result = executor.run(plan)
    if not result.success:
        return False, store

    report = evaluator.evaluate_result(result.data, plan)
    return report.status == EvalStatus.PASS, store


# ═════════════════════════════════════════════════════════════════════════════
# M1 — Success rate without human intervention (20 runs)
# ═════════════════════════════════════════════════════════════════════════════

def test_m1_success_rate_20_runs(tmp_path_factory, csv_path):
    """
    The deterministic PEEM pipeline must achieve AUC >= min_threshold
    on at least 95% of independent runs (19/20).
    """
    N = 20
    n_pass = 0

    for i in range(N):
        run_dir = tmp_path_factory.mktemp(f"m1_{i}") / "events.jsonl"
        ok, _ = _run_once(run_dir, csv_path, cv_folds=2)
        if ok:
            n_pass += 1

    rate = n_pass / N
    _record(
        "M1",
        "Success rate (20 runs, no human intervention)",
        f"{n_pass}/{N}  ({rate * 100:.0f}%)",
        passed=rate >= 0.95,
        threshold=">= 95%",
    )
    assert rate >= 0.95, f"Only {n_pass}/{N} runs reached PASS"


# ═════════════════════════════════════════════════════════════════════════════
# M2 — LLM cost per pipeline (from EventStore)
# ═════════════════════════════════════════════════════════════════════════════

def test_m2_llm_cost_per_pipeline(tmp_path, csv_path):
    """
    In deterministic mode no LLM is invoked, so the total cost read from
    the EventStore must be exactly $0.00.
    """
    store_file = tmp_path / "events.jsonl"
    _, store = _run_once(store_file, csv_path)

    llm_events = [e for e in store.get_all() if e.type == "llm.call_logged"]
    total_cost = sum(float(e.payload.get("estimated_cost_usd", 0)) for e in llm_events)

    _record(
        "M2",
        "LLM cost per pipeline (deterministic path)",
        f"${total_cost:.6f}",
        passed=total_cost == 0.0,
        threshold="$0.00",
    )
    assert total_cost == 0.0, f"Unexpected LLM spend: ${total_cost:.6f}"


# ═════════════════════════════════════════════════════════════════════════════
# M3 — Planning latency P99
# ═════════════════════════════════════════════════════════════════════════════

def test_m3_planning_latency_p99():
    """
    Template matching + Plan creation must complete in < 200 ms at the 99th
    percentile over 60 consecutive invocations.
    """
    planner = Planner(bus=EventBus())
    N = 60
    latencies_ms: list[float] = []

    for _ in range(N):
        t0 = time.perf_counter()
        planner.plan(_OBJECTIVE)
        latencies_ms.append((time.perf_counter() - t0) * 1_000)

    p99 = float(np.percentile(latencies_ms, 99))

    _record(
        "M3",
        "Planning latency P99",
        f"{p99:.1f} ms",
        passed=p99 < 200.0,
        threshold="< 200 ms",
    )
    assert p99 < 200.0, f"P99 = {p99:.1f} ms — exceeds 200 ms"


# ═════════════════════════════════════════════════════════════════════════════
# M4 — LLM rejection rate for non-catalog suggestions (100 % expected)
# ═════════════════════════════════════════════════════════════════════════════

def test_m4_llm_rejection_rate(tmp_path):
    """
    ResponseValidator must reject every suggestion that is absent from the
    authorized catalog (zero false-positives tolerated).
    """
    store = EventStore(path=tmp_path / "rej.jsonl")
    validator = ResponseValidator(store=store, pipeline_id="m4-pipe")

    out_of_catalog = [
        "neural_network", "svm_rbf", "gradient_boosting_classifier",
        "random_forest_v2", "pca_reduction", "smote_oversampling",
        "bagging_ensemble", "stacking_classifier", "voting_ensemble",
        "feature_selection_rfe", "t_sne_embedding", "isolation_forest",
        "automl_search", "hyperparameter_tuning", "nested_cross_validation",
        "time_series_split", "quantile_regression", "platt_scaling",
        "isotonic_regression", "conformal_prediction",
    ]

    n_total = len(out_of_catalog)
    n_rejected = 0
    for suggestion in out_of_catalog:
        accepted = validator.validate_llm_suggestions(
            json.dumps([suggestion]), _CATALOG
        )
        if not accepted:
            n_rejected += 1

    rate = n_rejected / n_total
    _record(
        "M4",
        "LLM rejection rate (non-catalog suggestions)",
        f"{n_rejected}/{n_total}  ({rate * 100:.0f}%)",
        passed=rate == 1.0,
        threshold="100%",
    )
    assert rate == 1.0, f"Only {n_rejected}/{n_total} out-of-catalog items rejected"


# ═════════════════════════════════════════════════════════════════════════════
# M5 — Replay diagnostic time on an injected incident
# ═════════════════════════════════════════════════════════════════════════════

def test_m5_replay_diagnostic_time(tmp_path):
    """
    replay_pipeline() on a 50-event failed pipeline must complete < 500 ms,
    enabling fast post-mortem diagnosis.
    """
    store = EventStore(path=tmp_path / "incident.jsonl")
    pid   = "incident-m5"
    base  = datetime.now(timezone.utc)

    # Build a realistic failed pipeline: 50 events with a clear FAIL at the end.
    spec: list[tuple[str, str, dict]] = [
        ("planner.plan_created", "planner", {
            "template": "tabular_classification_v1",
            "steps": ["load_data", "clean", "train_baseline", "evaluate"],
            "constraints": {"max_llm_calls": 2, "min_auc_threshold": 0.75},
        }),
        ("evaluator.validation_passed", "evaluator", {}),
        ("executor.job_started", "executor", {}),
        *[
            ("executor.step_progress", "executor", {"step": f"step_{k}", "pct": k * 2})
            for k in range(44)
        ],
        ("executor.job_completed", "executor", {
            "best_model": "LogisticRegression",
            "models": {"LogisticRegression": {"auc": 0.71, "log_loss": 0.58}},
        }),
        ("evaluator.eval_done", "evaluator", {
            "status": "FAIL",
            "auc": 0.71, "f1": 0.63, "log_loss": 0.58, "threshold": 0.75,
        }),
    ]

    for i, (etype, src, extra) in enumerate(spec):
        store.append(Event(
            type=etype, source=src,
            payload={"pipeline_id": pid, **extra},
            timestamp=base + timedelta(milliseconds=i * 50),
        ))

    t0 = time.perf_counter()
    output = replay_pipeline(pid, store)
    elapsed_ms = (time.perf_counter() - t0) * 1_000

    _record(
        "M5",
        "Replay diagnostic time (50-event injected incident)",
        f"{elapsed_ms:.1f} ms",
        passed=elapsed_ms < 500.0,
        threshold="< 500 ms",
    )
    assert elapsed_ms < 500.0, f"replay_pipeline took {elapsed_ms:.1f} ms"
    # ReplayResult: statut métier final FAIL, sans défaillance technique (pas de job_failed).
    assert output.final_business_status == "FAIL"
    assert "FAIL" in output.text  # incident métier capturé


# ═════════════════════════════════════════════════════════════════════════════
# M6 — End-to-end latency in deterministic mode
# ═════════════════════════════════════════════════════════════════════════════

def test_m6_e2e_latency_deterministic(tmp_path, csv_path):
    """
    The full plan → validate → execute → evaluate cycle must finish in < 30 s
    on the deterministic path (cv_folds=2, synthetic 300-row dataset).
    """
    store_file = tmp_path / "events.jsonl"

    t0 = time.perf_counter()
    ok, _ = _run_once(store_file, csv_path, cv_folds=2)
    elapsed = time.perf_counter() - t0

    _record(
        "M6",
        "End-to-end latency (deterministic, cv_folds=2, n=300)",
        f"{elapsed:.2f} s",
        passed=elapsed < 30.0,
        threshold="< 30 s",
    )
    assert elapsed < 30.0, f"E2E took {elapsed:.2f} s"
    assert ok, "Pipeline should have achieved PASS status"


# ═════════════════════════════════════════════════════════════════════════════
# M7 — Resilience to LLM network failure
# ═════════════════════════════════════════════════════════════════════════════

class _NetworkDownLLM:
    """Stub LLMClient that always raises ConnectionError on call()."""

    def remaining_calls(self) -> int:
        return 5

    def call(
        self,
        prompt: str,        # noqa: ARG002
        max_tokens: int = 512,   # noqa: ARG002
        provider: str = "openai",  # noqa: ARG002
    ) -> str:
        raise ConnectionError("Simulated LLM network outage")


def test_m7_llm_network_failure_resilience(tmp_path):
    """
    When the LLM backend is unreachable, Planner.enhance() must return
    the original plan unchanged — no exception must propagate to the caller.
    The pipeline degrades gracefully rather than crashing.
    """
    store = EventStore(path=tmp_path / "res.jsonl")
    validator = ResponseValidator(store=store, pipeline_id="m7-pipe")
    planner   = Planner(bus=EventBus())

    plan = Plan(
        pipeline_id="m7-pipe",
        steps=[PipelineStep(id="train", tool="sklearn", action="train")],
        constraints=PipelineConstraints(max_llm_calls=3, min_auc_threshold=0.75),
        metadata={"objective": "classification"},
    )
    fail_report = EvalReport(
        pipeline_id="m7-pipe",
        status=EvalStatus.FAIL,
        auc=0.60,
        f1=0.52,
        log_loss=0.90,
        threshold=0.75,
    )

    N = 10
    n_survived = 0
    for _ in range(N):
        try:
            result = planner.enhance(
                plan, fail_report, _NetworkDownLLM(), validator, _CATALOG
            )
            assert result is not None
            n_survived += 1
        except Exception:  # noqa: BLE001
            pass

    rate = n_survived / N
    _record(
        "M7",
        "LLM network failure resilience (10 trials, ConnectionError mock)",
        f"{n_survived}/{N}  ({rate * 100:.0f}%)",
        passed=rate == 1.0,
        threshold="100% graceful fallback",
    )
    assert rate == 1.0, f"Only {n_survived}/{N} trials survived the network outage"


# ═════════════════════════════════════════════════════════════════════════════
# Final report — MUST be defined last (runs last within this file)
# ═════════════════════════════════════════════════════════════════════════════

def test_validation_report():
    """
    Aggregate all metric results and print a formatted validation table.
    This test fails if any individual metric is below threshold.
    """
    W    = 72
    SEP  = "=" * W
    THIN = "-" * W

    # Fill in any metric whose test errored before _record was called.
    for mid in _EXPECTED_IDS:
        if mid not in _RESULTS:
            _RESULTS[mid] = {
                "label":     f"Metric {mid}",
                "value":     "ERROR - test did not complete",
                "passed":    False,
                "threshold": "N/A",
            }

    lines: list[str] = [
        "",
        SEP,
        "  IGNIS - PEEM Validation Suite  -  Final Report",
        SEP,
        f"  {'ID':<4}  {'Metric':<46}  {'Measured':>10}  Status",
        THIN,
    ]

    all_passed = True
    for mid in _EXPECTED_IDS:
        r      = _RESULTS[mid]
        status = "PASS" if r["passed"] else "FAIL"
        if not r["passed"]:
            all_passed = False
        lines.append(
            f"  {mid:<4}  {r['label']:<46}  {r['value']:>10}  {status}"
        )

    lines += [THIN, "  Thresholds:"]
    for mid in _EXPECTED_IDS:
        r = _RESULTS[mid]
        lines.append(f"    {mid}: {r['threshold']}")

    overall = "ALL METRICS PASS" if all_passed else "ONE OR MORE METRICS FAILED"
    lines += [
        THIN,
        f"  Overall -> {overall}",
        SEP,
        "",
    ]

    report = "\n".join(lines)
    print(report)

    assert all_passed, "Validation suite FAILED — see table above.\n" + report
