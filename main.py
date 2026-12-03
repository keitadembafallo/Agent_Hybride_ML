"""
agent-peem — CLI entry point

Usage:
    python main.py "pipeline churn CSV" [--data path/to/data.csv]

Orchestration: Planner → Evaluator.validate_plan → Executor.run → Evaluator.evaluate_result
All components communicate exclusively through the EventBus.
Zero LLM calls in the deterministic path.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Ensure Unicode output works on Windows consoles using cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from bus.event_bus import Event, EventBus
from evaluator.evaluator import (
    DRIFT_HALT_THRESHOLD,
    DRIFT_THRESHOLD,
    EvalReport,
    EvalStatus,
    Evaluator,
    build_reference_snapshot,
)
from evaluator.multiclass_metrics import AUC_METRIC as MULTICLASS_AUC_METRIC
from evaluator.multiclass_metrics import weak_classes as _weak_classes
from executor.adapters.sklearn_adapter import (
    SklearnAdapter,
    supported_suggestions,
)
from executor.executor import Executor
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.objective import ObjectiveError, parse_objective, resolve_target
from planner.planner import TASK_MULTICLASS, Plan, Planner, PlannerException
from evaluator.regression_metrics import METRIC_LABEL as R2_LABEL
from evaluator.regression_metrics import MIN_USABLE_R2
from planner.planner import REGRESSION_METRIC, TASK_REGRESSION, plan_task


# ── Display helpers ───────────────────────────────────────────────────────────

SEP = "─" * 60


def _header(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def _ok(msg: str) -> None:
    print(f"  [OK]  {msg}")


def _err(msg: str) -> None:
    print(f"  [ERR] {msg}", file=sys.stderr)


def _info(msg: str) -> None:
    print(f"        {msg}")


# ── Wire-up ───────────────────────────────────────────────────────────────────

class _DefaultTarget(str):
    """Equal to "Churn", but marks a target that was NOT given explicitly, so an
    objective-level target ("cible Fraude") can still apply (cli > objectif > défaut)."""


_DEFAULT_TARGET = _DefaultTarget("Churn")
_LLM_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
_LLM_SDK_PACKAGE = {
    "openai": "openai",
    "anthropic": "anthropic",
}


def _missing_llm_api_key(provider: str) -> str | None:
    """Load an optional local .env only for an enabled LLM provider."""
    key_name = _LLM_KEY_ENV.get(provider)
    if key_name is None:
        return f"unknown provider '{provider}'"
    # python-dotenv is an existing project dependency. It stays off the
    # deterministic path, alongside the provider SDK imports.
    from dotenv import load_dotenv

    load_dotenv()
    return None if os.environ.get(key_name) else key_name


def _missing_llm_sdk(provider: str) -> str | None:
    """Return the provider SDK package name when it is not installed.

    ``importlib.util.find_spec`` locates the module without importing it, so the
    deterministic path and the pre-flight check never load a provider SDK.
    """
    package = _LLM_SDK_PACKAGE.get(provider)
    if package is None:
        return None
    return None if importlib.util.find_spec(package) is not None else package


def _preresolve_target(objective: str, cli_target: str | None) -> str:
    """Target the adapter is built with, BEFORE planning (cli > objectif > défaut).

    Same pure rule as Planner.plan, which records it in planner.plan_created.  An
    invalid objective falls back here; planner.plan then rejects it (code 1)
    before anything runs.
    """
    try:
        objective_target = parse_objective(objective).target
    except ObjectiveError:
        objective_target = None
    value, _source, _conflict = resolve_target(
        objective_target, cli_target, str(_DEFAULT_TARGET)
    )
    return value


def _build_components(
    data_path: Path, store_dir: Path, target: str = _DEFAULT_TARGET,
    positive_label: str | None = None,
):
    bus = EventBus()
    store = EventStore(path=store_dir / "events.jsonl")
    state = StateManager(path=store_dir / "state.json")

    # Persist every event that crosses the bus
    def _persist(event: Event) -> None:
        store.append(event)

    for event_type in (
        "planner.plan_created",
        "planner.llm_call_requested",
        "planner.llm_enhance_error",
        "planner.llm_suggestions_validated",
        "planner.suggestion_applied",
        "planner.suggestions_reverted",
        "evaluator.validation_passed",
        "evaluator.validation_failed",
        "executor.job_started",
        "executor.job_completed",
        "executor.job_failed",
        "executor.model_exported",
        "evaluator.eval_done",
        "evaluator.test_eval_done",
        # Published only when --reference is given (drift check, opt-in).
        "evaluator.drift_detected",
        "evaluator.drift_halt",
        "pipeline.drift_checked",
        "llm.call_attempted",
        "llm.call_logged",
        "llm.suggestions_rejected",
        "llm.unavailable",
        "llm.internal_error",
        "pipeline.concluded",
    ):
        bus.subscribe(event_type, _persist)

    planner  = Planner(bus=bus)
    evaluator = Evaluator(bus=bus)
    executor  = Executor(
        bus=bus,
        data_path=data_path,
        adapter=SklearnAdapter(
            target_col=target, cv_folds=5, positive_label=positive_label
        ),
    )
    return bus, store, state, planner, evaluator, executor


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_pipeline(
    objective: str,
    data_path: Path,
    store_dir: Path,
    target: str = _DEFAULT_TARGET,
    llm_provider: str = "off",
    llm_client=None,
    positive_label: str | None = None,
    reference_path: Path | None = None,
    halt_on_drift: bool = False,
) -> int:
    """
    Run the deterministic pipeline, optionally entering the existing correction
    loop after a failed CV report.  ``llm_client`` is test-only dependency
    injection; the CLI never exposes a simulation option.  ``positive_label``
    (binary only) is the target value encoded as the positive class.
    ``reference_path`` (opt-in) enables the PSI drift check before training;
    ``halt_on_drift`` stops the run (exit code 3) on a strong drift.
    """
    if halt_on_drift and reference_path is None:
        _err("--halt-on-drift requires --reference PATH (reference CSV).")
        return 1

    if llm_provider != "off" and llm_client is None:
        missing_key = _missing_llm_api_key(llm_provider)
        if missing_key:
            _err(
                f"LLM provider '{llm_provider}' requires {missing_key}. "
                "Set it in the environment or .env before running with --llm."
            )
            return 1
        missing_sdk = _missing_llm_sdk(llm_provider)
        if missing_sdk:
            _err(
                f"LLM provider '{llm_provider}' requires the '{missing_sdk}' SDK, "
                f"which is not installed. Install it with: pip install {missing_sdk}"
            )
            return 1

    if llm_provider != "off":
        _info(
            f"LLM enabled: provider={llm_provider}; transmitted data is limited to "
            "aggregate metrics, dataset shape, total missing values and the "
            "authorised suggestion catalog (no CSV row values or column names)."
        )

    cli_target = None if isinstance(target, _DefaultTarget) else target
    resolved_target = _preresolve_target(objective, cli_target)
    # The keyword is passed only when the option is given, so callers that
    # replace _build_components with the historical 3-argument form still work.
    bus, store, state, planner, evaluator, executor = _build_components(
        data_path, store_dir, resolved_target,
        **({} if positive_label is None else {"positive_label": positive_label}),
    )
    events_before = len(store.get_all())

    t_start = time.perf_counter()

    # ── Step 1: Plan ──────────────────────────────────────────────────────────
    _header("Step 1 — Planner")
    try:
        plan = planner.plan(objective, target=cli_target, default_target=str(_DEFAULT_TARGET))
    except PlannerException as exc:
        _err(f"Planning failed: {exc}")
        return 1

    _ok(f"Template matched : {plan.metadata['template']}")
    _ok(f"Pipeline ID      : {plan.pipeline_id}")
    _info(f"Steps ({len(plan.steps)})        : {' → '.join(s.id for s in plan.steps)}")
    _info(f"Max LLM calls    : {plan.constraints.max_llm_calls}")
    _info(f"Min {_metric_label(plan)} threshold: {plan.constraints.min_auc_threshold}")
    resolution = plan.metadata.get("objective_resolution") or {}
    if resolution:
        _info(f"Objective (norm.): {resolution['objective_normalized']}")
        _info(f"Keywords         : {', '.join(resolution['matched_keywords'])}")
        _info(f"Threshold source : {resolution['threshold']['source']}")
        if resolution.get("threshold_warning"):
            _err(f"WARNING: {resolution['threshold_warning']}")
        _info(
            f"Target           : {resolution['target']['value']} "
            f"(source: {resolution['target']['source']})"
        )
        if resolution["target"]["conflict"]:
            _err(f"WARNING: {resolution['target']['conflict']}")

    # ── Step 2: Validate plan ─────────────────────────────────────────────────
    _header("Step 2 — Evaluator: validate_plan")
    validation = evaluator.validate_plan(plan)

    if not validation.passed:
        _err("Plan validation FAILED:")
        for e in validation.errors:
            _err(f"  • {e}")
        return 1

    _ok("Plan structure is valid — all constraints coherent")

    # ── Step 2b: Drift check (opt-in, before any training) ────────────────────
    drift_state: dict = {}
    if reference_path is not None:
        code, drift_state = _check_drift(
            bus=bus, evaluator=evaluator, state=state, plan=plan,
            data_path=data_path, reference_path=Path(reference_path),
            target=resolved_target, halt_on_drift=halt_on_drift,
        )
        if code is not None:
            return code

    # ── Step 3: Execute ───────────────────────────────────────────────────────
    _header("Step 3 — Executor: run")
    result = executor.run(plan)

    if not result.success:
        _err(f"Execution failed: {result.error}")
        return 1

    if plan_task(plan) == TASK_REGRESSION:
        # Regression: own console (R², RMSE, MAE — never "AUC"), same
        # orchestration (Evaluator, bounded loop, single hold-out, verdict).
        return _run_regression_tail(
            bus=bus, store=store, state=state, planner=planner,
            evaluator=evaluator, executor=executor, plan=plan, result=result,
            llm_provider=llm_provider, llm_client=llm_client,
            store_dir=store_dir, t_start=t_start, events_before=events_before,
            drift_state=drift_state,
        )

    models = result.data.get("models", {})
    _ok(f"Execution succeeded  ({len(models)} model(s) trained)")
    for model_name, metrics in models.items():
        marker = " ← best" if model_name == result.data.get("best_model") else ""
        _info(f"  {model_name:25s} AUC={metrics['auc']:.4f}  log-loss={metrics['log_loss']:.4f}{marker}")
    if positive_label is not None:
        positive = next(
            (label for label, code in (result.data.get("target_classes") or {}).items()
             if code == 1),
            positive_label,
        )
        _info(f"Positive class   : {positive} (source: --positive-label)")

    # Persist final execution state
    state.set_pipeline_state(plan.pipeline_id, {
        "status": "completed",
        "target": result.data.get("target"),
        "target_classes": result.data.get("target_classes"),
        "best_model": result.data.get("best_model"),
        "models": {k: {"auc": v["auc"], "log_loss": v["log_loss"]} for k, v in models.items()},
        **drift_state,  # empty without --reference: state unchanged
    })

    # ── Step 4: Evaluate result ───────────────────────────────────────────────
    _header("Step 4 — Evaluator: evaluate_result")
    report = evaluator.evaluate_result(result.data, plan)

    _ok(f"AUC      : {report.auc:.4f}  (threshold: {report.threshold})")
    _ok(f"F1       : {report.f1:.4f}")
    _ok(f"Log-loss : {report.log_loss:.4f}")
    if report.task == TASK_MULTICLASS:
        _info("Task             : multiclass — AUC one-vs-rest macro, F1 macro")
        per_class = ", ".join(
            f"{label}={auc:.4f}" for label, auc in (report.auc_per_class or {}).items()
        )
        _info(f"AUC per class (CV): {per_class}")

    if llm_provider != "off" and report.status == EvalStatus.FAIL:
        if llm_client is None:
            # LLM imports stay wholly outside the deterministic path.
            from llm.llm_client import LLMClient
            from llm.response_validator import ResponseValidator

            llm_client = LLMClient(
                state=state, store=store, pipeline_id=plan.pipeline_id,
                max_llm_calls=plan.constraints.max_llm_calls,
                provider=llm_provider, bus=bus,
            )
        else:
            # A simulated client is injected only by a function caller (tests),
            # never by a command-line option.
            if callable(llm_client):
                llm_client = llm_client(
                    state=state, store=store, pipeline_id=plan.pipeline_id,
                    max_llm_calls=plan.constraints.max_llm_calls,
                    provider=llm_provider, bus=bus,
                )
            _info("LLM client injected for this programmatic run.")

        from llm.response_validator import ResponseValidator

        catalog = json.loads(
            (Path(__file__).parent / "llm" / "suggestion_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        outcome = run_correction_loop(
            bus=bus, planner=planner, evaluator=evaluator, executor=executor,
            llm_client=llm_client,
            validator=ResponseValidator(
                store=store, pipeline_id=plan.pipeline_id, bus=bus
            ),
            plan=plan, report=report, result_data=result.data, catalog=catalog,
            profile=result.data.get("profile"), state=state, store_dir=store_dir,
        )
        final = outcome.final
        result_data = outcome.result_data
        summary_llm_calls = outcome.llm_calls
    else:
        final = _conclude_with_holdout(
            bus=bus, evaluator=evaluator, executor=executor, state=state,
            plan=plan, report=report, result_data=result.data, llm_calls=0,
            applied=[], store_dir=store_dir, correction_attempted=False,
        )
        result_data = result.data
        summary_llm_calls = 0

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    _header("Summary")
    status_label = f"[{final.verdict}]"
    print(f"  {status_label} reason={final.reason}")
    _info(f"AUC CV          : {final.auc_cv:.4f}")
    _info(
        "AUC test        : " + (
            "non mesurée (hold-out ignoré)" if final.auc_test is None
            else f"{final.auc_test:.4f}"
        )
    )
    if final.holdout_skipped:
        _err("WARNING: hold-out ignoré; verdict fondé sur la CV seule.")
    for message in _weak_class_messages(final):
        _err(f"WARNING: {message}")
    if final.verdict in ("PASS_WITH_RESERVE", "FAIL"):
        _info(f"Recommendation  : {final.recommendation}")
        _err(_final_warning(final))
    _info(f"Best model      : {result_data.get('best_model')}")
    _info(f"LLM calls       : {summary_llm_calls}")
    _info(f"Events persisted: {len(store.get_all()) - events_before}")
    _info(f"Elapsed         : {elapsed:.2f}s")
    print()

    return exit_code_for_verdict(final.verdict)


# ── Drift check (opt-in: --reference) ─────────────────────────────────────────

_EVENT_DRIFT_CHECKED = "pipeline.drift_checked"
DRIFT_HALT_EXIT_CODE = 3


def _read_csv_for_drift(path: Path, what: str):
    """Read a CSV for the drift check; None (message printed) when unreadable."""
    import pandas as pd

    if not path.is_file():
        _err(f"{what} file not found: {path}")
        return None
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, ValueError,
            pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        _err(f"Cannot read {what.lower()} file {path}: {type(exc).__name__}: {exc}")
        return None


def _check_drift(
    *, bus: EventBus, evaluator: Evaluator, state: StateManager, plan: Plan,
    data_path: Path, reference_path: Path, target: str, halt_on_drift: bool,
) -> tuple[int | None, dict]:
    """PSI drift of the run data against a reference CSV, BEFORE training.

    Monitored columns (automatic): numeric columns of the reference, minus the
    resolved target, minus degenerate ones (fewer than 10 distinct values),
    that are present and numeric in the run data.  Returns ``(exit_code, {})``
    to stop the run (1: unusable reference/data, 3: drift halt), else
    ``(None, {"drift_detected": bool, "drift_features": [...]})``.
    """
    from pandas.api.types import is_numeric_dtype

    _header("Step 2b — Evaluator: detect_drift")
    ref_df = _read_csv_for_drift(reference_path, "Reference")
    if ref_df is None:
        return 1, {}
    current = _read_csv_for_drift(data_path, "Data")
    if current is None:
        return 1, {}

    snapshot = build_reference_snapshot(ref_df, target_col=target)
    monitored = [
        c for c in snapshot["features"]
        if c in current.columns and is_numeric_dtype(current[c])
    ]
    if not monitored:
        _err(
            "No column in common between the reference and the data that can be "
            "monitored (numeric, at least 10 distinct values in the reference, "
            f"target '{target}' excluded) — drift check impossible."
        )
        return 1, {}

    report = evaluator.detect_drift(
        current, snapshot, plan.pipeline_id, continuous_cols=monitored,
        halt_on_drift=halt_on_drift, target_col=target,
    )
    missing = [c for c in snapshot["features"] if c not in monitored]
    bus.publish(Event(type=_EVENT_DRIFT_CHECKED, source="orchestrator", payload={
        "pipeline_id": plan.pipeline_id,
        "drift_detected": report.has_drift,
        "features": list(report.drifted_features),
        "max_feature": report.max_feature,
        "max_psi": report.max_psi,
        "psi": dict(report.per_feature),
        "monitored": monitored,
        "excluded": list(report.excluded_features),
        "missing": missing,
        "target_col": target,
        "threshold": DRIFT_THRESHOLD,
        "halt_on_drift": halt_on_drift,
        "halt_threshold": DRIFT_HALT_THRESHOLD,
        "halted": report.halted,
        "reference": str(reference_path),
    }))

    _info(f"Reference        : {reference_path} ({snapshot['n_rows']} rows)")
    _info(f"Monitored columns: {', '.join(monitored)} (target '{target}' excluded)")
    if report.excluded_features or missing:
        _info(f"Not monitored    : {sorted(set(report.excluded_features) | set(missing))}")
    for col in monitored:
        flag = "  ← drift" if col in report.drifted_features else ""
        _info(f"  {col:25s} PSI={report.per_feature[col]:.4f}{flag}")
    features = list(report.drifted_features)
    if not report.has_drift:
        _ok(f"No drift (max PSI {report.max_psi:.4f} < {DRIFT_THRESHOLD})")
    elif report.halted:
        _err(
            f"Drift halt: {features}, max PSI {report.max_psi:.4f} >= "
            f"{DRIFT_HALT_THRESHOLD} — run stopped before training "
            f"(exit code {DRIFT_HALT_EXIT_CODE})."
        )
        state.set_pipeline_state(plan.pipeline_id, {
            "status": "drift_halt", "drift_detected": True,
            "drift_features": features,
        })
        return DRIFT_HALT_EXIT_CODE, {}
    else:
        _err(
            f"WARNING: drift detected on {features} (PSI >= {DRIFT_THRESHOLD}, "
            f"max {report.max_feature}={report.max_psi:.4f}) — run continues."
        )
    return None, {"drift_detected": report.has_drift, "drift_features": features}


# ── Regression (tabular_regression_v1) ────────────────────────────────────────

def _metric_label(plan) -> str:
    """Console name of the decision metric: "AUC" for every classification plan
    (output unchanged), "R²" for a regression plan."""
    return R2_LABEL if plan_task(plan) == TASK_REGRESSION else "AUC"


def _make_llm_client(llm_client, *, state, store, plan, llm_provider, bus):
    """Same client construction as run_pipeline (real provider or test factory)."""
    if llm_client is None:
        from llm.llm_client import LLMClient

        return LLMClient(
            state=state, store=store, pipeline_id=plan.pipeline_id,
            max_llm_calls=plan.constraints.max_llm_calls,
            provider=llm_provider, bus=bus,
        )
    if callable(llm_client):
        llm_client = llm_client(
            state=state, store=store, pipeline_id=plan.pipeline_id,
            max_llm_calls=plan.constraints.max_llm_calls,
            provider=llm_provider, bus=bus,
        )
    _info("LLM client injected for this programmatic run.")
    return llm_client


def _fmt_opt(value) -> str:
    return "non mesuré (hold-out ignoré)" if value is None else f"{value:.4f}"


def _run_regression_tail(
    *, bus, store, state, planner, evaluator, executor, plan, result,
    llm_provider, llm_client, store_dir, t_start, events_before,
    drift_state: dict | None = None,
) -> int:
    """Steps 3 (report) and 4, bounded correction loop, single hold-out and
    summary for a regression plan.  Same components, same events and same
    verdict codes as classification; the console names R², never AUC."""
    data = result.data
    models = data.get("models", {})
    _ok(f"Execution succeeded  ({len(models)} model(s) trained)")
    for model_name, m in models.items():
        marker = " ← best" if model_name == data.get("best_model") else ""
        _info(
            f"  {model_name:25s} R²={m['r2']:.4f}  RMSE={m['rmse']:.4f}  "
            f"MAE={m['mae']:.4f}{marker}"
        )
    state.set_pipeline_state(plan.pipeline_id, {
        "status": "completed",
        "task": TASK_REGRESSION,
        "metric": REGRESSION_METRIC,
        "target": data.get("target"),
        "best_model": data.get("best_model"),
        "models": {k: {"r2": v["r2"], "rmse": v["rmse"], "mae": v["mae"]}
                   for k, v in models.items()},
        **(drift_state or {}),  # empty without --reference: state unchanged
    })

    _header("Step 4 — Evaluator: evaluate_result")
    report = evaluator.evaluate_result(data, plan)
    _ok(f"R²       : {report.r2:.4f}  (threshold: {report.threshold})")
    _ok(f"RMSE     : {report.rmse:.4f}")
    _ok(f"MAE      : {report.mae:.4f}")
    _info("Task             : regression — decision on R² (CV); RMSE/MAE in target units")
    stats = data.get("target_stats") or {}
    if stats:
        _info(
            f"Target (train)   : min={stats['min']:.4g}  max={stats['max']:.4g}  "
            f"mean={stats['mean']:.4g}  std={stats['std']:.4g}"
        )

    if llm_provider != "off" and report.status == EvalStatus.FAIL:
        from llm.response_validator import ResponseValidator

        llm_client = _make_llm_client(
            llm_client, state=state, store=store, plan=plan,
            llm_provider=llm_provider, bus=bus,
        )
        catalog = json.loads(
            (Path(__file__).parent / "llm" / "suggestion_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        outcome = run_correction_loop(
            bus=bus, planner=planner, evaluator=evaluator, executor=executor,
            llm_client=llm_client,
            validator=ResponseValidator(store=store, pipeline_id=plan.pipeline_id, bus=bus),
            plan=plan, report=report, result_data=data, catalog=catalog,
            profile=data.get("profile"), state=state, store_dir=store_dir,
        )
        final, result_data, llm_calls = outcome.final, outcome.result_data, outcome.llm_calls
        last_report = outcome.report
    else:
        final = _conclude_with_holdout(
            bus=bus, evaluator=evaluator, executor=executor, state=state,
            plan=plan, report=report, result_data=data, llm_calls=0,
            applied=[], store_dir=store_dir, correction_attempted=False,
        )
        result_data, llm_calls, last_report = data, 0, report

    elapsed = time.perf_counter() - t_start
    _header("Summary")
    print(f"  [{final.verdict}] reason={final.reason} (métrique de décision : R²)")
    _info(f"R² CV           : {final.auc_cv:.4f}")
    _info(f"R² test         : {_fmt_opt(final.auc_test)}")
    _info(f"RMSE CV / test  : {last_report.rmse:.4f} / {_fmt_opt(final.rmse_test)}")
    _info(f"MAE  CV / test  : {last_report.mae:.4f} / {_fmt_opt(final.mae_test)}")
    if final.holdout_skipped:
        _err("WARNING: hold-out ignoré; verdict fondé sur la CV seule.")
    if final.verdict in ("PASS_WITH_RESERVE", "FAIL") or final.recommendation == "non_exploitable":
        _info(f"Recommendation  : {final.recommendation}")
        _err(_final_warning(final))
    _info(f"Best model      : {result_data.get('best_model')}")
    _info(f"LLM calls       : {llm_calls}")
    _info(f"Events persisted: {len(store.get_all()) - events_before}")
    _info(f"Elapsed         : {elapsed:.2f}s")
    print()
    return exit_code_for_verdict(final.verdict)


# ── Résilience LLM (coupure réseau) ───────────────────────────────────────────

_EVENT_LLM_UNAVAILABLE = "llm.unavailable"
_EVENT_LLM_INTERNAL_ERROR = "llm.internal_error"
_EVENT_PIPELINE_CONCLUDED = "pipeline.concluded"
MIN_USABLE_AUC = 0.6


@dataclass(frozen=True)
class FinalVerdict:
    verdict: str
    reason: str
    recommendation: str
    auc_cv: float
    auc_test: float | None
    holdout_skipped: bool
    # Multi-class only: classes whose one-vs-rest AUC (test if measured, else
    # CV) is below MIN_USABLE_AUC.  Informative: the verdict is unchanged.
    weak_classes: tuple = ()
    weak_macro_auc: float | None = None
    # Regression only (auc_cv/auc_test then carry R²).
    rmse_test: float | None = None
    mae_test: float | None = None


def _weak_class_messages(final: FinalVerdict) -> list[str]:
    return [
        f"classe {w['classe']} peu discriminée (AUC {w['auc']:.2f} < "
        f"{MIN_USABLE_AUC}) malgré une AUC macro de {final.weak_macro_auc:.2f}"
        for w in final.weak_classes
    ]


def _final_verdict(
    report: EvalReport,
    holdout: dict,
    *,
    llm_outage: bool = False,
    correction_attempted: bool = False,
) -> FinalVerdict:
    """Derive the post-loop business verdict; ``report.status`` remains CV-only."""
    auc_test = holdout.get("auc_test")
    skipped = bool(holdout.get("holdout_skipped"))
    if report.status == EvalStatus.PASS:
        if not skipped and auc_test is not None and auc_test < report.threshold:
            verdict, reason = "PASS_WITH_RESERVE", "test_threshold_not_met"
        else:
            verdict, reason = "PASS", "auc_threshold_met"
    elif llm_outage:
        verdict, reason = "FAIL", "llm_unavailable_fallback"
    elif not correction_attempted:
        verdict, reason = "FAIL", "no_correction_attempted"
    else:
        verdict, reason = "FAIL", "correction_loop_exhausted"

    if getattr(report, "task", "binary") == TASK_REGRESSION:
        # Same verdict and reasons; floor: R² (test, else CV) <= 0 is not
        # better than predicting the mean → non_exploitable.
        usable_r2 = report.auc if skipped else auc_test
        if usable_r2 is not None and usable_r2 <= MIN_USABLE_R2:
            recommendation = "non_exploitable"
        elif verdict == "PASS":
            recommendation = "utilisable"
        else:
            recommendation = "prudence"
        return FinalVerdict(
            verdict=verdict, reason=reason, recommendation=recommendation,
            auc_cv=report.auc, auc_test=auc_test, holdout_skipped=skipped,
            rmse_test=holdout.get("rmse_test"), mae_test=holdout.get("mae_test"),
        )
    usable_auc = report.auc if skipped else auc_test
    if usable_auc is not None and usable_auc < MIN_USABLE_AUC:
        recommendation = "non_exploitable"
    elif verdict == "PASS":
        recommendation = "utilisable"
    else:
        recommendation = "prudence"
    weak: tuple = ()
    weak_macro = None
    if getattr(report, "task", "binary") == TASK_MULTICLASS:
        # Same source rule as the usable AUC: test when measured, else CV.
        if not skipped and holdout.get("auc_per_class_test") is not None:
            per_class = holdout.get("auc_per_class_test")
        else:
            per_class = report.auc_per_class
        weak = tuple(_weak_classes(per_class, MIN_USABLE_AUC))
        weak_macro = usable_auc
    return FinalVerdict(
        verdict=verdict, reason=reason, recommendation=recommendation,
        auc_cv=report.auc, auc_test=auc_test, holdout_skipped=skipped,
        weak_classes=weak, weak_macro_auc=weak_macro,
    )


def _final_warning(final: FinalVerdict) -> str:
    """Return the user-visible warning for a non-terminal-success verdict."""
    prefix = f"WARNING: verdict {final.verdict} — {final.reason}; recommendation={final.recommendation}."
    if final.recommendation == "non_exploitable":
        if final.verdict == "PASS_WITH_RESERVE":
            return prefix + " Ne pas utiliser ce modèle malgré le mot PASS du verdict."
        return prefix + " Ne pas utiliser ce modèle."
    return prefix


def exit_code_for_verdict(verdict: str) -> int:
    """Map the terminal business verdict to the documented CLI exit code."""
    return {"PASS": 0, "PASS_WITH_RESERVE": 2, "FAIL": 1}[verdict]


def _conclude_with_holdout(
    *, bus: EventBus, evaluator: Evaluator, executor: Executor, state: StateManager | None,
    plan: Plan, report: EvalReport, result_data: dict, llm_calls: int,
    applied: list[str], store_dir: Path | None, llm_outage: bool = False,
    correction_attempted: bool = False, reverted: list[str] | None = None,
) -> FinalVerdict:
    """Measure the untouched test set once, persist its trace and close the run."""
    # Export the fitted final model BEFORE the hold-out trace event, so the
    # terminal event stays pipeline.concluded (existing contract). The artifact
    # is fitted on the train partition only; it is the very object measured on
    # the hold-out just below. Without a store_dir nothing is written.
    export: dict | None = None
    export_model = getattr(executor, "export_model", None)
    if store_dir is not None and export_model is not None:
        try:
            candidate = export_model(
                pipeline_id=plan.pipeline_id, dest_dir=store_dir
            )
        except Exception as exc:  # export must never crash a concluded run
            _err(f"Model export failed: {type(exc).__name__}: {exc}")
        else:
            if isinstance(candidate, dict):
                export = candidate

    # A minimal executor supplied by an orchestrator caller may not expose the
    # optional hold-out hook; in that case the verdict rests on CV alone instead
    # of crashing the conclusion.
    evaluate_holdout = getattr(executor, "evaluate_holdout", None)
    if evaluate_holdout is None:
        holdout = {
            "holdout_skipped": True,
            "holdout_reason": "executor does not expose hold-out evaluation",
        }
    else:
        holdout = evaluate_holdout()
    test_event = evaluator.publish_holdout_evaluation(holdout, report)
    final = _final_verdict(
        report, holdout, llm_outage=llm_outage,
        correction_attempted=correction_attempted,
    )

    existing = state.get_pipeline_state(plan.pipeline_id) if state is not None else None
    existing = existing or {}
    existing.update({
        "status": "completed", "best_model": result_data.get("best_model"),
        "verdict": final.verdict, "reason": final.reason,
        "auc_cv": final.auc_cv, "auc_test": final.auc_test,
        "recommendation": final.recommendation,
        "holdout_skipped": final.holdout_skipped,
    })
    if state is not None:
        state.set_pipeline_state(plan.pipeline_id, existing)

    payload = {
        "pipeline_id": plan.pipeline_id, "verdict": final.verdict,
        "target": result_data.get("target"),
        "target_classes": result_data.get("target_classes"),
        # Kept for replay compatibility; new consumers must use ``verdict``.
        "business_status": final.verdict, "reason": final.reason,
        "auc_cv": final.auc_cv, "auc_test": final.auc_test,
        "recommendation": final.recommendation, "llm_calls": llm_calls,
        "holdout_skipped": final.holdout_skipped,
        "holdout_reason": holdout.get("holdout_reason", ""),
        "best_model": result_data.get("best_model"),
        "gap": test_event["gap"],
    }
    multiclass = getattr(report, "task", "binary") == TASK_MULTICLASS
    if multiclass:  # binary payload unchanged
        payload["task"] = TASK_MULTICLASS
        payload["weak_classes"] = list(final.weak_classes)
    regression = getattr(report, "task", "binary") == TASK_REGRESSION
    if regression:  # auc_cv/auc_test/gap carry R² here; explicit fields added
        payload.update({
            "task": TASK_REGRESSION, "metric": REGRESSION_METRIC,
            "r2_cv": final.auc_cv, "r2_test": final.auc_test,
            "rmse_test": final.rmse_test, "mae_test": final.mae_test,
        })
    bus.publish(Event(type=_EVENT_PIPELINE_CONCLUDED, source="orchestrator", payload=payload))

    card = {
        "pipeline_id": plan.pipeline_id, "verdict": final.verdict,
        "target": result_data.get("target"),
        "target_classes": result_data.get("target_classes"),
        "reason": final.reason, "recommendation": final.recommendation,
        "auc_cv": final.auc_cv, "auc_test": final.auc_test,
        "f1_test": holdout.get("f1_test"), "logloss_test": holdout.get("logloss_test"),
        "train_size": holdout.get("train_size"), "test_size": holdout.get("test_size"),
        "holdout_skipped": final.holdout_skipped, "best_model": result_data.get("best_model"),
        "llm_calls": llm_calls, "suggestions_appliquees": applied,
        "drift_detected": existing.get("drift_detected"), "seuil": report.threshold,
        "random_state": 42,
        # Objective as understood by the Planner: raw/normalised text, keywords,
        # threshold and target with their source (None for hand-built plans).
        "objective_resolution": plan.metadata.get("objective_resolution"),
    }
    if reverted:  # only when a degrading suggestion was cancelled
        card["suggestions_annulees"] = list(reverted)
    if export is not None:
        card.update({
            "model_file": export["model_file"],
            "model_sha256": export["model_sha256"],
            "sklearn_version": export["sklearn_version"],
            "feature_columns": export["feature_columns"],
        })
        if "positive_class" in export:  # binary: unchanged key and position
            card["positive_class"] = export["positive_class"]
        if "positive_class_source" in export:  # only with --positive-label
            card["positive_class_source"] = export["positive_class_source"]
    if multiclass:
        # No positive_class: every class, in predict_proba column order.
        classes = (export or {}).get("classes") or [
            label for label, _ in sorted(
                (result_data.get("target_classes") or {}).items(), key=lambda kv: kv[1]
            )
        ]
        card.update({
            "task": "multiclass_classification",
            "classes": classes,
            "auc_metric": MULTICLASS_AUC_METRIC,
            "auc_per_class_cv": report.auc_per_class,
            "auc_per_class_test": holdout.get("auc_per_class_test"),
            "weak_classes": list(final.weak_classes),
            "weak_classes_floor": MIN_USABLE_AUC,
        })
    if regression:
        # Explicit regression keys only: no AUC/F1/log-loss, no classes.
        for key in ("target_classes", "auc_cv", "auc_test", "f1_test", "logloss_test"):
            card.pop(key, None)
        card.update({
            "task": "regression",
            "metric": REGRESSION_METRIC,
            "r2_cv": final.auc_cv, "r2_test": final.auc_test,
            "rmse_cv": report.rmse, "rmse_test": final.rmse_test,
            "mae_cv": report.mae, "mae_test": final.mae_test,
            "r2_floor_non_exploitable": MIN_USABLE_R2,
            "target_stats": (export or {}).get("target_stats")
            or result_data.get("target_stats"),
        })
    if "drift_features" in existing:  # only when --reference was given
        card["drift_features"] = existing["drift_features"]
    if store_dir is not None:
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / "model_card.json").write_text(
            json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return final


_LLM_OUTAGE_MODULES = frozenset({"openai", "anthropic", "httpx", "httpcore"})
_LLM_OUTAGE_CLASSES = frozenset({
    # Provider SDK errors (openai / anthropic)
    "APIConnectionError", "APITimeoutError", "APIError", "APIStatusError",
    "RateLimitError", "InternalServerError", "ServiceUnavailableError",
    "OverloadedError",
    # HTTP client errors (httpx / httpcore)
    "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
    "PoolTimeout", "TimeoutException", "RemoteProtocolError",
})


def _is_llm_outage(exc: Exception) -> bool:
    """True si l'exception traduit une indisponibilité réseau/API du LLM.

    Classification par TYPE, jamais par sous-chaîne du nom de classe : un bug
    interne dont le nom contient « Connection » ou « Timeout » n'est pas une
    coupure. Les erreurs réseau standard (ConnectionError/TimeoutError) sont
    reconnues par ``isinstance`` ; les exceptions des SDK fournisseurs et de
    leurs clients HTTP le sont par (module, nom de classe) exacts, sans importer
    ces SDK.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    module = (type(exc).__module__ or "").split(".")[0]
    if module not in _LLM_OUTAGE_MODULES:
        return False
    return type(exc).__name__ in _LLM_OUTAGE_CLASSES


class _OutageAwareLLM:
    """Enveloppe un client LLM pour OBSERVER une coupure réseau que
    ``planner.enhance`` absorbe en interne (dégradation gracieuse Phase-2).

    Le Planner (module cœur) reste inchangé : il continue de retomber sur le plan
    courant en cas d'erreur LLM. Cet adaptateur — couche orchestration — mémorise
    la dernière coupure pour que ``run_correction_loop`` puisse en émettre une
    trace (``llm.unavailable``) et conclure proprement en mode déterministe.
    Une exception non réseau est mémorisée séparément comme erreur interne :
    elle n'est jamais déguisée en panne LLM.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.outage: Exception | None = None
        self.internal_error: Exception | None = None

    def remaining_calls(self) -> int:
        return self._inner.remaining_calls()

    def call(self, *args, **kwargs):
        try:
            return self._inner.call(*args, **kwargs)
        except Exception as exc:
            if _is_llm_outage(exc):
                self.outage = exc
            else:
                self.internal_error = exc
            raise


# ── Hybrid correction loop (Phase 2) ──────────────────────────────────────────

@dataclass
class CorrectionOutcome:
    plan: Plan
    report: EvalReport
    applied: list[str]          # cumulative suggestions actually applied
    llm_calls: int             # LLM calls consumed by the loop
    iterations: int            # re-executions performed
    final: FinalVerdict
    result_data: dict
    reverted: list[str] = field(default_factory=list)  # cancelled (degrading) suggestions


def run_correction_loop(
    *,
    bus: EventBus,
    planner: Planner,
    evaluator: Evaluator,
    executor: Executor,
    llm_client,
    validator,
    plan: Plan,
    report: EvalReport,
    result_data: dict,
    catalog: list[str],
    profile: dict | None = None,
    state: StateManager | None = None,
    store_dir: Path | None = None,
) -> CorrectionOutcome:
    """
    Close the PEEM correction loop: while AUC < threshold AND LLM budget remains,
    ask the LLM for suggestions, validate them, RE-VALIDATE the enriched plan,
    apply them, re-train and re-evaluate — feeding the NEW state back into the
    next LLM call.

    Stop conditions:
      • AUC >= threshold (success)
      • LLM budget exhausted (forced stop, status reported as-is)
      • no un-tried supported suggestion left to send  (pre-call, no call consumed)
      • LLM returned nothing new/applicable             (post-call, call consumed)

    Convention: every component is reached through the EventBus; the enriched plan
    NEVER bypasses the Evaluator; the LLM cap is enforced via remaining_calls().

    Degradation rule: when a re-training scores strictly BELOW the best CV score
    reached so far (AUC, OvR macro AUC or R²; a tie is not a degradation), the
    suggestions of that turn are cancelled (planner.suggestions_reverted), never
    proposed again, and the loop goes on from the best configuration. If the
    last re-training is not the best one, the best configuration is validated
    and re-executed once before the single hold-out, so the exported model, the
    card and the hold-out always describe the best configuration.
    """
    # Résilience : on observe les coupures LLM que planner.enhance absorbe en
    # interne, afin d'en tracer une (llm.unavailable) et de retomber proprement
    # sur le rapport déterministe. Sans effet quand le LLM répond normalement.
    llm_client = _OutageAwareLLM(llm_client)

    # Only suggestions this adapter can actually apply (respects the sklearn guard:
    # e.g. target_encoding is absent on sklearn < 1.9).
    supported = supported_suggestions()
    dropped = [c for c in catalog if c not in supported]
    if dropped:
        _info(f"Suggestions not applicable on this stack (ignored): {dropped}")
    effective_catalog = [c for c in catalog if c in supported]

    applied: set[str] = set()
    current_plan = plan
    current_report = report
    final_result_data = result_data
    llm_calls = 0
    iterations = 0
    # Best configuration reached so far (degradation rule) and cancelled suggestions.
    best_plan, best_report, best_result_data = plan, report, result_data
    best_applied: set[str] = set()
    reverted: set[str] = set()
    last_run_is_best = True

    while current_report.status == EvalStatus.FAIL and llm_client.remaining_calls() > 0:
        # (stop, pre-call) exclude already-tried suggestions (applied or
        # cancelled); nothing left → stop WITHOUT consuming a call.
        turn_catalog = [c for c in effective_catalog if c not in applied and c not in reverted]
        if not turn_catalog:
            _info("No un-tried suggestion left — stopping before consuming a call.")
            break

        # Consumes exactly one LLM call; publishes llm_call_requested / _validated;
        # the LLM sees the CURRENT (post-previous-turn) report and the filtered
        # catalog — fixing the 'identical 2nd call' bug.
        #
        # GARDE-FOU RÉSILIENCE : si le LLM est injoignable (coupure réseau/API),
        # on NE tente PAS la correction. On émet llm.unavailable (tracé dans la
        # Memory) et on retombe sur le rapport déterministe courant — le pipeline
        # se conclut proprement (FAIL métier si l'AUC est sous le seuil) sans
        # crasher.
        #
        # planner.enhance absorbe l'erreur réseau en interne (renvoie le plan
        # inchangé) ; on lit donc la coupure sur l'adaptateur _OutageAwareLLM.
        # Le bloc except reste un filet de sécurité si enhance venait un jour à
        # propager : toute exception non réseau remonte telle quelle.
        try:
            enhanced = planner.enhance(
                current_plan, current_report, llm_client, validator,
                turn_catalog, profile,
            )
        except Exception as exc:
            if not _is_llm_outage(exc):
                raise
            llm_client.outage = exc

        if getattr(llm_client, "outage", None) is not None:
            bus.publish(Event(
                type=_EVENT_LLM_UNAVAILABLE,
                source="llm",
                payload={
                    "pipeline_id": current_plan.pipeline_id,
                    "error": f"{type(llm_client.outage).__name__}: {llm_client.outage}",
                    "stage": "enhance",
                    "fallback": "deterministic",
                },
            ))
            _info(
                f"LLM indisponible ({type(llm_client.outage).__name__}) — repli "
                "déterministe, aucune correction tentée."
            )
            break

        # A non-network exception raised by the LLM call (TypeError, KeyError,
        # SDK bug...) is NOT an outage: it is traced as a distinct internal
        # error and the loop stops cleanly instead of silently pretending the
        # LLM had "nothing new". No call is counted: the budget is only
        # decremented after a successful provider response.
        internal_error = getattr(llm_client, "internal_error", None)
        if internal_error is not None:
            bus.publish(Event(
                type=_EVENT_LLM_INTERNAL_ERROR,
                source="llm",
                payload={
                    "pipeline_id": current_plan.pipeline_id,
                    "error": f"{type(internal_error).__name__}: {internal_error}",
                    "stage": "enhance",
                    "fallback": "deterministic",
                },
            ))
            _err(
                f"Internal error during LLM call "
                f"({type(internal_error).__name__}: {internal_error}) — "
                "no correction applied."
            )
            break
        llm_calls += 1

        new = [
            s for s in enhanced.metadata.get("enrichments", [])
            if s in supported and s not in applied and s not in reverted
        ]
        # (stop, post-call) the LLM proposed nothing new/applicable — call already
        # consumed, but we do NOT re-execute.
        if not new:
            _info("LLM proposed nothing new — stopping (call already consumed).")
            break

        cumulative = applied | set(new)

        # (reinforcement 1) the enriched plan MUST pass the Evaluator again, and
        # its validation event MUST be emitted, BEFORE any re-training.
        candidate = planner.build_enriched_plan(current_plan, cumulative)
        validation = evaluator.validate_plan(candidate)
        if not validation.passed:
            _err("Enriched plan failed re-validation — stopping:")
            for e in validation.errors:
                _err(f"  • {e}")
            break

        applied = cumulative
        auc_before = current_report.auc

        result = executor.run(candidate)          # re-train → executor.job_* events
        if not result.success:
            _err(f"Re-execution failed: {result.error}")
            break

        current_report = evaluator.evaluate_result(result.data, candidate)  # eval_done
        current_plan = candidate
        final_result_data = result.data
        iterations += 1

        # Emitted AFTER the re-evaluation so the trace shows the measured effect
        # (auc_after / delta) of this correction directly in the event.
        planner.publish_suggestion_applied(
            candidate,
            applied_now=new,
            applied_cumulative=cumulative,
            auc_before=auc_before,
            auc_after=current_report.auc,
            threshold=current_report.threshold,
        )
        _info(
            f"[iter {iterations}] applied={sorted(new)} "
            f"{_metric_label(candidate)} {auc_before:.4f} -> {current_report.auc:.4f} "
            f"(threshold {current_report.threshold}) status={current_report.status.value}"
        )

        # Degradation rule: strictly below the best score → cancel this turn's
        # suggestions and go on from the best configuration (tie = kept).
        if current_report.auc < best_report.auc:
            reverted |= set(new)
            planner.publish_suggestions_reverted(
                candidate,
                reverted=new,
                score_before=auc_before,
                score_after=current_report.auc,
                best_score=best_report.auc,
                applied_cumulative=best_applied,
                threshold=current_report.threshold,
            )
            _info(
                f"[iter {iterations}] reverted={sorted(new)} "
                f"{_metric_label(candidate)} {current_report.auc:.4f} < best "
                f"{best_report.auc:.4f} — suggestions annulées"
            )
            applied = set(best_applied)
            current_plan, current_report = best_plan, best_report
            final_result_data = best_result_data
            last_run_is_best = False
        else:
            best_plan, best_report, best_result_data = current_plan, current_report, final_result_data
            best_applied = set(applied)
            last_run_is_best = True

    # The executor holds the LAST fitted configuration: when it is not the best
    # one, validate and re-execute the best configuration once, so the exported
    # model and the single hold-out below describe it (never a degraded one).
    if not last_run_is_best:
        restored = None
        validation = evaluator.validate_plan(best_plan)
        if validation.passed:
            result = executor.run(best_plan)
            if result.success:
                restored = evaluator.evaluate_result(result.data, best_plan)
                current_report, final_result_data = restored, result.data
                if restored.auc != best_report.auc:
                    _err(
                        f"WARNING: best configuration re-executed with "
                        f"{_metric_label(best_plan)} {restored.auc:.4f} "
                        f"(expected {best_report.auc:.4f})."
                    )
        if restored is None:
            _err("Restoring the best configuration failed — concluding on the last state.")
        else:
            _info(
                f"Best configuration restored: applied={sorted(applied)} "
                f"{_metric_label(best_plan)} {restored.auc:.4f}"
            )

    # Persist the final report so loop-corrected pipelines appear in state.json
    # exactly like the deterministic path (Phase-3 dashboard reads this).
    if state is not None:
        _persist_final_state(state, current_plan.pipeline_id, current_report, final_result_data)

    # CLÔTURE EXPLICITE : marque la fin propre du pipeline dans la trace, APRÈS un
    # éventuel llm.unavailable. La trace se termine ainsi sur une ISSUE métier
    # (PASS/FAIL), pas seulement sur la détection d'une panne. reason distingue le
    # repli sur coupure LLM des arrêts normaux de la boucle.
    final = _conclude_with_holdout(
        bus=bus, evaluator=evaluator, executor=executor, state=state,
        plan=current_plan, report=current_report, result_data=final_result_data,
        llm_calls=llm_calls, applied=sorted(applied), store_dir=store_dir,
        llm_outage=getattr(llm_client, "outage", None) is not None,
        correction_attempted=True, reverted=sorted(reverted),
    )

    return CorrectionOutcome(
        plan=current_plan,
        report=current_report,
        applied=sorted(applied),
        llm_calls=llm_calls,
        iterations=iterations,
        final=final,
        result_data=final_result_data,
        reverted=sorted(reverted),
    )


def _persist_final_state(
    state: StateManager,
    pipeline_id: str,
    report: EvalReport,
    result_data: dict,
) -> None:
    """
    Write the final report into the StateManager, same shape as the deterministic
    path (status/best_model/models) plus the evaluation outcome. Merges into any
    existing entry so the LLM budget counter (llm_calls_made) is preserved.
    """
    if getattr(report, "task", "binary") == TASK_REGRESSION:
        existing = state.get_pipeline_state(pipeline_id) or {}
        existing.update({
            "status": "completed",
            "best_model": result_data.get("best_model"),
            "models": {name: {"r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"]}
                       for name, m in (result_data.get("models") or {}).items()},
            "eval_status": report.status.value,
            "metric": REGRESSION_METRIC,
            "auc": report.auc,          # decision score (R²), as in the events
            "r2": report.r2, "rmse": report.rmse, "mae": report.mae,
            "threshold": report.threshold,
        })
        state.set_pipeline_state(pipeline_id, existing)
        return
    models = {
        name: {"auc": m["auc"], "log_loss": m["log_loss"]}
        for name, m in (result_data.get("models") or {}).items()
    }
    existing = state.get_pipeline_state(pipeline_id) or {}
    existing.update({
        "status": "completed",
        "best_model": result_data.get("best_model"),
        "models": models,
        "eval_status": report.status.value,
        "auc": report.auc,
        "f1": report.f1,
        "log_loss": report.log_loss,
        "threshold": report.threshold,
    })
    state.set_pipeline_state(pipeline_id, existing)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agent-peem",
        description="Hybrid ML agent — deterministic PEEM orchestration",
    )
    parser.add_argument(
        "objective",
        help=(
            'Pipeline objective, e.g. "pipeline churn CSV classification". '
            "Case, accents and punctuation are ignored. Needs an ML task word "
            "(classification, classer, prédire, predict, binaire, csv, auc...); "
            "domain words (churn, attrition, fraude...) are not sufficient alone. "
            'May carry an AUC threshold in ]0.5, 1] ("AUC minimum 0,8", '
            '"seuil 0.9") replacing the template one (0.75; a lower value prints '
            'a WARNING), and a target column '
            '("cible Fraude", "target: Fraude"). A multi-class target (3 to 10 '
            'classes) needs an explicit keyword: multiclasse, multi-classes, '
            'multiclass, "plusieurs classes" (decision metric: one-vs-rest macro '
            'AUC). A continuous numeric target needs an explicit regression '
            'keyword: régression, regression, "valeur continue", quantitative '
            '(decision metric: R², template threshold 0.5, objective threshold '
            '"R2 minimum 0,6" in ]0, 1]). Unrecognised or ambiguous objective: '
            'exit code 1'
        ),
    )
    parser.add_argument(
        "--data",
        default="data.csv",
        metavar="PATH",
        help="Path to the input CSV file (default: data.csv)",
    )
    parser.add_argument(
        "--store-dir",
        default=".",
        metavar="DIR",
        help="Directory for events.jsonl and state.json (default: current dir)",
    )
    parser.add_argument(
        "--target",
        default=_DEFAULT_TARGET,
        metavar="NAME",
        help=(
            "Name of the target column, binary or multi-class (default: Churn). Priority: "
            "--target > target read in the objective > Churn; on conflict "
            "--target wins and a WARNING is printed"
        ),
    )
    parser.add_argument(
        "--llm",
        choices=("off", "openai", "anthropic"),
        default="off",
        help=(
            "Enable the bounded correction loop with this provider "
            "(default: off; the provider API key and SDK are required — "
            "install the SDK with 'pip install openai' or 'pip install anthropic'; "
            "only aggregate metrics, dataset shape, total missing values and "
            "the suggestion catalog are sent — never CSV rows or column names)"
        ),
    )
    parser.add_argument(
        "--positive-label",
        default=None,
        metavar="VALUE",
        help=(
            "Binary classification only: value of the target column (--target) "
            "to treat as the positive class, i.e. the class whose probability "
            "predict.py prints (e.g. --positive-label Fraude; for a 0/1 target, "
            "--positive-label 0). It must be one of the two values observed in "
            "the target, otherwise the run stops with exit code 1 before any "
            "training. Refused (exit code 1) for multi-class and regression. "
            "Default: the last value in alphabetical order"
        ),
    )
    parser.add_argument(
        "--reference",
        default=None,
        metavar="PATH",
        help=(
            "Opt-in data drift check (PSI) before training: CSV of reference "
            "data compared with --data. Monitored columns: numeric columns of "
            "the reference with at least 10 distinct values, present and "
            "numeric in --data, never the target. A column with PSI >= 0.2 is "
            "reported (console, events.jsonl, model card drift_detected / "
            "drift_features) and the run continues. Missing or unreadable "
            "file, or no monitorable column in common: exit code 1 before any "
            "training. Without this option no drift is computed"
        ),
    )
    parser.add_argument(
        "--halt-on-drift",
        action="store_true",
        help=(
            "With --reference only: stop the run before training when the max "
            "PSI is >= 0.3 (evaluator.drift_halt event, no model, no card), "
            "exit code 3. Without --reference: exit code 1"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, llm_client=None) -> None:
    """CLI entry point; ``llm_client`` exists solely for programmatic tests."""
    args = _parse_args(argv)
    code = run_pipeline(
        objective=args.objective,
        data_path=Path(args.data),
        store_dir=Path(args.store_dir),
        target=args.target,
        llm_provider=args.llm,
        llm_client=llm_client,
        positive_label=args.positive_label,
        reference_path=None if args.reference is None else Path(args.reference),
        halt_on_drift=args.halt_on_drift,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
