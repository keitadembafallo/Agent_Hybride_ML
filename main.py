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
import sys
import time
from pathlib import Path

# Ensure Unicode output works on Windows consoles using cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from bus.event_bus import Event, EventBus
from evaluator.evaluator import EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Planner, PlannerException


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

def _build_components(data_path: Path, store_dir: Path):
    bus = EventBus()
    store = EventStore(path=store_dir / "events.jsonl")
    state = StateManager(path=store_dir / "state.json")

    # Persist every event that crosses the bus
    def _persist(event: Event) -> None:
        store.append(event)

    for event_type in (
        "planner.plan_created",
        "evaluator.validation_passed",
        "evaluator.validation_failed",
        "executor.job_started",
        "executor.job_completed",
        "executor.job_failed",
        "evaluator.eval_done",
    ):
        bus.subscribe(event_type, _persist)

    planner  = Planner(bus=bus)
    evaluator = Evaluator(bus=bus)
    executor  = Executor(
        bus=bus,
        data_path=data_path,
        adapter=SklearnAdapter(target_col="Churn", cv_folds=5),
    )
    return bus, store, state, planner, evaluator, executor


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_pipeline(objective: str, data_path: Path, store_dir: Path) -> int:
    """
    Full deterministic pipeline.
    Returns 0 on success, 1 on any error.
    """
    bus, store, state, planner, evaluator, executor = _build_components(data_path, store_dir)

    t_start = time.perf_counter()

    # ── Step 1: Plan ──────────────────────────────────────────────────────────
    _header("Step 1 — Planner")
    try:
        plan = planner.plan(objective)
    except PlannerException as exc:
        _err(f"Planning failed: {exc}")
        return 1

    _ok(f"Template matched : {plan.metadata['template']}")
    _ok(f"Pipeline ID      : {plan.pipeline_id}")
    _info(f"Steps ({len(plan.steps)})        : {' → '.join(s.id for s in plan.steps)}")
    _info(f"Max LLM calls    : {plan.constraints.max_llm_calls}")
    _info(f"Min AUC threshold: {plan.constraints.min_auc_threshold}")

    # ── Step 2: Validate plan ─────────────────────────────────────────────────
    _header("Step 2 — Evaluator: validate_plan")
    validation = evaluator.validate_plan(plan)

    if not validation.passed:
        _err("Plan validation FAILED:")
        for e in validation.errors:
            _err(f"  • {e}")
        return 1

    _ok("Plan structure is valid — all constraints coherent")

    # ── Step 3: Execute ───────────────────────────────────────────────────────
    _header("Step 3 — Executor: run")
    result = executor.run(plan)

    if not result.success:
        _err(f"Execution failed: {result.error}")
        return 1

    models = result.data.get("models", {})
    _ok(f"Execution succeeded  ({len(models)} model(s) trained)")
    for model_name, metrics in models.items():
        marker = " ← best" if model_name == result.data.get("best_model") else ""
        _info(f"  {model_name:25s} AUC={metrics['auc']:.4f}  log-loss={metrics['log_loss']:.4f}{marker}")

    # Persist final execution state
    state.set_pipeline_state(plan.pipeline_id, {
        "status": "completed",
        "best_model": result.data.get("best_model"),
        "models": {k: {"auc": v["auc"], "log_loss": v["log_loss"]} for k, v in models.items()},
    })

    # ── Step 4: Evaluate result ───────────────────────────────────────────────
    _header("Step 4 — Evaluator: evaluate_result")
    report = evaluator.evaluate_result(result.data, plan)

    _ok(f"AUC      : {report.auc:.4f}  (threshold: {report.threshold})")
    _ok(f"F1       : {report.f1:.4f}")
    _ok(f"Log-loss : {report.log_loss:.4f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    _header("Summary")
    status_label = "[PASS]" if report.status == EvalStatus.PASS else "[FAIL]"
    print(f"  {status_label} AUC {report.auc:.4f} vs threshold {report.threshold}")
    _info(f"Best model      : {result.data.get('best_model')}")
    _info(f"LLM calls       : 0   (cost: $0.00)")
    _info(f"Events persisted: {len(store.get_all())}")
    _info(f"Elapsed         : {elapsed:.2f}s")
    print()

    return 0 if report.status == EvalStatus.PASS else 1


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agent-peem",
        description="Hybrid ML agent — deterministic PEEM orchestration",
    )
    parser.add_argument(
        "objective",
        help='Pipeline objective, e.g. "pipeline churn CSV classification"',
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    code = run_pipeline(
        objective=args.objective,
        data_path=Path(args.data),
        store_dir=Path(args.store_dir),
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
