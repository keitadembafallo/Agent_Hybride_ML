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
from dataclasses import dataclass
from pathlib import Path

# Ensure Unicode output works on Windows consoles using cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from bus.event_bus import Event, EventBus
from evaluator.evaluator import EvalReport, EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import (
    SklearnAdapter,
    supported_suggestions,
)
from executor.executor import Executor
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Plan, Planner, PlannerException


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


# ── Hybrid correction loop (Phase 2) ──────────────────────────────────────────

@dataclass
class CorrectionOutcome:
    plan: Plan
    report: EvalReport
    applied: list[str]          # cumulative suggestions actually applied
    llm_calls: int             # LLM calls consumed by the loop
    iterations: int            # re-executions performed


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
    """
    # Only suggestions this adapter can actually apply (respects the sklearn guard:
    # e.g. target_encoding is absent on sklearn < 1.3).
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

    while current_report.status == EvalStatus.FAIL and llm_client.remaining_calls() > 0:
        # (stop, pre-call) exclude already-tried suggestions; nothing left → stop
        # WITHOUT consuming a call.
        turn_catalog = [c for c in effective_catalog if c not in applied]
        if not turn_catalog:
            _info("No un-tried suggestion left — stopping before consuming a call.")
            break

        # Consumes exactly one LLM call; publishes llm_call_requested / _validated;
        # the LLM sees the CURRENT (post-previous-turn) report and the filtered
        # catalog — fixing the 'identical 2nd call' bug.
        enhanced = planner.enhance(
            current_plan, current_report, llm_client, validator,
            turn_catalog, profile,
        )
        llm_calls += 1

        new = [
            s for s in enhanced.metadata.get("enrichments", [])
            if s in supported and s not in applied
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
            f"AUC {auc_before:.4f} -> {current_report.auc:.4f} "
            f"(threshold {current_report.threshold}) status={current_report.status.value}"
        )

    # Persist the final report so loop-corrected pipelines appear in state.json
    # exactly like the deterministic path (Phase-3 dashboard reads this).
    if state is not None:
        _persist_final_state(state, current_plan.pipeline_id, current_report, final_result_data)

    return CorrectionOutcome(
        plan=current_plan,
        report=current_report,
        applied=sorted(applied),
        llm_calls=llm_calls,
        iterations=iterations,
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
