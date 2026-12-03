from __future__ import annotations

import dataclasses
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from bus.event_bus import Event, EventBus
from llm.response_validator import InvalidLLMResponseException
from planner.objective import (
    LEGACY_KEYWORDS,
    SOURCE_OBJECTIVE,
    SOURCE_TEMPLATE,
    TASK_KEYWORDS,
    ObjectiveError,
    ObjectiveSpec,
    parse_objective,
    resolve_target,
)
from planner.template_loader import (
    PipelineConstraints,
    PipelineStep,
    PipelineTemplate,
    list_templates,
    load_template,
)

if TYPE_CHECKING:
    from evaluator.evaluator import EvalReport
    from llm.llm_client import LLMClient
    from llm.response_validator import ResponseValidator

# Keywords that map to a template name.  Order matters: first match wins.
# Legacy keywords and task synonyms match as whole words (see
# planner/objective.py); domain synonyms are traced but never sufficient alone.
_TEMPLATE_KEYWORDS: dict[str, list[str]] = {
    "tabular_classification_v1": list(LEGACY_KEYWORDS) + list(TASK_KEYWORDS),
}
# Selected only when the objective carries an explicit multi-class keyword.
_MULTICLASS_TEMPLATE = "tabular_multiclass_v1"   # keywords: MULTICLASS_KEYWORDS
_DEFAULT_TARGET = "Churn"

TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"
SUPPORTED_TASKS = (TASK_BINARY, TASK_MULTICLASS)
# Regression (tabular_regression_v1, step ``clean`` carries ``task: regression``),
# selected only by an explicit regression keyword.  Decision metric: R².
TASK_REGRESSION = "regression"
SUPPORTED_TASKS = SUPPORTED_TASKS + (TASK_REGRESSION,)
_REGRESSION_TEMPLATE = "tabular_regression_v1"   # keywords: REGRESSION_KEYWORDS
REGRESSION_METRIC = "r2"


def plan_task(plan: "Plan") -> str:
    """Task declared by the plan's template: ``multiclass`` when a step carries
    ``task: multiclass`` (tabular_multiclass_v1), ``binary`` otherwise.

    An unknown declared value is returned as-is so that the Evaluator can reject
    the plan (default-deny) instead of silently treating it as binary.
    """
    for step in getattr(plan, "steps", None) or []:
        extra = getattr(step, "extra", None)
        if isinstance(extra, dict) and extra.get("task") is not None:
            return str(extra["task"])
    return TASK_BINARY

_EVENT_PLAN_CREATED = "planner.plan_created"
_EVENT_LLM_CALL_REQUESTED = "planner.llm_call_requested"
_EVENT_LLM_ENHANCE_ERROR = "planner.llm_enhance_error"
_EVENT_LLM_SUGGESTIONS_VALIDATED = "planner.llm_suggestions_validated"
_EVENT_SUGGESTION_APPLIED = "planner.suggestion_applied"
_EVENT_SUGGESTIONS_REVERTED = "planner.suggestions_reverted"


class PlannerException(Exception):
    """Raised when the Planner cannot produce a plan for the given objective."""


@dataclass
class Plan:
    pipeline_id: str
    steps: list[PipelineStep]
    constraints: PipelineConstraints
    metadata: dict = field(default_factory=dict)


def _match_template(spec: ObjectiveSpec, templates_dir: Path) -> str:
    """Return the name of the best matching template or raise PlannerException."""
    if not spec.normalized:
        raise PlannerException(
            "Objective is empty or blank. Please describe what you want to accomplish."
        )

    available = [p.stem for p in list_templates(templates_dir)]
    if spec.regression_ambiguous:
        raise PlannerException(
            f"Ambiguous objective: '{spec.raw}' asks for both a regression and a "
            "classification task. Objectif ambigu : retirez le mot de "
            "classification (classification, binaire, multiclasse, AUC...) pour "
            "prédire une valeur continue, ou le mot 'régression' pour classer."
        )
    if spec.regression_matched:
        if _REGRESSION_TEMPLATE in available:
            return _REGRESSION_TEMPLATE
        raise PlannerException(
            f"Regression objective '{spec.raw}' but template "
            f"'{_REGRESSION_TEMPLATE}' is not available. "
            f"Available templates: {available}."
        )
    if spec.multiclass_ambiguous:
        raise PlannerException(
            f"Ambiguous objective: '{spec.raw}' asks for both a multi-class and a "
            "binary task. Objectif ambigu : retirez 'binaire' (cible à 3 classes "
            "ou plus) ou le mot-clé 'multiclasse' (cible à 2 classes)."
        )
    if spec.multiclass_matched:
        if _MULTICLASS_TEMPLATE in available:
            return _MULTICLASS_TEMPLATE
        raise PlannerException(
            f"Multi-class objective '{spec.raw}' but template "
            f"'{_MULTICLASS_TEMPLATE}' is not available. "
            f"Available templates: {available}."
        )
    if spec.task_matched:
        for template_name in _TEMPLATE_KEYWORDS:
            # Make sure the template file actually exists
            if template_name in available:
                return template_name

    examples = ", ".join(
        ["classification", "classer", "prédire", "predict", "binaire", "csv", "auc"]
    )
    domain_hint = ""
    if spec.keywords:
        domain_hint = (
            f" Recognised domain words {spec.keywords} are not sufficient alone; "
            "add an ML task word."
        )
    raise PlannerException(
        f"No template matches objective: '{spec.raw}'.{domain_hint} "
        f"Expected keywords (examples): {examples} "
        "(domain words such as churn, attrition, fraude need a task word). "
        f"Available templates: {available}. "
        "Refine your objective or add a new template."
    )


class Planner:
    def __init__(
        self,
        bus: EventBus,
        templates_dir: Path | str | None = None,
    ) -> None:
        self._bus = bus
        self._templates_dir = (
            Path(templates_dir)
            if templates_dir is not None
            else Path(__file__).parent / "templates"
        )

    # ── Hybrid enhancement ────────────────────────────────────────────────────

    def enhance(
        self,
        plan: Plan,
        eval_report: EvalReport,
        llm_client: LLMClient,
        validator: ResponseValidator,
        catalog: list[str],
        profile: dict | None = None,
    ) -> Plan:
        """
        Hybrid mode: if Phase-1 AUC failed and LLM budget remains, call the LLM
        for improvement suggestions, validate them against the catalog, and return
        an enriched plan. Returns the original plan unchanged when not triggered.

        Publishes:
            planner.llm_call_requested        — before the LLM call
            planner.llm_suggestions_validated — after validation
        """
        # Lazy import avoids the evaluator → planner circular dependency.
        from evaluator.evaluator import EvalStatus  # noqa: PLC0415

        if eval_report.status != EvalStatus.FAIL:
            return plan

        if llm_client.remaining_calls() <= 0:
            return plan

        # 1. Signal intent before consuming budget.
        self._bus.publish(Event(
            type=_EVENT_LLM_CALL_REQUESTED,
            source="planner",
            payload={
                "pipeline_id": plan.pipeline_id,
                "auc": eval_report.auc,
                "threshold": eval_report.threshold,
                "remaining_calls": llm_client.remaining_calls(),
                # Regression only: "auc" carries the decision score (R²).
                **({"metric": REGRESSION_METRIC, "r2": eval_report.auc}
                   if plan_task(plan) == TASK_REGRESSION else {}),
            },
        ))

        # 2. Build structured prompt and call LLM (budget decremented inside).
        prompt = self._build_llm_prompt(plan, eval_report, catalog, profile)
        try:
            response = llm_client.call(prompt, max_tokens=512)
        except Exception:
            # LLM unreachable (network outage, timeout, etc.) — degrade gracefully.
            return plan

        # 3. Validate — rejects are logged by ResponseValidator to EventStore.
        # A syntactically invalid answer (prose, truncated JSON, wrong shape) is
        # not a crash: the call already happened and is traced (llm.call_logged
        # carries the raw response), so we record an explicit enhance error and
        # fall back to the current plan. Other bugs are NOT swallowed here.
        try:
            valid_suggestions = validator.validate_llm_suggestions(response, catalog)
        except InvalidLLMResponseException as exc:
            self._bus.publish(Event(
                type=_EVENT_LLM_ENHANCE_ERROR,
                source="planner",
                payload={
                    "pipeline_id": plan.pipeline_id,
                    "stage": "validate_response",
                    "error": f"{type(exc).__name__}: {exc}",
                    "fallback": "deterministic",
                },
            ))
            return plan

        # 4. Publish validated suggestions.
        self._bus.publish(Event(
            type=_EVENT_LLM_SUGGESTIONS_VALIDATED,
            source="planner",
            payload={
                "pipeline_id": plan.pipeline_id,
                "suggestions": valid_suggestions,
            },
        ))

        # 5. Return enriched plan (enrichments key always set after LLM path).
        return self._enrich(plan, valid_suggestions)

    # ── Prompt builder ────────────────────────────────────────────────────────

    def _build_llm_prompt(
        self,
        plan: Plan,
        eval_report: EvalReport,
        catalog: list[str],
        profile: dict | None,
    ) -> str:
        profile_lines = ""
        if profile:
            shape = profile.get("shape", "?")
            null_total = sum(
                v for v in (profile.get("null_counts") or {}).values() if v
            )
            profile_lines = (
                f"Dataset shape: {shape}, total missing values: {null_total}.\n"
            )

        # Regression only: its own metrics (aggregates, never values or column
        # names).  Classification prompts below are unchanged.
        if plan_task(plan) == TASK_REGRESSION:
            return (
                "You are an ML pipeline optimizer.\n"
                "A tabular regression pipeline (continuous numeric target) "
                "produced these results:\n"
                f"  R² (coefficient of determination): {eval_report.auc:.4f}  "
                f"(minimum required: {eval_report.threshold:.4f})\n"
                f"  RMSE (target units): {eval_report.rmse:.4f}\n"
                f"  MAE  (target units): {eval_report.mae:.4f}\n"
                f"{profile_lines}\n"
                "Select transformations from the authorised catalog below that are "
                "most likely to improve R²:\n"
                f"{json.dumps(catalog)}\n\n"
                "Reply with ONLY a valid JSON array of transformation names. "
                "Example: [\"name_a\", \"name_b\"]\n"
                "Do not include any explanation or text outside the JSON array."
            )

        # Multi-class only: name the decision metric. The binary prompt is
        # byte-for-byte unchanged.
        auc_label = "AUC      "
        if plan_task(plan) == TASK_MULTICLASS:
            auc_label = "AUC (one-vs-rest macro, multi-class)"
        return (
            "You are an ML pipeline optimizer.\n"
            "A tabular classification pipeline produced these results:\n"
            f"  {auc_label}: {eval_report.auc:.4f}  (minimum required: "
            f"{eval_report.threshold:.4f})\n"
            f"  F1       : {eval_report.f1:.4f}\n"
            f"  Log-loss : {eval_report.log_loss:.4f}\n"
            f"{profile_lines}\n"
            "Select transformations from the authorised catalog below that are "
            "most likely to improve AUC:\n"
            f"{json.dumps(catalog)}\n\n"
            "Reply with ONLY a valid JSON array of transformation names. "
            "Example: [\"name_a\", \"name_b\"]\n"
            "Do not include any explanation or text outside the JSON array."
        )

    # ── Plan enrichment ───────────────────────────────────────────────────────

    def _enrich(self, plan: Plan, suggestions: list[str]) -> Plan:
        return Plan(
            pipeline_id=plan.pipeline_id,
            steps=plan.steps,
            constraints=plan.constraints,
            metadata={**plan.metadata, "enrichments": suggestions},
        )

    # ── Correction-loop helpers ────────────────────────────────────────────────

    def build_enriched_plan(self, plan: Plan, suggestions: set[str] | list[str]) -> Plan:
        """
        Build a plan carrying the CUMULATIVE, deduplicated set of validated
        suggestions in metadata["enrichments"]. The adapter rebuilds the whole
        preprocessing/model pipeline from this set, so passing the same suggestion
        across turns can never stack — application is idempotent.

        This does NOT publish any event: the enriched plan must first be
        re-validated by the Evaluator before anything is applied or re-executed.
        """
        return Plan(
            pipeline_id=plan.pipeline_id,
            steps=plan.steps,
            constraints=plan.constraints,
            metadata={**plan.metadata, "enrichments": sorted(set(suggestions))},
        )

    def publish_suggestion_applied(
        self,
        plan: Plan,
        applied_now: list[str] | set[str],
        applied_cumulative: list[str] | set[str],
        auc_before: float,
        auc_after: float,
        threshold: float,
    ) -> None:
        """
        Record that validated suggestions were applied and re-evaluated this turn.

        Emitted AFTER the enriched plan passed evaluator.validate_plan, was
        re-trained, and re-evaluated — so the payload carries BOTH the AUC that
        triggered the turn (auc_before) and the measured effect (auc_after). The
        Evaluator is never bypassed: validate_plan still fires before the
        re-training (see run_correction_loop).
        """
        self._bus.publish(Event(
            type=_EVENT_SUGGESTION_APPLIED,
            source="planner",
            payload={
                "pipeline_id": plan.pipeline_id,
                "applied_now": sorted(set(applied_now)),
                "applied_cumulative": sorted(set(applied_cumulative)),
                "auc_before": auc_before,
                "auc_after": auc_after,
                "delta_auc": round(auc_after - auc_before, 6),
                "threshold": threshold,
                "passed": auc_after >= threshold,
                # Regression only: auc_* carry the decision score (R²).
                **({"metric": REGRESSION_METRIC, "r2_before": auc_before,
                    "r2_after": auc_after}
                   if plan_task(plan) == TASK_REGRESSION else {}),
            },
        ))

    def publish_suggestions_reverted(
        self,
        plan: Plan,
        reverted: list[str] | set[str],
        score_before: float,
        score_after: float,
        best_score: float,
        applied_cumulative: list[str] | set[str],
        threshold: float,
    ) -> None:
        """
        Record that this turn's suggestions were cancelled: the re-trained CV
        score (score_after) is strictly below the best score reached so far.
        ``applied_cumulative`` lists the suggestions kept (best configuration).
        Scores are the decision metric (AUC, OvR macro AUC or R²).
        """
        self._bus.publish(Event(
            type=_EVENT_SUGGESTIONS_REVERTED,
            source="planner",
            payload={
                "pipeline_id": plan.pipeline_id,
                "reverted": sorted(set(reverted)),
                "score_before": score_before,
                "score_after": score_after,
                "best_score": best_score,
                "applied_cumulative": sorted(set(applied_cumulative)),
                "threshold": threshold,
                # Regression only: scores are R².
                **({"metric": REGRESSION_METRIC}
                   if plan_task(plan) == TASK_REGRESSION else {}),
            },
        ))

    # ── Phase-1 deterministic plan ────────────────────────────────────────────

    def plan(
        self,
        objective: str,
        target: str | None = None,
        default_target: str = _DEFAULT_TARGET,
    ) -> Plan:
        """
        Build the deterministic plan.  ``target`` is the explicit CLI target
        (None when not given); it wins over a target read in the objective,
        which wins over ``default_target``.  A threshold read in the objective
        replaces the template's one in a copy of the constraints — the
        Evaluator still validates the plan before anything runs.
        """
        try:
            spec = parse_objective(objective)
        except ObjectiveError as exc:
            raise PlannerException(f"Invalid objective '{objective}': {exc}") from exc

        template_name = _match_template(spec, self._templates_dir)
        template: PipelineTemplate = load_template(template_name, self._templates_dir)

        constraints = template.constraints
        threshold_source = SOURCE_TEMPLATE
        threshold_warning = None
        if spec.threshold is not None:
            template_threshold = constraints.min_auc_threshold
            constraints = dataclasses.replace(constraints, min_auc_threshold=spec.threshold)
            threshold_source = SOURCE_OBJECTIVE
            if spec.threshold < template_threshold:
                threshold_warning = (
                    f"seuil abaissé par l'objectif ({spec.threshold:.2f} "
                    f"au lieu de {template_threshold:.2f})"
                )
        target_value, target_source, target_conflict = resolve_target(
            spec.target, target, default_target
        )
        resolution = {
            "objective_raw": objective,
            "objective_normalized": spec.normalized,
            "matched_keywords": spec.keywords,
            "threshold": {
                "value": constraints.min_auc_threshold,
                "source": threshold_source,
            },
            "threshold_warning": threshold_warning,
            "target": {
                "value": target_value,
                "source": target_source,
                "conflict": target_conflict,
            },
        }

        pipeline_id = str(uuid.uuid4())
        plan = Plan(
            pipeline_id=pipeline_id,
            steps=template.steps,
            constraints=constraints,
            metadata={
                "objective": objective,
                "template": template_name,
                "objective_resolution": resolution,
            },
        )

        self._bus.publish(
            Event(
                type=_EVENT_PLAN_CREATED,
                source="planner",
                payload={
                    "pipeline_id": pipeline_id,
                    "template": template_name,
                    "objective": objective,
                    "steps": [s.id for s in plan.steps],
                    "constraints": {
                        "max_llm_calls": plan.constraints.max_llm_calls,
                        "min_auc_threshold": plan.constraints.min_auc_threshold,
                    },
                    "objective_normalized": resolution["objective_normalized"],
                    "matched_keywords": resolution["matched_keywords"],
                    "threshold": resolution["threshold"],
                    "threshold_warning": resolution["threshold_warning"],
                    "target": resolution["target"],
                    # Regression only: min_auc_threshold holds the R² threshold.
                    **({"metric": REGRESSION_METRIC}
                       if plan_task(plan) == TASK_REGRESSION else {}),
                },
            )
        )

        return plan
