from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from bus.event_bus import Event, EventBus
from llm.response_validator import InvalidLLMResponseException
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
_TEMPLATE_KEYWORDS: dict[str, list[str]] = {
    "tabular_classification_v1": [
        "classification",
        "classify",
        "tabular",
        "logistic",
        "random forest",
        "roc",
        "auc",
        "csv",
    ],
}

_EVENT_PLAN_CREATED = "planner.plan_created"
_EVENT_LLM_CALL_REQUESTED = "planner.llm_call_requested"
_EVENT_LLM_ENHANCE_ERROR = "planner.llm_enhance_error"
_EVENT_LLM_SUGGESTIONS_VALIDATED = "planner.llm_suggestions_validated"
_EVENT_SUGGESTION_APPLIED = "planner.suggestion_applied"


class PlannerException(Exception):
    """Raised when the Planner cannot produce a plan for the given objective."""


@dataclass
class Plan:
    pipeline_id: str
    steps: list[PipelineStep]
    constraints: PipelineConstraints
    metadata: dict = field(default_factory=dict)


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for keyword matching."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _match_template(objective: str, templates_dir: Path) -> str:
    """Return the name of the best matching template or raise PlannerException."""
    normalized = _normalize(objective)

    if not normalized:
        raise PlannerException(
            "Objective is empty or blank. Please describe what you want to accomplish."
        )

    for template_name, keywords in _TEMPLATE_KEYWORDS.items():
        if any(kw in normalized for kw in keywords):
            # Make sure the template file actually exists
            available = [p.stem for p in list_templates(templates_dir)]
            if template_name in available:
                return template_name

    available = [p.stem for p in list_templates(templates_dir)]
    raise PlannerException(
        f"No template matches objective: '{objective}'. "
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

        return (
            "You are an ML pipeline optimizer.\n"
            "A tabular classification pipeline produced these results:\n"
            f"  AUC      : {eval_report.auc:.4f}  (minimum required: "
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
            },
        ))

    # ── Phase-1 deterministic plan ────────────────────────────────────────────

    def plan(self, objective: str) -> Plan:
        template_name = _match_template(objective, self._templates_dir)
        template: PipelineTemplate = load_template(template_name, self._templates_dir)

        pipeline_id = str(uuid.uuid4())
        plan = Plan(
            pipeline_id=pipeline_id,
            steps=template.steps,
            constraints=template.constraints,
            metadata={
                "objective": objective,
                "template": template_name,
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
                },
            )
        )

        return plan
