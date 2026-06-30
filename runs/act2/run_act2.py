"""
Acte 2 — chemin LLM (mode hybride PEEM) avec BOUCLE DE CORRECTION fermée.

Déroulé :
  Plan -> validate_plan -> Executor.run -> evaluate_result (attendu : FAIL)
  -> run_correction_loop :
       tour 1 : LLM (mocké) -> "xgboost_model"                 -> HistGradientBoosting
       tour 2 : LLM (mocké) -> "log_transform_skewed_features" -> PowerTransformer(yeo-johnson)

À chaque tour, AVANT la ré-exécution :
  • le plan enrichi repasse par evaluator.validate_plan (event de validation émis) ;
  • planner.suggestion_applied est loggé (auc_before ; auc_after = eval_done suivant).
La nouvelle AUC après chaque tour est re-mesurée et renvoyée à l'appel LLM suivant
(catalogue filtré des suggestions déjà tentées). La boucle s'arrête sur succès
(AUC ≥ seuil) ou au plafond de 2 appels LLM.

Le LLM est mocké (aucune clé API, aucun appel réseau). Tous les événements sont
persistés dans runs/act2/events.jsonl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Racine du projet sur le path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bus.event_bus import EventBus
from evaluator.evaluator import EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from main import run_correction_loop
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Planner

STORE_DIR = ROOT / "runs" / "act2"
DATA = STORE_DIR / "data.csv"
# Baseline volontairement linéaire (LogisticRegression seul) : sur le dataset
# « cercles concentriques », elle échoue sous le seuil et xgboost_model la rattrape.
TEMPLATES_DIR = STORE_DIR / "templates"
OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

# Séquence de réponses LLM simulées (une par tour). Chaque item valide est dans
# le catalogue ; "svm_rbf" est hors catalogue → rejeté et loggé. Au tour 1,
# xgboost_model (→ HistGradientBoosting) fait passer l'AUC au-dessus du seuil, donc
# la boucle s'arrête sur SUCCÈS avant de consommer le 2ᵉ appel.
MOCK_LLM_RESPONSES = [
    json.dumps(["xgboost_model", "svm_rbf"]),
    json.dumps(["log_transform_skewed_features"]),
]

PERSISTED_EVENTS = (
    "planner.plan_created",
    "evaluator.validation_passed",
    "evaluator.validation_failed",
    "executor.job_started",
    "executor.job_completed",
    "executor.job_failed",
    "evaluator.eval_done",
    "planner.llm_call_requested",
    "planner.llm_suggestions_validated",
    "planner.suggestion_applied",
)


def _inject_mock_openai(responses: list[str]) -> MagicMock:
    """Injecte un faux module openai renvoyant *responses* tour par tour."""
    mock_client = MagicMock()

    def _make_completion(text: str) -> MagicMock:
        comp = MagicMock()
        comp.choices[0].message.content = text
        comp.usage.prompt_tokens = 64
        comp.usage.completion_tokens = 12
        return comp

    mock_client.chat.completions.create.side_effect = [
        _make_completion(r) for r in responses
    ]
    mock_mod = MagicMock()
    mock_mod.OpenAI.return_value = mock_client
    sys.modules["openai"] = mock_mod
    return mock_client


def main() -> int:
    bus = EventBus()
    store = EventStore(path=STORE_DIR / "events.jsonl")
    state = StateManager(path=STORE_DIR / "state.json")

    for et in PERSISTED_EVENTS:
        bus.subscribe(et, store.append)

    planner = Planner(bus=bus, templates_dir=TEMPLATES_DIR)
    evaluator = Evaluator(bus=bus)
    executor = Executor(
        bus=bus,
        data_path=DATA,
        adapter=SklearnAdapter(target_col="Churn", cv_folds=5),
    )

    # ── Phase déterministe ──────────────────────────────────────────────────
    plan = planner.plan(OBJECTIVE)
    print(f"[plan]      pipeline_id={plan.pipeline_id}")
    print(f"[plan]      max_llm_calls={plan.constraints.max_llm_calls} "
          f"min_auc_threshold={plan.constraints.min_auc_threshold}")

    validation = evaluator.validate_plan(plan)
    print(f"[validate]  passed={validation.passed}")

    result = executor.run(plan)
    print(f"[execute]   success={result.success} best={result.data.get('best_model')}")

    report = evaluator.evaluate_result(result.data, plan)
    print(f"[evaluate]  AUC={report.auc:.4f} threshold={report.threshold} "
          f"status={report.status.value}")

    if report.status != EvalStatus.FAIL:
        print("[!]  AUC n'a PAS échoué — le chemin LLM ne sera pas déclenché.")
        return 1

    # ── Phase hybride : boucle de correction fermée ─────────────────────────
    _inject_mock_openai(MOCK_LLM_RESPONSES)
    catalog = json.loads((ROOT / "llm" / "suggestion_catalog.json").read_text())

    llm_client = LLMClient(
        state=state, store=store,
        pipeline_id=plan.pipeline_id,
        max_llm_calls=plan.constraints.max_llm_calls,
    )
    validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)
    profile = result.data.get("profile")

    print(f"[llm]       budget initial = {llm_client.remaining_calls()}")

    outcome = run_correction_loop(
        bus=bus, planner=planner, evaluator=evaluator, executor=executor,
        llm_client=llm_client, validator=validator,
        plan=plan, report=report, result_data=result.data,
        catalog=catalog, profile=profile, state=state,
    )

    print("─" * 60)
    print(f"[result]    AUC initiale -> finale : {report.auc:.4f} -> "
          f"{outcome.report.auc:.4f}")
    print(f"[result]    statut final          : {outcome.report.status.value}")
    print(f"[result]    suggestions appliquées : {outcome.applied}")
    print(f"[result]    ré-exécutions          : {outcome.iterations}")
    print(f"[result]    appels LLM consommés    : "
          f"{plan.constraints.max_llm_calls - llm_client.remaining_calls()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
