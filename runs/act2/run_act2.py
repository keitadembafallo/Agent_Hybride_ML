"""
Acte 2 — chemin LLM (mode hybride PEEM).

Déroulé :
  Plan -> validate_plan -> Executor.run -> evaluate_result (attendu : FAIL)
  -> Planner.enhance() qui déclenche l'appel LLM (mocké, aucune clé API requise).

Le LLM mocké renvoie une réponse MIXTE :
  - "xgboost_model"  -> présent au catalogue   -> ACCEPTÉ
  - "svm_rbf"        -> absent du catalogue     -> REJETÉ (loggé)

enhance() est appelé 4 fois de suite pour prouver que le compteur d'appels
LLM est plafonné à max_llm_calls (=2) et ne dépasse JAMAIS cette valeur.

Tous les événements sont persistés dans runs/act2/events.jsonl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Racine du projet sur le path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bus.event_bus import Event, EventBus
from evaluator.evaluator import EvalStatus, Evaluator
from executor.adapters.sklearn_adapter import SklearnAdapter
from executor.executor import Executor
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from memory.event_store import EventStore
from memory.state_manager import StateManager
from planner.planner import Planner

STORE_DIR = ROOT / "runs" / "act2"
DATA = STORE_DIR / "data.csv"
OBJECTIVE = "tabular classification pipeline on a churn CSV dataset"

# Réponse LLM simulée : un item valide + un item hors catalogue.
MOCK_LLM_RESPONSE = json.dumps(["xgboost_model", "svm_rbf"])


def _inject_mock_openai(response_text: str) -> MagicMock:
    """Injecte un faux module openai dans sys.modules (aucun appel réseau)."""
    mock_client = MagicMock()
    create = mock_client.chat.completions.create.return_value
    create.choices[0].message.content = response_text
    create.usage.prompt_tokens = 64
    create.usage.completion_tokens = 12
    mock_mod = MagicMock()
    mock_mod.OpenAI.return_value = mock_client
    sys.modules["openai"] = mock_mod
    return mock_client


def main() -> int:
    bus = EventBus()
    store = EventStore(path=STORE_DIR / "events.jsonl")
    state = StateManager(path=STORE_DIR / "state.json")

    # Persiste tous les événements bus (y compris ceux du chemin LLM).
    for et in (
        "planner.plan_created",
        "evaluator.validation_passed",
        "evaluator.validation_failed",
        "executor.job_started",
        "executor.job_completed",
        "executor.job_failed",
        "evaluator.eval_done",
        "planner.llm_call_requested",
        "planner.llm_suggestions_validated",
    ):
        bus.subscribe(et, store.append)

    planner = Planner(bus=bus)
    evaluator = Evaluator(bus=bus)
    executor = Executor(
        bus=bus,
        data_path=DATA,
        adapter=SklearnAdapter(target_col="Churn", cv_folds=5),
    )

    # ── Phase déterministe ──────────────────────────────────────────────
    plan = planner.plan(OBJECTIVE)
    print(f"[plan]      pipeline_id={plan.pipeline_id}")
    print(f"[plan]      max_llm_calls={plan.constraints.max_llm_calls} "
          f"min_auc_threshold={plan.constraints.min_auc_threshold}")

    validation = evaluator.validate_plan(plan)
    print(f"[validate]  passed={validation.passed}")

    result = executor.run(plan)
    print(f"[execute]   success={result.success} best={result.data.get('best_model')}")

    report = evaluator.evaluate_result(result.data, plan)
    print(f"[evaluate]  AUC={report.auc:.4f} threshold={report.threshold} status={report.status.value}")

    if report.status != EvalStatus.FAIL:
        print("[!]  AUC n'a PAS échoué — le chemin LLM ne sera pas déclenché.")
        return 1

    # ── Phase hybride (LLM) ─────────────────────────────────────────────
    _inject_mock_openai(MOCK_LLM_RESPONSE)
    catalog = json.loads((ROOT / "llm" / "suggestion_catalog.json").read_text())

    llm_client = LLMClient(
        state=state, store=store,
        pipeline_id=plan.pipeline_id,
        max_llm_calls=plan.constraints.max_llm_calls,
    )
    validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)

    profile = result.data.get("profile")
    print(f"[llm]       budget initial = {llm_client.remaining_calls()}")

    # Appelle enhance() 4 fois : prouve le plafond à max_llm_calls (=2).
    enhanced = plan
    for i in range(1, 5):
        before = llm_client.remaining_calls()
        enhanced = planner.enhance(enhanced, report, llm_client, validator, catalog, profile)
        after = llm_client.remaining_calls()
        fired = after < before
        print(f"[enhance#{i}] fired={fired}  remaining={after}  "
              f"enrichments={enhanced.metadata.get('enrichments', '∅')}")

    print(f"[llm]       appels LLM consommés = {plan.constraints.max_llm_calls - llm_client.remaining_calls()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
