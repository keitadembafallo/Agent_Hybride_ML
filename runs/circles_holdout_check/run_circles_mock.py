"""Trace one mocked circles correction loop, including its terminal hold-out."""
from __future__ import annotations

import json
from pathlib import Path

from evaluator.evaluator import EvalStatus
from llm.llm_client import LLMClient
from llm.response_validator import ResponseValidator
from main import run_correction_loop
from scripts import run_validation as validation

store_dir = Path(__file__).parent
data = store_dir / "data.csv"
validation.make_circles(data, n=800, seed=11)
bus, store, state, planner, evaluator, executor = validation._wire(
    store_dir, data, validation.ACT2_TEMPLATES
)

plan = planner.plan(validation.OBJECTIVE)
assert evaluator.validate_plan(plan).passed
result = executor.run(plan)
report = evaluator.evaluate_result(result.data, plan)
assert report.status == EvalStatus.FAIL

validation._inject_mock_openai([json.dumps(["xgboost_model", "svm_rbf"])])
client = LLMClient(
    state=state, store=store, pipeline_id=plan.pipeline_id,
    max_llm_calls=plan.constraints.max_llm_calls,
)
validator = ResponseValidator(store=store, pipeline_id=plan.pipeline_id)
outcome = run_correction_loop(
    bus=bus, planner=planner, evaluator=evaluator, executor=executor,
    llm_client=client, validator=validator, plan=plan, report=report,
    result_data=result.data, catalog=validation.CATALOG,
    profile=result.data.get("profile"), state=state, store_dir=store_dir,
)

events = store.get_all()
types = [event.type for event in events]
test_idx = types.index("evaluator.test_eval_done")
last_cv_idx = max(i for i, kind in enumerate(types) if kind == "evaluator.eval_done")
after_test = types[test_idx + 1:]
print("OUTCOME", outcome.report.status.value, "LLM_CALLS", outcome.llm_calls)
print("EVENTS", " -> ".join(types))
print("TEST_EVAL_COUNT", types.count("evaluator.test_eval_done"))
print("LAST_CV_INDEX", last_cv_idx, "TEST_INDEX", test_idx)
print("AFTER_TEST", after_test)
print("LLM_OR_RETRAIN_AFTER_TEST", any(
    kind.startswith("llm.") or kind.startswith("planner.llm") or kind.startswith("executor.job")
    for kind in after_test
))
