"""Read-only replay and dashboard-loader smoke check for test_eval_done."""
from __future__ import annotations

import json
from pathlib import Path

from dashboard.app import build_pipeline_view, group_by_pipeline, load_events, load_states
from memory.replay import replay_pipeline

root = Path(__file__).parent
pipeline_id = json.loads((root / "model_card.json").read_text(encoding="utf-8"))["pipeline_id"]
replay = replay_pipeline(pipeline_id, root)
events = load_events(root)
view = build_pipeline_view(
    pipeline_id, group_by_pipeline(events)[pipeline_id], load_states(root).get(pipeline_id)
)
print("REPLAY_OK", replay.final_business_status, len(replay.events))
print("DASHBOARD_OK", view.final_status, len(view.events))
print("TEST_EVENT_PRESENT", any(e["type"] == "evaluator.test_eval_done" for e in events))
