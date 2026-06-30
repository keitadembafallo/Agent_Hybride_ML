"""
Integration-level fixtures shared across the test suite.

Provides an autouse fixture that subscribes to executor.job_completed on the
shared bus and persists pipeline state to store_dir/state.json.

This wires the memory layer automatically so individual tests do not need to
call state.set_pipeline_state() explicitly while still exercising real disk
persistence.
"""
from __future__ import annotations

import pytest

from memory.state_manager import StateManager


@pytest.fixture(autouse=True)
def _auto_persist_state(bus, store_dir) -> None:
    """
    Subscribe to executor.job_completed on the shared EventBus and write
    pipeline state to store_dir/state.json.

    The bus and store_dir fixtures are function-scoped, so they are the same
    instances used by the components fixture within the same test function.
    """
    state = StateManager(path=store_dir / "state.json")

    def _on_job_completed(event) -> None:
        payload = event.payload
        state.set_pipeline_state(
            payload["pipeline_id"],
            {
                "status": "completed",
                "best_model": payload.get("best_model"),
                "models": payload.get("models", {}),
            },
        )

    bus.subscribe("executor.job_completed", _on_job_completed)
