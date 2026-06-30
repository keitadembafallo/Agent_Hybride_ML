import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bus.event_bus import Event
from memory.event_store import EventStore
from memory.state_manager import StateManager


def make_event(event_type: str = "test.event", source: str = "test", **payload) -> Event:
    return Event(type=event_type, source=source, payload=payload)


def make_pipeline_event(pipeline_id: str, event_type: str = "pipeline.start") -> Event:
    return Event(type=event_type, source="planner", payload={"pipeline_id": pipeline_id})


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path):
    return EventStore(path=tmp_path / "events.jsonl")


@pytest.fixture
def manager(tmp_path):
    return StateManager(path=tmp_path / "state.json")


# ── EventStore ───────────────────────────────────────────────────────────────

def test_store_append_creates_file(store, tmp_path):
    store.append(make_event())
    assert (tmp_path / "events.jsonl").exists()


def test_store_get_all_empty_when_no_file(tmp_path):
    store = EventStore(path=tmp_path / "missing.jsonl")
    assert store.get_all() == []


def test_store_get_all_returns_appended_events(store):
    e1 = make_event("a")
    e2 = make_event("b")
    store.append(e1)
    store.append(e2)
    result = store.get_all()
    assert len(result) == 2
    assert result[0].id == e1.id
    assert result[1].id == e2.id


def test_store_preserves_event_fields(store):
    event = make_event("model.trained", source="executor", dataset="iris", score=0.95)
    store.append(event)
    restored = store.get_all()[0]
    assert restored.id == event.id
    assert restored.type == event.type
    assert restored.source == event.source
    assert restored.payload == event.payload


def test_store_preserves_timestamp(store):
    event = make_event()
    store.append(event)
    restored = store.get_all()[0]
    # Compare up to microsecond (isoformat round-trip)
    assert restored.timestamp == event.timestamp


def test_store_timestamp_remains_utc(store):
    store.append(make_event())
    restored = store.get_all()[0]
    assert restored.timestamp.tzinfo is not None


def test_store_one_json_line_per_event(store, tmp_path):
    store.append(make_event())
    store.append(make_event())
    lines = [l for l in (tmp_path / "events.jsonl").read_text().splitlines() if l.strip()]
    assert len(lines) == 2
    for line in lines:
        json.loads(line)  # each line must be valid JSON


def test_store_append_is_cumulative(store):
    store.append(make_event())
    store.append(make_event())
    store.append(make_event())
    assert len(store.get_all()) == 3


def test_store_replay_filters_by_pipeline_id(store):
    e1 = make_pipeline_event("pipe-1")
    e2 = make_pipeline_event("pipe-2")
    e3 = make_pipeline_event("pipe-1", event_type="pipeline.end")
    store.append(e1)
    store.append(e2)
    store.append(e3)
    result = store.replay("pipe-1")
    assert len(result) == 2
    assert all(e.payload["pipeline_id"] == "pipe-1" for e in result)


def test_store_replay_returns_empty_for_unknown_pipeline(store):
    store.append(make_pipeline_event("pipe-1"))
    assert store.replay("pipe-unknown") == []


def test_store_replay_preserves_order(store):
    events = [make_pipeline_event("pipe-1", event_type=f"step.{i}") for i in range(5)]
    for e in events:
        store.append(e)
    result = store.replay("pipe-1")
    assert [e.id for e in result] == [e.id for e in events]


def test_store_replay_excludes_events_without_pipeline_id(store):
    store.append(make_event("orphan.event"))
    store.append(make_pipeline_event("pipe-1"))
    result = store.replay("pipe-1")
    assert len(result) == 1


# ── StateManager ─────────────────────────────────────────────────────────────

def test_manager_get_unknown_pipeline_returns_none(manager):
    assert manager.get_pipeline_state("nonexistent") is None


def test_manager_set_and_get(manager):
    state = {"status": "running", "auc": 0.87}
    manager.set_pipeline_state("pipe-1", state)
    assert manager.get_pipeline_state("pipe-1") == state


def test_manager_creates_json_file(manager, tmp_path):
    manager.set_pipeline_state("pipe-1", {"status": "done"})
    assert (tmp_path / "state.json").exists()


def test_manager_state_file_is_valid_json(manager, tmp_path):
    manager.set_pipeline_state("pipe-1", {"x": 1})
    data = json.loads((tmp_path / "state.json").read_text())
    assert "pipe-1" in data


def test_manager_update_overwrites_existing_state(manager):
    manager.set_pipeline_state("pipe-1", {"status": "running"})
    manager.set_pipeline_state("pipe-1", {"status": "done", "auc": 0.92})
    assert manager.get_pipeline_state("pipe-1") == {"status": "done", "auc": 0.92}


def test_manager_multiple_pipelines_independent(manager):
    manager.set_pipeline_state("pipe-1", {"status": "running"})
    manager.set_pipeline_state("pipe-2", {"status": "done"})
    assert manager.get_pipeline_state("pipe-1")["status"] == "running"
    assert manager.get_pipeline_state("pipe-2")["status"] == "done"


def test_manager_set_does_not_affect_other_pipelines(manager):
    manager.set_pipeline_state("pipe-1", {"status": "running"})
    manager.set_pipeline_state("pipe-2", {"status": "done"})
    manager.set_pipeline_state("pipe-1", {"status": "failed"})
    assert manager.get_pipeline_state("pipe-2")["status"] == "done"


def test_manager_persists_across_instances(tmp_path):
    path = tmp_path / "state.json"
    StateManager(path).set_pipeline_state("pipe-1", {"auc": 0.88})
    assert StateManager(path).get_pipeline_state("pipe-1") == {"auc": 0.88}


def test_store_persists_across_instances(tmp_path):
    path = tmp_path / "events.jsonl"
    event = make_event()
    EventStore(path).append(event)
    result = EventStore(path).get_all()
    assert len(result) == 1
    assert result[0].id == event.id
