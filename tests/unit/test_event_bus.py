import uuid
from datetime import datetime, timezone

import pytest

from bus.event_bus import Event, EventBus


def make_event(**kwargs) -> Event:
    defaults = dict(type="test.event", source="test", payload={})
    defaults.update(kwargs)
    return Event(**defaults)


# --- Event dataclass ---

def test_event_has_uuid_id():
    event = make_event()
    uuid.UUID(event.id)  # raises if invalid


def test_event_id_is_unique():
    assert make_event().id != make_event().id


def test_event_timestamp_is_utc():
    event = make_event()
    assert event.timestamp.tzinfo == timezone.utc


def test_event_timestamp_is_recent():
    before = datetime.now(timezone.utc)
    event = make_event()
    after = datetime.now(timezone.utc)
    assert before <= event.timestamp <= after


def test_event_fields_stored():
    event = Event(type="pipeline.start", source="planner", payload={"dataset": "iris"})
    assert event.type == "pipeline.start"
    assert event.source == "planner"
    assert event.payload == {"dataset": "iris"}


# --- EventBus.subscribe / publish ---

def test_callback_called_on_matching_event():
    bus = EventBus()
    received = []
    bus.subscribe("model.trained", received.append)
    event = make_event(type="model.trained")
    bus.publish(event)
    assert received == [event]


def test_callback_not_called_on_different_event_type():
    bus = EventBus()
    received = []
    bus.subscribe("model.trained", received.append)
    bus.publish(make_event(type="pipeline.start"))
    assert received == []


def test_multiple_subscribers_called_in_order():
    bus = EventBus()
    order = []
    bus.subscribe("ev", lambda e: order.append(1))
    bus.subscribe("ev", lambda e: order.append(2))
    bus.subscribe("ev", lambda e: order.append(3))
    bus.publish(make_event(type="ev"))
    assert order == [1, 2, 3]


def test_multiple_event_types_independent():
    bus = EventBus()
    a_received, b_received = [], []
    bus.subscribe("type.a", a_received.append)
    bus.subscribe("type.b", b_received.append)
    ev_a = make_event(type="type.a")
    ev_b = make_event(type="type.b")
    bus.publish(ev_a)
    bus.publish(ev_b)
    assert a_received == [ev_a]
    assert b_received == [ev_b]


def test_no_subscribers_publish_does_not_raise():
    bus = EventBus()
    bus.publish(make_event(type="orphan.event"))  # must not raise


def test_same_callback_subscribed_twice_called_twice():
    bus = EventBus()
    count = []
    cb = lambda e: count.append(1)
    bus.subscribe("ev", cb)
    bus.subscribe("ev", cb)
    bus.publish(make_event(type="ev"))
    assert len(count) == 2


def test_publish_passes_exact_event_object():
    bus = EventBus()
    received = []
    bus.subscribe("ev", received.append)
    event = make_event(type="ev", source="executor", payload={"key": "value"})
    bus.publish(event)
    assert received[0] is event


def test_callbacks_execute_synchronously():
    """Callback side-effects must be visible immediately after publish returns."""
    bus = EventBus()
    state = {"done": False}
    bus.subscribe("ev", lambda e: state.update({"done": True}))
    bus.publish(make_event(type="ev"))
    assert state["done"] is True
