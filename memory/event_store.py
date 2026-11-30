from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from bus.event_bus import Event

_DEFAULT_PATH = Path("events.jsonl")
_logger = logging.getLogger(__name__)


def _event_to_dict(event: Event) -> dict:
    return {
        "id": event.id,
        "type": event.type,
        "source": event.source,
        "payload": event.payload,
        "timestamp": event.timestamp.isoformat(),
    }


def _dict_to_event(data: dict) -> Event:
    event = Event(
        type=data["type"],
        source=data["source"],
        payload=data["payload"],
        id=data["id"],
        timestamp=datetime.fromisoformat(data["timestamp"]),
    )
    return event


class EventStore:
    def __init__(self, path: Path | str = _DEFAULT_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: Event) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_event_to_dict(event)) + "\n")

    def get_all(self) -> list[Event]:
        if not self._path.exists():
            return []
        events = []
        with self._path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(_dict_to_event(json.loads(line)))
                except (ValueError, KeyError, TypeError) as exc:
                    # Ligne corrompue : on l'ignore et on la signale, sans
                    # jamais réécrire le fichier (trace append-only).
                    _logger.warning(
                        "EventStore: ligne %d illisible ignorée dans %s (%s)",
                        lineno, self._path, exc,
                    )
        return events

    def replay(self, pipeline_id: str) -> list[Event]:
        return [e for e in self.get_all() if e.payload.get("pipeline_id") == pipeline_id]
