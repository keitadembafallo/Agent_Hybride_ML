from __future__ import annotations

import json
from pathlib import Path

_DEFAULT_PATH = Path("state.json")


class StateManager:
    def __init__(self, path: Path | str = _DEFAULT_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        if not self._path.exists():
            return {}
        with self._path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict) -> None:
        with self._path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def set_pipeline_state(self, pipeline_id: str, state: dict) -> None:
        data = self._load()
        data[pipeline_id] = state
        self._save(data)

    def get_pipeline_state(self, pipeline_id: str) -> dict | None:
        return self._load().get(pipeline_id)
