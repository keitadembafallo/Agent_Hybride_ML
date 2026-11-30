from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

_DEFAULT_PATH = Path("state.json")
_logger = logging.getLogger(__name__)


class StateManager:
    def __init__(self, path: Path | str = _DEFAULT_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _preserve_corrupt(self) -> Path | None:
        """Copie un state.json illisible vers un nom de sauvegarde libre.

        Le premier fichier corrompu va dans ``state.json.corrupt`` ; une
        corruption ultérieure ne l'écrase jamais : elle prend le premier suffixe
        libre (``state.json.corrupt.1``, ``.2``, ...). Chaque sauvegarde est
        journalisée. La copie (et non un renommage) laisse le fichier en place
        jusqu'à la réécriture, sans perturber les lectures concurrentes.
        """
        target = self._path.with_name(self._path.name + ".corrupt")
        counter = 1
        while target.exists():
            target = self._path.with_name(f"{self._path.name}.corrupt.{counter}")
            counter += 1
        try:
            shutil.copy2(self._path, target)
        except OSError as exc:
            _logger.warning(
                "StateManager: impossible de conserver %s avant réécriture (%s).",
                self._path, exc,
            )
            return None
        _logger.warning(
            "StateManager: state.json corrompu conservé dans %s avant réécriture.",
            target,
        )
        return target

    def _load(self, *, preserve_corrupt: bool = False) -> dict:
        """Charge l'état ; un fichier corrompu donne un état vide.

        ``preserve_corrupt=True`` est réservé au chemin d'écriture : le fichier
        illisible est alors copié avant d'être écrasé, pour ne rien détruire.
        """
        if not self._path.exists():
            return {}
        try:
            with self._path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, ValueError):
            _logger.warning(
                "StateManager: %s illisible (JSON corrompu) ; état vide utilisé.",
                self._path,
            )
            if preserve_corrupt:
                self._preserve_corrupt()
            return {}
        if not isinstance(data, dict):
            _logger.warning(
                "StateManager: %s ne contient pas un objet JSON ; état vide utilisé.",
                self._path,
            )
            if preserve_corrupt:
                self._preserve_corrupt()
            return {}
        return data

    def _save(self, data: dict) -> None:
        with self._path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def set_pipeline_state(self, pipeline_id: str, state: dict) -> None:
        data = self._load(preserve_corrupt=True)
        data[pipeline_id] = state
        self._save(data)

    def get_pipeline_state(self, pipeline_id: str) -> dict | None:
        return self._load().get(pipeline_id)
