"""Persistance des snapshots de référence pour la détection de dérive (PSI).

Un snapshot de référence est l'empreinte légère (bin_edges + ref_pct par feature
continue, aucune donnée brute) du jeu d'entraînement d'un run nominal. Il sert de
point de comparaison au calcul de PSI sur un nouveau jeu de données.

Stockage : un simple JSON keyé (miroir de ``StateManager``), par défaut
``reference.json``. La clé est typiquement le nom du template du pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DEFAULT_PATH = Path("reference.json")


class ReferenceStore:
    def __init__(self, path: Path | str = _DEFAULT_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            with self._path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, ValueError):
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        with self._path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def save(self, key: str, snapshot: dict[str, Any]) -> None:
        """Enregistre (ou remplace) le snapshot de référence pour *key*."""
        data = self._load()
        data[key] = snapshot
        self._save(data)

    def get(self, key: str) -> dict[str, Any] | None:
        """Retourne le snapshot de référence pour *key*, ou None s'il n'existe pas."""
        return self._load().get(key)

    def has(self, key: str) -> bool:
        return key in self._load()
