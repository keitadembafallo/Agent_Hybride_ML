from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

_DEFAULT_PATH = Path("state.json")
_logger = logging.getLogger(__name__)

# Un verrou de thread par fichier d'état (chemin absolu normalisé), partagé par
# toutes les instances du processus qui visent le même fichier.
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock_for(path: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


class StateManager:
    def __init__(self, path: Path | str = _DEFAULT_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Fichier compagnon du verrou inter-processus. Il reste sur disque : le
        # supprimer après usage ouvrirait une course (deux processus
        # verrouilleraient deux fichiers différents). Ignoré par git (*.json.lock).
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._thread_lock = _thread_lock_for(self._path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Exclusion mutuelle entre threads (verrou de module) et entre
        processus (verrou de fichier fcntl/msvcrt sur ``<state>.lock``)."""
        with self._thread_lock:
            with open(self._lock_path, "a+b") as lock_file:
                fd = lock_file.fileno()
                if sys.platform == "win32":
                    lock_file.seek(0)
                    while True:
                        try:
                            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                            break
                        except OSError:  # LK_LOCK abandonne après ~10 s : on réessaie
                            continue
                    try:
                        yield
                    finally:
                        lock_file.seek(0)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(fd, fcntl.LOCK_UN)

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
        """Écriture atomique : fichier temporaire voisin puis ``os.replace``.
        Un lecteur voit l'ancien ou le nouveau contenu, jamais un fichier tronqué.
        Appelée sous ``_locked()`` : un nom temporaire fixe suffit."""
        tmp = self._path.with_name(self._path.name + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self._path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def set_pipeline_state(self, pipeline_id: str, state: dict) -> None:
        with self._locked():
            data = self._load(preserve_corrupt=True)
            data[pipeline_id] = state
            self._save(data)

    def get_pipeline_state(self, pipeline_id: str) -> dict | None:
        with self._locked():
            return self._load().get(pipeline_id)
