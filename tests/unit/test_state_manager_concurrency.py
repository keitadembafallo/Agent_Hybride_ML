"""StateManager sous concurrence (W2) : plusieurs processus, plusieurs instances,
aucun fichier résiduel, écriture atomique, format et gestion de corruption
inchangés. Le test de campagne W2 couvre le cas « threads, une instance »."""
from __future__ import annotations

import json
import multiprocessing as mp
import threading
from pathlib import Path

import pytest

import memory.state_manager as sm_module
from memory.state_manager import StateManager

N_PROCS = 4
WRITES_PER_PROC = 25


def _proc_writer(path: str, proc_id: int, start) -> None:
    start.wait()
    sm = StateManager(path=path)
    for k in range(WRITES_PER_PROC):
        sm.set_pipeline_state(f"p{proc_id}_{k}", {"llm_calls_made": proc_id * 1000 + k})


EXPECTED_FILES = {"state.json", "state.json.lock"}


class TestMultiProcess:
    def test_concurrent_processes_all_survive(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{}", encoding="utf-8")
        ctx = mp.get_context("spawn")
        start = ctx.Event()
        procs = [ctx.Process(target=_proc_writer, args=(str(path), i, start))
                 for i in range(N_PROCS)]
        for p in procs:
            p.start()
        start.set()
        for p in procs:
            p.join(timeout=120)
        assert all(p.exitcode == 0 for p in procs)

        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data) == N_PROCS * WRITES_PER_PROC
        for i in range(N_PROCS):
            for k in range(WRITES_PER_PROC):
                assert data[f"p{i}_{k}"]["llm_calls_made"] == i * 1000 + k
        assert {f.name for f in tmp_path.iterdir()} == EXPECTED_FILES


class TestMultiInstanceThreads:
    def test_distinct_instances_same_file_all_survive(self, tmp_path):
        path = tmp_path / "state.json"
        n = 30
        errors: list[str] = []
        barrier = threading.Barrier(n)

        def worker(i):
            try:
                sm = StateManager(path=path)
                barrier.wait()
                sm.set_pipeline_state(f"pipe_{i}", {"llm_calls_made": i})
            except Exception as exc:  # pragma: no cover - signalé par l'assertion
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data == {f"pipe_{i}": {"llm_calls_made": i} for i in range(n)}

    def test_no_temp_or_corrupt_file_left(self, tmp_path):
        path = tmp_path / "state.json"
        sm = StateManager(path=path)
        threads = [threading.Thread(target=sm.set_pipeline_state,
                                    args=(f"p{i}", {"i": i})) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        names = {f.name for f in tmp_path.iterdir()}
        assert names == EXPECTED_FILES
        assert not any(n.endswith(".tmp") or ".corrupt" in n for n in names)


class TestAtomicWrite:
    def test_failed_replace_keeps_previous_state_and_no_tmp(self, tmp_path, monkeypatch):
        path = tmp_path / "state.json"
        sm = StateManager(path=path)
        sm.set_pipeline_state("a", {"v": 1})
        before = path.read_bytes()

        def boom(*_a, **_k):
            raise OSError("disque plein simulé")

        monkeypatch.setattr(sm_module.os, "replace", boom)
        with pytest.raises(OSError, match="disque plein"):
            sm.set_pipeline_state("b", {"v": 2})
        monkeypatch.undo()

        assert path.read_bytes() == before
        assert not (tmp_path / "state.json.tmp").exists()
        assert sm.get_pipeline_state("b") is None
        assert sm.get_pipeline_state("a") == {"v": 1}

    def test_format_is_unchanged(self, tmp_path):
        path = tmp_path / "state.json"
        sm = StateManager(path=path)
        sm.set_pipeline_state("x", {"auc": 0.81, "llm_calls_made": 0})
        sm.set_pipeline_state("y", {"status": "PASS"})
        expected = json.dumps(
            {"x": {"auc": 0.81, "llm_calls_made": 0}, "y": {"status": "PASS"}}, indent=2
        )
        assert path.read_text(encoding="utf-8") == expected


class TestCorruptionUnchanged:
    def test_corrupt_file_preserved_once_under_lock(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('{"pipe": {"llm_calls', encoding="utf-8")
        sm = StateManager(path=path)
        assert sm.get_pipeline_state("pipe") is None
        sm.set_pipeline_state("fresh", {"ok": True})
        sm.set_pipeline_state("other", {"ok": False})

        assert (tmp_path / "state.json.corrupt").read_text(encoding="utf-8") == \
            '{"pipe": {"llm_calls'
        assert not (tmp_path / "state.json.corrupt.1").exists()
        assert json.loads(path.read_text(encoding="utf-8")) == {
            "fresh": {"ok": True}, "other": {"ok": False}}
