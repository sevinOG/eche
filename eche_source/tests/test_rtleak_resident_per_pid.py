"""gpu.resident.eche-<pid>.json: one file per Eche process, dead pids skipped, legacy read only."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from core import gpu_lock
from core.runtime import lockguard, residency
from core.runtime.residency import Resident, read_all_resident_files, write_resident_file

ME = os.getpid()
GUI, BOT, DEAD = 41001, 41002, 41003


@pytest.fixture
def lockdir(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_LOCK", str(tmp_path / "gpu.lock"))
    gpu_lock.reset_for_tests()
    alive = {ME, GUI, BOT}
    monkeypatch.setattr(gpu_lock._hooks, "pid_alive", lambda pid: int(pid) in alive)
    yield tmp_path
    gpu_lock.reset_for_tests()


def _file(directory, name, pid, alias, nbytes=100, **extra):
    data = {"app": "eche", "pid": pid, "models": [{"alias": alias, "bytes": nbytes, "since": 1.0}],
            "updated": 1.0, **extra}
    path = directory / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _aliases(view):
    return sorted(m.alias for m in view.models)


def test_writes_only_its_own_per_pid_file_and_removes_it(lockdir, monkeypatch):
    registered = []
    monkeypatch.setattr(lockguard, "_cleanup_registered", False)
    monkeypatch.setattr("atexit.register", lambda fn: registered.append(fn))
    lockguard.write_own_resident([Resident("chat", 5, since=1.0)])
    own = lockdir / f"gpu.resident.eche-{ME}.json"
    assert own.is_file()
    assert not (lockdir / "gpu.resident.eche.json").exists()  # legacy is no longer written
    payload = json.loads(own.read_text(encoding="utf-8"))
    assert payload["pid"] == ME and payload["models"][0]["alias"] == "chat"
    lockguard.write_own_resident([])
    assert registered == [lockguard.remove_own_resident]  # once
    assert lockguard.remove_own_resident() is True
    assert not own.exists()
    assert lockguard.remove_own_resident() is True  # already gone is fine


def test_gui_and_bot_cannot_overwrite_each_other(lockdir):
    _file(lockdir, f"gpu.resident.eche-{GUI}.json", GUI, "gui-chat")
    lockguard.write_own_resident([Resident("bot-chat", 7, since=1.0)])
    assert json.loads((lockdir / f"gpu.resident.eche-{GUI}.json").read_text())["models"][0]["alias"] == "gui-chat"
    view = lockguard.read_other_residents()
    assert view.unknown is False
    assert _aliases(view) == ["gui-chat"]  # the other Eche process counts; our own file does not


def test_union_of_all_apps(lockdir):
    _file(lockdir, f"gpu.resident.eche-{GUI}.json", GUI, "gui-chat")
    _file(lockdir, f"gpu.resident.eche-{BOT}.json", BOT, "bot-chat")
    w = _file(lockdir, "gpu.resident.waerhouse.json", GUI, "wh-27b")
    data = json.loads(w.read_text()); data["app"] = "waerhouse"; w.write_text(json.dumps(data))
    view = lockguard.read_other_residents()
    assert view.unknown is False
    assert _aliases(view) == ["bot-chat", "gui-chat", "wh-27b"]


def test_dead_pid_file_is_skipped_even_when_unreadable(lockdir):
    _file(lockdir, f"gpu.resident.eche-{DEAD}.json", DEAD, "crashed")
    (lockdir / "gpu.resident.eche-41004.json").write_text("{not json", encoding="utf-8")  # dead too
    view = lockguard.read_other_residents()
    assert view.unknown is False and view.models == ()


def test_live_corrupt_file_still_fails_closed(lockdir):
    (lockdir / f"gpu.resident.eche-{GUI}.json").write_text("{not json", encoding="utf-8")
    _file(lockdir, f"gpu.resident.eche-{BOT}.json", BOT, "bot-chat")
    view = lockguard.read_other_residents()
    assert view.unknown is True
    assert _aliases(view) == ["bot-chat"]


def test_per_pid_file_naming_another_pid_is_not_trusted(lockdir):
    _file(lockdir, f"gpu.resident.eche-{GUI}.json", BOT, "mismatch")
    assert lockguard.read_other_residents().unknown is True


def test_liveness_check_error_is_unknown(lockdir, monkeypatch):
    _file(lockdir, f"gpu.resident.eche-{GUI}.json", GUI, "gui-chat")

    def boom(pid):
        raise OSError("denied")

    monkeypatch.setattr(gpu_lock._hooks, "pid_alive", boom)
    assert lockguard.read_other_residents().unknown is True


def test_legacy_shared_file_is_still_read(lockdir):
    _file(lockdir, "gpu.resident.eche.json", GUI, "old-version-chat")
    assert _aliases(lockguard.read_other_residents()) == ["old-version-chat"]
    (lockdir / "gpu.resident.eche.json").unlink()
    _file(lockdir, "gpu.resident.eche.json", DEAD, "stale")
    view = lockguard.read_other_residents()
    assert view.unknown is False and view.models == ()
    (lockdir / "gpu.resident.eche.json").write_text("[]", encoding="utf-8")
    assert lockguard.read_other_residents().unknown is True  # corrupt legacy still fails closed


def test_legacy_file_with_our_own_pid_is_ours(lockdir):
    _file(lockdir, "gpu.resident.eche.json", ME, "mine")
    assert lockguard.read_other_residents().models == ()


def test_reused_pid_does_not_keep_a_crashed_claim(lockdir, monkeypatch):
    _file(lockdir, f"gpu.resident.eche-{GUI}.json", GUI, "crashed", started=1000.0)
    fake = SimpleNamespace(Process=lambda pid: SimpleNamespace(create_time=lambda: 5000.0))
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake)
    assert lockguard.read_other_residents().models == ()
    fake.Process = lambda pid: SimpleNamespace(create_time=lambda: 1000.5)
    assert _aliases(lockguard.read_other_residents()) == ["crashed"]


def test_started_is_recorded_and_paths_are_listed(lockdir):
    lockguard.write_own_resident([])
    payload = json.loads(gpu_lock.own_resident_path().read_text())
    assert abs(payload["started"] - __import__("psutil").Process(ME).create_time()) < 1
    names = [p.name for p in gpu_lock.resident_json_paths()]
    assert f"gpu.resident.eche-{ME}.json" in names
    assert gpu_lock.per_pid_of(gpu_lock.own_resident_path()) == ME
    assert gpu_lock.per_pid_of("gpu.resident.eche.json") is None
    assert gpu_lock.per_pid_of("gpu.resident.waerhouse-27.json") is None


def test_path_list_reader_keeps_exclude_app(tmp_path):
    a = _file(tmp_path, "gpu.resident.eche.json", ME, "x")
    view = read_all_resident_files([a], pid_alive=lambda pid: True, exclude_app="eche")
    assert view.models == () and view.unknown is False
