"""LDS-26 runtime leak: llama-servers die with the bot, orphans are reaped, one chat server.

No real process is started or stopped. psutil and kernel32 are fakes.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

from core.runtime import proc_guard, server
from core.runtime.server import Launch, ProcessGuard
from tests.runtime_fakes import FakeClock, ScriptedHTTP, ScriptedPopen


# ------------------------------------------------------------------ fakes


class _Fn:
    """A kernel32 function stand-in that accepts ctypes prototype attributes."""

    def __init__(self, result):
        self.result = result
        self.calls = []
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        self.calls.append(args)
        return self.result(*args) if callable(self.result) else self.result


class FakeKernel:
    def __init__(self, *, create=0x7FFF_0000_1234, set_ok=1, assign_ok=1):
        self.CreateJobObjectW = _Fn(create)
        self.SetInformationJobObject = _Fn(set_ok)
        self.AssignProcessToJobObject = _Fn(assign_ok)
        self.CloseHandle = _Fn(1)


class FakeProc:
    def __init__(self, pid, *, name="llama-server.exe", start=100.0, alive=True, exits=True, maps=(), exe=""):
        self.pid = pid
        self._name = name
        self._start = start
        self.alive = alive
        self.exits = exits
        self.terminated = False
        self.killed = False
        self._maps = [SimpleNamespace(path=p) for p in maps]
        self._exe = exe

    def name(self):
        return self._name

    def exe(self):
        return self._exe

    def create_time(self):
        return self._start

    def is_running(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        if self.exits:
            self.alive = False

    def kill(self):
        self.killed = True
        if self.exits:
            self.alive = False

    def wait(self, timeout=None):
        if self.alive:
            raise TimeoutError("still running")
        return 0

    def memory_maps(self, grouped=True):
        return list(self._maps)

    def children(self, recursive=False):
        return list(getattr(self, "kids", []))


class FakePsutil:
    def __init__(self, procs):
        self.procs = {p.pid: p for p in procs}

    def Process(self, pid):
        proc = self.procs.get(int(pid))
        if proc is None or not proc.alive:
            raise LookupError("no such process")
        return proc

    def process_iter(self, *_a, **_k):
        return [p for p in self.procs.values() if p.alive]


def _record(root, *, pid, owner, start=100.0, owner_start=50.0, kind="chat"):
    folder = proc_guard.record_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "pid": pid, "create_time": start, "owner_pid": owner, "owner_create_time": owner_start,
        "exe": "C:/x/llama-server.exe", "alias": "inkling", "kind": kind, "port": 58257,
    }
    (folder / f"{pid}.json").write_text(json.dumps(data), encoding="utf-8")
    return folder / f"{pid}.json"


# ------------------------------------------------------------------ job object


def test_job_object_kills_on_close_and_declares_prototypes():
    kernel = FakeKernel()
    job = proc_guard.KillOnCloseJob(kernel, is_windows=True)
    proc = SimpleNamespace(_handle=0x1F4)
    assert job.attach(proc) is True
    assert job.attach(SimpleNamespace(_handle=0x1F8)) is True
    # One job for the life of the bot; it is never closed (closing kills the servers).
    assert len(kernel.CreateJobObjectW.calls) == 1
    assert kernel.CloseHandle.calls == []
    handle, info_class, info_ptr, size = kernel.SetInformationJobObject.calls[0]
    assert info_class == 9  # JobObjectExtendedLimitInformation
    info = info_ptr._obj
    assert info.BasicLimitInformation.LimitFlags & 0x2000  # KILL_ON_JOB_CLOSE
    assert size == __import__("ctypes").sizeof(info)
    assert [c[1] for c in kernel.AssignProcessToJobObject.calls] == [0x1F4, 0x1F8]
    # A 64-bit HANDLE must not be squeezed through ctypes' default int.
    assert kernel.CreateJobObjectW.restype is not None
    assert kernel.AssignProcessToJobObject.argtypes is not None


def test_job_object_failures_never_raise():
    off = proc_guard.KillOnCloseJob(FakeKernel(), is_windows=False)
    assert off.attach(SimpleNamespace(_handle=1)) is False
    no_job = proc_guard.KillOnCloseJob(FakeKernel(create=0), is_windows=True)
    assert no_job.attach(SimpleNamespace(_handle=1)) is False
    bad_set = FakeKernel(set_ok=0)
    job = proc_guard.KillOnCloseJob(bad_set, is_windows=True)
    assert job.attach(SimpleNamespace(_handle=1)) is False
    assert len(bad_set.CloseHandle.calls) == 1
    assert proc_guard.KillOnCloseJob(FakeKernel(), is_windows=True).attach(SimpleNamespace()) is False


# ------------------------------------------------------------------ records


def test_record_has_no_secret_and_is_forgotten(tmp_path):
    ps = FakePsutil([FakeProc(4321, start=123.0), FakeProc(os.getpid(), name="python", start=9.0)])
    proc = SimpleNamespace(pid=4321, args=["llama-server", "--api-key", "SECRETKEY123"])
    path = proc_guard.write_record(
        proc, alias="inkling", kind="chat", port=58257, exe="C:/x/llama-server.exe", root=tmp_path, psutil_mod=ps,
    )
    text = path.read_text(encoding="utf-8")
    assert "SECRETKEY123" not in text and "api" not in text.lower()
    data = json.loads(text)
    assert data["create_time"] == 123.0 and data["owner_pid"] == os.getpid() and data["kind"] == "chat"
    proc_guard.forget_record(4321, root=tmp_path)
    assert proc_guard.read_records(tmp_path) == []


def test_reap_stops_only_true_orphans(tmp_path):
    orphan = FakeProc(10328, start=100.0)
    live_owner_server = FakeProc(36328, start=200.0)
    owner = FakeProc(42796, name="Eche.exe", start=60.0)
    reused = FakeProc(777, name="llama-server.exe", start=999.0)  # pid reused by a newer server
    notllama = FakeProc(888, name="notepad.exe", start=100.0)
    ps = FakePsutil([orphan, live_owner_server, owner, reused, notllama])
    _record(tmp_path, pid=10328, owner=25412)                    # bot 25412 is gone
    _record(tmp_path, pid=36328, owner=42796, start=200.0, owner_start=60.0)
    _record(tmp_path, pid=777, owner=1, start=100.0)
    _record(tmp_path, pid=888, owner=1, start=100.0)
    _record(tmp_path, pid=999, owner=1)                           # already exited
    lines = []
    stopped = proc_guard.reap_orphans(tmp_path, psutil_mod=ps, log=lines.append, wait_s=0.2)
    assert stopped == [10328]
    assert orphan.terminated and not live_owner_server.terminated
    assert not reused.terminated and not reused.killed
    assert not notllama.terminated
    left = sorted(r["pid"] for r in proc_guard.read_records(tmp_path))
    assert left == [36328]
    assert any("10328" in line for line in lines)


def test_reap_keeps_own_and_detects_reused_owner_pid(tmp_path):
    me = os.getpid()
    mine = FakeProc(5001, start=10.0)
    stale = FakeProc(5002, start=11.0)
    ps = FakePsutil([mine, stale, FakeProc(me, name="python", start=77.0)])
    _record(tmp_path, pid=5001, owner=me, start=10.0, owner_start=77.0)
    # Same owner pid, different start: an earlier process that had our pid. That server is an orphan.
    _record(tmp_path, pid=5002, owner=me, start=11.0, owner_start=5.0)
    assert proc_guard.reap_orphans(tmp_path, psutil_mod=ps, log=lambda *_: None, wait_s=0.2) == [5002]
    assert not mine.terminated


def test_reap_without_psutil_touches_nothing(tmp_path, monkeypatch):
    _record(tmp_path, pid=1, owner=2)
    monkeypatch.setattr(proc_guard, "_psutil", lambda: None)
    assert proc_guard.reap_orphans(tmp_path) == []
    assert len(proc_guard.read_records(tmp_path)) == 1


def test_live_foreign_lists_other_processes_chat_servers(tmp_path):
    me = os.getpid()
    gui_server = FakeProc(6001, start=1.0)
    gui = FakeProc(6000, name="Eche.exe", start=0.5)
    checker = FakeProc(6002, start=2.0)
    ps = FakePsutil([gui_server, gui, checker, FakeProc(me, name="python", start=3.0)])
    _record(tmp_path, pid=6001, owner=6000, start=1.0, owner_start=0.5)
    _record(tmp_path, pid=6002, owner=6000, start=2.0, owner_start=0.5, kind="checker")
    found = proc_guard.live_foreign(tmp_path, kind="chat", psutil_mod=ps)
    assert [r["pid"] for r in found] == [6001]
    gui.alive = False
    assert proc_guard.live_foreign(tmp_path, kind="chat", psutil_mod=ps) == []


def test_stop_processes_and_children():
    kid = FakeProc(11, start=1.0)
    other = FakeProc(12, name="conhost.exe")
    bot = FakeProc(10, name="Eche.exe")
    bot.kids = [kid, other]
    ps = FakePsutil([kid, other, bot])
    kids = proc_guard.llama_children(10, psutil_mod=ps)
    assert kids == [kid]
    assert proc_guard.stop_processes(kids, wait_s=0.2, log=lambda *_: None) == [11]
    assert proc_guard.stop_processes([kid], wait_s=0.2, log=lambda *_: None) == []


# ------------------------------------------------------------------ updater helper


def test_release_install_locks_stops_llama_and_refuses_others(tmp_path):
    install = tmp_path / "eche"
    internal = install / "_internal"
    internal.mkdir(parents=True)
    dll = str(internal / "MSVCP140.dll")
    llama = FakeProc(34364, maps=[dll])
    unrelated = FakeProc(50, name="explorer.exe", maps=[dll])  # DLL maps of non-llama processes are not scanned
    ps = FakePsutil([llama, unrelated])
    assert proc_guard.release_install_locks(str(install), psutil_mod=ps, log=lambda *_: None, wait_s=0.2) == 0
    assert llama.terminated
    gui = FakeProc(29412, name="Eche.exe", exe=str(install / "_internal" / "x.exe"))
    stuck = FakeProc(34365, maps=[dll], exits=False)
    lines = []
    ps = FakePsutil([gui, stuck])
    assert proc_guard.release_install_locks(str(install), psutil_mod=ps, log=lines.append, wait_s=0.2) == 2
    assert any("29412" in line for line in lines) and any("34365" in line for line in lines)


# ------------------------------------------------------------------ manager integration


class RecordingGuard:
    def __init__(self, foreign=()):
        self.spawned = []
        self.exited = []
        self.reaps = 0
        self.foreign = list(foreign)

    def on_spawn(self, proc, *, alias, kind, port, exe):
        self.spawned.append((proc.pid, alias, kind))

    def on_exit(self, proc):
        self.exited.append(proc.pid)

    def reap(self):
        self.reaps += 1
        return []

    def foreign_chat(self):
        return list(self.foreign)


@pytest.fixture
def mgr(tmp_path, monkeypatch):
    from core.runtime import config
    from core.runtime.config import ServerFlags

    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"x")
    monkeypatch.setattr(config, "probe_flags", lambda path: ServerFlags(jinja=True, no_webui=True))
    clock = FakeClock()
    guard = RecordingGuard()
    ports = {"n": 30000}

    def bind():
        ports["n"] += 1
        return ports["n"]

    manager = server.ServerManager(
        popen=ScriptedPopen(), http_get=ScriptedHTTP(), clock=clock,
        sleep=lambda s: clock.advance(0.5), bind_port=bind,
        log_path=tmp_path / "logs" / "llama-server.log", guard=guard,
    )
    holder = SimpleNamespace(manager=manager, guard=guard, exe=str(exe), clock=clock)
    try:
        yield holder
    finally:
        server.reset_for_tests()
        config.clear_help_cache()


def _launch(h, alias, kind="chat"):
    return Launch(alias=alias, kind=kind, exe=h.exe, model="m.gguf", deadline=h.clock() + 60)


def test_spawn_is_guarded_and_exit_forgets(mgr):
    srv, status = mgr.manager.launch_locked(_launch(mgr, "inkling"))
    assert status == "ok"
    assert mgr.guard.spawned == [(srv.proc.pid, "inkling", "chat")]
    assert mgr.guard.reaps == 1
    mgr.manager.stop_locked("inkling", "test")
    assert mgr.guard.exited == [srv.proc.pid]
    assert "llama-server stop" in (mgr.manager._log_path().read_text(encoding="utf-8"))


def test_second_chat_alias_replaces_idle_first(mgr):
    first, _ = mgr.manager.launch_locked(_launch(mgr, "inkling"))
    second, status = mgr.manager.launch_locked(_launch(mgr, "qwen"))
    assert status == "ok"
    assert first.stopped and first.proc.terminated
    assert [s.alias for s in mgr.manager._servers.values() if not s.stopped] == ["qwen"]


def test_no_second_chat_server_while_first_answers(mgr):
    first, _ = mgr.manager.launch_locked(_launch(mgr, "inkling"))
    mgr.manager.add_call_locked("inkling")
    srv, status = mgr.manager.launch_locked(_launch(mgr, "qwen"))
    assert (srv, status) == (None, "busy")
    assert not first.stopped
    assert len(mgr.manager.popen.calls) == 1


def test_checker_is_not_blocked_by_chat(mgr):
    mgr.manager.launch_locked(_launch(mgr, "inkling"))
    srv, status = mgr.manager.launch_locked(_launch(mgr, "checker", kind="checker"))
    assert status == "ok" and srv is not None


def test_no_chat_server_when_other_eche_process_has_one(mgr, capsys):
    mgr.guard.foreign = [{"pid": 10328, "owner_pid": 29412, "kind": "chat"}]
    srv, status = mgr.manager.launch_locked(_launch(mgr, "inkling"))
    assert (srv, status) == (None, "busy")
    assert mgr.manager.popen.calls == []
    assert "29412" in capsys.readouterr().out


def test_chat_handle_reports_busy_as_its_own_error(mgr, monkeypatch):
    from core.runtime import chat_client
    from core.runtime.residency import ResidentView

    monkeypatch.setattr(chat_client, "read_other_residents", lambda: ResidentView(False, ()))
    mgr.guard.foreign = [{"pid": 1, "owner_pid": 2}]
    handle = chat_client.ChatHandle(mgr.manager, "inkling", mgr.exe, "m.gguf", nbytes=1)
    with pytest.raises(chat_client.ChatServerElsewhere) as err:
        handle._prepare_locked(mgr.clock() + 60)
    assert err.value.code == "chat-server-elsewhere"
    from core.runtime.messages import plain_message

    assert "only one copy" in plain_message("chat-server-elsewhere")


def test_slow_exit_is_waited_off_thread(mgr, monkeypatch):
    class Slow:
        pid = 77

        def __init__(self):
            self.done = False
            self.killed = False

        def poll(self):
            return 0 if self.done else None

        def terminate(self):
            pass

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            if not self.done:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            return 0

    monkeypatch.setattr(server, "_KILL_SETTLE_S", 0.01)
    started = []
    monkeypatch.setattr(server.ServerManager, "_reap_later", lambda self, proc: started.append(proc))
    proc = Slow()
    t0 = time.monotonic()
    mgr.manager._shutdown(proc)
    assert time.monotonic() - t0 < 1.0
    assert proc.killed and started == [proc]
    assert mgr.guard.exited == []  # the record stays until the process is really gone


def test_real_manager_gets_process_guard_and_fakes_do_not(mgr):
    assert isinstance(server.ServerManager().guard, ProcessGuard)
    assert isinstance(server.ServerManager(popen=ScriptedPopen()).guard, server._NoGuard)
    server.reset_for_tests()


def test_process_guard_ignores_non_popen(tmp_path):
    guard = ProcessGuard(job=proc_guard.KillOnCloseJob(FakeKernel(), is_windows=True), root=tmp_path)
    guard.on_spawn(SimpleNamespace(pid=5, _handle=1), alias="a", kind="chat", port=1, exe="x")
    assert proc_guard.read_records(tmp_path) == []


# ------------------------------------------------------------------ GUI stop and start


def test_gui_release_stops_own_servers_then_reaps(monkeypatch):
    import gui.main as gui_main

    stopped = []
    fake_mgr = SimpleNamespace(resident_rows=lambda: [object()], stop_all=lambda reason: stopped.append(reason))
    monkeypatch.setattr("core.runtime.manager.peek_manager", lambda: fake_mgr)
    reaped = []
    monkeypatch.setattr(proc_guard, "reap_orphans", lambda root, log=None: reaped.append(root) or [])
    lines = []
    gui_main.release_llama_servers("bot-start", lines.append)
    assert stopped == ["bot-start"] and reaped == [gui_main.PROJECT_ROOT]


def test_gui_stop_kills_bot_llama_children(monkeypatch):
    import gui.main as gui_main

    kid = FakeProc(10328)
    calls = {}
    monkeypatch.setattr(proc_guard, "llama_children", lambda pid, **_k: calls.setdefault("pid", pid) and [kid])
    monkeypatch.setattr(proc_guard, "reap_orphans", lambda root, log=None: calls.setdefault("reaped", root) and [])

    class Bot:
        pid = 25412

        def poll(self):
            return 0

    inst = SimpleNamespace(reader_thread=None, bot_process=Bot(), append_log=lambda *_: None, set_status=lambda *_: None)
    monkeypatch.setattr("gui.main.psutil.process_iter", lambda *a, **k: [])
    monkeypatch.setattr(proc_guard, "_stop_one", lambda proc, wait_s: proc.terminate() or True)
    gui_main.MainWindow.on_stop_clicked(inst)
    assert calls["pid"] == 25412 and kid.terminated and "reaped" in calls
