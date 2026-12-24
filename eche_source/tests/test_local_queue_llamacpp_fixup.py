# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""C fixup: unload poll, plain lock wait, notice, llama.cpp locality, gate order.

No GPU, no llama-server, no Ollama, no network.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from core import gpu_lock
from core.local_queue import (
    LocalQueue,
    _QueueBroken,
    get_queue,
    reset_queue,
    run_local,
)
from core.runtime.chat_client import ChatHandle
from core.runtime.messages import plain_message
from core.runtime.residency import mutate
from core.runtime.server import ManagedServer, ServerManager
from tests.runtime_fakes import FakeClock, ScriptedHTTP, ScriptedPopen


class _Proc:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 1

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return 0


class World:
    def __init__(self, tmp_path: Path):
        self.exe = tmp_path / "llama-server.exe"
        self.exe.write_bytes(b"not-a-real-server")
        self.model = tmp_path / "UNIQUE-MODEL-PATH-DO-NOT-LOG.gguf"
        self.model.write_bytes(b"gguf-placeholder")
        self.popen = ScriptedPopen()
        self.http = ScriptedHTTP()
        self.ports = iter(range(24100, 24200))
        self.manager = ServerManager(
            popen=self.popen,
            http_get=self.http,
            bind_port=lambda: next(self.ports),
            log_path=tmp_path / "logs" / "llama-server.log",
        )
        self.queue = LocalQueue()
        self.queue.ps = self._ps
        self.queue.unload = self._unload
        self.queue.tag_size = self._tags

    async def _ps(self, base):
        return []

    async def _unload(self, base, name):
        return None

    async def _tags(self, base, model):
        return None

    def plant(self, alias, *, kind="checker", nbytes=2048, loading=False, calls=0):
        server = ManagedServer(
            alias, kind, 25000 + len(self.manager._servers), "sk-plant", _Proc(), int(nbytes), 1.0,
        )
        server.loading = bool(loading)
        server.calls = int(calls)
        self.manager._servers[alias] = server
        return server

    def handle(self, alias="chat", nbytes=4096):
        return ChatHandle(self.manager, alias, str(self.exe), str(self.model), nbytes=int(nbytes))

    def fast_clock(self):
        clock = FakeClock(0.0)
        self.queue.clock = clock

        async def pause(seconds):
            clock.advance(seconds)

        self.queue._pause = pause
        return clock


def _run(coro):
    return asyncio.run(coro)


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _spawn(code: str, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", code, *args],
        cwd=str(_root()),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_ready(proc: subprocess.Popen, ready: Path) -> None:
    deadline = time.monotonic() + 5
    while not ready.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            err = b""
            if proc.stderr is not None:
                err = proc.stderr.read()
            raise AssertionError(err.decode("utf-8", "replace") or "child did not take the lock")
        time.sleep(0.01)


def _finish(proc: subprocess.Popen, release: Path | None = None) -> None:
    if release is not None:
        release.write_text("go", encoding="utf-8")
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate(timeout=5)


_HOLD = (
    "import os, sys, time\n"
    "os.environ['ECHE_GPU_LOCK'] = sys.argv[1]\n"
    "from core import gpu_lock\n"
    "ticket = gpu_lock.acquire(gpu_lock.CHAT, 'other-app', 5)\n"
    "open(sys.argv[2], 'w', encoding='utf-8').write('held')\n"
    "while not os.path.exists(sys.argv[3]):\n"
    "    time.sleep(0.01)\n"
    "gpu_lock.release(ticket)\n"
)

_HOLD_FOR = (
    "import os, sys, time\n"
    "os.environ['ECHE_GPU_LOCK'] = sys.argv[1]\n"
    "from core import gpu_lock\n"
    "ticket = gpu_lock.acquire(gpu_lock.CHAT, 'other-app', 5)\n"
    "open(sys.argv[2], 'w', encoding='utf-8').write('held')\n"
    "time.sleep(float(sys.argv[3]))\n"
    "gpu_lock.release(ticket)\n"
)


def test_stuck_unload_sleeps_between_ps_polls():
    queue = LocalQueue()
    queue.unload_timeout = 0.3
    queue.unload_poll = 0.05
    calls = {"n": 0}
    done = {"flag": False}
    seen = []

    async def unload(base, name):
        return None

    async def ps(base):
        calls["n"] += 1
        return [("stuck", 1)]

    async def other():
        seen.append(done["flag"])

    queue.unload = unload
    queue.ps = ps

    async def main():
        task = asyncio.create_task(other())
        with pytest.raises(_QueueBroken):
            await queue._unload("http://127.0.0.1:11434", "stuck")
        done["flag"] = True
        await task

    _run(main())
    print(f"FIXUP ps_calls={calls['n']}")
    assert calls["n"] < 20
    assert seen == [False]


def test_plain_lock_wait_then_runs(tmp_path):
    world = World(tmp_path)
    world.queue.lock_wait_s = 3.0
    world.queue.preempt_attempt_s = 0.05
    ready = tmp_path / "ready"
    proc = _spawn(_HOLD_FOR, str(gpu_lock.lock_file_path()), str(ready), "0.4")
    called = []

    async def fn():
        called.append(1)
        return "ran"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=4096,
        )

    try:
        _wait_ready(proc, ready)
        started = time.monotonic()
        result = _run(main())
        elapsed = time.monotonic() - started
    finally:
        _finish(proc)
    print(f"FIXUP plain_wait_s={elapsed:.3f}")
    assert result == "ran"
    assert called == [1]
    assert 0.3 <= elapsed < 2.5


def test_plain_lock_budget_fails_without_calling_fn(tmp_path):
    world = World(tmp_path)
    world.queue.lock_wait_s = 0.45
    world.queue.queue_timeout = 0.45
    world.queue.hard_wait_s = 0.45
    world.queue.preempt_attempt_s = 0.05
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    proc = _spawn(_HOLD, str(gpu_lock.lock_file_path()), str(ready), str(release))
    called = []

    async def fn():
        called.append(1)

    async def main():
        with pytest.raises(Exception) as caught:
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle("budget"), footprint_bytes=4096,
            )
        return caught.value

    try:
        _wait_ready(proc, ready)
        started = time.monotonic()
        exc = _run(main())
        elapsed = time.monotonic() - started
    finally:
        _finish(proc, release)
    assert type(exc).__name__ == "QueueBusy"
    assert exc.code == "queue-timeout"
    assert called == []
    assert elapsed >= 0.35


def test_preempt_success_clears_notice(tmp_path):
    world = World(tmp_path)
    world.fast_clock()
    world.queue.lock_wait_s = 6.0
    world.queue.preempt_attempt_s = 2.0
    ticket = gpu_lock.acquire(gpu_lock.CHAT, "holder", 1)
    with gpu_lock._state.mu:
        gpu_lock._state.preempt_seen = True
    notices = []
    world.queue.listeners.append(lambda status: notices.append(status.get("notice")))
    released = {"done": False}
    original = world.queue._pause

    async def pause(seconds):
        await original(seconds)
        if not released["done"]:
            gpu_lock.release(ticket)
            released["done"] = True

    world.queue._pause = pause

    async def fn():
        return "ran"

    async def main():
        try:
            return await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=4096,
            )
        finally:
            if not released["done"]:
                gpu_lock.release(ticket)

    assert _run(main()) == "ran"
    assert any(item and "waiting its turn" in item for item in notices)
    assert world.queue.status()["notice"] is None
    assert world.queue.inflight == 0
    assert gpu_lock.lock_held() is False


def test_gpu_busy_notice_stays_until_the_next_success(tmp_path):
    world = World(tmp_path)
    world.queue.lock_wait_s = 0.45
    world.queue.queue_timeout = 0.45
    world.queue.hard_wait_s = 0.45
    world.queue.preempt_attempt_s = 0.05
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    proc = _spawn(_HOLD, str(gpu_lock.lock_file_path()), str(ready), str(release))
    called = []

    async def fn():
        called.append(1)
        return "ran"

    async def fail_then_clear():
        with pytest.raises(Exception) as caught:
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle("busy"), footprint_bytes=4096,
            )
        failed = caught.value
        assert failed.code == "queue-timeout"
        assert world.queue.status()["notice"]
        release.write_text("go", encoding="utf-8")
        proc.wait(timeout=5)
        assert await world.queue.run("m", fn, base="b") == "ran"
        return world.queue.status()["notice"]

    try:
        _wait_ready(proc, ready)
        notice = _run(fail_then_clear())
    finally:
        _finish(proc, release)
    assert called == [1]
    assert notice is None


def test_llamacpp_blank_and_remote_urls_take_the_lock(tmp_path, monkeypatch):
    world = World(tmp_path)
    reset_queue()
    queue = get_queue()
    queue.ps = world._ps
    queue.unload = world._unload
    queue.tag_size = world._tags
    locks = []
    real = gpu_lock.acquire

    def spy(priority, model, wait_s):
        locks.append(priority)
        return real(priority, model, wait_s)

    monkeypatch.setattr(gpu_lock, "acquire", spy)

    async def fn():
        return "ran"

    async def main():
        blank = world.handle("blank")
        remote = world.handle("remote")
        assert await run_local("", "m", fn, engine="llamacpp", chat=blank, footprint_bytes=4096) == "ran"
        assert await run_local(
            "http://example.test:1/x", "m", fn, engine="llamacpp", chat=remote, footprint_bytes=4096,
        ) == "ran"

    _run(main())
    assert len(locks) >= 2
    assert len(world.popen.calls) == 2


def test_queue_off_and_remote_ollama_run_directly(tmp_path, monkeypatch):
    world = World(tmp_path)
    reset_queue()
    locks = []
    real = gpu_lock.acquire

    def spy(priority, model, wait_s):
        locks.append(priority)
        return real(priority, model, wait_s)

    monkeypatch.setattr(gpu_lock, "acquire", spy)
    prepared = []
    handle = world.handle("off")
    real_prepare = handle._prepare_locked

    def prepare(*args, **kwargs):
        prepared.append(1)
        return real_prepare(*args, **kwargs)

    handle._prepare_locked = prepare

    async def fn():
        return "direct"

    async def main():
        monkeypatch.setenv("ECHE_LOCAL_QUEUE", "off")
        assert await run_local("", "m", fn, engine="llamacpp", chat=handle, footprint_bytes=4096) == "direct"
        monkeypatch.delenv("ECHE_LOCAL_QUEUE", raising=False)
        assert await run_local("http://example.test:1/x", "m", fn) == "direct"

    _run(main())
    assert locks == []
    assert prepared == []
    assert world.popen.calls == []


def test_prepare_gate_drop_never_sees_idle_chat(tmp_path, monkeypatch):
    from core.runtime import residency

    world = World(tmp_path)
    observations = []
    saw = threading.Event()
    state = {"once": False}
    real_release = residency._gate.release

    def record():
        server = world.manager.get("chat")
        rows = [row for row in world.manager.resident_rows() if row.alias == "chat"]
        observations.append({
            "calls": 0 if server is None else int(server.calls),
            "in_flight": bool(rows and rows[0].in_flight),
            "loading": bool(rows and rows[0].loading),
        })

    def release(owner):
        real_release(owner)
        if state["once"]:
            return
        if not (isinstance(owner, tuple) and owner and owner[0] == "task"):
            return
        state["once"] = True

        def worker():
            with mutate():
                record()
            saw.set()

        threading.Thread(target=worker, daemon=True).start()
        if not saw.wait(timeout=5):
            raise AssertionError("checker did not take the gate after prepare")

    monkeypatch.setattr(residency._gate, "release", release)

    async def fn():
        return "ran"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=4096,
        )

    assert _run(main()) == "ran"
    assert observations
    seen = observations[0]
    assert seen["in_flight"] is True
    assert seen["calls"] > 0
    assert seen["loading"] is False
    server = world.manager.get("chat")
    assert server is not None and server.calls == 0
    assert world.queue.inflight == 0


def test_final_publish_keeps_concurrent_ensure_row(tmp_path, monkeypatch):
    from core.runtime import lockguard, residency

    world = World(tmp_path)
    armed = {"on": False}
    box = {"thread": None}
    real_to_thread = asyncio.to_thread
    real_write = lockguard.write_own_resident

    def holds_gate() -> bool:
        task = asyncio.current_task()
        owner = residency._gate._owner
        return task is not None and owner == ("task", id(task))

    def ensure_stub():
        with mutate():
            world.plant("ensure-checker", kind="checker", nbytes=2048)
            real_write(world.manager.resident_rows())

    async def spy_to_thread(func, /, *args, **kwargs):
        if armed["on"] and getattr(func, "__name__", "") == "write_own_resident":
            armed["on"] = False
            thread = threading.Thread(target=ensure_stub, daemon=True)
            box["thread"] = thread
            thread.start()
            if not holds_gate():
                thread.join(timeout=5)
            return await real_to_thread(func, *args, **kwargs)
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    async def fn():
        armed["on"] = True
        return "ran"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle("publish"), footprint_bytes=4096,
        )

    assert _run(main()) == "ran"
    thread = box["thread"]
    assert thread is not None
    thread.join(timeout=5)
    assert not thread.is_alive()
    path = gpu_lock.own_resident_path()  # per process since the shared file was retired
    payload = json.loads(path.read_text(encoding="utf-8"))
    aliases = [row["alias"] for row in payload["models"]]
    assert "ensure-checker" in aliases
