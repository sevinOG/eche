# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Engine-aware queue. No GPU, no llama-server, no Ollama, no network."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core import gpu_lock
from core.local_queue import (
    LOCK_WAIT_S,
    PREEMPT_ATTEMPT_S,
    Budget,
    GpuBusy,
    LocalQueue,
    QueueBusy,
    QueueTimeout,
    ResidencyUnknown,
    RuntimeLoadFailed,
    run_local,
)
from core.runtime.chat_client import ChatHandle
from core.runtime.residency import GIB, Resident, mutate
from core.runtime.server import ManagedServer, ServerManager
from tests.runtime_fakes import FakeClock, ScriptedHTTP, ScriptedPopen

GB = 1 << 30


class Proc:
    def __init__(self):
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 1

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return 0


def other_process_can_lock(path: Path) -> bool:
    code = (
        "import os, sys\n"
        "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\n"
        "try:\n"
        "    if os.name == 'nt':\n"
        "        import ctypes, msvcrt\n"
        "        from ctypes import wintypes\n"
        "        kernel = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "        kernel.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]\n"
        "        kernel.LockFileEx.restype = wintypes.BOOL\n"
        "        class OVERLAPPED(ctypes.Structure):\n"
        "            _fields_ = [('Internal', ctypes.c_void_p), ('InternalHigh', ctypes.c_void_p), ('Offset', wintypes.DWORD), ('OffsetHigh', wintypes.DWORD), ('hEvent', wintypes.HANDLE)]\n"
        "        ov = OVERLAPPED()\n"
        "        ok = kernel.LockFileEx(msvcrt.get_osfhandle(fd), 0x2 | 0x1, 0, 1, 0, ctypes.byref(ov))\n"
        "        raise SystemExit(0 if ok else 1)\n"
        "    import fcntl\n"
        "    try:\n"
        "        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    except OSError:\n"
        "        raise SystemExit(1)\n"
        "    raise SystemExit(0)\n"
        "finally:\n"
        "    os.close(fd)\n"
    )
    completed = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, timeout=15)
    return completed.returncode == 0


def lock_path() -> Path:
    return gpu_lock.lock_file_path()


class World:
    def __init__(self, tmp_path: Path):
        self.exe = tmp_path / "llama-server.exe"
        self.exe.write_bytes(b"not-a-real-server")
        self.model = tmp_path / "UNIQUE-MODEL-PATH-DO-NOT-LOG.gguf"
        self.model.write_bytes(b"gguf-placeholder")
        self.popen = ScriptedPopen()
        self.http = ScriptedHTTP()
        self.ports = iter(range(24000, 25000))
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
        self.loaded = {}
        self.unloads = []
        self.stops = []
        real_stop = self.manager.stop_locked

        def stop(alias, reason):
            self.stops.append((alias, reason))
            return real_stop(alias, reason)

        self.manager.stop_locked = stop

    async def _ps(self, base):
        return list(self.loaded.items())

    async def _unload(self, base, name):
        self.unloads.append(name)
        self.loaded.pop(name, None)

    async def _tags(self, base, model):
        return None

    def plant(self, alias, *, kind="checker", nbytes=GIB, loading=False, calls=0, since=1.0):
        server = ManagedServer(alias, kind, 25000 + len(self.manager._servers), "sk-plant", Proc(), int(nbytes), float(since))
        server.loading = bool(loading)
        server.calls = int(calls)
        self.manager._servers[alias] = server
        return server

    def handle(self, alias="chat", nbytes=1024):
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


async def _ok():
    return "ok"


def test_old_call_shape_and_direct_paths_take_no_lock(monkeypatch):
    calls = []
    real = gpu_lock.acquire

    def spy(priority, model, wait_s):
        calls.append(priority)
        return real(priority, model, wait_s)

    monkeypatch.setattr(gpu_lock, "acquire", spy)

    async def main():
        assert await run_local("http://127.0.0.1:11434/api/chat", "m", _ok, label="chat") == "ok"
        monkeypatch.setenv("ECHE_LOCAL_QUEUE", "off")
        assert await run_local("http://127.0.0.1:11434/api/chat", "m", _ok) == "ok"
        monkeypatch.delenv("ECHE_LOCAL_QUEUE", raising=False)
        assert await run_local("https://example.test/v1", "m", _ok) == "ok"

    _run(main())
    assert calls


def test_off_and_remote_do_not_lock(monkeypatch):
    monkeypatch.setattr(gpu_lock, "acquire", lambda *a, **k: (_ for _ in ()).throw(AssertionError("locked")))

    async def main():
        monkeypatch.setenv("ECHE_LOCAL_QUEUE", "off")
        assert await run_local("http://localhost:11434/api/chat", "m", _ok) == "ok"
        monkeypatch.delenv("ECHE_LOCAL_QUEUE", raising=False)
        assert await run_local("https://api.example.test/v1", "m", _ok) == "ok"

    _run(main())


def test_priority_safety_and_missing_chat_fail_clearly():
    async def fn():
        raise AssertionError("ran")

    with pytest.raises(ValueError):
        _run(run_local("http://127.0.0.1:11434/x", "m", fn, priority="safety"))
    with pytest.raises(ValueError):
        _run(run_local("http://127.0.0.1:11434/x", "m", fn, engine="llamacpp"))
    handle = ChatHandle(ServerManager(bind_port=lambda: 26001), "chat", "llama-server.exe", "m", nbytes=0)
    with pytest.raises(ResidencyUnknown) as caught:
        _run(run_local("http://127.0.0.1:11434/x", "m", fn, engine="llamacpp", chat=handle, footprint_bytes=0))
    assert caught.value.code == "residency-unknown"
    assert issubclass(type(caught.value), QueueBusy)


def test_llama_load_and_inflight_accounting(tmp_path):
    world = World(tmp_path)
    seen = {"during": None, "locked": None}

    async def fn():
        seen["during"] = (world.queue.inflight, world.manager.live("chat").calls, gpu_lock.lock_held())
        seen["locked"] = other_process_can_lock(lock_path())
        return "ready"

    async def main():
        handle = world.handle(nbytes=4096)
        value = await world.queue.run(
            "ignored-path", fn, base="http://127.0.0.1:11434", engine="llamacpp", chat=handle, footprint_bytes=4096,
        )
        return value

    assert _run(main()) == "ready"
    assert seen["during"] == (1, 1, True)
    assert seen["locked"] is False
    assert world.queue.inflight == 0
    assert world.manager.live("chat").calls == 0
    assert gpu_lock.lock_held() is False
    assert other_process_can_lock(lock_path()) is True
    assert world.popen.calls
    assert world.stops == []


@pytest.mark.parametrize("engine", ["llamacpp", "ollama"])
def test_failures_release_the_lock_and_the_counters(tmp_path, engine):
    world = World(tmp_path)

    async def boom():
        raise RuntimeError("mid-infer")

    async def cancel():
        raise asyncio.CancelledError()

    async def main():
        handle = world.handle()
        kwargs = {"engine": engine, "chat": handle, "footprint_bytes": 2048} if engine == "llamacpp" else {}
        with pytest.raises(RuntimeError, match="mid-infer"):
            await world.queue.run("m", boom, base="b", **kwargs)
        assert world.queue.inflight == 0
        assert gpu_lock.lock_held() is False
        server = world.manager.live("chat")
        assert server is None or server.calls == 0
        with pytest.raises((QueueTimeout, asyncio.CancelledError)):
            await world.queue.run("m", cancel, base="b", **kwargs)
        assert world.queue.inflight == 0
        assert gpu_lock.lock_held() is False
        assert other_process_can_lock(lock_path()) is True

    _run(main())


def test_prepare_timeout_and_launch_failure_do_not_call_fn(tmp_path):
    world = World(tmp_path)
    world.queue.prepare_timeout = 0.05
    called = []

    async def fn():
        called.append("fn")
        assert gpu_lock.lock_held() is False
        return "direct"

    async def stuck(base):
        await asyncio.Event().wait()

    async def main():
        world.queue.ps = stuck
        value = await world.queue.run("m", fn, base="b")
        assert value == "direct"
        assert world.queue.inflight == 0
        assert gpu_lock.lock_held() is False
        world.queue.ps = world._ps
        world.popen.add(alive=False)
        handle = world.handle()
        with pytest.raises(RuntimeLoadFailed) as caught:
            await world.queue.run("m", fn, base="b", engine="llamacpp", chat=handle, footprint_bytes=2048)
        assert caught.value.code == "llama-load-failed"
        world.queue.ps = stuck
        with pytest.raises(RuntimeLoadFailed):
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle("other"), footprint_bytes=2048,
            )

    _run(main())
    assert called == ["fn"]
    assert world.queue.inflight == 0
    assert gpu_lock.lock_held() is False
    assert other_process_can_lock(lock_path()) is True


def test_queue_timeout_leaves_counters_clear(tmp_path):
    world = World(tmp_path)
    world.queue.queue_timeout = 0.05
    ran = []

    async def hold():
        await asyncio.Event().wait()

    async def late():
        ran.append(1)

    async def main():
        first = asyncio.create_task(world.queue.run("m", hold, base="b"))
        await asyncio.sleep(0.01)
        with pytest.raises(QueueBusy):
            await world.queue.run("m", late, base="b")
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.sleep(0.02)

    _run(main())
    assert ran == []
    assert world.queue.inflight == 0
    assert gpu_lock.lock_held() is False


def test_gate_is_free_during_inference(tmp_path):
    world = World(tmp_path)
    took = {}

    async def fn():
        def grab():
            with mutate():
                return True

        took["gate"] = await asyncio.wait_for(asyncio.to_thread(grab), 1)
        return "ok"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=1024,
        )

    assert _run(asyncio.wait_for(main(), 2)) == "ok"
    assert took["gate"] is True


def test_idle_checker_is_stopped_only_when_required(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    world = World(tmp_path)
    world.plant("checker", nbytes=1 * GIB)
    handle = world.handle(nbytes=1 * GIB)

    async def main():
        await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1 * GIB)
        assert world.manager.live("checker") is not None
        assert world.popen.calls
        world.plant("checker", nbytes=20 * GIB)
        # the previous plant replaced nothing if alias exists and is live; overwrite the row.
        world.manager._servers["checker"].nbytes = 20 * GIB
        world.manager._servers["checker"].loading = False
        world.manager._servers["checker"].calls = 0
        await world.queue.run(
            "m", _ok, base="b", engine="llamacpp", chat=world.handle("wide"), footprint_bytes=4 * GIB,
        )

    _run(main())
    assert world.manager.live("checker") is None
    assert any(alias == "checker" for alias, _reason in world.stops)
    assert world.manager.live("wide") is not None


def test_inflight_checker_is_kept_and_the_job_waits_then_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    world = World(tmp_path)
    world.fast_clock()
    world.queue.queue_timeout = 0.4
    world.queue.hard_wait_s = 0.4
    world.plant("checker", nbytes=20 * GIB, loading=True)
    called = []

    async def fn():
        called.append(1)

    async def main():
        with pytest.raises(QueueBusy) as caught:
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=4 * GIB,
            )
        return caught.value

    exc = _run(main())
    assert exc.code == "queue-timeout"
    assert called == []
    assert world.popen.calls == []
    assert world.manager.live("checker") is not None
    assert world.manager.live("checker").loading is True
    assert world.queue.inflight == 0
    assert gpu_lock.lock_held() is False


def test_eviction_order_and_foreign_models_stay(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    world = World(tmp_path)
    world.loaded = {"older": 1 * GIB, "newer": 1 * GIB, "someone-else": 1 * GIB}
    world.queue.owned["older"] = 1.0
    world.queue.owned["newer"] = 5.0
    world.queue.sizes = {name: size for name, size in world.loaded.items()}
    world.plant("checker", nbytes=2 * GIB, since=2)
    world.plant("other", kind="chat", nbytes=2 * GIB, since=3)
    world.plant("incoming", kind="chat", nbytes=1 * GIB, since=9)

    async def main():
        await world.queue.run(
            "m", _ok, base="b", engine="llamacpp",
            chat=world.handle("incoming"), footprint_bytes=20 * GIB,
        )

    _run(main())
    assert world.unloads == ["older", "newer"]
    assert "someone-else" in world.loaded
    stopped = [alias for alias, _reason in world.stops]
    assert stopped[:2] == ["checker", "other"]
    assert "incoming" not in stopped
    assert world.manager.live("incoming") is not None


def test_hidden_vram_is_counted_and_unknown_swaps_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    world = World(tmp_path)
    world.loaded = {"foreign-12": 12 * GIB}
    called = []

    async def fn():
        called.append(1)
        return "no"

    async def main():
        # LDS-122: a foreign idle Ollama model in the way is asked to unload (keep_alive 0), then Eche loads.
        assert await world.queue.run(
            "m", _ok, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=12 * GIB,
        ) == "ok"
        assert world.unloads == ["foreign-12"]
        assert world.popen.calls
        world.loaded = {}
        await world.queue.run(
            "m", _ok, base="b", engine="llamacpp", chat=world.handle("empty"), footprint_bytes=1 * GIB,
        )
        assert world.popen.calls

        async def none_ps(base):
            return None

        world.queue.ps = none_ps
        before = len(world.popen.calls)
        # LDS-26: llama.cpp does not need Ollama. An unreadable /api/ps is no Ollama models.
        assert await world.queue.run(
            "m", _ok, base="b", engine="llamacpp", chat=world.handle("next"), footprint_bytes=1 * GIB,
        ) == "ok"
        assert len(world.popen.calls) == before + 1
        assert world.unloads == ["foreign-12"]
        world.loaded = {"mystery": None}
        world.queue.ps = world._ps
        with pytest.raises(ResidencyUnknown):
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle("sized"), footprint_bytes=1 * GIB,
            )

    _run(main())
    assert called == []
    parent = lock_path().parent
    (parent / "gpu.resident.other.json").write_text("{", encoding="utf-8")
    world.queue.ps = world._ps
    world.loaded = {}
    pops = len(world.popen.calls)

    async def corrupt():
        with pytest.raises(ResidencyUnknown):
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle("corrupt"), footprint_bytes=1 * GIB,
            )

    _run(corrupt())
    assert len(world.popen.calls) == pops
    assert world.stops == [] or all(alias != "corrupt" for alias, _reason in world.stops)


def test_plain_ollama_unknown_ps_runs_until_something_is_managed(tmp_path):
    world = World(tmp_path)

    async def none_ps(base):
        return None

    async def main():
        world.queue.ps = none_ps
        assert await world.queue.run("m", _ok, base="b") == "ok"
        world.plant("checker", nbytes=GIB)
        with pytest.raises(ResidencyUnknown):
            await world.queue.run("m2", _ok, base="b")
        assert world.manager.live("checker") is not None
        assert world.unloads == []

    _run(main())


def test_ollama_job_stops_a_managed_chat_only_when_both_will_not_fit(tmp_path):
    world = World(tmp_path)
    world.queue.budget = Budget(24 * GB, 4 * GB)
    world.plant("chat", kind="chat", nbytes=2 * GB)

    async def main():
        await world.queue.run("job", _ok, base="b", footprint_bytes=2 * GB)
        assert world.manager.live("chat") is not None
        assert world.stops == []
        world.manager._servers["chat"].nbytes = 18 * GB
        await world.queue.run("big", _ok, base="b", footprint_bytes=4 * GB)

    _run(main())
    assert any(alias == "chat" for alias, _reason in world.stops)


def test_preempt_retries_then_runs_and_a_stuck_preempt_does_not_call_fn(tmp_path):
    assert PREEMPT_ATTEMPT_S <= 2.0
    assert LOCK_WAIT_S >= 45.0
    world = World(tmp_path)
    world.fast_clock()
    world.queue.lock_wait_s = 6.0
    world.queue.preempt_attempt_s = 2.0
    waits = []
    from core.runtime import lockguard

    real = lockguard.ahold_chat

    class Wrap:
        def __init__(self, model, wait_s):
            waits.append(float(wait_s))
            self.inner = real(model, wait_s)

        async def __aenter__(self):
            return await self.inner.__aenter__()

        async def __aexit__(self, exc_type, exc, tb):
            return await self.inner.__aexit__(exc_type, exc, tb)

    lockguard.ahold_chat = Wrap
    ticket = gpu_lock.acquire(gpu_lock.CHAT, "holder", 1)
    with gpu_lock._state.mu:
        gpu_lock._state.preempt_seen = True
    notices = []
    world.queue.listeners.append(lambda status: notices.append(status.get("notice")))
    released = {"done": False}
    original_pause = world.queue._pause

    async def pause(seconds):
        await original_pause(seconds)
        if not released["done"]:
            gpu_lock.release(ticket)
            released["done"] = True

    world.queue._pause = pause
    called = []

    async def fn():
        called.append(1)
        return "ran"

    async def main():
        try:
            return await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=1024,
            )
        finally:
            if not released["done"]:
                gpu_lock.release(ticket)

    try:
        assert _run(main()) == "ran"
    finally:
        lockguard.ahold_chat = real
    assert called == [1]
    assert waits
    assert max(waits) <= 2.0
    assert any(item and "waiting its turn" in item for item in notices)
    assert world.queue.inflight == 0
    assert gpu_lock.lock_held() is False

    world = World(tmp_path)
    world.fast_clock()
    world.queue.lock_wait_s = 4.0
    world.queue.queue_timeout = 4.0
    world.queue.hard_wait_s = 4.0
    world.queue.preempt_attempt_s = 2.0
    ticket = gpu_lock.acquire(gpu_lock.CHAT, "holder", 1)
    with gpu_lock._state.mu:
        gpu_lock._state.preempt_seen = True
    called.clear()

    async def never():
        called.append(1)

    async def stuck():
        try:
            with pytest.raises(QueueBusy) as caught:
                await world.queue.run(
                    "m", never, base="b", engine="llamacpp", chat=world.handle("stuck"), footprint_bytes=1024,
                )
            return caught.value
        finally:
            gpu_lock.release(ticket)

    exc = _run(stuck())
    assert exc.code == "queue-timeout"
    assert exc.plain
    assert called == []
    assert "directly" not in str(exc)
    assert world.queue.inflight == 0


def _child_holds_lock(path: Path, ready: Path, release: Path):
    """Another process holds the OS lock. Same-process acquire joins the hold."""
    code = (
        "import os, sys, time\n"
        "os.environ['ECHE_GPU_LOCK'] = sys.argv[1]\n"
        "from core import gpu_lock\n"
        "ticket = gpu_lock.acquire(gpu_lock.CHAT, 'other-app', 5)\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write('held')\n"
        "while not os.path.exists(sys.argv[3]):\n"
        "    time.sleep(0.01)\n"
        "gpu_lock.release(ticket)\n"
    )
    root = Path(__file__).resolve().parents[1]
    return subprocess.Popen(
        [sys.executable, "-c", code, str(path), str(ready), str(release)],
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_plain_lock_timeout_and_path_change(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.queue.preempt_attempt_s = 0.05
    world.queue.lock_wait_s = 1.0
    world.queue.queue_timeout = 1.0
    world.queue.hard_wait_s = 1.0
    ready = tmp_path / "ready"
    release_flag = tmp_path / "release"
    proc = _child_holds_lock(lock_path(), ready, release_flag)
    called = []

    async def fn():
        called.append(1)

    async def main():
        with pytest.raises(QueueBusy) as caught:
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=1024,
            )
        return caught.value

    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                err = proc.stderr.read().decode("utf-8", "replace")
                raise AssertionError(err or "child did not take the lock")
            time.sleep(0.01)
        assert other_process_can_lock(lock_path()) is False
        exc = _run(main())
    finally:
        release_flag.write_text("go", encoding="utf-8")
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    assert exc.code == "queue-timeout"
    assert called == []

    from core.runtime import lockguard

    lockguard.reset_for_tests()
    lockguard.pinned_lock_path()
    monkeypatch.setenv("ECHE_GPU_LOCK", str(tmp_path / "elsewhere" / "gpu.lock"))

    async def moved():
        with pytest.raises(GpuBusy) as caught:
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle("moved"), footprint_bytes=1024,
            )
        return caught.value

    changed = _run(moved())
    assert changed.code == "gpu-lock-path-changed"
    assert called == []


def test_yield_point_pauses_before_the_next_job(tmp_path, monkeypatch):
    world = World(tmp_path)
    pauses = []
    original = world.queue._pause

    async def pause(seconds):
        pauses.append(seconds)
        await original(0)

    world.queue._pause = pause
    monkeypatch.setattr(gpu_lock, "yield_point", lambda: True)

    async def main():
        await world.queue.run("a", _ok, base="b")
        await world.queue.run("b", _ok, base="b")

    _run(main())
    assert pauses
    assert pauses[0] == world.queue.preempt_yield_s


def test_host_owned_is_fifo_and_touches_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(gpu_lock, "acquire", lambda *a, **k: (_ for _ in ()).throw(AssertionError("locked")))
    world = World(tmp_path)
    order = []

    async def first():
        order.append("first")
        await asyncio.sleep(0.01)
        order.append("first-done")

    async def second():
        order.append("second")

    async def main():
        await world.queue.run("a", first, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=10)
        await world.queue.run("b", second, base="b")

    _run(main())
    assert order == ["first", "first-done", "second"]
    assert world.popen.calls == []
    assert world.unloads == []
    assert world.stops == []


def test_f16_retry_that_no_longer_fits_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    from core.runtime.config import ServerFlags

    monkeypatch.setattr("core.runtime.config.probe_flags", lambda exe: ServerFlags(fa=True, ctk=True, ctv=True))

    def fake_footprint(path, mmproj="", ctx=None, kv=None, exe=None):
        if kv == "f16":
            return 30 * GIB
        return GIB

    monkeypatch.setattr("core.runtime.swap.chat_footprint", fake_footprint)
    world = World(tmp_path)
    world.popen.add(alive=False, echo_key=True)
    world.popen.add(alive=True, echo_key=True)
    called = []

    async def fn():
        called.append(1)

    async def main():
        with pytest.raises(RuntimeLoadFailed) as caught:
            await world.queue.run(
                "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=1 * GIB,
            )
        return caught.value

    exc = _run(main())
    assert exc.code == "llama-does-not-fit"
    assert called == []
    assert world.manager.live("chat") is None
    assert any(item.get("event") == "llama-server-retry" for item in world.manager.audit)
    assert world.queue.inflight == 0
    assert gpu_lock.lock_held() is False


def test_partial_offload_is_not_a_chat_failure(tmp_path):
    world = World(tmp_path)
    world.popen.add(stdout=b"load_tensors: offloaded 10/37 layers to GPU\nassigned to CPU\n", alive=True)

    async def main():
        return await world.queue.run(
            "m", _ok, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=1024,
        )

    assert _run(main()) == "ok"
    assert world.manager.live("chat") is not None


def test_status_union_and_no_secret_leak(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.loaded = {"ollama-model": 1000}
    logs = []
    events = []

    def capture(line):
        logs.append(str(line))

    monkeypatch.setattr("core.local_queue.dprint", capture)
    monkeypatch.setattr("core.runtime.server.dprint", capture)
    monkeypatch.setattr("core.runtime.chat_client.dprint", capture)
    monkeypatch.setattr("core.gpu_lock.dprint", capture)
    monkeypatch.setattr("core.gui_bridge.emit", lambda name, data=None: events.append((name, data)))
    user = "UNIQUE-USER-TEXT-DO-NOT-LOG"
    key_box = {}
    handle = world.handle()
    handle.http_post = lambda url, headers, payload, timeout: {"choices": []}

    async def fn():
        server = world.manager.live("chat")
        key_box["key"] = server.api_key
        await handle.complete_queued([{"role": "user", "content": user}])
        return "done"

    async def main():
        await world.queue.run("m", fn, base="b", engine="llamacpp", chat=handle, footprint_bytes=2048)
        return world.queue.status()

    status = _run(main())
    assert set(status) >= {"running", "waiting", "loaded", "managed", "inflight", "notice", "residency_unknown"}
    assert "ollama-model" in status["loaded"]
    assert "chat" in status["loaded"]
    assert status["inflight"] == 0
    row = next(item for item in status["managed"] if item["alias"] == "chat")
    assert set(row) == {"alias", "kind", "bytes", "loading", "in_flight", "since"}
    blob = repr(status) + repr(events) + "\n".join(logs)
    assert key_box["key"] not in blob
    assert user not in blob
    assert "UNIQUE-MODEL-PATH-DO-NOT-LOG" not in "\n".join(
        line for line in logs if not line.startswith("[runtime] argv")
    )
    assert str(world.model) not in repr(status)
    assert str(world.model) not in repr(events)


def test_queuebusy_subclass_matches_the_client_handler():
    async def stand_in():
        try:
            raise GpuBusy("no-room")
        except QueueBusy as exc:
            return {"error": "busy", "code": exc.code}

    assert _run(stand_in()) == {"error": "busy", "code": "no-room"}
    assert issubclass(ResidencyUnknown, QueueBusy)
    assert issubclass(RuntimeLoadFailed, QueueBusy)


def test_media_priority_is_not_safety(tmp_path):
    world = World(tmp_path)
    seen = {}

    async def fn():
        with gpu_lock._state.mu:
            seen["priorities"] = [item[0] for item in gpu_lock._state.jobs.values()]
        return "ok"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=1024, priority="media",
        )

    assert _run(main()) == "ok"
    assert seen["priorities"] == [gpu_lock.MEDIA]


def test_not_started_here_is_not_a_victim():
    from core.runtime.residency import GpuBudget, ResidentView
    from core.runtime.swap import plan_llama_job

    foreign = Resident("other-app", 2 * GIB, since=1, started_here=False, kind="chat")
    plan = plan_llama_job(22 * GIB, [foreign], [], ResidentView(False, ()), GpuBudget(24 * GIB, int(1.5 * GIB)))
    assert all(item.key != "other-app" for item in plan.victims)
    assert plan.blocked == "no-room"
