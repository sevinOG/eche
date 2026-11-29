# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""C fixup 2: llama.cpp /api/ps base, in-flight alias, plain lock pickup.

The HTTP case calls the real ``_http_ps``. The stub is local and answers 401.
No GPU, no llama-server, and no model file.
"""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core import gpu_lock
from core.local_queue import OLLAMA_BASE, LocalQueue, get_queue, reset_queue, run_local
from core.runtime.chat_client import ChatHandle
from core.runtime.residency import GIB
from core.runtime.server import ManagedServer, ServerManager
from tests.runtime_fakes import ScriptedHTTP, ScriptedPopen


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
        self.ports = iter(range(24300, 24400))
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


def _finish(proc: subprocess.Popen) -> None:
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate(timeout=5)


_HOLD_FOR = (
    "import os, sys, time\n"
    "os.environ['ECHE_GPU_LOCK'] = sys.argv[1]\n"
    "from core import gpu_lock\n"
    "ticket = gpu_lock.acquire(gpu_lock.CHAT, 'other-app', 5)\n"
    "open(sys.argv[2], 'w', encoding='utf-8').write('held')\n"
    "time.sleep(float(sys.argv[3]))\n"
    "gpu_lock.release(ticket)\n"
)


class _Deny(BaseHTTPRequestHandler):
    """401 for every method, the way llama-server answers ``/api/ps``."""

    def do_GET(self):
        self.server.hits.append(("GET", self.path))
        self._empty(401)

    def do_POST(self):
        self.server.hits.append(("POST", self.path))
        self._empty(401)

    def _empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format, *args):
        return


def _stub_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Deny)
    server.hits = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _close_stub(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _guard_dns(monkeypatch):
    """Fail a resolve that is not this PC. ``127.0.0.1`` never reaches DNS."""
    real = socket.getaddrinfo
    seen = []

    def guard(host, port, *args, **kwargs):
        name = "" if host is None else str(host)
        seen.append(name)
        if name not in ("127.0.0.1", "localhost", "::1", ""):
            raise OSError("refusing non-local resolve")
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guard)
    return seen


def test_llamacpp_ps_uses_local_ollama_not_the_job_url(tmp_path, monkeypatch):
    world = World(tmp_path)
    reset_queue()
    seen = _guard_dns(monkeypatch)
    server, thread = _stub_server()
    port = int(server.server_address[1])
    stub = f"http://127.0.0.1:{port}"

    async def fn():
        return "ran"

    async def llama(alias, url):
        return await run_local(
            url, "m", fn, engine="llamacpp", chat=world.handle(alias), footprint_bytes=4096,
        )

    async def main():
        # Ollama first, while nothing is managed, so a 401 is the legacy direct run.
        assert await run_local(stub + "/api/chat", "m", fn) == "ran"
        assert any(path == "/api/ps" for _method, path in server.hits)
        marked = len(server.hits)
        assert await llama("stub", stub + "/v1/chat/completions") == "ran"
        assert len(server.hits) == marked
        assert len(world.popen.calls) == 1
        assert await llama("blank", "") == "ran"
        assert len(server.hits) == marked
        started = time.monotonic()
        assert await llama("remote", "http://example.test:1/x") == "ran"
        remote_s = time.monotonic() - started
        assert len(server.hits) == marked
        assert remote_s < 1.0
        assert len(world.popen.calls) == 3
        return remote_s

    try:
        _run(main())
    finally:
        _close_stub(server, thread)
    assert all(name in ("127.0.0.1", "localhost", "::1", "") for name in seen)
    assert OLLAMA_BASE == "http://127.0.0.1:11434"


def test_resident_key_does_not_drop_the_chat_mark(tmp_path):
    world = World(tmp_path)
    server = world.plant("chat", kind="chat", nbytes=12 * GIB, loading=False)
    stopped = []
    real_stop = world.manager.stop_locked

    def stop(alias, reason):
        stopped.append((str(alias), str(reason)))
        return real_stop(alias, reason)

    world.manager.stop_locked = stop
    during = {}

    async def fn():
        during["calls"] = server.calls
        during["stopped"] = server.stopped
        return "ran"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle("chat", 12 * GIB),
            footprint_bytes=12 * GIB, resident_key="custom",
        )

    assert _run(main()) == "ran"
    assert during == {"calls": 1, "stopped": False}
    assert server.calls == 0
    assert server.stopped is False
    assert world.popen.calls == []
    assert all(alias != "chat" for alias, _reason in stopped)


def test_plain_lock_picks_up_without_an_extra_pause(tmp_path):
    world = World(tmp_path)
    world.queue.lock_wait_s = 3.0
    world.queue.preempt_attempt_s = 0.2
    ready = tmp_path / "ready"
    proc = _spawn(_HOLD_FOR, str(gpu_lock.lock_file_path()), str(ready), "0.3")
    started_at = []

    async def fn():
        started_at.append(time.monotonic())
        return "ran"

    async def main():
        return await world.queue.run(
            "m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=4096,
        )

    try:
        _wait_ready(proc, ready)
        started = time.monotonic()
        result = _run(main())
        elapsed = started_at[0] - started
    finally:
        _finish(proc)
    print(f"FIXUP2 pickup_s={elapsed:.3f}")
    assert result == "ran"
    # Holder lets go at 0.3s. The failed attempt already used its 0.2s, so the
    # next try is waiting on the lock and the call is in well before 0.5s.
    # Pausing for another attempt would not return until 0.4s plus launch.
    assert 0.25 <= elapsed < 0.40
