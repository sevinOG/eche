# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Shared manager, gate order, and the static rules for PR C."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from core.runtime.checker_runtime import LlamaCheckerRuntime
from core.runtime.manager import get_manager, peek_manager, reset_manager_for_tests
from core.runtime.residency import amutate, mutate
from core.runtime.server import ServerManager

ROOT = Path(__file__).resolve().parents[1]


def test_get_manager_is_lazy_and_shared_with_the_checker():
    reset_manager_for_tests()
    assert peek_manager() is None
    first = get_manager()
    assert peek_manager() is first
    assert get_manager() is first
    runtime = LlamaCheckerRuntime()
    assert runtime.manager is first
    private = ServerManager()
    other = LlamaCheckerRuntime(private, clock=lambda: 5.0, sleep=lambda _s: None)
    assert other.manager is private
    assert other.manager.clock() == 5.0
    assert get_manager() is first
    reset_manager_for_tests()
    assert peek_manager() is None


def test_chat_prepare_and_checker_mutate_do_not_overlap_or_deadlock():
    order = []
    loads = {"n": 0, "max": 0}

    def checker():
        with mutate():
            order.append("checker-in")
            loads["n"] += 1
            loads["max"] = max(loads["max"], loads["n"])
            threading.Event().wait(0.02)
            loads["n"] -= 1
            order.append("checker-out")

    async def chat():
        async with amutate():
            order.append("chat-in")
            loads["n"] += 1
            loads["max"] = max(loads["max"], loads["n"])
            await asyncio.sleep(0.02)
            loads["n"] -= 1
            order.append("chat-out")

    async def main():
        worker = asyncio.create_task(asyncio.to_thread(checker))
        await asyncio.sleep(0.005)
        await chat()
        await worker

    asyncio.run(asyncio.wait_for(main(), 2))
    assert loads["max"] == 1
    assert order in (
        ["checker-in", "checker-out", "chat-in", "chat-out"],
        ["chat-in", "chat-out", "checker-in", "checker-out"],
    )


def test_static_rules():
    queue = (ROOT / "core" / "local_queue.py").read_text(encoding="utf-8")
    assert "core.classifier" not in queue
    assert "tools_watch" not in queue
    assert "0.0.0.0" not in queue
    for path in (ROOT / "core").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "0.0.0.0" not in text
        assert "import waerhouse" not in text
        assert "from waerhouse" not in text
        if path.name == "gpu_lock.py":
            continue
        assert "LockFileEx" not in text
        assert "fcntl" not in text
        assert "msvcrt" not in text
        assert "os.open(" not in text
    for name in ("checker.py", "checker_runtime.py", "checker_catalog.py"):
        body = (ROOT / "core" / "runtime" / name).read_text(encoding="utf-8")
        assert 'getenv("ECHE_RUNTIME_URL")' not in body
        assert "environ.get(\"ECHE_RUNTIME_URL\")" not in body
        assert "environ['ECHE_RUNTIME_URL']" not in body


def test_complete_queued_does_not_take_the_gate_or_the_lock(monkeypatch):
    from core import gpu_lock
    from core.runtime.chat_client import ChatError, ChatHandle
    from core.runtime.server import ManagedServer

    manager = ServerManager(bind_port=lambda: 23111)
    proc = type("Proc", (), {"poll": lambda self: None})()
    server = ManagedServer("chat", "chat", 23111, "sk-test-DO-NOT-LEAK", proc, 10, 1.0)
    server.loading = False
    manager._servers["chat"] = server
    seen = {}

    def post(url, headers, payload, timeout):
        seen["url"] = url
        seen["auth"] = headers.get("Authorization")
        seen["text"] = payload["messages"][0]["content"]
        return {"ok": True}

    handle = ChatHandle(manager, "chat", "llama-server.exe", "alias-only", nbytes=10, http_post=post)
    before = gpu_lock.inflight_count()
    held = threading.Event()
    release = threading.Event()

    def occupy():
        with mutate():
            held.set()
            release.wait(1)

    async def main():
        worker = asyncio.create_task(asyncio.to_thread(occupy))
        assert await asyncio.to_thread(held.wait, 1)
        try:
            result = await asyncio.wait_for(
                handle.complete_queued([{"role": "user", "content": "UNIQUE-USER-TEXT"}]),
                1,
            )
        finally:
            release.set()
            await worker
        return result

    assert asyncio.run(main()) == {"ok": True}
    assert seen["text"] == "UNIQUE-USER-TEXT"
    assert seen["auth"] == "Bearer sk-test-DO-NOT-LEAK"
    assert gpu_lock.inflight_count() == before
    assert not gpu_lock.lock_held()
    dead = ChatHandle(manager, "missing", "llama-server.exe", "nope")
    with pytest.raises(ChatError):
        asyncio.run(dead.complete_queued([{"role": "user", "content": "x"}]))
