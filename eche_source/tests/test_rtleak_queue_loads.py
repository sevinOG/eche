"""LDS-26: model loads run off the event loop, the Ollama-down line is said once, stall length is right."""

from __future__ import annotations

import asyncio
import threading
import time

from core import local_queue as Q
from core import loop_watchdog as D
from core.runtime.residency import GIB


def test_off_loop_runs_on_a_worker_and_returns():
    loop_thread = {}

    def load(x, *, y):
        loop_thread["worker"] = threading.get_ident()
        return x + y

    async def main():
        loop_thread["loop"] = threading.get_ident()
        return await Q._off_loop(load, 1, y=2)

    assert asyncio.run(main()) == 3
    assert loop_thread["worker"] != loop_thread["loop"]


def test_off_loop_cancel_waits_for_the_load_to_finish():
    finished = threading.Event()

    def load():
        time.sleep(0.2)
        finished.set()
        return "server"

    async def main():
        task = asyncio.ensure_future(Q._off_loop(load))
        await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return finished.is_set()
        return None

    # The gate holder must not let go while the load still edits the server table.
    assert asyncio.run(main()) is True


def test_loop_keeps_running_while_a_chat_server_loads(tmp_path):
    from tests.test_local_queue_llamacpp import World

    world = World(tmp_path)
    ticks = []

    def slow_health(url, headers, timeout):
        time.sleep(0.05)
        return 200

    world.manager.http_get = slow_health
    real = world.manager._wait_health

    def wait_health(server, deadline):
        time.sleep(0.3)  # a slow model load
        return real(server, deadline)

    world.manager._wait_health = wait_health

    async def ok():
        return "ok"

    async def ticker():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)

    async def main():
        tick = asyncio.create_task(ticker())
        try:
            return await world.queue.run(
                "m", ok, base="b", engine="llamacpp", chat=world.handle("chat"), footprint_bytes=GIB,
            )
        finally:
            tick.cancel()

    assert asyncio.run(main()) == "ok"
    assert len(ticks) >= 8  # the loop ticked through the 0.3 s load
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert max(gaps) < 0.25


def test_ollama_down_is_logged_once_until_it_answers(tmp_path, monkeypatch):
    from tests.test_local_queue_llamacpp import World

    world = World(tmp_path)
    lines = []
    monkeypatch.setattr(Q.LocalQueue, "_log", lambda self, line: lines.append(line))
    state = {"answer": None}

    async def ps(base):
        return state["answer"]

    world.queue.ps = ps

    async def ok():
        return "ok"

    async def once():
        return await world.queue.run(
            "m", ok, base="b", engine="llamacpp", chat=world.handle("chat"), footprint_bytes=GIB,
        )

    for _ in range(3):
        assert asyncio.run(once()) == "ok"
    assert sum("did not answer /api/ps" in line for line in lines) == 1
    state["answer"] = []
    asyncio.run(once())
    state["answer"] = None
    asyncio.run(once())
    assert sum("did not answer /api/ps" in line for line in lines) == 2


class _Loop:
    def __init__(self):
        self.pending = []

    def call_soon_threadsafe(self, fn):
        self.pending.append(fn)

    def run_pending(self):
        todo, self.pending = self.pending, []
        for fn in todo:
            fn()


def test_watchdog_reports_the_whole_stall(monkeypatch):
    now = {"t": 100.0}
    monkeypatch.setattr(D.time, "monotonic", lambda: now["t"])
    loop = _Loop()
    lines = []
    dog = D.Watchdog(loop, stall_s=1.0, max_dumps=0, log=lines.append)
    dog.check_once()
    loop.run_pending()            # beat = 100
    now["t"] = 103.0              # loop stuck for 3 s
    dog.check_once()
    assert lines[-1].startswith("[loop] stalled for 3.0s")
    now["t"] = 108.0
    loop.run_pending()            # loop runs again at 108
    dog.check_once()
    assert lines[-1] == "[loop] running again after a stall of about 8.0s"
