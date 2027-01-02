"""The event loop must not start OS threads at runtime (voice freeze, 2027-01-02)."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time

import pytest

from core import loop_watchdog, worker_pool
from voice import stt


def _forbid_thread_start(monkeypatch):
    started: list[str] = []
    orig = threading.Thread.start

    def guard(self):
        started.append(self.name)
        return orig(self)

    monkeypatch.setattr(threading.Thread, "start", guard)
    return started


def test_default_executor_is_prestarted_and_to_thread_starts_nothing(monkeypatch):
    async def run():
        pool = worker_pool.install(workers=4)
        assert pool.alive_workers() == 4
        started = _forbid_thread_start(monkeypatch)
        # More concurrent jobs than workers: extras queue, no new thread.
        results = await asyncio.gather(*[asyncio.to_thread(time.sleep, 0.05) for _ in range(12)])
        names = await asyncio.gather(*[asyncio.to_thread(lambda: threading.current_thread().name) for _ in range(6)])
        return started, results, names, pool

    started, results, names, pool = asyncio.run(run())
    assert [s for s in started if "_do_shutdown" not in s] == []
    assert all(n.startswith("eche-pool") for n in names)
    assert pool.workers == 4


def test_prestart_executor_fills_thread_pool():
    import concurrent.futures

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="t-prestart")
    try:
        assert len(ex._threads) == 0
        assert worker_pool.prestart_executor(ex) == 3
    finally:
        ex.shutdown(wait=True)


def test_ffmpeg_cleanup_on_loop_does_not_wait_or_start_threads(monkeypatch):
    from discord import player

    async def run():
        worker_pool.install(workers=2)
        assert worker_pool.install_ffmpeg_cleanup_offload()
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        src = player.FFmpegPCMAudio.__new__(player.FFmpegPCMAudio)
        src._process = proc
        src._stdout = None
        src._stderr = None
        started = _forbid_thread_start(monkeypatch)
        t0 = time.monotonic()
        src._kill_process()
        elapsed = time.monotonic() - t0
        for _ in range(100):
            if proc.poll() is not None:
                break
            await asyncio.sleep(0.05)
        return elapsed, started, proc.poll()

    elapsed, started, rc = asyncio.run(run())
    assert elapsed < 1.0
    assert [s for s in started if "_do_shutdown" not in s] == []
    assert rc is not None


def test_ffmpeg_cleanup_off_loop_uses_original():
    from discord import player

    worker_pool.install_ffmpeg_cleanup_offload()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    src = player.FFmpegPCMAudio.__new__(player.FFmpegPCMAudio)
    src._process = proc
    src._stdout = None
    src._stderr = None
    src._kill_process()
    assert proc.poll() is not None


def test_prewarm_child_gets_devnull_stdin(monkeypatch):
    seen = {}
    real_run = subprocess.run

    def spy(cmd, *args, **kwargs):
        seen.update(kwargs)
        seen["cmd"] = cmd
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    monkeypatch.delenv("ECHE_SKIP_SUBPROCESS_PREWARM", raising=False)
    assert stt._prewarm_in_subprocess(timeout=60.0) is True
    assert seen.get("stdin") == subprocess.DEVNULL
    assert stt._SUBPROCESS_PREWARM_TIMEOUT_S <= 180.0


def test_prewarm_uses_base_executable_in_windows_venv(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(sys, "executable", r"C:\venv\Scripts\python.exe")
    monkeypatch.setattr(sys, "_base_executable", r"C:\Python314\python.exe", raising=False)
    monkeypatch.setattr(sys, "prefix", r"C:\venv")
    monkeypatch.setattr(sys, "base_prefix", r"C:\Python314")
    cmd, env = stt._prewarm_command_and_env()
    assert cmd[0] == r"C:\Python314\python.exe"
    assert env is not None and env["__PYVENV_LAUNCHER__"] == r"C:\venv\Scripts\python.exe"


def test_warmup_runs_on_pool_when_installed(monkeypatch):
    monkeypatch.setattr(stt, "_warmup_thread", None)
    monkeypatch.setattr(stt, "_warmup_started", False)
    monkeypatch.setattr(stt, "_subprocess_prewarm_done", threading.Event())
    monkeypatch.setattr(stt, "_warmup_done", threading.Event())
    ran = threading.Event()
    names: list[str] = []

    def fake_warmup():
        names.append(threading.current_thread().name)
        ran.set()
        stt._warmup_done.set()

    monkeypatch.setattr(stt, "_run_startup_warmup", fake_warmup)

    async def run():
        worker_pool.install(workers=2)
        started = _forbid_thread_start(monkeypatch)
        h = stt.start_startup_warmup()
        await asyncio.to_thread(ran.wait, 5.0)
        h.join(timeout=5.0)
        return started, h

    started, h = asyncio.run(run())
    assert ran.is_set()
    assert [s for s in started if "_do_shutdown" not in s] == []
    assert names and names[0].startswith("eche-pool")
    assert not h.is_alive()


def test_watchdog_writes_current_frames(tmp_path):
    path = tmp_path / "loop_stall.txt"

    async def run():
        dog = loop_watchdog.Watchdog(asyncio.get_running_loop(), stall_s=0.0, path_fn=lambda: str(path), log=lambda s: None)
        dog.beat = time.monotonic() - 5
        dog.check_once()

    asyncio.run(run())
    text = path.read_text(encoding="utf-8")
    assert "=== loop stalled" in text
    assert "--- sys._current_frames() ---" in text
    assert "[MainThread]" in text
