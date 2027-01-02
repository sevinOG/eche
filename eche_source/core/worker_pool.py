# core/worker_pool.py
# A fixed pool of worker threads that are all started at boot, plus helpers so the
# asyncio event loop never has to start an OS thread while the bot is running.
#
# Live 2027-01-01/02: while in voice, the loop sat in Thread.start() for minutes
# (asyncio.to_thread starting a default-executor worker, and ffmpeg cleanup's
# proc.communicate() starting its pipe reader threads). On Windows a new thread
# cannot start while another thread holds the DLL loader lock, e.g. during a
# native DLL load. ThreadPoolExecutor starts its workers lazily, on the first
# submit that finds none idle, and that submit often runs on the loop.
#
# So: at startup (before voice or native imports) start every worker of a fixed
# pool and make it the loop's default executor. asyncio.to_thread and
# run_in_executor(None, ...) then only queue work. Other ThreadPoolExecutors are
# filled to max_workers the same way.

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import queue
import threading

POOL_WORKERS = max(8, min(32, (os.cpu_count() or 1) + 4))

_pool: "PrestartedPool | None" = None
_pool_lock = threading.Lock()
_loop_thread_id: int | None = None


def _say(line: str) -> None:
    try:
        print(line, flush=True)
    except Exception:
        pass


class PrestartedPool(concurrent.futures.ThreadPoolExecutor):
    """ThreadPoolExecutor whose worker threads are all started in __init__, never later.

    Once len(_threads) == max_workers, submit() only queues work: it starts a new
    thread only when no worker is idle and fewer than max_workers exist.
    """

    def __init__(self, workers: int = POOL_WORKERS, prefix: str = "eche-pool"):
        self.workers = max(1, int(workers))
        super().__init__(max_workers=self.workers, thread_name_prefix=prefix)
        prestart_executor(self)

    def submit_detached(self, fn, /, *args, **kwargs) -> bool:
        """Queue work and do not wait for it. False if the pool is shut down."""
        try:
            self.submit(fn, *args, **kwargs)
            return True
        except RuntimeError:
            return False

    def alive_workers(self) -> int:
        return sum(1 for t in self._threads if t.is_alive())


def get_pool() -> PrestartedPool | None:
    return _pool


def install(loop: asyncio.AbstractEventLoop | None = None, workers: int = POOL_WORKERS) -> PrestartedPool:
    """Start the pool (once) and make it the loop's default executor.

    Call on the event loop thread at startup, before voice or native imports.
    """
    global _pool, _loop_thread_id
    if loop is None:
        loop = asyncio.get_running_loop()
    try:
        if asyncio.get_running_loop() is loop:
            _loop_thread_id = threading.get_ident()
    except RuntimeError:
        pass
    with _pool_lock:
        if _pool is None or getattr(_pool, "_shutdown", False):
            _pool = PrestartedPool(workers)
        pool = _pool
    loop.set_default_executor(pool)
    return pool


def on_event_loop_thread() -> bool:
    """True when the caller is the thread that runs the bot's event loop."""
    if _loop_thread_id is not None and threading.get_ident() == _loop_thread_id:
        return True
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def prestart_executor(executor, timeout: float = 10.0) -> int:
    """Start every worker of a ThreadPoolExecutor now (it otherwise starts them lazily).

    Returns how many worker threads the executor has afterwards.
    """
    n = int(getattr(executor, "_max_workers", 0) or 0)
    if n <= 0 or not hasattr(executor, "_threads"):
        return 0
    if len(executor._threads) >= n:
        return len(executor._threads)
    gate = threading.Event()
    entered = [threading.Event() for _ in range(n)]

    def hold(ev: threading.Event) -> None:
        ev.set()
        gate.wait(timeout=timeout)

    futures = []
    try:
        for i in range(n):
            futures.append(executor.submit(hold, entered[i]))
        for ev in entered:
            ev.wait(timeout=timeout)
    finally:
        gate.set()
    for f in futures:
        try:
            f.result(timeout=timeout)
        except Exception:
            pass
    return len(executor._threads)


def prestart_known_executors() -> None:
    """Fill the bot's own lazily-started executors at boot."""
    for mod_name, attr in (("voice.stt", "_executor_get"),
                           ("core.gpu_lock", "_executor"),
                           ("core.runtime.residency", "_mutate_executor")):
        try:
            import importlib

            mod = importlib.import_module(mod_name)
            ex = getattr(mod, attr)
            if callable(ex):
                ex = ex()
            count = prestart_executor(ex)
            _say(f"[pool] {mod_name}.{attr}: {count} worker threads started")
        except Exception as exc:
            _say(f"[pool] {mod_name}.{attr} prestart skipped: {type(exc).__name__}")


# ------------------------------------------------------------------ ffmpeg cleanup

_ffmpeg_patched = False


def install_ffmpeg_cleanup_offload() -> bool:
    """Make discord.py's ffmpeg cleanup never start threads or wait on the event loop.

    FFmpegAudio._kill_process kills ffmpeg and, if it has not exited yet, calls
    proc.communicate(), which starts pipe reader threads and waits for exit.
    skip/stop/set_music call that on the loop. On the loop thread, kill ffmpeg
    here and hand the wait (communicate) to the pre-started pool without waiting.
    Off the loop the original runs unchanged.
    """
    global _ffmpeg_patched
    if _ffmpeg_patched:
        return True
    try:
        from discord import player as dplayer
    except Exception:
        return False
    cls = getattr(dplayer, "FFmpegAudio", None)
    if cls is None or not hasattr(cls, "_kill_process"):
        return False
    original = cls._kill_process
    log = getattr(dplayer, "_log", None)
    missing = getattr(dplayer, "MISSING", None)

    def _kill_process(self) -> None:
        pool = _pool
        if pool is None or not on_event_loop_thread():
            return original(self)
        try:
            self._check_process_returncode()
        except Exception:
            pass
        proc = getattr(self, "_process", missing)
        if proc is missing:
            return None
        pid = getattr(proc, "pid", "unknown")
        if log is not None:
            log.debug("Preparing to terminate ffmpeg process %s.", pid)
        try:
            proc.kill()
        except Exception:
            if log is not None:
                log.exception("Ignoring error attempting to kill ffmpeg process %s", pid)
        try:
            still_running = proc.poll() is None
        except Exception:
            if log is not None:
                log.exception("Error checking poll() on ffmpeg process %s", pid)
            still_running = False
        if not still_running:
            if log is not None:
                log.info(
                    "ffmpeg process %s successfully terminated with return code of %s.",
                    pid, getattr(proc, "returncode", "unknown"),
                )
            return None
        if log is not None:
            log.info("ffmpeg process %s has not terminated. Waiting to terminate...", pid)

        def reap() -> None:
            try:
                proc.communicate()
            except Exception:
                pass
            if log is not None:
                log.info(
                    "ffmpeg process %s should have terminated with a return code of %s.",
                    pid, getattr(proc, "returncode", "unknown"),
                )

        if not pool.submit_detached(reap):
            # Pool gone (shutdown): fall back to the original wait.
            try:
                proc.communicate()
            except Exception:
                pass
        return None

    _kill_process._eche_original = original  # type: ignore[attr-defined]
    cls._kill_process = _kill_process
    _ffmpeg_patched = True
    return True
