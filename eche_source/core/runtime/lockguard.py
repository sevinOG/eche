# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Pin the GPU lock path once, then wrap every B2 call into ``core.gpu_lock``.

``acquire`` re-reads ``ECHE_GPU_LOCK`` and would open a second file handle if
the path changed. On Windows a second handle in this process can drop the
lock. The pin is checked before every acquire. Nothing here opens the lock
file; only ``gpu_lock.FileLockBackend`` does that.
"""

from __future__ import annotations

import os
import threading
import time

_pin: str | None = None
_mu = threading.Lock()


class LockPathChanged(RuntimeError):
    """``lock_file_path()`` moved after the process pinned it."""


def pinned_lock_path():
    """The lock path captured at first use. Stable for the life of the process."""
    global _pin
    with _mu:
        if _pin is None:
            from core.gpu_lock import lock_file_path

            _pin = os.path.normcase(os.path.abspath(os.fspath(lock_file_path())))
        return _pin


def assert_lock_path_unchanged() -> None:
    """Raise ``LockPathChanged`` when the env path no longer matches the pin.

    There is a tiny TOCTOU between this check and ``gpu_lock.acquire``.
    B1 re-reads ``ECHE_GPU_LOCK`` and resolves the path again on every call.
    """
    from core.gpu_lock import lock_file_path

    current = os.path.normcase(os.path.abspath(os.fspath(lock_file_path())))
    if current != pinned_lock_path():
        raise LockPathChanged("gpu-lock-path-changed")


def reset_for_tests() -> None:
    """Forget the pin. Does not touch ``gpu_lock.reset_for_tests``."""
    global _pin
    with _mu:
        _pin = None


def acquire_safety(model: str, wait_s: float):
    """SAFETY ticket. The pin is checked before ``gpu_lock.acquire``."""
    assert_lock_path_unchanged()
    from core.gpu_lock import SAFETY, acquire

    return acquire(SAFETY, str(model or ""), wait_s)


def acquire_chat(model: str, wait_s: float):
    """CHAT ticket. The pin is checked before ``gpu_lock.acquire``."""
    assert_lock_path_unchanged()
    from core.gpu_lock import CHAT, acquire

    return acquire(CHAT, str(model or ""), wait_s)


def release_ticket(ticket) -> None:
    """Release a ticket this process acquired. Safe if the env path later changes."""
    from core.gpu_lock import release

    release(ticket)


class hold_safety:
    """``with hold_safety(model, wait_s)``. Releases on every exit."""

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None

    def __enter__(self):
        self.ticket = acquire_safety(self.model, self.wait_s)
        return self.ticket

    def __exit__(self, exc_type, exc, tb):
        ticket = self.ticket
        self.ticket = None
        if ticket is not None:
            release_ticket(ticket)
        return False


class hold_chat:
    """``with hold_chat(model, wait_s)``. The chat lock covers the in-flight call only."""

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None

    def __enter__(self):
        self.ticket = acquire_chat(self.model, self.wait_s)
        return self.ticket

    def __exit__(self, exc_type, exc, tb):
        ticket = self.ticket
        self.ticket = None
        if ticket is not None:
            release_ticket(ticket)
        return False


class ahold_safety:
    """``async with ahold_safety(...)``. Delegates to ``gpu_lock.ahold`` after the pin check.

    The pin check and B1's acquire do not share one resolved path. See
    ``assert_lock_path_unchanged``.
    """

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None
        self._inner = None

    async def __aenter__(self):
        assert_lock_path_unchanged()
        from core.gpu_lock import SAFETY, ahold

        self._inner = ahold(SAFETY, str(self.model or ""), self.wait_s)
        self.ticket = await self._inner.__aenter__()
        return self.ticket

    async def __aexit__(self, exc_type, exc, tb):
        inner = self._inner
        self._inner = None
        self.ticket = None
        if inner is None:
            return False
        return await inner.__aexit__(exc_type, exc, tb)


class ahold_chat:
    """``async with ahold_chat(...)``. Delegates to ``gpu_lock.ahold`` after the pin check.

    The pin check and B1's acquire do not share one resolved path. See
    ``assert_lock_path_unchanged``.
    """

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None
        self._inner = None

    async def __aenter__(self):
        assert_lock_path_unchanged()
        from core.gpu_lock import CHAT, ahold

        self._inner = ahold(CHAT, str(self.model or ""), self.wait_s)
        self.ticket = await self._inner.__aenter__()
        return self.ticket

    async def __aexit__(self, exc_type, exc, tb):
        inner = self._inner
        self._inner = None
        self.ticket = None
        if inner is None:
            return False
        return await inner.__aexit__(exc_type, exc, tb)


class ahold_media:
    """``async with ahold_media(...)``. MEDIA priority after the pin check.

    The queue uses this for ``priority="media"``. SAFETY is never taken here.
    """

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None
        self._inner = None

    async def __aenter__(self):
        assert_lock_path_unchanged()
        from core.gpu_lock import MEDIA, ahold

        self._inner = ahold(MEDIA, str(self.model or ""), self.wait_s)
        self.ticket = await self._inner.__aenter__()
        return self.ticket

    async def __aexit__(self, exc_type, exc, tb):
        inner = self._inner
        self._inner = None
        self.ticket = None
        if inner is None:
            return False
        return await inner.__aexit__(exc_type, exc, tb)


_cleanup_registered = False
_cleanup_mu = threading.Lock()


def write_own_resident(models) -> None:
    """Rewrite this process's ``gpu.resident.eche-<pid>.json``, including an empty list.

    The GUI and the bot are separate processes; each writes only its own file,
    so neither can overwrite the other's claim. The legacy shared
    ``gpu.resident.eche.json`` is no longer written. The file is deleted on a
    clean exit; after a crash readers skip it because its pid is dead.

    Caller holds the residency gate, or is the worker that gate hopped to.
    This does not take the gate and does not open the lock file.
    """
    assert_lock_path_unchanged()
    from core.gpu_lock import APP_NAME, own_resident_path
    from core.runtime.residency import write_resident_file

    path = own_resident_path()
    rows = list(models or [])
    write_resident_file(
        path,
        app=APP_NAME,
        pid=os.getpid(),
        models=rows,
        updated=time.time(),
        started=_own_start_time(),
        extra=_share_fields(rows),
    )
    _register_cleanup()


def _share_fields(rows) -> dict | None:
    """``busy`` and ``last_active`` for the other app's status text (core.gpu_share). Never raises."""
    try:
        from core import gpu_lock, gpu_share

        busy = sum(1 for row in rows if getattr(row, "in_flight", False) or getattr(row, "loading", False))
        return gpu_share.state_fields(busy + int(gpu_lock.inflight_count()))
    except Exception:
        return None


def remove_own_resident() -> bool:
    """Delete this process's resident file. True when it is gone. Never raises."""
    try:
        from core.gpu_lock import own_resident_path

        path = own_resident_path()
    except Exception:
        return False
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _register_cleanup() -> None:
    global _cleanup_registered
    with _cleanup_mu:
        if _cleanup_registered:
            return
        import atexit

        atexit.register(remove_own_resident)
        _cleanup_registered = True


def _own_start_time() -> float | None:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).create_time())
    except Exception:
        return None


def read_other_residents():
    """Other processes' resident files. A missing lock directory is a known-empty card.

    Every ``gpu.resident.*.json`` counts except this process's own file: other
    apps, and the other Eche process (GUI or bot). A present file that cannot
    be parsed stays unknown (``residency`` does that). A per-process file
    whose pid is dead is skipped.
    """
    assert_lock_path_unchanged()
    from core.gpu_lock import lock_file_path
    from core.runtime.residency import ResidentView, read_resident_directory

    parent = lock_file_path().parent
    try:
        exists = parent.is_dir()
    except OSError:
        return ResidentView(True, ())
    if not exists:
        return ResidentView(False, ())
    return read_resident_directory(pid_alive=_pid_alive, exclude_pid=os.getpid())


def _pid_alive(pid: int) -> bool:
    from core.gpu_lock import _hooks

    return bool(_hooks.pid_alive(pid))
