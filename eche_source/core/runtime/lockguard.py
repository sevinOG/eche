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
    """Raise ``LockPathChanged`` when the env path no longer matches the pin."""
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
    """``async with ahold_safety(...)``. The blocking acquire runs off the loop."""

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None

    async def __aenter__(self):
        import asyncio

        self.ticket = await asyncio.to_thread(acquire_safety, self.model, self.wait_s)
        return self.ticket

    async def __aexit__(self, exc_type, exc, tb):
        ticket = self.ticket
        self.ticket = None
        if ticket is not None:
            import asyncio

            await asyncio.to_thread(release_ticket, ticket)
        return False


class ahold_chat:
    """``async with ahold_chat(...)``. The blocking acquire runs off the loop."""

    def __init__(self, model: str, wait_s: float):
        self.model = model
        self.wait_s = wait_s
        self.ticket = None

    async def __aenter__(self):
        import asyncio

        self.ticket = await asyncio.to_thread(acquire_chat, self.model, self.wait_s)
        return self.ticket

    async def __aexit__(self, exc_type, exc, tb):
        ticket = self.ticket
        self.ticket = None
        if ticket is not None:
            import asyncio

            await asyncio.to_thread(release_ticket, ticket)
        return False


def write_own_resident(models) -> None:
    """Rewrite ``gpu.resident.eche.json``, including an empty model list.

    Caller holds the residency gate, or is the worker that gate hopped to.
    This does not take the gate and does not open the lock file.
    """
    assert_lock_path_unchanged()
    from core.gpu_lock import APP_NAME, resident_json_path
    from core.runtime.residency import write_resident_file

    write_resident_file(
        resident_json_path(APP_NAME),
        app=APP_NAME,
        pid=os.getpid(),
        models=list(models or []),
        updated=time.time(),
    )


def read_other_residents():
    """Other apps' resident files. A missing lock directory is a known-empty card.

    A present file that cannot be parsed stays unknown (``residency`` does that).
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
    return read_resident_directory(pid_alive=_pid_alive, exclude_app="eche")


def _pid_alive(pid: int) -> bool:
    from core.gpu_lock import _hooks

    return bool(_hooks.pid_alive(pid))
