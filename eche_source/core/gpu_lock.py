"""Cross-process GPU lock between the Eche bot and (later) Waerhouse.

The primitive is a process-owned file lock on ``gpu.lock``, held on one
process-wide handle. Windows uses ``LockFileEx``; other platforms use
``fcntl.flock``. The kernel drops that lock when the process dies, which is
how a stale holder is recovered. This is not a thread-owned mutex: the
checker runs in a worker thread and the queue runs on the event loop, so a
refcount on ``CreateMutex`` would leak or fail to release. A named mutex is
not used.

The refcount counts in-flight jobs only. 0→1 takes the file lock and starts
one heartbeat. 1→0 releases the file lock and stops that heartbeat. A parked
checker or a warm chat model holds nothing.

The heartbeat is one thread owned by this module. Every 5 s it rewrites
``lease_until = now + 60 s``. A higher-priority waiter sets
``preempt_requested`` on the holder's sidecar. The holder starts no new
non-safety job after that, and ``yield_point`` is the chat-job boundary.
A checker call that is still in flight is never dropped. A live pid is never
stolen, even when its lease looks expired.

Logs may include pid, app, and model. They never include keys.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from core.debuglog import dprint

SAFETY = 2
CHAT = 1
MEDIA = 0
HEARTBEAT_S = 5.0
LEASE_S = 60.0
CHECKER_LOCK_MARGIN_S = 15.0
APP_NAME = "eche"
_POLL_S = 0.05
_LOCK_BYTES = 1

_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="eche-gpu-lock")


class GpuLockTimeout(TimeoutError):
    """The wait ended before the file lock was held, or a preempt refused a new job."""


class _Hooks:
    def __init__(self):
        self.clock = time.time
        self.pid_alive = _pid_alive_default
        self.sleep = time.sleep
        self.poll = time.sleep
        self.heartbeat_s = HEARTBEAT_S
        self.backend = None


def _now() -> float:
    return float(_hooks.clock())


def _pid_alive_default(pid: int) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        return _win_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True


def _win_pid_alive(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    kernel.CloseHandle(handle)
    return True


_hooks = _Hooks()


def default_lock_path() -> Path:
    """The lock file. Never under Eche's user root or a Waerhouse home."""
    if os.name == "nt":
        base = (os.environ.get("LOCALAPPDATA") or "").strip()
        if not base:
            base = str(Path.home() / "AppData" / "Local")
        return Path(base) / "EcheGpu" / "gpu.lock"
    return Path.home() / ".local" / "share" / "eche-gpu" / "gpu.lock"


def _under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except (OSError, ValueError):
        return False
    return True


def _forbidden(path: Path) -> bool:
    try:
        from core.paths import user_dir

        root = Path(user_dir())
        if root and _under(path, root):
            return True
    except Exception:
        pass
    home = Path.home()
    for guess in (
        home / "Waerhouse",
        home / ".waerhouse",
        home / "AppData" / "Local" / "Waerhouse",
    ):
        if _under(path, guess):
            return True
    return False


def lock_file_path() -> Path:
    """``ECHE_GPU_LOCK`` when it is an absolute path, otherwise the default."""
    override = (os.environ.get("ECHE_GPU_LOCK") or "").strip()
    if override:
        path = Path(override)
        if not path.is_absolute():
            dprint("[gpu-lock] ECHE_GPU_LOCK is not absolute; using the default path")
        elif _forbidden(path):
            raise ValueError("GPU lock must not live under the Eche data folder or a Waerhouse home")
        else:
            return path
    path = default_lock_path()
    if _forbidden(path):
        raise ValueError("GPU lock must not live under the Eche data folder or a Waerhouse home")
    return path


def resident_json_path() -> Path:
    """Advisory ``gpu.resident.json`` beside the lock file."""
    return lock_file_path().parent / "gpu.resident.json"


def sidecar_path(lock_path: Path | None = None) -> Path:
    path = Path(lock_path) if lock_path is not None else lock_file_path()
    return Path(str(path) + ".json")


def checker_lock_wait(timeout_s: float) -> float:
    """Longest the checker may block on this lock: its deadline minus 15 s."""
    try:
        timeout_s = float(timeout_s)
    except (TypeError, ValueError):
        timeout_s = 0.0
    return max(0.0, timeout_s - CHECKER_LOCK_MARGIN_S)


class FileLockBackend:
    """One process-wide file handle. Any thread may lock and unlock it."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fd = None
        self._held = False

    def try_lock(self) -> bool:
        if self._held:
            return True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self._fd is None:
                self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return False
        ok = _try_file_lock(self._fd)
        self._held = bool(ok)
        if not ok:
            self._close()
        return bool(ok)

    def unlock(self) -> None:
        fd = self._fd
        held = self._held
        self._held = False
        self._fd = None
        if fd is None:
            return
        if held:
            _unlock_file(fd)
        try:
            os.close(fd)
        except OSError:
            pass

    def _close(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _try_file_lock(fd: int) -> bool:
    if os.name == "nt":
        return _win_lock(fd)
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock_file(fd: int) -> None:
    if os.name == "nt":
        _win_unlock(fd)
        return
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _overlapped():
    import ctypes
    from ctypes import wintypes

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    return OVERLAPPED()


def _win_lock(fd: int) -> bool:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    kernel.LockFileEx.restype = wintypes.BOOL
    handle = msvcrt.get_osfhandle(fd)
    overlapped = _overlapped()
    # Exclusive, fail immediately, one byte at offset 0.
    ok = kernel.LockFileEx(handle, 0x2 | 0x1, 0, _LOCK_BYTES, 0, ctypes.byref(overlapped))
    return bool(ok)


def _win_unlock(fd: int) -> None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.UnlockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    kernel.UnlockFileEx.restype = wintypes.BOOL
    handle = msvcrt.get_osfhandle(fd)
    overlapped = _overlapped()
    kernel.UnlockFileEx(handle, 0, _LOCK_BYTES, 0, ctypes.byref(overlapped))


class _State:
    def __init__(self):
        self.mu = threading.Lock()
        self.jobs: dict[int, tuple[int, str]] = {}
        self.seq = 0
        self.held = False
        self.since = 0.0
        self.preempt_seen = False
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.backend = None
        self.path: Path | None = None

    def backend_for(self, path: Path):
        if _hooks.backend is not None:
            self.backend = _hooks.backend
            self.path = path
            return self.backend
        if self.backend is None or self.path != path:
            self.backend = FileLockBackend(path)
            self.path = path
        return self.backend


_state = _State()


def install_test_hooks(*, clock=None, pid_alive=None, backend=None, sleep=None, poll=None, heartbeat_s=None) -> None:
    """Test seam. Production callers never set these."""
    if clock is not None:
        _hooks.clock = clock
    if pid_alive is not None:
        _hooks.pid_alive = pid_alive
    if backend is not None:
        _hooks.backend = backend
    if sleep is not None:
        _hooks.sleep = sleep
    if poll is not None:
        _hooks.poll = poll
    if heartbeat_s is not None:
        _hooks.heartbeat_s = float(heartbeat_s)
    with _state.mu:
        _state.backend = _hooks.backend


def reset_for_tests() -> None:
    """Drop in-process state and restore the real clock, pid check, and backend."""
    thread = None
    with _state.mu:
        _state.jobs.clear()
        _state.held = False
        _state.preempt_seen = False
        _state.stop.set()
        thread = _state.thread
        _state.thread = None
        backend = _state.backend
        _state.backend = None
        _state.path = None
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=2)
    if backend is not None:
        try:
            backend.unlock()
        except Exception:
            pass
    _hooks.clock = time.time
    _hooks.pid_alive = _pid_alive_default
    _hooks.sleep = time.sleep
    _hooks.poll = time.sleep
    _hooks.heartbeat_s = HEARTBEAT_S
    _hooks.backend = None
    _state.stop = threading.Event()


def inflight_count() -> int:
    with _state.mu:
        return len(_state.jobs)


def lock_held() -> bool:
    with _state.mu:
        return bool(_state.held)


def heartbeat_running() -> bool:
    with _state.mu:
        thread = _state.thread
    return thread is not None and thread.is_alive()


def acquire(priority: int, model: str, wait_s: float):
    """Count one in-flight job. Block up to ``wait_s`` for the file lock.

    A dead holder's pid is recovered. A live pid is never stolen. Raises
    ``GpuLockTimeout``.
    """
    priority = int(priority)
    model = str(model or "")
    try:
        wait_s = float(wait_s)
    except (TypeError, ValueError):
        wait_s = 0.0
    deadline = _now() + max(0.0, wait_s)
    path = lock_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with _state.mu:
            _observe_preempt_locked()
            if _state.held:
                if priority < SAFETY and _state.preempt_seen:
                    raise GpuLockTimeout("preempt-requested")
                return _add_job_locked(priority, model)
            backend = _state.backend_for(path)
        if backend.try_lock():
            with _state.mu:
                if _state.held:
                    return _add_job_locked(priority, model)
                _state.held = True
                _state.since = _now()
                _state.preempt_seen = False
                ticket = _add_job_locked(priority, model, clear_preempt=True)
                _start_heartbeat_locked()
                return ticket
        side = _read_sidecar(path)
        alive = _sidecar_alive(side)
        if side is not None and not alive:
            if backend.try_lock():
                with _state.mu:
                    _state.held = True
                    _state.since = _now()
                    _state.preempt_seen = False
                    ticket = _add_job_locked(priority, model, clear_preempt=True)
                    _start_heartbeat_locked()
                    dprint(f"[gpu-lock] recovered dead pid app={APP_NAME} model={model}")
                    return ticket
        elif side is not None and alive and priority > int(side.get("priority") or 0):
            _request_preempt(path, side)
        if _now() >= deadline:
            raise GpuLockTimeout("gpu-lock-timeout")
        remaining = deadline - _now()
        _hooks.poll(min(_POLL_S, max(0.0, remaining)))


def release(ticket) -> None:
    """Drop one in-flight job. The last job releases the file lock. Any thread may call this."""
    thread = None
    with _state.mu:
        if ticket not in _state.jobs:
            return
        del _state.jobs[ticket]
        if _state.jobs:
            _write_sidecar_locked(clear_preempt=False)
            return
        _state.held = False
        _state.stop.set()
        thread = _state.thread
        _state.thread = None
        backend = _state.backend
        path = _state.path
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=2)
    if backend is not None:
        try:
            backend.unlock()
        except Exception:
            pass
    if path is not None:
        _remove_sidecar(path)
    dprint(f"[gpu-lock] release pid={os.getpid()} app={APP_NAME}")


def yield_point() -> bool:
    """Chat-job boundary.

    Returns True when a preempt was requested and no safety job is in flight
    and no job is still in flight (the file lock is already released).
    Returns False while a checker call is in flight, and does not drop that
    call. Returns False while any job is still in flight: this does not abort
    a request.
    """
    with _state.mu:
        safety = any(priority >= SAFETY for priority, _model in _state.jobs.values())
        if safety:
            return False
        if _state.jobs:
            return False
        if not _state.preempt_seen:
            return False
        _state.preempt_seen = False
        return True


class hold:
    """``with hold(priority, model, wait_s)``. Releases on every exit, including exceptions."""

    def __init__(self, priority: int, model: str, wait_s: float):
        self.priority = priority
        self.model = model
        self.wait_s = wait_s
        self.ticket = None

    def __enter__(self):
        self.ticket = acquire(self.priority, self.model, self.wait_s)
        return self.ticket

    def __exit__(self, exc_type, exc, tb):
        ticket = self.ticket
        self.ticket = None
        if ticket is not None:
            release(ticket)
        return False


class ahold:
    """``async with ahold(...)``. The blocking acquire runs off the event loop."""

    def __init__(self, priority: int, model: str, wait_s: float):
        self.priority = priority
        self.model = model
        self.wait_s = wait_s
        self.ticket = None

    async def __aenter__(self):
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            _executor, lambda: acquire(self.priority, self.model, self.wait_s)
        )
        try:
            self.ticket = await future
        except asyncio.CancelledError:
            _release_later(future)
            raise
        return self.ticket

    async def __aexit__(self, exc_type, exc, tb):
        ticket = self.ticket
        self.ticket = None
        if ticket is None:
            return False
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_executor, release, ticket)
        return False


def _release_later(future) -> None:
    def _done(done) -> None:
        try:
            ticket = done.result()
        except Exception:
            return
        try:
            release(ticket)
        except Exception:
            return

    if future.done():
        _done(future)
    else:
        future.add_done_callback(_done)


def _add_job_locked(priority: int, model: str, *, clear_preempt: bool = False):
    _state.seq += 1
    ticket = _state.seq
    _state.jobs[ticket] = (priority, model)
    _write_sidecar_locked(clear_preempt=clear_preempt)
    dprint(
        f"[gpu-lock] acquire pid={os.getpid()} app={APP_NAME} "
        f"model={model} priority={priority}"
    )
    return ticket


def _start_heartbeat_locked() -> None:
    if _state.thread is not None and _state.thread.is_alive():
        return
    _state.stop = threading.Event()
    thread = threading.Thread(target=_heartbeat_loop, name="eche-gpu-lock-heartbeat", daemon=True)
    _state.thread = thread
    thread.start()


def _heartbeat_loop() -> None:
    while True:
        interval = float(_hooks.heartbeat_s)
        if _hooks.sleep is time.sleep:
            if _state.stop.wait(interval):
                return
        else:
            _hooks.sleep(interval)
            if _state.stop.is_set():
                return
        with _state.mu:
            if _state.stop.is_set() or not _state.held:
                return
            _write_sidecar_locked(clear_preempt=False)


def _observe_preempt_locked() -> None:
    path = _state.path or lock_file_path()
    side = _read_sidecar(path)
    if isinstance(side, dict) and side.get("preempt_requested"):
        _state.preempt_seen = True


def _sidecar_alive(side) -> bool:
    if not isinstance(side, dict) or "pid" not in side:
        return True
    try:
        pid = int(side["pid"])
    except (TypeError, ValueError):
        return True
    try:
        return bool(_hooks.pid_alive(pid))
    except Exception:
        return True


def _request_preempt(path: Path, side: dict) -> None:
    updated = dict(side)
    updated["preempt_requested"] = True
    _atomic_json(sidecar_path(path), updated)


def _write_sidecar_locked(*, clear_preempt: bool) -> None:
    path = _state.path or lock_file_path()
    preempt = False
    if not clear_preempt:
        existing = _read_sidecar(path)
        if isinstance(existing, dict) and existing.get("preempt_requested"):
            preempt = True
            _state.preempt_seen = True
        preempt = preempt or _state.preempt_seen
    if not _state.jobs:
        return
    priority = max(item[0] for item in _state.jobs.values())
    model = ""
    for job_priority, job_model in _state.jobs.values():
        if job_priority == priority:
            model = job_model
    payload = {
        "pid": os.getpid(),
        "exe": sys.executable,
        "app": APP_NAME,
        "model": model,
        "priority": int(priority),
        "since": float(_state.since),
        "lease_until": float(_now() + LEASE_S),
        "preempt_requested": bool(preempt),
    }
    _atomic_json(sidecar_path(path), payload)


def _read_sidecar(lock_path: Path):
    path = sidecar_path(lock_path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _remove_sidecar(lock_path: Path) -> None:
    try:
        os.remove(sidecar_path(lock_path))
    except OSError:
        pass


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
