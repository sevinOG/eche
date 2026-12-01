# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""llama.cpp checker runtime. Call ``ensure`` on a worker thread (``asyncio.to_thread``).

``install_default`` is not called at import or at bot startup. PR D / C wires it.
The checker never reads a host runtime URL, never downloads, and never calls discovery.

``checker_call`` and ``release_call`` are synchronous worker-thread APIs. PR D
should hop them with ``asyncio.to_thread``. There is no ``acheck_call``.

``assert_lock_path_unchanged`` and B1's ``acquire`` do not share one resolved
path: B1 re-reads ``ECHE_GPU_LOCK`` on every call. The window is the pin check
followed by that re-read.
"""

from __future__ import annotations

import os
import stat
import threading
from contextlib import contextmanager

from core.debuglog import dprint
from core.runtime.checker import (
    CheckerEndpoint,
    CheckerRuntime,
    CheckerUnavailable,
    CheckerUnsafe,
    get_checker_runtime,
    set_checker_runtime,
)
from core.runtime.checker_catalog import (
    ALIAS,
    MMPROJ_BYTES,
    MMPROJ_NAME,
    WEIGHTS_BYTES,
    WEIGHTS_NAME,
    checker_dir,
    pinned_header,
    verify_files,
)
from core.runtime.lockguard import LockPathChanged, acquire_safety, release_ticket
from core.runtime.residency import CHECKER_CTX, CHECKER_KV, GpuBudget, footprint, mutate
from core.runtime.server import Launch, ServerManager

_ALIAS = ALIAS
# One successful verification for this process. Not written to disk.
# The key is (path, size, mtime_ns, inode, device) for both pinned files.
_verify_cache: dict = {"sig": None}


def clear_verify_cache() -> None:
    """Drop the in-process hash cache. Tests call this. It does not touch disk."""
    _verify_cache["sig"] = None


def idle_minutes() -> float:
    """``ECHE_CHECKER_IDLE_MIN``. Default 3. Non-numeric stays 3. Numbers clamp to 2–5."""
    raw = os.environ.get("ECHE_CHECKER_IDLE_MIN")
    if raw is None or str(raw).strip() == "":
        return 3.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 3.0
    if value < 2:
        return 2.0
    if value > 5:
        return 5.0
    return value


class _DaemonScheduler:
    """Real idle timer. Tests inject a scheduler that does not start a thread."""

    def __init__(self):
        self._timer = None
        self._mu = threading.Lock()

    def call_later(self, delay: float, fn) -> None:
        def run():
            try:
                fn()
            except Exception:
                dprint("[runtime] checker-idle-park failed")

        with self._mu:
            if self._timer is not None:
                self._timer.cancel()
            timer = threading.Timer(max(0.0, float(delay)), run)
            timer.daemon = True
            timer.name = "eche-checker-idle"
            self._timer = timer
            timer.start()

    def cancel(self) -> None:
        with self._mu:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None


class LlamaCheckerRuntime(CheckerRuntime):
    """Synchronous checker. ``ensure`` holds the SAFETY lock until ``release_call``."""

    def __init__(self, manager: ServerManager | None = None, *, search_dirs=None, clock=None, sleep=None, scheduler=None):
        if manager is None:
            from core.runtime.manager import get_manager

            manager = get_manager()
        self.manager = manager
        self.search_dirs = search_dirs
        self.clock = clock or self.manager.clock
        self.sleep = sleep or self.manager.sleep
        if clock is not None:
            self.manager.clock = clock
        if sleep is not None:
            self.manager.sleep = sleep
        self.scheduler = scheduler or _DaemonScheduler()
        self._calls = 0
        self._tickets: list = []
        self._mu = threading.Lock()
        self._share_asked: set = set()

    def ensure(self, *, timeout_s: float) -> CheckerEndpoint:
        """Start or reuse the checker. On success the lock stays held until ``release_call``."""
        try:
            timeout = float(timeout_s)
        except (TypeError, ValueError):
            timeout = 0.0
        deadline = float(self.clock()) + max(0.0, timeout)
        ticket = None
        try:
            exe = self._exe()
            ticket = self._lock(timeout, deadline)
            self._verify(deadline)
            with mutate():
                endpoint = self._load_locked(exe, deadline)
            with self._mu:
                self._calls += 1
                self._tickets.append(ticket)
            ticket = None
            return endpoint
        except CheckerUnavailable:
            raise
        except CheckerUnsafe:
            raise
        except LockPathChanged:
            raise CheckerUnsafe("gpu-lock-path-changed") from None
        except Exception:
            raise CheckerUnsafe("checker-unfit") from None
        finally:
            self._share_withdraw()
            if ticket is not None:
                release_ticket(ticket)

    def health(self) -> bool:
        """Loopback ``GET /health`` with the bearer. True only on 200. Never raises."""
        try:
            server = self.manager.live(_ALIAS)
            if server is None:
                return False
            return self.manager.probe_health(server) == "ok"
        except Exception:
            return False

    def stop(self, reason: str) -> None:
        """Stop only the checker this process started. Idempotent."""
        try:
            with mutate():
                self.manager.stop_locked(_ALIAS, str(reason or ""))
                self._publish()
        except Exception:
            dprint("[runtime] checker-stop-failed")
        self.scheduler.cancel()

    def inflight(self) -> int:
        with self._mu:
            return int(self._calls)

    def available(self) -> bool:
        """Cheap presence check. Stat the pinned sizes, then the exe.

        No hashing, no GPU lock, no launch. Never raises. A missing file, a
        symlink, a size mismatch, or an exe ``validate_server_path`` rejects
        is False.
        """
        try:
            from core.runtime import checker_catalog as catalog
            from core.runtime.config import find_server_exe, validate_server_path

            folder = catalog.checker_dir()
            expected = (
                (catalog.WEIGHTS_NAME, int(catalog.WEIGHTS_BYTES)),
                (catalog.MMPROJ_NAME, int(catalog.MMPROJ_BYTES)),
            )
            for name, size in expected:
                path = folder / name
                if path.is_symlink():
                    return False
                info = path.stat()
                if not stat.S_ISREG(info.st_mode):
                    return False
                if int(info.st_size) != size:
                    return False
            return validate_server_path(find_server_exe(search_dirs=self.search_dirs)) is not None
        except Exception:
            return False

    def release_call(self) -> None:
        """Drop one ensure. The last call releases the SAFETY ticket and arms idle park."""
        with self._mu:
            if self._calls > 0:
                self._calls -= 1
            ticket = self._tickets.pop() if self._tickets else None
            left = self._calls
        if ticket is not None:
            release_ticket(ticket)
        try:
            with mutate():
                self.manager.end_call_locked(_ALIAS)
                self._publish()
        except Exception:
            dprint("[runtime] checker-release-failed")
        if left == 0:
            self._arm_idle()

    @contextmanager
    def checker_call(self, timeout_s: float):
        """Synchronous worker-thread API. ``ensure``, yield, then ``release_call``.

        PR D hops this with ``asyncio.to_thread``. There is no ``acheck_call``.
        Do not call it on the event-loop thread: ``ensure`` takes the GPU lock.
        The pin check and B1's re-read of ``ECHE_GPU_LOCK`` have a tiny TOCTOU.
        """
        endpoint = self.ensure(timeout_s=timeout_s)
        try:
            yield endpoint
        finally:
            self.release_call()

    def _verify(self, deadline: float) -> None:
        """Stat first. Hash only when the signature is new, and only inside ``deadline``.

        A failure is never cached. The cache lives in this process only.
        """
        if float(self.clock()) >= float(deadline):
            raise CheckerUnsafe("checker-unfit")
        sig = _pin_signature()
        if sig is not None and sig == _verify_cache["sig"]:
            return
        problems = list(verify_files(checker_dir()) or [])
        late = float(self.clock()) >= float(deadline)
        if problems:
            if any(str(item).startswith("wrong ") for item in problems):
                raise CheckerUnsafe("checker-model-mismatch")
            raise CheckerUnavailable("model missing")
        if late:
            raise CheckerUnsafe("checker-unfit")
        if sig is None or _pin_signature() != sig:
            # Missing files with an empty problem list are a patched verifier.
            # A signature that moved during the hash is not a success.
            if sig is not None:
                raise CheckerUnsafe("checker-model-mismatch")
            return
        _verify_cache["sig"] = sig

    def _exe(self):
        from core.runtime.config import find_server_exe, validate_server_path

        try:
            found = find_server_exe(search_dirs=self.search_dirs)
            return validate_server_path(found)
        except (RuntimeError, ValueError, OSError):
            raise CheckerUnavailable("llama-server not found") from None

    def _lock(self, timeout_s: float, deadline: float):
        from core.gpu_lock import GpuLockTimeout, checker_lock_wait

        remaining = (deadline - 15.0) - float(self.clock())
        wait = min(float(checker_lock_wait(timeout_s)), max(0.0, remaining))
        if float(self.clock()) > deadline - 15.0 and wait <= 0:
            # Still one non-blocking attempt when the margin is already gone.
            wait = 0.0
        try:
            return acquire_safety(_ALIAS, wait)
        except GpuLockTimeout:
            raise CheckerUnsafe("gpu-lock-timeout") from None
        except LockPathChanged:
            raise CheckerUnsafe("gpu-lock-path-changed") from None

    def _load_locked(self, exe, deadline: float) -> CheckerEndpoint:
        """Fit, evict, start, health, and offload. Caller holds ``mutate``."""
        try:
            return self._open_locked(exe, deadline)
        except (CheckerUnavailable, CheckerUnsafe, LockPathChanged):
            raise
        except Exception:
            self.manager.stop_locked(_ALIAS, "checker-error")
            self._publish()
            raise CheckerUnsafe("checker-unfit") from None

    def _open_locked(self, exe, deadline: float) -> CheckerEndpoint:
        needed = footprint(WEIGHTS_BYTES, MMPROJ_BYTES, CHECKER_CTX, CHECKER_KV, pinned_header())
        self._make_room(needed, deadline)
        folder = checker_dir()
        launch = Launch(
            alias=_ALIAS,
            kind="checker",
            exe=str(exe),
            model=str(folder / WEIGHTS_NAME),
            mmproj=str(folder / MMPROJ_NAME),
            nbytes=int(needed),
            deadline=float(deadline),
            before_popen=lambda: self._verify(deadline),
        )
        existing = self.manager.live(_ALIAS)
        if existing is not None:
            status = self.manager.probe_health(existing)
            if status != "ok":
                self.manager.stop_locked(_ALIAS, "checker-health")
                self._publish()
                if status == "exit":
                    raise CheckerUnavailable("llama-server failed to start")
                raise CheckerUnsafe("checker-health")
            self.manager.add_call_locked(_ALIAS)
            self._publish()
            return _endpoint(existing)
        server, status = self.manager.launch_locked(launch)
        if status != "ok" or server is None:
            if server is not None:
                self.manager.stop_locked(_ALIAS, "checker-health" if status != "exit" else "checker-exit")
            self._publish()
            if status == "exit" or server is None:
                raise CheckerUnavailable("llama-server failed to start")
            raise CheckerUnsafe("checker-health")
        if not server.offload.full:
            self.manager.stop_locked(_ALIAS, "checker-partial-offload")
            self._publish()
            raise CheckerUnsafe("checker-partial-offload")
        self.manager.add_call_locked(_ALIAS)
        self._publish()
        return _endpoint(server)

    def _make_room(self, needed: int, deadline: float) -> None:
        """``fits_view`` is the only fit signal. Unknown, or not evictable in time, is unsafe.

        The SAFETY job is already in flight, so ``gpu_lock.yield_point`` stays false.
        A chat row is evictable only when this process started it and it is idle.
        """
        from core.runtime.lockguard import read_other_residents

        budget = GpuBudget.from_env()
        limit = float(deadline) - 15.0
        if self._fits(budget, needed):
            return
        view = read_other_residents()
        if view is None or view.unknown:
            raise CheckerUnsafe("checker-unfit")
        if not self._wait_idle(limit):
            raise CheckerUnsafe("checker-unfit")
        victims = budget.plan_evictions(self._own_rows(), needed)
        for victim in victims:
            if getattr(victim, "kind", "chat") != "chat":
                continue
            if not getattr(victim, "started_here", False):
                continue
            if getattr(victim, "in_flight", False) or getattr(victim, "loading", False):
                raise CheckerUnsafe("checker-unfit")
            if float(self.clock()) > limit and not self._fits(budget, needed):
                raise CheckerUnsafe("checker-unfit")
            self.manager.stop_locked(victim.alias, "checker-evict")
        self._publish()
        if not self._fits(budget, needed) and not self._wait_for_share(budget, needed, limit):
            raise CheckerUnsafe("checker-unfit")

    def _wait_for_share(self, budget, needed: int, limit: float) -> bool:
        """Ask another app to unload its idle model, then wait until the checker fits.

        Bounded by ``limit`` (the checker deadline minus its margin). Unknown
        residency, no other app holding memory, or a fit that would fail even
        with the other app gone returns False, and the caller fails closed.
        """
        from core import gpu_share

        if not gpu_share.enabled():
            return False
        holders = gpu_share.read_holders()
        if holders.unknown or not holders.rows:
            return False
        if not budget.fits(needed, self._own_bytes()):
            return False
        while True:
            fresh = gpu_share.read_holders()
            if fresh.unknown:
                return False
            if not fresh.rows or self._fits(budget, needed):
                # Requests stay open until ``ensure`` has started and published the checker.
                return self._fits(budget, needed)
            asked = gpu_share.ask(fresh, need_bytes=int(needed), model=_ALIAS)
            self._share_asked.update(asked)
            if not asked:
                return False
            if float(self.clock()) >= float(limit):
                return False
            self.sleep(min(gpu_share.POLL_S, max(0.0, float(limit) - float(self.clock()))))

    def _share_withdraw(self) -> None:
        if not self._share_asked:
            return
        try:
            from core import gpu_share

            gpu_share.withdraw_all(self._share_asked)
        except Exception:
            pass
        self._share_asked.clear()

    def _fits(self, budget, needed: int) -> bool:
        from core.runtime.lockguard import read_other_residents

        view = read_other_residents()
        return bool(budget.fits_view(needed, self._own_bytes(), view))

    def _own_rows(self):
        return [row for row in self.manager.resident_rows() if row.alias != _ALIAS]

    def _own_bytes(self) -> list[int]:
        return [int(row.nbytes) for row in self._own_rows()]

    def _wait_idle(self, limit: float) -> bool:
        """Wait until our busy chats are idle, or until ``limit``. False when time runs out."""
        while True:
            busy = [
                row for row in self._own_rows()
                if row.kind == "chat" and (row.in_flight or row.loading)
            ]
            if not busy:
                return True
            if float(self.clock()) >= float(limit):
                return False
            self.sleep(0.01)

    def _publish(self) -> None:
        if _on_loop_thread():
            return
        try:
            self.manager.publish_locked()
        except LockPathChanged:
            raise
        except Exception:
            dprint("[runtime] resident publish failed")

    def _arm_idle(self) -> None:
        delay = idle_minutes() * 60.0
        try:
            self.scheduler.call_later(delay, self._park)
        except Exception:
            dprint("[runtime] checker-idle-arm-failed")

    def _park(self) -> None:
        """Re-check inflight inside the gate. A call that arrived wins."""
        try:
            with mutate():
                if self.inflight() > 0:
                    return
                server = self.manager.get(_ALIAS)
                if server is None or server.stopped or server.loading or server.calls > 0:
                    return
                self.manager.stop_locked(_ALIAS, "idle")
                self._publish()
        except Exception:
            dprint("[runtime] checker-idle-park failed")


def install_default() -> bool:
    """Install the real runtime when the exe and the pinned files are present.

    Never raises. Nothing in B2 calls this except tests. Startup wiring is PR D / C.
    """
    try:
        from core.runtime.config import find_server_exe

        find_server_exe()
        problems = verify_files(checker_dir())
    except Exception:
        return False
    if problems:
        return False
    try:
        set_checker_runtime(LlamaCheckerRuntime())
    except Exception:
        return False
    return True


def _endpoint(server) -> CheckerEndpoint:
    return CheckerEndpoint(
        chat_url=f"http://127.0.0.1:{int(server.port)}/v1/chat/completions",
        api_key=server.api_key,
        alias=_ALIAS,
        host="127.0.0.1",
        port=int(server.port),
    )


def _on_loop_thread() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _pin_signature():
    """``None`` when either pinned file is missing, a symlink, or not a regular file."""
    folder = checker_dir()
    left = _file_signature(folder / WEIGHTS_NAME)
    right = _file_signature(folder / MMPROJ_NAME)
    if left is None or right is None:
        return None
    return (left, right)


def _file_signature(path):
    try:
        if path.is_symlink():
            return None
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (
        os.path.normcase(os.path.abspath(os.fspath(path))),
        int(info.st_size),
        int(getattr(info, "st_mtime_ns", int(info.st_mtime * 1_000_000_000))),
        int(getattr(info, "st_ino", 0)),
        int(getattr(info, "st_dev", 0)),
    )


def _stub_is_default() -> bool:
    """True when the process still has the B1 stub. Used by tests."""
    runtime = get_checker_runtime()
    return not isinstance(runtime, LlamaCheckerRuntime)
