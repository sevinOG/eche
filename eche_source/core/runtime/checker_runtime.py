# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""llama.cpp checker runtime. Call ``ensure`` on a worker thread (``asyncio.to_thread``).

``install_default`` is not called at import or at bot startup. PR D / C wires it.
The checker never reads a host runtime URL, never downloads, and never calls discovery.
"""

from __future__ import annotations

import os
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
        self.manager = manager or ServerManager(clock=clock, sleep=sleep)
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

    def ensure(self, *, timeout_s: float) -> CheckerEndpoint:
        """Start or reuse the checker. On success the lock stays held until ``release_call``."""
        try:
            timeout = float(timeout_s)
        except (TypeError, ValueError):
            timeout = 0.0
        deadline = float(self.clock()) + max(0.0, timeout)
        ticket = None
        try:
            self._verify()
            exe = self._exe()
            ticket = self._lock(timeout, deadline)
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
        """``ensure``, yield the endpoint, then release the ticket on every exit."""
        endpoint = self.ensure(timeout_s=timeout_s)
        try:
            yield endpoint
        finally:
            self.release_call()

    def _verify(self) -> None:
        problems = list(verify_files(checker_dir()) or [])
        if not problems:
            return
        if any(str(item).startswith("wrong ") for item in problems):
            raise CheckerUnsafe("checker-model-mismatch")
        raise CheckerUnavailable("model missing")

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
        if not self._fits(budget, needed):
            raise CheckerUnsafe("checker-unfit")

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


def _stub_is_default() -> bool:
    """True when the process still has the B1 stub. Used by tests."""
    runtime = get_checker_runtime()
    return not isinstance(runtime, LlamaCheckerRuntime)
