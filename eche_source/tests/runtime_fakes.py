"""Fakes the checker integration (PR D) imports.

No GPU, no llama-server, no network. Clock, pid table, and file-lock backend
are injectable into ``core.gpu_lock``.
"""

from __future__ import annotations

import threading

from core.runtime.checker import CheckerEndpoint, CheckerRuntime


class FakeCheckerRuntime(CheckerRuntime):
    """Configurable checker. Records ``ensure`` calls and ``stop`` reasons."""

    def __init__(self, endpoint: CheckerEndpoint | None = None, error: BaseException | None = None):
        self.endpoint = endpoint
        self.error = error
        self.calls: list[tuple] = []
        self.stops: list[str] = []
        self._inflight = 0

    def ensure(self, *, timeout_s: float) -> CheckerEndpoint:
        self.calls.append(("ensure", float(timeout_s)))
        if self.error is not None:
            raise self.error
        if self.endpoint is None:
            raise RuntimeError("FakeCheckerRuntime has no endpoint")
        self._inflight += 1
        return self.endpoint

    def health(self) -> bool:
        self.calls.append(("health",))
        return self.error is None and self.endpoint is not None

    def stop(self, reason: str) -> None:
        self.stops.append(str(reason))
        self.calls.append(("stop", str(reason)))
        self._inflight = 0

    def inflight(self) -> int:
        return self._inflight


class FakeClock:
    """Monotonic test clock. ``advance`` moves it; call it to read the time."""

    def __init__(self, start: float = 1_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class FakePids:
    """Pid liveness table. A pid is alive only when it was added."""

    def __init__(self, alive: set[int] | None = None):
        self.alive = set(alive or ())

    def __call__(self, pid: int) -> bool:
        try:
            return int(pid) in self.alive
        except (TypeError, ValueError):
            return False

    def kill(self, pid: int) -> None:
        self.alive.discard(int(pid))


class FakeLockBackend:
    """File-lock stand-in. A live ``foreign_pid`` keeps the lock; a dead one does not.

    The real kernel drops a file lock when its owner dies. This backend does
    the same: ``try_lock`` succeeds when ``foreign_pid`` is missing or dead.
    """

    def __init__(self, pid_alive: FakePids | None = None):
        self.pid_alive = pid_alive or FakePids()
        self.foreign_pid: int | None = None
        self.held = False
        self._epoch = 0
        self.calls: list[str] = []
        self.block: threading.Event | None = None
        self.unlock_gate: threading.Event | None = None
        self.unlock_entered = threading.Event()
        self._mu = threading.Lock()

    def try_lock(self) -> bool:
        if self.block is not None:
            self.block.wait(timeout=2)
        with self._mu:
            self.calls.append("try")
            if self.held:
                return True
            foreign = self.foreign_pid
            if foreign is not None and self.pid_alive(foreign):
                return False
            self.foreign_pid = None
            self.held = True
            return True

    def held_epoch(self) -> int:
        with self._mu:
            if not self.held:
                return -1
            return self._epoch

    def same_hold(self, epoch: int) -> bool:
        with self._mu:
            return bool(self.held) and self._epoch == epoch

    def unlock(self) -> None:
        gate = self.unlock_gate
        if gate is not None:
            self.unlock_entered.set()
            gate.wait(timeout=3)
        with self._mu:
            self.calls.append("unlock")
            if self.held:
                self._epoch += 1
            self.held = False
