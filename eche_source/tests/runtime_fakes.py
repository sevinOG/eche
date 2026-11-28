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


class PreloadedStream:
    """Stdout that already holds the child's text. ``preloaded`` skips the reader thread."""

    def __init__(self, data: bytes):
        self._data = bytes(data or b"")
        self._pos = 0
        self.preloaded = True

    def read(self, n: int = 4096) -> bytes:
        if self._pos >= len(self._data):
            return b""
        chunk = self._data[self._pos:self._pos + int(n)]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        self._pos = len(self._data)


class FakeLlamaProcess:
    """Stand-in for ``subprocess.Popen``. No real process is created."""

    def __init__(self, *, pid: int = 4242, stdout: bytes = b"", alive: bool = True, echo_key: bool = False):
        self.pid = int(pid)
        self.returncode = None if alive else 1
        self.stdout = PreloadedStream(stdout)
        self.args: list[str] = []
        self.terminated = False
        self.killed = False
        self.bind_failed = False
        self.echo_key = bool(echo_key)

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = 1

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            import subprocess

            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode


_DEFAULT_LOG = (
    b"load_tensors: offloading 36 repeating layers to GPU\n"
    b"load_tensors: offloading output layer to GPU\n"
    b"load_tensors: offloaded 37/37 layers to GPU\n"
)


class ScriptedPopen:
    """Records argv. Each call consumes one scripted process, or a live default.

    The default log is a full GPU offload, and the child's stdout echoes the
    per-launch key so tests can prove the log scrubber removed it.
    """

    def __init__(self):
        self.calls: list[list[str]] = []
        self.procs: list[FakeLlamaProcess] = []
        self.script: list[dict] = []
        self._mu = threading.Lock()

    def add(self, *, stdout: bytes = _DEFAULT_LOG, alive: bool = True, echo_key: bool = True, pid: int | None = None) -> None:
        self.script.append({
            "stdout": stdout,
            "alive": alive,
            "echo_key": echo_key,
            "pid": pid,
        })

    def __call__(self, argv, **kwargs):
        with self._mu:
            args = [str(item) for item in argv]
            self.calls.append(args)
            spec = self.script.pop(0) if self.script else {
                "stdout": _DEFAULT_LOG,
                "alive": True,
                "echo_key": True,
            }
            text = bytes(spec.get("stdout") or b"")
            if spec.get("echo_key"):
                key = ""
                if "--api-key" in args:
                    key = args[args.index("--api-key") + 1]
                text += f"\nargv --api-key {key}\n".encode()
            proc = FakeLlamaProcess(
                pid=int(spec.get("pid") or (45000 + len(self.procs))),
                stdout=text,
                alive=bool(spec.get("alive", True)),
                echo_key=bool(spec.get("echo_key")),
            )
            proc.args = args
            self.procs.append(proc)
            return proc


class ScriptedHTTP:
    """Health and POST stand-in. A sticky result is reused; otherwise the script, else 200."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.script: list = []
        self.sticky = None
        self._mu = threading.Lock()

    def __call__(self, url, headers, timeout):
        with self._mu:
            self.calls.append((str(url), dict(headers or {}), timeout))
            if self.sticky is not None:
                item = self.sticky
            elif self.script:
                item = self.script.pop(0)
            else:
                item = 200
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(url, headers, timeout)
        return item
