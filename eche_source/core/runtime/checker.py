"""Checker runtime contract.

The child-safety checker calls this module. It does not choose an engine
itself. The caller (the maintainer's checker integration) walks a fixed
fallback order and must treat the two errors differently:

* ``CheckerUnavailable`` — this engine could not be used (no llama-server
  executable, model files missing, the process never started, or the first
  health/connect failed before the server was up). The caller MAY try the
  next engine.
* ``CheckerUnsafe`` — anything else. Hash or size mismatch, a timeout after
  the process was up, VRAM that does not fit, a partial offload, a GPU-lock
  timeout, or a health check that is not 200. The caller MUST block and
  MUST NOT try another engine.

Any failure is unsafe unless it is one of the Unavailable cases above.
Never retry a timeout or a parse failure on another engine. A timeout that
happens after the server process was started is ``CheckerUnsafe``. A reply
that cannot be parsed is also unsafe: do not send that image to a second
engine.

Intended caller fallback order:

1. xAI
2. llama.cpp (this runtime)
3. Ollama at ``127.0.0.1:11434`` (the hardcoded checker path; not this module)
4. block

``ECHE_RUNTIME_URL`` is never used for the checker. That variable is only a
host-owned chat server. The checker always uses the pinned local model and
a loopback server this process started, or it fails closed.

``ensure`` returns only after ``GET /health`` is 200 with the bearer token
sent. ``health`` is loopback only and sends the bearer. ``stop`` stops only
the server this process started.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckerEndpoint:
    """Loopback OpenAI-style chat endpoint for one checker launch.

    ``api_key`` lives in memory for this launch only. ``repr`` and ``str``
    never include it.
    """

    chat_url: str
    api_key: str
    alias: str
    host: str
    port: int

    def __post_init__(self) -> None:
        if self.host != "127.0.0.1":
            raise ValueError("checker host must be 127.0.0.1")

    def __repr__(self) -> str:
        return (
            f"CheckerEndpoint(chat_url={self.chat_url!r}, api_key='***', "
            f"alias={self.alias!r}, host={self.host!r}, port={self.port!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


class CheckerUnavailable(RuntimeError):
    """This engine cannot be used. The caller may try the next engine."""


class CheckerUnsafe(RuntimeError):
    """Fail closed. The caller must block and must not try another engine."""


class CheckerRuntime(abc.ABC):
    """Start, probe, and stop the llama.cpp checker server."""

    @abc.abstractmethod
    def ensure(self, *, timeout_s: float) -> CheckerEndpoint:
        """Start or reuse the checker. Return only after health is 200.

        Sends the bearer token on that health check. Raises
        ``CheckerUnavailable`` or ``CheckerUnsafe``.
        """

    @abc.abstractmethod
    def health(self) -> bool:
        """Loopback ``GET /health`` with the bearer token. True only on 200."""

    @abc.abstractmethod
    def stop(self, reason: str) -> None:
        """Stop only the server this process started."""

    @abc.abstractmethod
    def inflight(self) -> int:
        """Checker calls currently between ensure and the answer coming back."""

    def available(self) -> bool:
        """Cheap check, no lock, no launch: could ensure() possibly work?

        False means "not installed" (no executable or no model files): the
        caller skips this engine without taking the GPU lock, exactly like
        CheckerUnavailable. True promises nothing; ensure() still decides.
        """
        return True


class _StubCheckerRuntime(CheckerRuntime):
    """Default until the llama.cpp runtime is installed (PR B2)."""

    def ensure(self, *, timeout_s: float) -> CheckerEndpoint:
        raise CheckerUnavailable("llama.cpp checker runtime not installed")

    def health(self) -> bool:
        return False

    def stop(self, reason: str) -> None:
        return None

    def inflight(self) -> int:
        return 0

    def available(self) -> bool:
        return False


_runtime: CheckerRuntime | None = None


def get_checker_runtime() -> CheckerRuntime:
    """The active checker runtime. The stub until a host installs one."""
    global _runtime
    if _runtime is None:
        _runtime = _StubCheckerRuntime()
    return _runtime


def set_checker_runtime(rt: CheckerRuntime | None) -> None:
    """Test and host seam. ``None`` restores the default stub."""
    global _runtime
    _runtime = _StubCheckerRuntime() if rt is None else rt
