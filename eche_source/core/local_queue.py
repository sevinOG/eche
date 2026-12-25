# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
# core/local_queue.py
# One queue for Eche's local model calls (the GPU is shared).
#
# A slim, in-process take on Waerhouse's GpuScheduler, for Eche only:
#   * one asyncio worker runs local model jobs one at a time, replies before summaries, then oldest first;
#   * before a job, /api/ps says what is loaded. Models THIS queue ran are
#     evicted least-recently-used until the new one fits the VRAM budget
#     (unknown size = does not fit), each unload is keep_alive 0 and is checked
#     gone in /api/ps. Models other programs loaded are counted, never unloaded;
#   * a llama.cpp job shares that worker. It takes the cross-process GPU lock,
#     then one residency amutate section (fit, evict, launch, publish), then
#     runs the call, then releases the lock. The image checker is never queued;
#   * a later job for a model that is already loaded may go first, at most
#     MAX_BYPASS times / BATCH_WAIT_S for the job it passes, so nothing starves;
#   * waits in line, on the GPU lock, on gpu_share, and on no-room emit
#     queued/position/eta events and keep waiting. A generous hard ceiling
#     (HARD_WAIT_S) then fails with queue-timeout. Only an explicit
#     user Stop cancels a waiting job. The job's run limit once started and
#     UNLOAD_TIMEOUT_S per unload still bound the work itself;
#   * a "gpu_queue" GUI event and short [gpu] log lines say what it is doing.
#     Logs name aliases, ports, byte counts, durations, and reason codes.
#
# Remote Ollama calls never come here: callers only queue an Ollama call whose
# URL is this PC. A llama.cpp job is queued whenever the queue is on. Its
# server is always loopback, so the URL is not a locality check, and /api/ps
# still goes to this PC's Ollama at OLLAMA_BASE.
# ECHE_LOCAL_QUEUE=off (or 0/false/no) runs the call directly, with no queue
# and no GPU lock. The image checker still takes the SAFETY lock on its own.
#
# ECHE_RUNTIME_URL set means the host owns the GPU. The worker stays FIFO and
# does not take the lock, read residency, start, stop, or evict anything.
#
# If the queue itself breaks (a bug, another event loop, an unload that never
# finishes) an Ollama job still runs directly when nothing is managed here
# (no llama-server this process started, no checker resident). A llama.cpp job
# never takes that direct path. Hitting the hard wait ceiling, or unknown
# residency, fails clearly (QueueBusy or a subclass). An exception from the
# job itself is passed through unchanged.
#
# The lock is held only while a job is in flight (prepare through reply). A
# warm model and a parked checker hold nothing. A lock timeout, including
# preempt-requested, retries in short attempts so the shared lock pool is not
# hogged, until the hard wait ceiling. The job stays queued. It is never run
# directly and never dropped on the floor.
#
# Whisper runs on the CPU and is not queued here (core/watch_listen keeps it to
# one transcription at a time).
#
# Settings (env): ECHE_LOCAL_QUEUE=off, ECHE_RUNTIME_URL (host-owned GPU),
# ECHE_GPU_VRAM_GB (24), ECHE_GPU_RESERVE_GB (4, the Ollama budget),
# ECHE_LLAMA_RESERVE_GB (1.5, the llama.cpp budget). No new settings keys.

from __future__ import annotations

import asyncio
import contextvars
import collections
import itertools
import os
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable
from urllib.parse import urlsplit

from core.debuglog import dprint

GB = 1 << 30
DEFAULT_VRAM_GB = 24.0
DEFAULT_RESERVE_GB = 4.0
KV_OVERHEAD = 1.12            # loaded = weights plus a context cache
QUEUE_TIMEOUT_S = 240.0       # kept for tests that still name the old line wait
HARD_WAIT_S = 1800.0          # generous ceiling for line / lock / share / no-room waits
RUN_TIMEOUT_S = 300.0
UNLOAD_TIMEOUT_S = 30.0
UNLOAD_POLL_S = 0.5
PS_TIMEOUT_S = 2.0
# Hard caps on each bookkeeping call, enforced with asyncio.wait_for on top of aiohttp's own
# timeout (live 2026-11-25 16:04 ET: the loop froze inside /api/ps). A slow or failed call
# skips the budget work and the job runs anyway when nothing is managed here.
PS_CALL_TIMEOUT_S = 3.0
UNLOAD_CALL_TIMEOUT_S = 12.0
PREPARE_TIMEOUT_S = 75.0
MAX_BYPASS = 3
BATCH_WAIT_S = 30.0
MAX_QUEUED = 32
LOCK_WAIT_S = 45.0
PREEMPT_ATTEMPT_S = 2.0
PREEMPT_YIELD_S = 1.0
FIT_WAIT_S = 30.0
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
OLLAMA_BASE = "http://127.0.0.1:11434"
_PRIORITIES = ("chat", "media", "summary")
# Lower rank runs first. Replies beat media and bookkeeping; summaries wait.
_PRIORITY_RANK = {"chat": 0, "media": 1, "summary": 2}

_priority_override = contextvars.ContextVar("eche_queue_priority", default="")
_label_override = contextvars.ContextVar("eche_queue_label", default="")


class use_priority:
    """Tag LLM posts in this block as bookkeeping (summary) or chat."""

    def __init__(self, priority: str, label: str | None = None):
        self.priority = str(priority or "chat")
        self.label = str(label or self.priority)
        self._pts = None
        self._lts = None

    def __enter__(self):
        self._pts = _priority_override.set(self.priority)
        self._lts = _label_override.set(self.label)
        return self

    def __exit__(self, *exc):
        if self._pts is not None:
            _priority_override.reset(self._pts)
        if self._lts is not None:
            _label_override.reset(self._lts)
        return False


def effective_priority(explicit: str | None = None) -> str:
    forced = str(_priority_override.get() or "").strip()
    if forced:
        return forced
    return str(explicit or "chat")


def effective_label(explicit: str | None = None) -> str:
    forced = str(_label_override.get() or "").strip()
    if forced:
        return forced
    return str(explicit or "chat")



async def _off_loop(fn, *args, **kwargs):
    """Run a blocking model load on a worker thread while this task keeps the gate.

    ``launch_locked`` polls ``/health`` until the weights are in (13-22 s live
    on 2026-11-30). On the loop thread that froze Discord for the whole load and
    the loop watchdog dumped stacks in ``_wait_health``. The worker does not
    take the residency gate; the calling task already holds it. A cancelled
    wait still lets the load finish before the gate is released, so no other
    task changes the server table while the load is running.
    """
    work = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        raise


class QueueBusy(RuntimeError):
    """Waited too long in line, or the GPU could not be taken. The call fails clearly."""

    def __init__(self, message: str = "local model queue is busy", code: str = "queue-timeout"):
        self.code = str(code or "queue-timeout")
        self.plain = str(message or "local model queue is busy")
        super().__init__(message)


class CancelledByUser(QueueBusy):
    """The user pressed Stop. The waiting job is dropped."""

    def __init__(self, message: str = "cancelled by user"):
        super().__init__(message, code="cancelled")


class QueueTimeout(RuntimeError):
    """The job ran past its limit. The call fails clearly."""


class GpuBusy(QueueBusy):
    """The GPU lock or the fit check refused the job. Never run directly."""

    def __init__(self, code: str = "no-room"):
        from core.runtime.messages import plain_message

        self.code = str(code or "no-room")
        self.plain = plain_message(self.code)
        super().__init__(self.plain, code=self.code)


class ResidencyUnknown(QueueBusy):
    """Residency could not be read. Nothing was swapped."""

    def __init__(self, code: str = "residency-unknown"):
        from core.runtime.messages import plain_message

        self.code = str(code or "residency-unknown")
        self.plain = plain_message(self.code)
        super().__init__(self.plain, code=self.code)


class RuntimeLoadFailed(QueueBusy):
    """A llama.cpp load failed or no longer fits. The job function is not called."""

    def __init__(self, code: str = "llama-load-failed"):
        from core.runtime.messages import plain_message

        self.code = str(code or "llama-load-failed")
        self.plain = plain_message(self.code)
        super().__init__(self.plain, code=self.code)


IDLE_UNLOAD_FAILED = "idle-unload-failed"
IDLE_UNLOAD_PREFIX = "Idle model unload failed (idle-unload-failed):"
MODEL_TOO_BIG = "model-too-big"


class IdleUnloadFailed(RuntimeLoadFailed):
    """An idle model holder Eche asked to unload did not free the GPU (LDS-122).

    Raised instead of the generic load failure when another app (Waerhouse)
    or an idle Ollama model was asked to unload and refused, did not answer
    in time, or stayed loaded afterwards. Nothing is loaded over a full card.
    """

    code_name = IDLE_UNLOAD_FAILED

    def __init__(self, plain: str, *, holders=(), still_bytes: int = 0, why: str = ""):
        self.code = self.code_name
        self.plain = str(plain)
        self.holders = tuple(holders or ())
        self.still_bytes = int(still_bytes or 0)
        self.why = str(why or "")
        RuntimeError.__init__(self, self.plain)


class _QueueBroken(RuntimeError):
    """The queue machinery failed. An unmanaged Ollama job runs directly."""


# --- sizes and the budget (pure) ---------------------------------------------------------------

def norm(name: str) -> str:
    text = str(name or "").strip().lower()
    return text[: -len(":latest")] if text.endswith(":latest") else text


def guess_bytes(name: str) -> int | None:
    """~Q4 weights from a size in the name ('…27B…' -> ~16.7 GB). None when the name has none."""
    hit = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*b(?![a-z])", str(name or "").lower())
    if not hit:
        return None
    params = float(hit.group(1))
    if params <= 0 or params > 400:
        return None
    return int(params * 0.62 * GB)


def footprint(weights: int | None) -> int | None:
    if not weights or weights <= 0:
        return None
    return int(weights * KV_OVERHEAD)


def _env_gb(key: str, default: float) -> float:
    try:
        value = float(os.environ.get(key) or default)
    except ValueError:
        value = default
    return max(0.0, value)


@dataclass
class Budget:
    total: int
    reserve: int

    @classmethod
    def from_env(cls) -> "Budget":
        total = max(1.0, _env_gb("ECHE_GPU_VRAM_GB", DEFAULT_VRAM_GB))
        reserve = min(_env_gb("ECHE_GPU_RESERVE_GB", DEFAULT_RESERVE_GB), total - 1.0)
        return cls(int(total * GB), int(reserve * GB))

    @property
    def usable(self) -> int:
        return max(0, self.total - self.reserve)

    def plan(self, fixed: list[int | None], owned: list[tuple[str, int | None]], new: int | None) -> list[str]:
        """Owned models to unload (least recently used first) so `new` fits beside `fixed` (other programs'
        models, never unloaded) and the owned ones kept. `owned` is most recent first. Unknown sizes never fit:
        an unknown new model or an unknown fixed model means every owned model goes."""
        if new is None or any(size is None for size in fixed):
            return [key for key, _size in reversed(owned)]
        used = int(new) + sum(int(size) for size in fixed)
        keep_room = self.usable - used
        drop: list[str] = []
        for key, size in owned:  # most recent first get the room first
            if size is not None and size <= keep_room:
                keep_room -= size
            else:
                drop.append(key)
        return list(reversed(drop))  # least recently used first


# --- the queue --------------------------------------------------------------------------------

@dataclass
class _Job:
    seq: int
    model: str
    base: str
    fn: Callable[[], Awaitable]
    label: str
    run_timeout: float
    enqueued: float
    bypassed: int = 0
    started: asyncio.Event = field(default_factory=asyncio.Event)
    future: asyncio.Future | None = None
    cancelled: bool = False
    user_stopped: bool = False
    client_req_id: str = ""
    job_id: str = ""
    last_position: int = 0
    engine: str = "ollama"
    footprint_bytes: int | None = None
    resident_key: str | None = None
    priority: str = "chat"
    chat: object = None
    server_marked: bool = False
    share_asked: set = field(default_factory=set)
    share_waited: float = 0.0   # seconds spent waiting on another app; added to the prepare limit
    turn_notice: object = None  # core.wait_notice turn this job belongs to
    ollama_asked: dict = field(default_factory=dict)   # foreign idle Ollama model -> bytes, asked to unload
    share_write_failed: bool = False  # a request to another app could not be written


def is_local(url: str) -> bool:
    try:
        return (urlsplit(str(url or "")).hostname or "").lower() in _LOOPBACK
    except ValueError:
        return False


def ip_literal(host: str) -> str:
    """'localhost' -> '127.0.0.1'. aiohttp resolves names through loop.getaddrinfo, which needs
    a thread from the default executor; an IP literal skips resolution entirely."""
    host = str(host or "").strip().lower()
    return "127.0.0.1" if host in ("", "localhost") else host


def base_of(url: str) -> str:
    parts = urlsplit(str(url or ""))
    host = ip_literal(parts.hostname or "")
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme or 'http'}://{host}:{parts.port or 11434}"


def _host_owned() -> bool:
    return bool((os.environ.get("ECHE_RUNTIME_URL") or "").strip())



def _loaded_chat_server(manager, alias: str):
    """The running chat server for ``alias`` when it is already loaded, else None.

    A server whose process is alive and whose load finished is loaded, even
    when its alias differs only by case. A ``loading`` flag left set on a
    server that answers /health is stale: clear it. Never raises.
    """
    try:
        live = manager.live(alias)
        if live is None:
            want = str(alias or "").strip().lower()
            for other in list(getattr(manager, "_servers", {}).values()):
                if str(getattr(other, "alias", "") or "").strip().lower() != want:
                    continue
                if getattr(other, "kind", "chat") != "chat":
                    continue
                cand = manager.live(other.alias)
                if cand is not None:
                    live = cand
                    break
        if live is None:
            return None
        if not bool(getattr(live, "loading", False)):
            return live
        probe = getattr(manager, "probe_health", None)
        if probe is not None and probe(live) == "ok":
            live.loading = False
            return live
        return None
    except Exception:
        return None


class LocalQueue:
    def __init__(self):
        self._queue: list[_Job] = []
        self._current: _Job | None = None
        self._seq = itertools.count(1)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._worker: asyncio.Task | None = None
        self.owned: "collections.OrderedDict[str, float]" = collections.OrderedDict()  # model -> last use
        self.sizes: dict[str, int] = {}       # model -> bytes /api/ps showed while it was loaded
        self.resident: set[str] = set()       # last /api/ps view
        self.budget = Budget.from_env()
        self.queue_timeout = HARD_WAIT_S
        self.hard_wait_s = HARD_WAIT_S
        self.unload_timeout = UNLOAD_TIMEOUT_S
        self.unload_poll = UNLOAD_POLL_S
        self.max_bypass = MAX_BYPASS
        self.batch_wait = BATCH_WAIT_S
        self.lock_wait_s = LOCK_WAIT_S
        self.preempt_attempt_s = PREEMPT_ATTEMPT_S
        self.preempt_yield_s = PREEMPT_YIELD_S
        self.fit_wait_s = FIT_WAIT_S
        self.prepare_timeout = PREPARE_TIMEOUT_S
        self.clock = time.monotonic
        self.notice: str | None = None
        self.residency_unknown = False
        self._inflight = 0
        self._ollama_quiet = False
        self._yield_wait = 0.0
        self._bound_manager = None
        self._user_stop = False
        self.listeners: list[Callable[[dict], None]] = []
        # I/O seams (tests replace these): base -> [(name, size_vram|None)] or None; base,name -> None;
        # base,name -> weight bytes or None. None from ps is unknown. [] is a daemon with nothing loaded.
        self.ps = _http_ps
        self.unload = _http_unload
        self.tag_size = _http_tag_size

    @property
    def inflight(self) -> int:
        return int(self._inflight)

    # -- public --------------------------------------------------------------------------------

    async def run(self, model: str, fn: Callable[[], Awaitable], *, base: str, label: str = "chat",
                  run_timeout: float = RUN_TIMEOUT_S, engine: str = "ollama", footprint_bytes=None,
                  resident_key: str | None = None, priority: str = "chat", chat=None):
        """Run `fn()` (a coroutine factory) when the GPU is free for `model`.

        QueueBusy / QueueTimeout fail clearly. A broken queue runs an unmanaged Ollama
        `fn()` directly. A llama.cpp job never runs directly. fn's own errors pass through."""
        self._user_stop = False
        engine, priority, model, footprint_bytes, resident_key = self._checked(
            model, engine, footprint_bytes, resident_key, priority, chat,
        )
        from core.wait_clock import on_start

        fn = on_start(fn)
        slot = None
        try:
            from core import scheduler_client as sched

            if sched.waerhouse_configured() or sched._transport is not None:
                slot = await sched.acquire_slot(
                    model=str(model or ""),
                    estimated_vram_bytes=int(footprint_bytes) if footprint_bytes else None,
                    priority=priority,
                    label=label,
                    max_wait_s=0,
                    resource="gpu",
                )
        except Exception as exc:
            from core.scheduler_client import SchedulerError

            if isinstance(exc, SchedulerError):
                raise QueueBusy(str(exc) or "scheduler refused the job", code=exc.code) from None
            dprint(f"[gpu] scheduler slot skipped: {type(exc).__name__}")
            slot = None
        try:
            job = await self._enqueue_waiting(
                model, fn, base, label, run_timeout, engine, footprint_bytes, resident_key, priority, chat,
            )
        except _QueueBroken as exc:
            dprint(f"[gpu] queue unavailable ({exc}); running {label} directly")
            try:
                return await fn()
            finally:
                await self._release_slot(slot, outcome="completed")
        try:
            await self._wait_until_started(job)
        except CancelledByUser:
            job.cancelled = True
            job.user_stopped = True
            self._drop(job)
            await self._release_slot(slot, outcome="failed")
            if slot is not None:
                try:
                    from core import scheduler_client as sched

                    await sched.cancel_job(slot.job_id, user_stop=True)
                except Exception:
                    pass
            raise
        except QueueBusy:
            job.cancelled = True
            self._drop(job)
            await self._release_slot(slot, outcome="failed", error_code="queue-timeout")
            raise
        except asyncio.CancelledError:
            job.cancelled = True
            self._drop(job)
            await self._release_slot(slot, outcome="failed")
            raise
        if job.user_stopped or self._user_stop:
            job.cancelled = True
            self._drop(job)
            await self._release_slot(slot, outcome="failed")
            raise CancelledByUser()
        # Started: the worker enforces the run limit; this is only a backstop so nobody hangs.
        # Lock / share / no-room waits now run up to the hard ceiling after the job is taken.
        backstop = job.run_timeout + self.unload_timeout * 4 + self._ceiling() + 10
        if job.engine == "llamacpp":
            backstop += _share_extra()
        try:
            outcome = await asyncio.wait_for(asyncio.shield(job.future), backstop)
        except asyncio.TimeoutError:
            await self._release_slot(slot, outcome="failed")
            raise QueueTimeout(f"{label} ran past its limit") from None
        kind, value = outcome
        if kind == "ok":
            await self._release_slot(slot, outcome="completed")
            return value
        if kind == "job":
            await self._release_slot(slot, outcome="failed")
            raise value
        if kind == "timeout":
            await self._release_slot(slot, outcome="failed")
            raise QueueTimeout(f"{label} ran past {job.run_timeout:.0f}s") from None
        if job.engine == "llamacpp" or self._has_managed(job):
            failed = RuntimeLoadFailed("llama-load-failed")
            self.notice = failed.plain
            await self._release_slot(slot, outcome="failed", error_code="llama-load-failed")
            raise failed
        dprint(f"[gpu] queue failed before {label} ({value}); running it directly")
        try:
            return await fn()
        finally:
            await self._release_slot(slot, outcome="completed")

    async def _release_slot(self, slot, *, outcome: str = "completed", error_code: str | None = None) -> None:
        if slot is None:
            return
        try:
            from core import scheduler_client as sched

            await sched.release_slot(slot, outcome=outcome, error_code=error_code)
        except Exception:
            pass

    def status(self) -> dict:
        cur = self._current
        names = set(self.resident)
        managed = []
        for manager in self._managers():
            for row in manager.resident_rows():
                names.add(str(row.alias))
                managed.append({
                    "alias": str(row.alias),
                    "kind": str(row.kind),
                    "bytes": int(row.nbytes),
                    "loading": bool(row.loading),
                    "in_flight": bool(row.in_flight),
                    "since": float(row.since),
                })
        managed.sort(key=lambda item: item["alias"])
        return {
            "running": {"model": _short(cur.model), "label": cur.label} if cur else None,
            "waiting": len([j for j in self._queue if not j.cancelled]),
            "loaded": sorted(_short(name) for name in names),
            "managed": managed,
            "inflight": self.inflight,
            "notice": self.notice,
            "residency_unknown": bool(self.residency_unknown),
        }

    # -- internals -----------------------------------------------------------------------------

    def _checked(self, model, engine, footprint_bytes, resident_key, priority, chat):
        engine = str(engine or "ollama")
        priority = str(priority or "chat")
        if priority == "safety":
            raise ValueError("the queue does not run safety work")
        if priority not in _PRIORITIES:
            raise ValueError("priority must be chat, media, or summary")
        if engine not in ("ollama", "llamacpp"):
            raise ValueError("engine must be ollama or llamacpp")
        if engine == "llamacpp":
            if chat is None:
                raise ValueError("llamacpp job needs a chat handle")
            if not resident_key:
                resident_key = getattr(chat, "alias", "") or ""
            if not resident_key:
                raise ValueError("llamacpp job needs a chat handle")
            if footprint_bytes is None:
                footprint_bytes = getattr(chat, "nbytes", 0)
            try:
                footprint_bytes = int(footprint_bytes or 0)
            except (TypeError, ValueError):
                footprint_bytes = 0
            if footprint_bytes <= 0:
                raise ResidencyUnknown("residency-unknown")
            try:
                chat.nbytes = footprint_bytes
            except Exception:
                pass
            self._bound_manager = getattr(chat, "manager", None)
            model = str(resident_key)
        return engine, priority, model, footprint_bytes, resident_key

    def _enqueue(self, model, fn, base, label, run_timeout, engine, footprint_bytes, resident_key, priority, chat) -> _Job:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            raise _QueueBroken("no event loop") from exc
        if self._loop is None or self._loop.is_closed():
            self._loop, self._wake, self._worker = loop, asyncio.Event(), None
            self._queue, self._current = [], None
        elif self._loop is not loop:
            raise _QueueBroken("another event loop")
        job = _Job(
            next(self._seq), norm(model) if engine != "llamacpp" else str(model), base, fn, label,
            float(run_timeout), self.clock(), engine=engine, footprint_bytes=footprint_bytes,
            resident_key=str(resident_key) if resident_key else None, priority=priority, chat=chat,
        )
        job.future = loop.create_future()
        try:
            from core.wait_notice import turn_notice

            job.turn_notice = turn_notice()
        except Exception:
            job.turn_notice = None
        self._queue.append(job)
        if self._worker is None or self._worker.done():
            self._worker = loop.create_task(self._work(), name="eche-local-queue")
        self._wake.set()
        if self._current is not None:
            self._log(f"{label} for {_short(job.model)} waiting behind {self._current.label}")
        self._note_waiting(job)
        return job

    def _ceiling(self) -> float:
        try:
            hard = float(getattr(self, "hard_wait_s", HARD_WAIT_S) or HARD_WAIT_S)
        except (TypeError, ValueError):
            hard = HARD_WAIT_S
        try:
            line = float(self.queue_timeout or hard)
        except (TypeError, ValueError):
            line = hard
        # Tests that shorten queue_timeout still bound the wait; production uses the generous ceiling.
        return max(0.01, min(hard, line))

    def _position_of(self, job: _Job) -> int:
        waiting = [j for j in self._queue if not j.cancelled]
        waiting.sort(key=lambda j: (_PRIORITY_RANK.get(j.priority, 9), j.seq))
        try:
            ahead = waiting.index(job)
        except ValueError:
            ahead = 0
        if self._current is not None:
            return ahead + 1
        return max(1, ahead + 1)

    def _eta_s(self, position: int) -> float:
        return float(max(1, int(position)) * 20)

    def _behind_other_work(self, job: _Job, reason: str = "") -> tuple[bool, int]:
        """Is this job really waiting behind other work? Returns (behind, display position).

        A job that is alone in an idle queue is not waiting for the GPU, even
        though its queue position is 1. Once the worker has taken the job, a
        gpu-lock / gpu-share / no-room wait means the GPU is held elsewhere.
        """
        if reason in ("gpu-share", "gpu-lock", "no-room"):
            return True, 1
        if job not in self._queue:
            return False, 1
        waiting = [j for j in self._queue if not j.cancelled]
        waiting.sort(key=lambda j: (_PRIORITY_RANK.get(j.priority, 9), j.seq))
        try:
            ahead = waiting.index(job)
        except ValueError:
            ahead = 0
        busy = self._current is not None and self._current is not job
        position = ahead + (2 if busy else 1)
        return (busy or ahead > 0), max(1, position)

    def _note_waiting(self, job: _Job, *, reason: str = "") -> None:
        position = self._position_of(job)
        eta = self._eta_s(position)
        first = job.last_position == 0
        if position != job.last_position or reason:
            job.last_position = position
            behind, shown = self._behind_other_work(job, reason)
            self._emit_scheduler(
                job, "queued" if first else "wait_timer", position=shown if behind else position,
                eta_s=eta, behind=behind,
            )
        if reason == "gpu-share":
            self._set_notice("gpu-share-wait")
        elif reason in ("no-room", "gpu-lock"):
            self._set_notice("no-room" if reason == "no-room" else "gpu-lock-timeout")

    def _emit_scheduler(self, job: _Job, kind: str, **fields) -> None:
        try:
            from core import scheduler_client as sched

            if not job.job_id:
                job.job_id = f"local-{job.seq}"
            if not job.client_req_id:
                job.client_req_id = job.job_id
            if kind in ("queued", "wait_timer"):
                event = sched.queued_event(
                    job_id=job.job_id,
                    client_req_id=job.client_req_id,
                    position=int(fields.get("position") or 1),
                    eta_s=float(fields.get("eta_s") or 0),
                )
                if "behind" in fields:
                    event["data"]["behind"] = bool(fields.get("behind"))
                if kind == "wait_timer":
                    event["event"] = "job.wait_timer"
                    event["data"]["ahead_count"] = max(0, int(fields.get("position") or 1) - 1)
                    event["data"]["message"] = ""
                    event["data"]["holder_client_id"] = ""
            elif kind == "started":
                event = sched.started_event(job_id=job.job_id)
            elif kind == "done":
                event = sched.done_event(job_id=job.job_id)
            else:
                event = sched.error_event(
                    job_id=job.job_id,
                    code=str(fields.get("code") or "queue-timeout"),
                    message=str(fields.get("message") or ""),
                )
            sched.emit_event(event)
        except Exception:
            pass

    async def _enqueue_waiting(self, model, fn, base, label, run_timeout, engine, footprint_bytes,
                               resident_key, priority, chat) -> _Job:
        deadline = self.clock() + self._ceiling()
        while len(self._queue) >= MAX_QUEUED:
            if self._user_stop:
                raise CancelledByUser()
            if self.clock() >= deadline:
                raise QueueBusy("local model queue is full", code="queue-full")
            try:
                from core.wait_notice import note_queued

                note_queued(position=len(self._queue) + 1, eta_s=self._eta_s(len(self._queue) + 1), behind=True)
            except Exception:
                pass
            await self._pause(min(0.2, max(0.0, deadline - self.clock())))
        return self._enqueue(
            model, fn, base, label, run_timeout, engine, footprint_bytes, resident_key, priority, chat,
        )

    async def _wait_until_started(self, job: _Job) -> None:
        deadline = self.clock() + self._ceiling()
        last_beat = 0.0
        while not job.started.is_set():
            if job.user_stopped or self._user_stop:
                raise CancelledByUser()
            if job.cancelled:
                raise CancelledByUser()
            now = self.clock()
            if now >= deadline:
                self._log(f"{job.label} for {_short(job.model)} waited {self._ceiling():.0f}s in line; gave up")
                raise QueueBusy("local model queue wait timed out", code="queue-timeout")
            self._note_waiting(job)
            last_beat = now
            try:
                await asyncio.wait_for(job.started.wait(), min(1.0, max(0.05, deadline - now)))
            except asyncio.TimeoutError:
                if now - last_beat >= 5.0:
                    self._note_waiting(job, reason="heartbeat")
                continue

    def cancel_waiting(self, *, user_stop: bool = False) -> None:
        """Drop waiting jobs only when the user explicitly pressed Stop."""
        if not user_stop:
            return
        self._user_stop = True
        for job in list(self._queue):
            job.cancelled = True
            job.user_stopped = True
            if job.started is not None:
                job.started.set()
        self._queue = [j for j in self._queue if not j.cancelled]
        self._emit()

    def _drop(self, job: _Job) -> None:
        try:
            self._queue.remove(job)
        except ValueError:
            pass
        self._emit()

    def _take(self) -> _Job | None:
        jobs = [j for j in self._queue if not j.cancelled]
        self._queue = jobs
        if not jobs:
            return None
        jobs.sort(key=lambda j: (_PRIORITY_RANK.get(j.priority, 9), j.seq))
        best = jobs[0].priority
        same = [j for j in jobs if j.priority == best]
        head = same[0]
        chosen = head
        if (head.model not in self.resident and head.bypassed < self.max_bypass
                and self.clock() - head.enqueued < self.batch_wait):
            for job in same[1:]:
                if job.model in self.resident:
                    head.bypassed += 1
                    chosen = job
                    break
        self._queue.remove(chosen)
        return chosen

    async def _work(self) -> None:
        while True:
            if self._yield_wait > 0:
                pause = self._yield_wait
                self._yield_wait = 0.0
                self._log("preempt yield; pausing before the next job")
                await self._pause(pause)
            job = self._take()
            if job is None:
                self._wake.clear()
                self._current = None
                self._emit()
                try:
                    await asyncio.wait_for(self._wake.wait(), 60)
                except asyncio.TimeoutError:
                    if not self._queue:
                        self._worker = None
                        return
                continue
            self._current = job
            job.started.set()
            self._emit_scheduler(job, "started")
            self._emit()
            try:
                from core.wait_notice import use_notice

                with use_notice(getattr(job, "turn_notice", None)):
                    if _host_owned():
                        await self._run_host(job)
                    else:
                        await self._run_locked(job)
            except asyncio.CancelledError:
                if job.future is not None and not job.future.done():
                    _settle(job, ("timeout", None))
                self._current = None
                raise
            self._current = None
            self._emit()

    async def _run_host(self, job: _Job) -> None:
        """FIFO only. The host's server and models are not touched."""
        outcome = await self._call(job, track_server=False)
        _settle(job, outcome)
        self._clear_settled(outcome)

    async def _run_locked(self, job: _Job) -> None:
        from core.gpu_lock import GpuLockTimeout
        from core.runtime.lockguard import LockPathChanged

        deadline = self.clock() + self._ceiling()
        saw_preempt = False
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                self._fail(job, QueueBusy("local model queue wait timed out", code="queue-timeout"))
                self._arm_yield()
                return
            wait = min(float(self.preempt_attempt_s), max(0.0, remaining))
            try:
                async with self._ahold(job, wait):
                    self._clear_notice()
                    outcome = await self._inside(job)
            except _QueueBroken as exc:
                self._broken(job, exc)
                self._arm_yield()
                return
            except GpuLockTimeout as exc:
                preempt = str(exc) == "preempt-requested"
                if preempt:
                    saw_preempt = True
                    self._set_notice("preempt-requested")
                    self._log("preempt-requested")
                    self._emit()
                left = deadline - self.clock()
                if left <= 0:
                    self._fail(job, QueueBusy("local model queue wait timed out", code="queue-timeout"))
                    self._arm_yield()
                    return
                self._note_waiting(job, reason="gpu-lock")
                # A plain timeout already waited out this attempt. Pausing again
                # would leave the lock idle after the holder lets go. Preempt
                # returns immediately, so that case still waits out the attempt.
                if preempt:
                    await self._pause(min(float(self.preempt_attempt_s), left))
                continue
            except LockPathChanged:
                self._fail(job, GpuBusy("gpu-lock-path-changed"))
                self._arm_yield()
                return
            except (GpuBusy, ResidencyUnknown, RuntimeLoadFailed, QueueBusy) as exc:
                self._fail(job, exc)
                self._arm_yield()
                return
            except asyncio.CancelledError:
                if job.future is not None and not job.future.done():
                    _settle(job, ("timeout", None))
                self._arm_yield()
                raise
            except Exception as exc:
                if job.engine == "llamacpp" or self._has_managed(job):
                    self._fail(job, RuntimeLoadFailed("llama-load-failed"))
                else:
                    _settle(job, ("broken", type(exc).__name__))
                self._arm_yield()
                return
            else:
                _settle(job, outcome)
                self._clear_settled(outcome)
                self._arm_yield()
                return

    async def _inside(self, job: _Job):
        """Caller holds the GPU lock. Returns an outcome. Does not settle the future."""
        try:
            await self._prepare_bound(job)
            return await self._call(job, track_server=job.engine == "llamacpp")
        finally:
            if job.server_marked:
                self._end_marked(job)

    async def _call(self, job: _Job, *, track_server: bool):
        self._inflight += 1
        manager = self._manager_for(job) if track_server else None
        try:
            self._emit()
            try:
                value = await asyncio.wait_for(job.fn(), job.run_timeout)
            except asyncio.TimeoutError:
                self._log(f"{job.label} on {_short(job.model)} passed {job.run_timeout:.0f}s; stopped waiting")
                self._mark_owned(job)
                return ("timeout", None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._mark_owned(job)
                return ("job", exc)
            else:
                self._mark_owned(job)
                return ("ok", value)
        finally:
            if self._inflight > 0:
                self._inflight -= 1
            self._end_marked(job)
            try:
                await self._publish(manager)
            except asyncio.CancelledError:
                raise
            finally:
                self._emit()

    async def _prepare_bound(self, job: _Job) -> None:
        timeout = float(self.prepare_timeout)
        try:
            await self._wait_prepare(job, timeout)
        except asyncio.TimeoutError:
            managed = self._has_managed(job)
            if job.engine == "llamacpp" or managed:
                self._log(f"getting the GPU ready for {job.label} took over {timeout:.0f}s")
                raise RuntimeLoadFailed("llama-load-failed")
            self._log(f"getting the GPU ready for {job.label} took over {timeout:.0f}s; running it directly")
            raise _QueueBroken("prepare timeout")

    async def _wait_prepare(self, job: _Job, timeout: float) -> None:
        """``wait_for`` on the prepare, except time spent waiting on another app (core.gpu_share) is not counted.

        That wait has its own bound (``gpu_share.handoff_s`` / ``wait_s``), so the load itself still gets
        ``prepare_timeout``. Real (loop) time, as ``wait_for`` uses.
        """
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(self._prepare_dispatch(job))
        start = loop.time()
        try:
            while True:
                left = start + float(timeout) + float(job.share_waited) - loop.time()
                if left > 0:
                    done, _pending = await asyncio.wait({task}, timeout=left)
                    if task in done:
                        return task.result()
                    continue
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
                raise asyncio.TimeoutError()
        except asyncio.CancelledError:
            task.cancel()
            raise

    async def _prepare_dispatch(self, job: _Job) -> None:
        if job.engine != "llamacpp" and not self._has_managed(job):
            from core.runtime.residency import amutate

            if self.resident and job.model not in self.resident:
                # Only when we have seen /api/ps before and the model was not in it.
                try:
                    from core.wait_notice import note_loading

                    note_loading()
                except Exception:
                    pass
            async with amutate():
                await self._prepare(job)
            return
        if job.engine == "llamacpp":
            await self._prepare_llama(job)
            return
        await self._prepare_ollama_managed(job)

    async def _prepare(self, job: _Job) -> None:
        """Make room for job.model. /api/ps unreadable or slow: run anyway (Ollama decides, as before)."""
        listed = await self._ps(job.base)
        if listed is None:
            return
        self._note_ps(listed)
        if job.model in self.resident:
            return
        new = await self._size(job.base, job.model)
        owned = [(m, self.sizes.get(m)) for m in reversed(self.owned) if m in self.resident]
        fixed = [self.sizes.get(norm(n)) for n, _s in listed if norm(n) not in self.owned]
        for name in self.budget.plan(fixed, owned, new):
            await self._unload(job.base, name)

    async def _prepare_llama(self, job: _Job) -> None:
        from core import gpu_share
        from core.runtime.residency import GpuBudget, amutate

        deadline = self.clock() + self._ceiling()
        share_deadline = None
        share_phase = ""
        try:
            while True:
                handoff = gpu_share.handoff_pending() if gpu_share.enabled() else ""
                if handoff:
                    # We just gave the GPU to another app: let it load before loading again.
                    action = "handoff"
                else:
                    async with amutate():
                        action = await self._llama_once(job, GpuBudget.from_env())
                if action in ("handoff", "share"):
                    if share_phase != action:
                        # Keep asking and waiting until the hard ceiling, not the old share wait.
                        share_phase = action
                        share_deadline = deadline
                    self._set_notice("gpu-share-wait")
                    self._note_waiting(job, reason="gpu-share")
                    self._emit()
                    if self.clock() >= share_deadline:
                        self._log(f"{job.label} for {_short(job.model)}: waited for the GPU until the hard ceiling")
                        if share_phase == "share":
                            raise self._unload_failed(job, "timed out")
                        raise QueueBusy("local model queue wait timed out", code="queue-timeout")
                    began = time.monotonic()
                    await self._pause(min(gpu_share.POLL_S, max(0.0, share_deadline - self.clock())))
                    job.share_waited += max(0.0, time.monotonic() - began)
                    continue
                if action != "wait":
                    self._clear_notice()
                    return
                if self.clock() >= deadline:
                    raise QueueBusy("local model queue wait timed out", code="queue-timeout")
                self._note_waiting(job, reason="no-room")
                step = min(float(self.preempt_attempt_s), max(0.0, deadline - self.clock()))
                began = time.monotonic()
                await self._pause(step)
                job.share_waited += max(0.0, time.monotonic() - began)
        finally:
            if job.share_asked:
                gpu_share.withdraw_all(job.share_asked)
                job.share_asked.clear()

    async def _share_boundary(self, job: _Job) -> bool:
        """Between jobs: honour another app's request to unload. Caller holds ``amutate``.

        Only idle servers this process started are stopped (nothing loading,
        no call running). True when we yielded; the caller then waits for the
        hand-off before loading again.
        """
        from core import gpu_share

        if not gpu_share.enabled():
            return False
        managers = self._managers()
        busy = 0
        resident = False
        for manager in managers:
            for row in manager.resident_rows():
                resident = True
                if row.in_flight or row.loading:
                    busy += 1
        chosen = gpu_share.should_yield(inflight=busy, resident=resident)
        if chosen is None:
            return False
        stopped = False
        for manager in managers:
            for row in manager.resident_rows():
                stopped = manager.stop_locked(row.alias, f"yield-to-{chosen.sender}") or stopped
            await manager.apublish_locked()
        if not stopped:
            return False
        gpu_share.mark_handoff(chosen)
        self._log(f"gave the GPU to {gpu_share.app_name(chosen.sender)} before {job.label}")
        return True

    def _share_helps(self, job: _Job, rows, uses, budget) -> bool:
        """True when the job would fit if the other apps unloaded their idle models."""
        from core.runtime.residency import ResidentView

        plan = self._plan_llama(job.footprint_bytes, job, rows, uses, ResidentView(False, ()), budget)
        return plan.blocked is None

    def _phantom_room(self, job: _Job, rows, uses, view, budget) -> bool:
        """True when ``no-room`` is blamed on claims no other app actually holds.

        Other Eche processes' resident files are counted by the fit check but
        never asked to unload (``read_holders`` skips Eche). A claim left by a
        crashed Eche whose pid looks alive, or a desktop window that is gone,
        then blocks every reload after an idle unload until Eche restarts.
        When no other app holds memory and the job fits with those claims
        ignored, load: ``launch_locked`` still refuses a second chat server
        while another live Eche process really runs one.
        """
        from core import gpu_share
        from core.runtime.residency import ResidentView

        if view is None or getattr(view, "unknown", True) or not getattr(view, "models", ()):
            return False
        holders = gpu_share.read_holders()
        if holders.unknown or holders.rows:
            return False
        plan = self._plan_llama(job.footprint_bytes, job, rows, uses, ResidentView(False, ()), budget)
        if plan.blocked is None:
            self._log(f"{job.label} for {_short(job.model)}: no other app holds the GPU; "
                      "ignoring a stale Eche resident claim")
            return True
        return False

    def _foreign_ollama(self, job: _Job, uses) -> list:
        """Ollama models on this PC that Eche's queue did not load: (name, bytes or None)."""
        out = []
        for item in uses or []:
            name = norm(getattr(item, "name", ""))
            if not name or getattr(item, "owned", False) or (job.engine == "ollama" and name == norm(job.model)):
                continue
            out.append((name, getattr(item, "nbytes", None)))
        return out

    def _foreign_ollama_left(self, job: _Job, uses) -> bool:
        names = {name for name, _size in self._foreign_ollama(job, uses)}
        return any(name in names for name in job.ollama_asked)

    def _share_helps_without_foreign_ollama(self, job: _Job, rows, uses, budget) -> bool:
        """True when another app holds memory and the job fits once it and the foreign idle Ollama models are gone."""
        from core import gpu_share
        from core.runtime.residency import ResidentView

        if not gpu_share.enabled():
            return False
        holders = gpu_share.read_holders()
        if holders.unknown or not holders.rows:
            return False
        foreign = {name for name, _size in self._foreign_ollama(job, uses)}
        if not foreign:
            return False
        kept = [item for item in uses or [] if norm(getattr(item, "name", "")) not in foreign]
        plan = self._plan_llama(job.footprint_bytes, job, rows, kept, ResidentView(False, ()), budget)
        return plan.blocked is None

    def _ollama_unload_helps(self, job: _Job, rows, uses, budget) -> bool:
        """True when idle Ollama models other programs loaded are in the way and the job fits without them
        (and without other apps' models, which the GPU-share ask handles)."""
        from core.runtime.residency import ResidentView

        foreign = {name for name, _size in self._foreign_ollama(job, uses)}
        if not foreign:
            return False
        kept = [item for item in uses or [] if norm(getattr(item, "name", "")) not in foreign]
        plan = self._plan_llama(job.footprint_bytes, job, rows, kept, ResidentView(False, ()), budget)
        return plan.blocked is None

    async def _ask_idle_ollama(self, job: _Job, uses) -> bool:
        """Ask idle Ollama models another program loaded to unload (keep_alive 0). Never stops a process.

        Only when Eche has no job of its own running on Ollama (the queue runs
        one job at a time, so a foreign model is not serving Eche). Each model is
        asked once per job. True when at least one request was sent now.
        """
        if (os.environ.get("ECHE_ASK_OLLAMA_UNLOAD") or "").strip().lower() in ("0", "off", "false", "no"):
            return False
        sent = False
        for name, size in self._foreign_ollama(job, uses):
            if name in job.ollama_asked:
                continue
            job.ollama_asked[name] = size
            self._log(f"{job.label} for {_short(job.model)}: asking idle Ollama model {_short(name)} to unload")
            try:
                await asyncio.wait_for(self.unload(job.base, name), UNLOAD_CALL_TIMEOUT_S)
            except Exception as exc:  # includes asyncio.TimeoutError: checked in /api/ps afterwards
                self._log(f"unload request to Ollama model {_short(name)} failed ({type(exc).__name__})")
            sent = True
        return sent

    def _unload_failed(self, job: _Job, why: str, *, listed=None, uses=None, view=None) -> "IdleUnloadFailed":
        """The one specific error for an idle holder that did not unload. Logs holders and bytes."""
        from core import gpu_share

        parts = []
        holders = []
        still = 0
        try:
            held = gpu_share.read_holders()
        except Exception:
            held = None
        if held is not None and not held.unknown:
            for app, rows in sorted(held.by_app().items()):
                if app not in job.share_asked and not job.share_write_failed:
                    continue
                names = sorted({str(a) for row in rows for a in (row.models or ()) if a})
                size = sum(int(row.nbytes) for row in rows)
                still += size
                label = gpu_share.app_name(app)
                holders.append(label)
                parts.append(f"{label} ({', '.join(_short(n) for n in names) or 'its model'}, {_gb(size)})")
        left = []
        if uses is not None:
            present = {name: size for name, size in self._foreign_ollama(job, uses)}
            left = [n for n in job.ollama_asked if n in present]
        elif job.ollama_asked:
            left = list(job.ollama_asked)
        for name in left:
            size = job.ollama_asked.get(name)
            if size:
                still += int(size)
            holders.append(f"Ollama:{_short(name)}")
            parts.append(f"Ollama model {_short(name)}" + (f" ({_gb(size)})" if size else ""))
        if not parts:
            parts.append("the idle model holder")
        reason = {
            "refused": "refused the unload request",
            "timed out": "did not unload in time",
            "still loaded": "is still loaded after the unload request",
        }.get(why, "did not unload")
        subject = "; ".join(parts)
        text = (f"{IDLE_UNLOAD_PREFIX} {subject} {reason}. "
                f"{_gb(still)} of GPU memory is still held by other models, so Eche did not load its model.")
        if len(text) > 300:
            text = text[:297] + "..."
        self._log(f"idle-unload-failed: {job.label} for {_short(job.model)}: {', '.join(holders) or 'holder'} "
                  f"{reason}; {_gb(still)} still held")
        return IdleUnloadFailed(text, holders=holders, still_bytes=still, why=why)

    def _model_too_big(self, job: _Job, budget) -> "GpuBusy":
        """model-too-big, naming the model, its estimated size and the GPU budget (LDS-122)."""
        exc = GpuBusy("model-too-big")
        try:
            chat = getattr(job, "chat", None)
            name = _short(str(getattr(chat, "alias", "") or job.model or "")) or "the local model"
            need = int(job.footprint_bytes or 0)
            room = int(budget.total_bytes) - int(budget.reserve_bytes)
            if need <= 0 or room <= 0:
                return exc
            offload = getattr(chat, "offload", None)
            reason = str(getattr(offload, "reason", "") or "")
            if reason == "insufficient-ram":
                cpu_need = int(getattr(offload, "cpu_bytes", 0) or 0)
                text = (f"Model too big ({MODEL_TOO_BIG}): My model {name} ({_gb(need)}) needs {_gb(cpu_need)} "
                        f"of system RAM for CPU offload, which does not fit. Pick a smaller model on the Eche tab.")
                self._log(f"model-too-big: {name} needs {_gb(need)} (GPU budget {_gb(room)}), "
                          f"CPU offload needs {_gb(cpu_need)} RAM (insufficient system RAM)")
            else:
                text = (f"Model too big ({MODEL_TOO_BIG}): My model {name} ({_gb(need)}) is too big for the "
                        f"GPU budget ({_gb(room)}), so I couldn't answer. Pick a smaller model on the Eche tab.")
                suffix = " (partial offload disabled)" if reason == "offload-disabled" else ""
                self._log(f"model-too-big: {name} needs {_gb(need)}, GPU budget {_gb(room)}{suffix}")
            if len(text) > 170:
                text = text[:167] + "..."
            exc.plain = text
        except Exception:
            pass
        return exc

    def _share_ask(self, job: _Job) -> bool:
        from core import gpu_share

        if not gpu_share.enabled():
            return False
        holders = gpu_share.read_holders()
        if holders.unknown or not holders.rows:
            return False
        asked = gpu_share.ask(holders, need_bytes=int(job.footprint_bytes or 0), model=_short(job.model))
        if not asked:
            job.share_write_failed = True
            return False
        if not job.share_asked:
            self._log(f"{job.label} for {_short(job.model)}: " + gpu_share.wait_text(asked[0], holders).lower())
        job.share_asked.update(asked)
        return True

    def _maybe_plan_offload(self, job: _Job, budget) -> None:
        """Plan partial GPU offload for an oversized chat GGUF before the fit check.

        Idle holders are still asked to unload first because ``plan.gpu_bytes``
        targets the empty-card budget. If the GGUF header is unreadable or offload
        is impossible, ``job.footprint_bytes`` stays at the full size so the
        existing ``model-too-big`` path fires.
        """
        chat = getattr(job, "chat", None)
        if chat is None:
            return
        existing = getattr(chat, "offload", None)
        if existing is not None:
            if getattr(existing, "partial", False) and not getattr(job, "_offload_logged", False):
                job._offload_logged = True
                self._log(existing.describe(_short(getattr(chat, "alias", "") or job.model)))
            return
        room = max(0, int(budget.total_bytes) - int(budget.reserve_bytes))
        if not job.footprint_bytes or int(job.footprint_bytes) <= room:
            return
        try:
            from core.runtime.offload import plan_chat_offload

            offload = plan_chat_offload(
                getattr(chat, "model", ""),
                getattr(chat, "mmproj", "") or "",
                exe=getattr(chat, "exe", None),
                budget=budget,
            )
        except Exception:
            offload = None
        if offload is None:
            return
        chat.offload = offload
        if offload.partial:
            chat.nbytes = int(offload.gpu_bytes)
            job.footprint_bytes = int(offload.gpu_bytes)
            job._offload_logged = True
            self._log(offload.describe(_short(getattr(chat, "alias", "") or job.model)))

    async def _llama_once(self, job: _Job, budget) -> str:
        from core.runtime.residency import ResidentView

        if await self._share_boundary(job):
            return "handoff"
        listed, uses, view, rows = await self._snapshot(job)
        if listed is None:
            self._unknown("residency-unknown")
            raise ResidencyUnknown("residency-unknown")
        self._maybe_plan_offload(job, budget)
        plan = self._plan_llama(job.footprint_bytes, job, rows, uses, view, budget)
        if plan.blocked == "residency-unknown":
            self._unknown(plan.blocked)
            raise ResidencyUnknown(plan.blocked)
        if plan.blocked == "checker-busy":
            self._set_notice("no-room")
            return "wait"
        if plan.blocked == "llama-does-not-fit":
            raise RuntimeLoadFailed("llama-does-not-fit")
        if plan.blocked == "no-room":
            helps = self._share_helps(job, rows, uses, budget) or self._share_helps_without_foreign_ollama(
                job, rows, uses, budget)
            ollama_helps = self._ollama_unload_helps(job, rows, uses, budget)
            if helps or ollama_helps:
                asked_app = self._share_ask(job) if helps else False
                asked_ollama = await self._ask_idle_ollama(job, uses) if ollama_helps else False
                if asked_app or asked_ollama or job.ollama_asked:
                    return "share"
                if job.share_write_failed:
                    raise self._unload_failed(job, "refused")
        if plan.blocked == "no-room" and self._phantom_room(job, rows, uses, view, budget):
            plan = self._plan_llama(job.footprint_bytes, job, rows, uses, ResidentView(False, ()), budget)
        if plan.blocked:
            if plan.blocked == "no-room" and job.ollama_asked and self._foreign_ollama_left(job, uses):
                raise self._unload_failed(job, "still loaded", listed=listed, uses=uses, view=view)
            if plan.blocked == "model-too-big":
                raise self._model_too_big(job, budget)
            if plan.blocked == "no-room":
                self._set_notice("no-room")
                return "wait"
            raise GpuBusy(plan.blocked)
        if job.ollama_asked:
            self._log(f"{job.label} for {_short(job.model)}: idle Ollama models unloaded; room on the GPU now")
        self.residency_unknown = False
        await self._apply(job, plan)
        # Our requests stay open until the new server is in our resident file (``_launch_chat`` publishes):
        # the other app stays in its hand-off meanwhile and cannot load into this room. ``_prepare_llama``
        # withdraws them on every exit.
        await self._launch_chat(job, plan)
        return "go"

    async def _prepare_ollama_managed(self, job: _Job) -> None:
        from core.runtime.residency import amutate

        deadline = self.clock() + self._ceiling()
        while True:
            async with amutate():
                action = await self._ollama_once(job)
            if action != "wait":
                self._clear_notice()
                return
            if self.clock() >= deadline:
                raise QueueBusy("local model queue wait timed out", code="queue-timeout")
            self._note_waiting(job, reason="no-room")
            step = min(float(self.preempt_attempt_s), max(0.0, deadline - self.clock()))
            began = time.monotonic()
            await self._pause(step)
            job.share_waited += max(0.0, time.monotonic() - began)

    async def _ollama_once(self, job: _Job) -> str:
        from core.runtime.swap import plan_ollama_job

        listed, uses, view, rows = await self._snapshot(job)
        if listed is None:
            self._unknown("residency-unknown")
            raise ResidencyUnknown("residency-unknown")
        self._note_ps(listed)
        if job.model in {item.name for item in uses} and _known(uses, job.model):
            needed = _known(uses, job.model)
            uses = [item for item in uses if item.name != job.model]
        elif _positive(job.footprint_bytes):
            needed = int(job.footprint_bytes)
        else:
            needed = await self._size(job.base, job.model)
        plan = plan_ollama_job(needed, rows, uses, view, self.budget, keep_alias=job.model)
        if plan.blocked == "residency-unknown":
            self._unknown(plan.blocked)
            raise ResidencyUnknown(plan.blocked)
        if plan.blocked == "checker-busy":
            self._set_notice("no-room")
            return "wait"
        if plan.blocked == "no-room":
            self._set_notice("no-room")
            return "wait"
        if plan.blocked:
            raise GpuBusy(plan.blocked)
        self.residency_unknown = False
        await self._apply(job, plan)
        manager = self._manager_for(job)
        if manager is not None:
            await manager.apublish_locked()
        return "go"

    async def _snapshot(self, job: _Job):
        from core.runtime.lockguard import read_other_residents
        from core.runtime.swap import OllamaUse

        listed = await self._ps(job.base)
        if listed is None:
            if getattr(job, "engine", "") != "llamacpp":
                return None, [], None, []
            # llama.cpp does not need Ollama. A slow or failed /api/ps (on Windows a closed
            # loopback port can take ~2 s to refuse) counts as no Ollama models. Other apps'
            # resident files still decide, and a present but unreadable one stays unknown.
            # Expected whenever Ollama is not running: said once, then only in the debug log.
            if not self._ollama_quiet:
                self._ollama_quiet = True
                self._log("Ollama did not answer /api/ps; counting no Ollama models for llama.cpp "
                          "(said once until Ollama answers again)")
            else:
                dprint("[gpu] Ollama still not answering /api/ps")
            return [], [], read_other_residents(), self._rows(job)
        self._ollama_quiet = False
        self._note_ps(listed)
        uses = []
        for name, size in listed:
            key = norm(name)
            known = self._resolve_size(key, size)
            if known is None and key in self.sizes:
                known = self.sizes.get(key)
            uses.append(OllamaUse(key, known, key in self.owned, float(self.owned.get(key, 0.0) or 0.0)))
            if known:
                self.sizes[key] = int(known)
        view = read_other_residents()
        return listed, uses, view, self._rows(job)

    async def _apply(self, job: _Job, plan) -> None:
        published = []
        for victim in plan.victims:
            if victim.kind == "ollama":
                await self._unload(job.base, victim.key)
                continue
            if victim.kind not in ("checker", "chat"):
                continue
            manager = self._manager_owning(victim.key)
            if manager is None:
                continue
            manager.stop_locked(victim.key, "evict")
            if manager not in published:
                published.append(manager)
        for manager in published:
            await manager.apublish_locked()

    async def _launch_chat(self, job: _Job, plan) -> None:
        chat = job.chat
        manager = chat.manager
        self._bound_manager = manager
        stop_checker = any(victim.kind == "checker" for victim in plan.victims)
        before = len(manager.audit)
        deadline = float(manager.clock()) + float(self.prepare_timeout)
        try:
            live = _loaded_chat_server(manager, chat.alias)
            if live is None:
                # Not resident (or still loading): this job really loads the model.
                # A live server, including one with MoE experts spilled to CPU, is loaded.
                from core.wait_notice import note_loading

                note_loading()
        except Exception:
            pass
        try:
            server = await _off_loop(chat._prepare_locked, deadline, stop_idle_checker=stop_checker)
        except Exception as exc:
            if getattr(exc, "code", "") == "chat-server-elsewhere":
                # Nothing was started. The other process keeps its server.
                self._set_notice("chat-server-elsewhere")
                raise RuntimeLoadFailed("chat-server-elsewhere") from None
            live = manager.live(chat.alias)
            if live is not None:
                manager.stop_locked(chat.alias, "chat-start")
            raise RuntimeLoadFailed("llama-load-failed") from None
        if self._retried(manager, before, chat.alias):
            await self._recheck_f16(job, server)
        manager.add_call_locked(str(chat.alias))
        job.server_marked = True
        await manager.apublish_locked()

    async def _recheck_f16(self, job: _Job, server) -> None:
        from core.runtime.residency import GpuBudget

        chat = job.chat
        size = None
        budget = GpuBudget.from_env()
        try:
            if getattr(getattr(chat, "offload", None), "partial", False):
                from core.runtime.offload import plan_chat_offload

                replan = plan_chat_offload(chat.model, chat.mmproj, kv="f16", exe=chat.exe, budget=budget)
                size = int(replan.gpu_bytes) if (replan is not None and (replan.partial or replan.method == "full")) else None
            else:
                from core.runtime.swap import chat_footprint

                size = chat_footprint(chat.model, chat.mmproj, kv="f16", exe=chat.exe)
        except Exception:
            size = None
        if not size:
            chat.manager.stop_locked(chat.alias, "llama-does-not-fit")
            raise RuntimeLoadFailed("llama-does-not-fit")
        listed, uses, view, rows = await self._snapshot(job)
        if listed is None or view is None:
            chat.manager.stop_locked(chat.alias, "llama-does-not-fit")
            raise RuntimeLoadFailed("llama-does-not-fit")
        plan = self._plan_llama(size, job, rows, uses, view, GpuBudget.from_env())
        if plan.blocked or plan.victims:
            chat.manager.stop_locked(chat.alias, "llama-does-not-fit")
            raise RuntimeLoadFailed("llama-does-not-fit")

    def _retried(self, manager, before: int, alias: str) -> bool:
        for item in manager.audit[before:]:
            if item.get("event") == "llama-server-retry" and item.get("alias") == alias:
                return True
        return False

    async def _size(self, base: str, model: str) -> int | None:
        if model in self.sizes:
            return self.sizes[model]
        try:
            weights = await asyncio.wait_for(self.tag_size(base, model), PS_CALL_TIMEOUT_S)
        except Exception:  # includes asyncio.TimeoutError
            weights = None
        return footprint(weights) or footprint(guess_bytes(model))

    def _resolve_size(self, name: str, size) -> int | None:
        try:
            if size is not None and int(size) > 0:
                return int(size)
        except (TypeError, ValueError):
            pass
        guessed = footprint(guess_bytes(name))
        return guessed

    async def _unload(self, base: str, name: str) -> None:
        """keep_alive 0, then /api/ps until it is gone. Not gone in time: the queue is broken for this job."""
        self._log(f"unloading {_short(name)} to make room")
        try:
            await asyncio.wait_for(self.unload(base, name), UNLOAD_CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise _QueueBroken("unload call timed out") from None
        deadline = self.clock() + self.unload_timeout
        while True:
            listed = await self._ps(base)
            if listed is not None and name not in {norm(n) for n, _s in listed}:
                self.owned.pop(name, None)
                self.resident.discard(name)
                self.sizes.pop(name, None)
                return
            if self.clock() >= deadline:
                self._log(f"{_short(name)} did not leave the GPU within {self.unload_timeout:.0f}s")
                raise _QueueBroken("unload not verified")
            await self._pause(self.unload_poll)

    async def _ps(self, base: str):
        """/api/ps with a hard cap. None (unknown) when it is slow or fails."""
        try:
            return await asyncio.wait_for(self.ps(base), PS_CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            self._log(f"/api/ps took over {PS_CALL_TIMEOUT_S:.0f}s; skipping the VRAM check")
            return None
        except Exception:
            return None

    def _note_ps(self, listed) -> None:
        self.resident = {norm(name) for name, _size in listed}
        for name, size in listed:
            resolved = self._resolve_size(norm(name), size)
            if resolved:
                self.sizes[norm(name)] = int(resolved)
        for name in list(self.owned):
            if name not in self.resident:
                self.owned.pop(name, None)

    def _rows(self, job: _Job):
        rows = []
        seen = set()
        for manager in self._managers():
            for row in manager.resident_rows():
                if row.alias in seen:
                    continue
                seen.add(row.alias)
                rows.append(row)
        return rows

    def _manager_owning(self, alias: str):
        for manager in self._managers():
            if manager.get(alias) is not None:
                return manager
        return None

    def _manager_for(self, job: _Job | None):
        if job is not None and getattr(job, "chat", None) is not None:
            manager = getattr(job.chat, "manager", None)
            if manager is not None:
                self._bound_manager = manager
                return manager
        if self._bound_manager is not None:
            return self._bound_manager
        from core.runtime.manager import peek_manager

        return peek_manager()

    def _managers(self):
        found = []
        seen = set()

        def add(manager):
            if manager is None or id(manager) in seen:
                return
            seen.add(id(manager))
            found.append(manager)

        add(self._bound_manager)
        from core.runtime.manager import peek_manager

        add(peek_manager())
        from core.runtime import server as server_mod

        for manager in list(server_mod._MANAGERS):
            add(manager)
        return found

    def _has_managed(self, job: _Job | None = None) -> bool:
        if job is not None and getattr(job, "chat", None) is not None:
            manager = getattr(job.chat, "manager", None)
            if manager is not None and manager.resident_rows():
                return True
        for manager in self._managers():
            if manager.resident_rows():
                return True
        return False

    def _mark_owned(self, job: _Job) -> None:
        if job.engine != "ollama" or _host_owned():
            return
        self.owned[job.model] = time.monotonic()
        self.owned.move_to_end(job.model)
        self.resident.add(job.model)

    def _broken(self, job: _Job, exc: BaseException) -> None:
        if job.engine == "llamacpp" or self._has_managed(job):
            self._fail(job, RuntimeLoadFailed("llama-load-failed"))
            return
        _settle(job, ("broken", type(exc).__name__))

    def _fail(self, job: _Job, exc: QueueBusy) -> None:
        plain = getattr(exc, "plain", None)
        code = getattr(exc, "code", "")
        if plain:
            self.notice = plain
        elif code:
            self._set_notice(str(code))
        if isinstance(exc, ResidencyUnknown):
            self.residency_unknown = True
        _settle(job, ("job", exc))
        self._emit()

    def _unknown(self, code: str) -> None:
        self.residency_unknown = True
        self._set_notice(code)

    def _set_notice(self, code: str) -> None:
        from core.runtime.messages import plain_message

        self.notice = plain_message(code)

    def _clear_notice(self) -> None:
        if self.notice is None:
            return
        self.notice = None
        self._emit()

    def _clear_settled(self, outcome: tuple) -> None:
        if outcome and outcome[0] in ("ok", "job", "timeout"):
            self._clear_notice()

    def _plan_llama(self, needed, job: _Job, rows, uses, view, budget):
        """Plan a llama swap that keeps ``chat.alias``.

        That alias is the server this job launches. ``resident_key`` stays a
        label on the job for status and logs.
        """
        from core.runtime.swap import plan_llama_job

        chat = getattr(job, "chat", None)
        alias = str(getattr(chat, "alias", "") or "")
        return plan_llama_job(needed, rows, uses, view, budget, keep_alias=alias)

    def _end_marked(self, job: _Job) -> None:
        """Drop one in-flight mark. Synchronous, so cancellation cannot skip it."""
        if not job.server_marked:
            return
        chat = getattr(job, "chat", None)
        alias = str(getattr(chat, "alias", "") or "")
        manager = getattr(chat, "manager", None) if chat is not None else None
        if manager is None:
            manager = self._manager_for(job)
        job.server_marked = False
        if manager is not None and alias:
            manager.end_call_locked(alias)

    def _ahold(self, job: _Job, wait: float):
        from core.runtime.lockguard import ahold_chat, ahold_media

        name = str(job.resident_key or job.model or "chat")
        if job.priority == "media":
            return ahold_media(name, wait)
        return ahold_chat(name, wait)

    def _arm_yield(self) -> None:
        from core.gpu_lock import yield_point

        try:
            paused = bool(yield_point())
        except Exception:
            return
        if paused:
            self._yield_wait = float(self.preempt_yield_s)

    async def _pause(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, float(seconds)))

    async def _publish(self, manager) -> None:
        if manager is None:
            return
        try:
            from core.runtime.residency import amutate

            async with amutate():
                await manager.apublish_locked()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._log("resident publish failed")

    def _emit(self) -> None:
        status = self.status()
        for fn in list(self.listeners):
            try:
                fn(status)
            except Exception:
                pass
        try:
            from core.gui_bridge import emit

            emit("gpu_queue", status)
        except Exception:
            pass

    def _log(self, line: str) -> None:
        dprint(f"[gpu] {line}")
        try:
            from core.gui_bridge import log

            log(line, channel="gpu")
        except Exception:
            pass


def _share_extra() -> float:
    """Extra prepare time for waiting on another app (core.gpu_share): the hand-off plus the ask."""
    try:
        from core import gpu_share

        if not gpu_share.enabled():
            return 0.0
        return float(gpu_share.handoff_s()) + float(gpu_share.wait_s())
    except Exception:
        return 0.0


def _positive(value) -> bool:
    try:
        return int(value or 0) > 0
    except (TypeError, ValueError):
        return False


def _known(uses, name: str):
    for item in uses:
        if item.name == name and item.nbytes:
            return int(item.nbytes)
    return None


def _settle(job: _Job, outcome: tuple) -> None:
    if job.future is not None and not job.future.done():
        job.future.set_result(outcome)


def _gb(nbytes) -> str:
    try:
        return f"{int(nbytes or 0) / (1024 ** 3):.1f} GB"
    except (TypeError, ValueError):
        return "an unknown amount"


def _short(model: str) -> str:
    return norm(model).rsplit("/", 1)[-1][:60]


# --- Ollama HTTP (local only) -------------------------------------------------------------------

def _local_base(base: str) -> str:
    """Always an IP literal: no DNS, so no executor thread, for this PC's Ollama."""
    return base_of(base)


def _refused(exc: BaseException) -> bool:
    """True when nothing is listening. That is an empty card, not an unknown one."""
    if isinstance(exc, (ConnectionRefusedError, ConnectionAbortedError)):
        return True
    name = type(exc).__name__
    if name in ("ClientConnectorError", "ClientOSError"):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc and _refused(cause):
        return True
    return False


async def _http_ps(base: str):
    import aiohttp

    base = _local_base(base)

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=PS_TIMEOUT_S)) as session:
            async with session.get(base + "/api/ps") as resp:
                if resp.status != 200:
                    return None
                try:
                    data = await resp.json(content_type=None)
                except Exception:
                    return None
    except Exception as exc:
        if _refused(exc):
            return []
        return None
    if not isinstance(data, dict):
        return None
    models = data.get("models")
    if models is None:
        models = []
    if not isinstance(models, list):
        return None
    rows = []
    for item in models:
        if not isinstance(item, dict):
            return None
        name = str(item.get("name") or item.get("model") or "")
        if item.get("size_vram"):
            size = item.get("size_vram")
        elif item.get("size"):
            size = item.get("size")
        else:
            size = None
        rows.append((name, size))
    return rows


async def _http_unload(base: str, name: str) -> None:
    import aiohttp

    base = _local_base(base)

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.post(base + "/api/chat", json={"model": name, "messages": [], "keep_alive": 0}):
                pass
    except Exception:
        pass


async def _http_tag_size(base: str, model: str) -> int | None:
    import aiohttp

    base = _local_base(base)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=PS_TIMEOUT_S)) as session:
        async with session.get(base + "/api/tags") as resp:
            data = await resp.json(content_type=None)
    for item in (data or {}).get("models") or []:
        if norm(item.get("name") or item.get("model") or "") == model:
            return int(item.get("size") or 0) or None
    return None


# --- the one queue ------------------------------------------------------------------------------

_QUEUE: LocalQueue | None = None


def get_queue() -> LocalQueue:
    global _QUEUE
    if _QUEUE is None:
        _QUEUE = LocalQueue()
    return _QUEUE


def reset_queue() -> None:
    global _QUEUE
    _QUEUE = None


def enabled() -> bool:
    return (os.environ.get("ECHE_LOCAL_QUEUE") or "").strip().lower() not in ("0", "off", "false", "no")


async def run_local(url: str, model: str, fn: Callable[[], Awaitable], *, label: str = "chat",
                    run_timeout: float = RUN_TIMEOUT_S, engine: str = "ollama", footprint_bytes=None,
                    resident_key: str | None = None, priority: str = "chat", chat=None):
    """Queue `fn` when this call should take the local GPU queue.

    Ollama is queued only when `url` is this PC. llama.cpp is queued whenever
    the queue is on. Its server URL is not an Ollama base: `/api/ps` goes to
    ``OLLAMA_BASE``.
    ``ECHE_LOCAL_QUEUE=off`` runs directly, with no queue and no lock.
    ``engine="llamacpp"`` needs ``chat``. ``priority="safety"`` is rejected.
    """
    priority = effective_priority(priority)
    label = effective_label(label)
    if priority == "safety":
        raise ValueError("the queue does not run safety work")
    if priority not in _PRIORITIES:
        raise ValueError("priority must be chat, media, or summary")
    if str(engine or "ollama") not in ("ollama", "llamacpp"):
        raise ValueError("engine must be ollama or llamacpp")
    if str(engine) == "llamacpp":
        if chat is None:
            raise ValueError("llamacpp job needs a chat handle")
        key = resident_key or getattr(chat, "alias", "")
        size = footprint_bytes if footprint_bytes is not None else getattr(chat, "nbytes", 0)
        try:
            size = int(size or 0)
        except (TypeError, ValueError):
            size = 0
        if not key or size <= 0:
            if not key:
                raise ValueError("llamacpp job needs a chat handle")
            raise ResidencyUnknown("residency-unknown")
    from core.wait_clock import on_start

    fn = on_start(fn)  # the reply's clock reaction goes when this job really starts
    if not enabled() or (str(engine) != "llamacpp" and not is_local(url)):
        return await fn()
    base = OLLAMA_BASE if str(engine) == "llamacpp" else base_of(url)
    return await get_queue().run(
        model, fn, base=base, label=label, run_timeout=run_timeout, engine=engine,
        footprint_bytes=footprint_bytes, resident_key=resident_key, priority=priority, chat=chat,
    )
