# core/scheduler_client.py
"""Phase 1 client for Waerhouse Scheduler Protocol v1.

Contract: sevinOG/waerhouse-dev ``wh-sched-contract`` at ``3a3eed5``
(``docs/SCHEDULER_PROTOCOL.md``, ``docs/scheduler_protocol_v1.json``).
Broker reference: ``wh-sched-broker`` at ``5c2076d``.

Transport is Waerhouse's aiohttp server (default ``:7488``) under ``/api/v1``,
Bearer auth. Events arrive over SSE at ``/api/v1/events``, with long-poll
``/api/v1/events/poll`` as fallback. Queued jobs return HTTP 202.

When no scheduler URL is set, this adapter falls back to a local in-process
scheduler that emits the same event envelopes. The Bearer token is never logged.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import time
import uuid
from typing import Any, Awaitable, Callable

from core.debuglog import dprint
from core.error_codes import ErrorCode, from_exception, reply_for, retryable
from core.turn_origin import current_channel_hint

PROTOCOL_V = 1
CLIENT_ID = "eche"
CLIENT_KIND = "eche"
ENV_URL = "ECHE_SCHEDULER_URL"
ENV_TOKEN = "ECHE_SCHEDULER_TOKEN"
DEFAULT_PORT = 7488
CAPABILITIES = ["gpu", "cpu", "clear-idle-weights", "wait-timers"]

_seq = itertools.count(1)
_local_seq = itertools.count(1)
_transport: "SchedulerTransport | None" = None
_listeners: list[Callable[[dict], None]] = []
_local_jobs: dict[str, "LocalJob"] = {}
_http: "HttpTransport | None" = None
_session_info: dict = {}
_event_task: asyncio.Task | None = None
_job_waits: dict[str, asyncio.Queue] = {}
_held: dict[str, "HeldSlot"] = {}
_bot = None


class SchedulerError(RuntimeError):
    def __init__(self, code: str, message: str = "", *, retryable: bool = False, job_id: str = ""):
        parsed = str(code or ErrorCode.INTERNAL_ERROR.value)
        self.code = parsed
        self.retryable = bool(retryable if retryable is not None else retryable_code(parsed))
        self.job_id = str(job_id or "")
        super().__init__(message or reply_for(self.code) or self.code)


class SchedulerTransport:
    """Injectable HTTP stand-in. Tests replace this. Never logs the token."""

    async def request(self, method: str, path: str, *, json_body: dict | None = None,
                      query: dict | None = None) -> tuple[int, dict]:
        raise NotImplementedError

    async def events(self, *, since: int = 0):
        raise NotImplementedError
        yield  # pragma: no cover

    async def close(self) -> None:
        return None


def set_transport(transport: SchedulerTransport | None) -> None:
    global _transport
    _transport = transport


def set_bot(bot) -> None:
    global _bot
    _bot = bot
    try:
        from core.wait_notice import set_bot as set_notice_bot

        set_notice_bot(bot)
    except Exception:
        pass


def reset_for_tests() -> None:
    global _transport, _seq, _local_seq, _http, _event_task, _session_info, _bot
    _transport = None
    _http = None
    _session_info = {}
    _bot = None
    _listeners.clear()
    _local_jobs.clear()
    _job_waits.clear()
    for slot in list(_held.values()):
        task = getattr(slot, "heartbeat_task", None)
        if task is not None and not task.done():
            task.cancel()
    _held.clear()
    if _event_task is not None and not _event_task.done():
        _event_task.cancel()
    _event_task = None
    _seq = itertools.count(1)
    _local_seq = itertools.count(1)


async def shutdown_for_tests() -> None:
    """Cancel background broker tasks so a test loop can finish."""
    task = _event_task
    reset_for_tests()
    pending = []
    if task is not None:
        pending.append(task)
    if pending:
        await asyncio.wait(pending, timeout=1.0)


def broker_url() -> str:
    return (os.environ.get(ENV_URL) or "").strip().rstrip("/")


def waerhouse_configured() -> bool:
    return bool(broker_url())


def _token() -> str:
    return (os.environ.get(ENV_TOKEN) or "").strip()


def _redact(text: str) -> str:
    token = _token()
    out = str(text or "")
    if token:
        out = out.replace(token, "[redacted]")
    return out.replace("Bearer ", "Bearer [redacted] ") if "Bearer " in out and token else out


def new_req_id() -> str:
    return f"eche-{next(_seq)}-{uuid.uuid4().hex[:12]}"


def _priority_int(priority: str | int | None) -> int:
    if isinstance(priority, int):
        return max(-10, min(10, priority))
    name = str(priority or "chat")
    return {"chat": 5, "media": 0, "summary": -5, "asset": 2}.get(name, 0)


def register_request(*, resident_models: list | None = None, pid: int | None = None,
                     host: str | None = None) -> dict:
    body = {
        "client_id": CLIENT_ID,
        "kind": CLIENT_KIND,
        "protocol_version": PROTOCOL_V,
        "capabilities": list(CAPABILITIES),
        "pid": int(pid if pid is not None else os.getpid()),
        "host": host,
        "resident_models": list(resident_models or []),
    }
    return body


def job_submit_request(*, resource: str = "gpu", model: str = "", estimated_vram_bytes: int | None = None,
                       priority: str | int = "chat", label: str = "", max_wait_s: float | None = None,
                       channel_hint: dict | None = None, idempotency_key: str | None = None) -> dict:
    body = {
        "client_id": CLIENT_ID,
        "resource": "cpu" if str(resource) == "cpu" else "gpu",
        "model": str(model or ""),
        "priority": _priority_int(priority),
        "label": str(label or "")[:200],
    }
    if estimated_vram_bytes is not None:
        try:
            body["estimated_vram_bytes"] = max(0, int(estimated_vram_bytes))
        except (TypeError, ValueError):
            pass
    # Protocol: 0 means wait indefinitely. Omitted would use the broker's 600 s policy.
    body["max_wait_s"] = 0.0 if max_wait_s is None else float(max_wait_s)
    hint = channel_hint if channel_hint is not None else current_channel_hint()
    if hint:
        body["channel_hint"] = dict(hint)
    if idempotency_key:
        body["idempotency_key"] = str(idempotency_key)[:128]
    return body


def job_ack_request(*, lease_id: str, vram_used_bytes: int | None = None) -> dict:
    body = {"client_id": CLIENT_ID, "lease_id": str(lease_id)}
    if vram_used_bytes is not None:
        body["vram_used_bytes"] = int(vram_used_bytes)
    return body


def job_heartbeat_request(*, lease_id: str, state: str = "running", progress_pct=None,
                          eta_remaining_s=None, vram_used_bytes=None) -> dict:
    body = {"client_id": CLIENT_ID, "lease_id": str(lease_id), "state": str(state or "running")}
    if progress_pct is not None:
        body["progress_pct"] = float(progress_pct)
    if eta_remaining_s is not None:
        body["eta_remaining_s"] = float(eta_remaining_s)
    if vram_used_bytes is not None:
        body["vram_used_bytes"] = int(vram_used_bytes)
    return body


def job_release_request(*, lease_id: str, outcome: str = "completed", error_code: str | None = None,
                        detail: str = "", duration_s: float | None = None) -> dict:
    body = {
        "client_id": CLIENT_ID,
        "lease_id": str(lease_id),
        "outcome": "failed" if outcome == "failed" else "completed",
        "error_code": error_code,
        "detail": str(detail or ""),
    }
    if duration_s is not None:
        body["duration_s"] = float(duration_s)
    return body


def job_cancel_request() -> dict:
    return {"client_id": CLIENT_ID}


def clear_idle_weights_ack_request(*, status: str, freed_vram_bytes: int = 0,
                                   unloaded_models: list | None = None, error_code: str | None = None,
                                   detail: str = "", retry_after_s: float | None = None) -> dict:
    body = {
        "client_id": CLIENT_ID,
        "status": str(status),
        "freed_vram_bytes": int(freed_vram_bytes or 0),
        "unloaded_models": list(unloaded_models or []),
        "error_code": error_code,
        "detail": str(detail or ""),
    }
    if retry_after_s is not None:
        body["retry_after_s"] = float(retry_after_s)
    return body


def event_envelope(*, event: str, data: dict, seq: int | None = None, ts: float | None = None) -> dict:
    return {
        "seq": int(seq if seq is not None else next(_local_seq)),
        "event": str(event),
        "ts": float(time.time() if ts is None else ts),
        "data": dict(data or {}),
    }


def retryable_code(code: str) -> bool:
    return retryable(code)


def on_event(fn: Callable[[dict], None]) -> None:
    _listeners.append(fn)


def emit_event(event: dict) -> None:
    kind = str((event or {}).get("event") or (event or {}).get("type") or "")
    data = event.get("data") if isinstance(event.get("data"), dict) else event
    if kind in ("job.queued", "job.wait_timer", "queued"):
        try:
            from core.wait_notice import note_wait_timer

            note_wait_timer(data if isinstance(data, dict) else {})
        except Exception:
            pass
    elif kind in ("job.granted", "job.started", "started"):
        # The queue picked the job up, but the model may still be loading.
        # The notice comes down when the model call itself starts
        # (wait_clock.on_start) or when the turn ends.
        pass
    for fn in list(_listeners):
        try:
            fn(event)
        except Exception:
            pass
    job_id = ""
    if isinstance(data, dict):
        job_id = str(data.get("job_id") or "")
    waiter = _job_waits.get(job_id)
    if waiter is not None:
        try:
            waiter.put_nowait(event)
        except Exception:
            pass
    try:
        from core.gui_bridge import emit

        safe = {k: event[k] for k in event if k != "token"}
        emit("scheduler", safe)
    except Exception:
        pass


def handle_clear_idle_weights(reason: str = "", deadline_s: float | None = None,
                              command: dict | None = None) -> dict:
    """Unload idle servers this process started. Refuse while a call runs.

    Maps to ``ServerManager.yield_idle``. Never stops a server mid-request.
    Returns a protocol v1 command-ack body.
    """
    from core.runtime.manager import peek_manager
    from core.runtime import server as server_mod

    managers = []
    seen = set()

    def add(manager):
        if manager is None or id(manager) in seen:
            return
        seen.add(id(manager))
        managers.append(manager)

    add(peek_manager())
    for manager in list(getattr(server_mod, "_MANAGERS", ())):
        add(manager)

    busy = False
    held = 0
    names = []
    for manager in managers:
        try:
            if int(manager.share_inflight() or 0) > 0:
                busy = True
        except Exception:
            busy = True
        try:
            for row in manager.resident_rows():
                held += int(getattr(row, "nbytes", 0) or 0)
                alias = str(getattr(row, "alias", "") or getattr(row, "model", "") or "")
                if alias:
                    names.append(alias)
                if getattr(row, "in_flight", False) or getattr(row, "loading", False):
                    busy = True
        except Exception:
            pass
    try:
        from core.local_queue import get_queue

        if int(get_queue().inflight or 0) > 0:
            busy = True
    except Exception:
        pass

    if busy:
        dprint("[scheduler] clear_idle_weights refused: a call is running")
        return clear_idle_weights_ack_request(
            status="busy", freed_vram_bytes=0, detail="A call is running.", retry_after_s=5.0,
        )

    cmd = command if isinstance(command, dict) else {}
    try:
        min_residency = float(cmd.get("min_residency_s") if cmd.get("min_residency_s") is not None else 0)
    except (TypeError, ValueError):
        min_residency = 0.0
    try:
        grace = float(cmd.get("grace_s") if cmd.get("grace_s") is not None else 0)
    except (TypeError, ValueError):
        grace = 0.0
    hold_s = max(0.0, min_residency) + max(0.0, grace)
    if hold_s > 0:
        youngest = None
        for manager in managers:
            clock = getattr(manager, "clock", None)
            now = float(clock()) if callable(clock) else time.monotonic()
            try:
                for row in manager.resident_rows():
                    since = getattr(row, "since", None)
                    if since is None:
                        continue
                    age = now - float(since)
                    youngest = age if youngest is None else min(youngest, age)
            except Exception:
                pass
        waited = 0.0
        try:
            if cmd.get("wait_s") is not None:
                waited = float(cmd.get("wait_s") or 0)
        except (TypeError, ValueError):
            waited = 0.0
        # Protocol: honor min_residency_s / grace_s unless the waiting job
        # has already exceeded fair_wait_s (default 30 s).
        fair_wait = 30.0
        if youngest is not None and youngest < hold_s and waited < fair_wait:
            retry = max(0.1, hold_s - youngest)
            dprint("[scheduler] clear_idle_weights deferred: model still inside min residency")
            return clear_idle_weights_ack_request(
                status="deferred",
                freed_vram_bytes=0,
                detail="Idle weights are still inside the minimum residency window.",
                retry_after_s=retry,
            )

    # Keep the chat model resident between messages. A clear request that
    # arrives while this process used its model recently (within the idle
    # unload window) is deferred, unless the waiting job already waited out
    # the fair-wait time: that is real GPU contention.
    try:
        from core import gpu_share

        idle_limit = float(gpu_share.idle_unload_s())
        since_use = float(gpu_share.idle_for())
        fair = float(gpu_share.fair_wait_s())
    except Exception:
        idle_limit, since_use, fair = 0.0, 0.0, 30.0
    waited = 0.0
    try:
        if cmd.get("wait_s") is not None:
            waited = float(cmd.get("wait_s") or 0)
    except (TypeError, ValueError):
        waited = 0.0
    if idle_limit > 0 and 0.0 < since_use < idle_limit and waited < fair:
        retry = max(0.1, min(idle_limit - since_use, max(0.1, fair - waited)))
        dprint("[scheduler] clear_idle_weights deferred: model was used recently and no job waited out the fair wait")
        return clear_idle_weights_ack_request(
            status="deferred",
            freed_vram_bytes=0,
            detail="The model was used recently; it stays loaded unless another job waits for the GPU.",
            retry_after_s=retry,
        )

    stopped_any = False
    why = str(reason or (command or {}).get("reason") or "clear_idle_weights")
    failed = False
    for manager in managers:
        try:
            stopped_any = bool(manager.yield_idle(why)) or stopped_any
        except Exception as exc:
            failed = True
            dprint(f"[scheduler] yield_idle failed: {type(exc).__name__}")
    left = 0
    left_names = []
    for manager in managers:
        try:
            for row in manager.resident_rows():
                left += int(getattr(row, "nbytes", 0) or 0)
                alias = str(getattr(row, "alias", "") or "")
                if alias:
                    left_names.append(alias)
        except Exception:
            pass
    unloaded = [name for name in names if name not in left_names]
    freed = max(0, int(held - left))
    if failed and not stopped_any:
        return clear_idle_weights_ack_request(
            status="failed",
            freed_vram_bytes=0,
            error_code=ErrorCode.IDLE_UNLOAD_FAILED.value,
            detail="Idle model unload failed.",
        )
    dprint(f"[scheduler] clear_idle_weights unloaded={bool(stopped_any)} freed_vram_bytes={freed if stopped_any else 0}")
    return clear_idle_weights_ack_request(
        status="ok",
        freed_vram_bytes=freed if stopped_any else 0,
        unloaded_models=unloaded if stopped_any else [],
        detail="Unloaded idle servers." if stopped_any else "No idle weights to unload.",
    )


def handle_incoming(message: dict) -> dict | None:
    """Handle one broker event that is not a job-state wait."""
    if not isinstance(message, dict):
        return None
    kind = str(message.get("event") or message.get("type") or "")
    data = message.get("data") if isinstance(message.get("data"), dict) else message
    if kind in ("command.clear_idle_weights", "clear_idle_weights"):
        return handle_clear_idle_weights(
            reason=str((data or {}).get("reason") or ""),
            command=data if isinstance(data, dict) else None,
        )
    return None


class LocalJob:
    def __init__(self, job_id: str, client_req_id: str):
        self.job_id = job_id
        self.client_req_id = client_req_id
        self.cancelled = False
        self.task: asyncio.Task | None = None


class HeldSlot:
    def __init__(self, job_id: str, lease_id: str, record: dict):
        self.job_id = job_id
        self.lease_id = lease_id
        self.record = record
        self.started = time.monotonic()
        self.heartbeat_task: asyncio.Task | None = None


class LocalScheduler:
    """In-process fallback: same v1 event envelopes, work stays in this process."""

    async def submit(self, fn: Callable[[], Awaitable], *, kind: str = "chat",
                     priority: str = "chat", estimated_vram_bytes: int | None = None,
                     model: str = "", label: str = "") -> Any:
        req = job_submit_request(
            resource=KIND_RESOURCE.get(str(kind or "chat"), "gpu"),
            model=model,
            estimated_vram_bytes=estimated_vram_bytes,
            priority=priority,
            label=label or kind,
        )
        job_id = f"local-{new_req_id()}"
        job = LocalJob(job_id, req.get("idempotency_key") or job_id)
        _local_jobs[job_id] = job
        hint = req.get("channel_hint")
        emit_event(event_envelope(event="job.queued", data={
            "job_id": job_id, "client_id": CLIENT_ID, "model": req.get("model") or "",
            "resource": req["resource"], "state": "queued", "position": 1, "wait_s": 0.0,
            "eta_s": 0.0, "channel_hint": hint,
        }))
        if job.cancelled:
            emit_event(event_envelope(event="job.failed", data={
                "job_id": job_id, "client_id": CLIENT_ID, "model": req.get("model") or "",
                "resource": req["resource"], "error_code": ErrorCode.CLIENT_DISCONNECTED.value,
                "detail": "cancelled", "channel_hint": hint,
            }))
            raise SchedulerError(ErrorCode.CLIENT_DISCONNECTED.value, job_id=job_id)
        emit_event(event_envelope(event="job.started", data={
            "job_id": job_id, "client_id": CLIENT_ID, "model": req.get("model") or "",
            "resource": req["resource"], "lease_id": f"lease-{job_id}",
        }))
        try:
            result = await fn()
        except asyncio.CancelledError:
            job.cancelled = True
            raise
        except Exception as exc:
            code = from_exception(exc)
            code_s = code.value if code is not None else ErrorCode.LLAMA_LOAD_FAILED.value
            emit_event(event_envelope(event="job.failed", data={
                "job_id": job_id, "client_id": CLIENT_ID, "model": req.get("model") or "",
                "resource": req["resource"], "error_code": code_s,
                "detail": reply_for(code_s), "channel_hint": hint,
            }))
            raise
        else:
            emit_event(event_envelope(event="job.released", data={
                "job_id": job_id, "client_id": CLIENT_ID, "model": req.get("model") or "",
                "resource": req["resource"], "outcome": "completed", "duration_s": 0.0,
            }))
            return result
        finally:
            _local_jobs.pop(job_id, None)

    async def cancel(self, job_id: str, *, user_stop: bool = False) -> None:
        if not user_stop:
            return
        job = _local_jobs.get(str(job_id))
        if job is None:
            try:
                from core.local_queue import get_queue

                get_queue().cancel_waiting(user_stop=True)
            except Exception:
                pass
            return
        job.cancelled = True
        if job.task is not None and not job.task.done():
            job.task.cancel()
        try:
            from core.local_queue import get_queue

            get_queue().cancel_waiting(user_stop=True)
        except Exception:
            pass


_LOCAL = LocalScheduler()


def local_scheduler() -> LocalScheduler:
    return _LOCAL


class HttpTransport(SchedulerTransport):
    """aiohttp client for the broker. Authorization is never logged."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self._session = None

    async def _session_get(self):
        import aiohttp

        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=70)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"}
        token = _token()
        if token:
            headers["Authorization"] = "Bearer " + token
        return headers

    async def request(self, method: str, path: str, *, json_body: dict | None = None,
                      query: dict | None = None) -> tuple[int, dict]:
        session = await self._session_get()
        url = self.base + path
        try:
            async with session.request(
                method, url, json=json_body, params=query, headers=self._headers(),
            ) as resp:
                try:
                    payload = await resp.json(content_type=None)
                except Exception:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                return int(resp.status), payload
        except Exception as exc:
            dprint(f"[scheduler] HTTP {method} {path} failed: {type(exc).__name__}")
            raise SchedulerError(ErrorCode.BROKER_SHUTTING_DOWN.value, retryable=True) from None

    async def events(self, *, since: int = 0):
        session = await self._session_get()
        url = self.base + "/api/v1/events"
        query = {"client_id": CLIENT_ID, "topics": "jobs,commands", "since": str(int(since or 0))}
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        try:
            async with session.get(url, params=query, headers=headers) as resp:
                if resp.status == 401:
                    raise SchedulerError(ErrorCode.UNAUTHORIZED.value)
                if resp.status >= 400:
                    raise SchedulerError(ErrorCode.INTERNAL_ERROR.value)
                buf = ""
                async for chunk in resp.content:
                    buf += chunk.decode("utf-8", "replace")
                    while "\n\n" in buf:
                        frame, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse(frame)
                        if parsed is not None:
                            yield parsed
        except SchedulerError:
            raise
        except Exception as exc:
            dprint(f"[scheduler] SSE failed: {type(exc).__name__}")
            raise

    async def poll(self, *, since: int = 0, timeout_s: float = 25.0) -> dict:
        status, payload = await self.request(
            "GET",
            "/api/v1/events/poll",
            query={
                "client_id": CLIENT_ID,
                "since": str(int(since or 0)),
                "timeout_s": str(timeout_s),
                "topics": "jobs,commands",
            },
        )
        if status == 401:
            raise SchedulerError(ErrorCode.UNAUTHORIZED.value)
        return payload if isinstance(payload, dict) else {"events": [], "last_seq": since}

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


def _parse_sse(frame: str) -> dict | None:
    data_lines = []
    for line in str(frame or "").splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if not data_lines:
        return None
    try:
        payload = json.loads("\n".join(data_lines))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _active_transport() -> SchedulerTransport | None:
    if _transport is not None:
        return _transport
    url = broker_url()
    if not url:
        return None
    global _http
    if _http is None or getattr(_http, "base", "") != url:
        _http = HttpTransport(url)
    return _http


async def _call(method: str, path: str, *, json_body: dict | None = None,
                query: dict | None = None) -> tuple[int, dict]:
    transport = _active_transport()
    if transport is None:
        raise SchedulerError(ErrorCode.BROKER_SHUTTING_DOWN.value)
    return await transport.request(method, path, json_body=json_body, query=query)


async def ensure_registered() -> dict:
    global _session_info
    if not waerhouse_configured() and _transport is None:
        return {}
    if _session_info.get("session_id"):
        return _session_info
    status, payload = await _call("POST", "/api/v1/clients/register", json_body=register_request())
    if status == 401:
        raise SchedulerError(ErrorCode.UNAUTHORIZED.value)
    if status >= 400:
        code = str(payload.get("error") or ErrorCode.INTERNAL_ERROR.value)
        raise SchedulerError(code, str(payload.get("detail") or ""), retryable=bool(payload.get("retryable")))
    _session_info = dict(payload)
    _start_event_loop()
    return _session_info


def _start_event_loop() -> None:
    global _event_task
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _event_task is not None and not _event_task.done():
        return
    _event_task = loop.create_task(_event_pump(), name="eche-scheduler-events")


async def _event_pump() -> None:
    since = 0
    while waerhouse_configured() or _transport is not None:
        transport = _active_transport()
        if transport is None:
            return
        try:
            async for env in transport.events(since=since):
                since = max(since, int(env.get("seq") or since))
                await _dispatch(env)
            continue
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        try:
            poll = getattr(transport, "poll", None)
            if poll is None:
                await asyncio.sleep(1.0)
                continue
            payload = await poll(since=since)
            for env in list(payload.get("events") or []):
                since = max(since, int(env.get("seq") or since))
                await _dispatch(env)
            since = max(since, int(payload.get("last_seq") or since))
            # Instant fake transports must still yield, or the loop starves.
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            dprint(f"[scheduler] event poll failed: {type(exc).__name__}")
            await asyncio.sleep(1.0)


async def _dispatch(env: dict) -> None:
    emit_event(env)
    kind = str(env.get("event") or "")
    data = env.get("data") if isinstance(env.get("data"), dict) else {}
    if kind == "command.clear_idle_weights":
        ack = handle_clear_idle_weights(reason=str(data.get("reason") or ""), command=data)
        command_id = str(data.get("command_id") or "")
        if command_id:
            try:
                await _call("POST", f"/api/v1/commands/{command_id}/ack", json_body=ack)
            except Exception as exc:
                dprint(f"[scheduler] command ack failed: {type(exc).__name__}")


async def acquire_slot(*, model: str = "", estimated_vram_bytes: int | None = None,
                       priority: str = "chat", label: str = "chat",
                       max_wait_s: float | None = None, resource: str = "gpu") -> HeldSlot | None:
    """Ask the broker for a slot. None means standalone / broker unreachable: use the local queue."""
    if not waerhouse_configured() and _transport is None:
        return None
    try:
        await ensure_registered()
    except SchedulerError:
        dprint("[scheduler] broker register failed; using the local queue")
        return None
    except Exception:
        dprint("[scheduler] broker unreachable; using the local queue")
        return None
    body = job_submit_request(
        resource=resource,
        model=model,
        estimated_vram_bytes=estimated_vram_bytes,
        priority=priority,
        label=label,
        max_wait_s=max_wait_s,
        idempotency_key=new_req_id(),
    )
    try:
        status, record = await _call("POST", "/api/v1/jobs", json_body=body)
    except Exception:
        dprint("[scheduler] job submit failed; using the local queue")
        return None
    if status == 401:
        raise SchedulerError(ErrorCode.UNAUTHORIZED.value)
    if status >= 400:
        code = str(record.get("error") or ErrorCode.INTERNAL_ERROR.value)
        raise SchedulerError(code, str(record.get("detail") or ""), retryable=bool(record.get("retryable")))
    job_id = str(record.get("job_id") or "")
    if not job_id:
        return None
    queue: asyncio.Queue = asyncio.Queue()
    _job_waits[job_id] = queue
    try:
        if status == 202 or str(record.get("state") or "") == "queued":
            emit_event(event_envelope(event="job.queued", data={
                "job_id": job_id,
                "client_id": CLIENT_ID,
                "model": record.get("model") or model,
                "resource": record.get("resource") or resource,
                "state": "queued",
                "position": int(record.get("position") or 1),
                "wait_s": float(record.get("wait_s") or 0),
                "eta_s": record.get("eta_s"),
                "channel_hint": record.get("channel_hint") or body.get("channel_hint"),
            }))
            record = await _wait_for_grant(job_id, queue, record)
        lease_id = str(record.get("lease_id") or "")
        if not lease_id:
            raise SchedulerError(ErrorCode.INVALID_STATE_TRANSITION.value, job_id=job_id)
        ack_status, acked = await _call(
            "POST", f"/api/v1/jobs/{job_id}/ack", json_body=job_ack_request(lease_id=lease_id),
        )
        if ack_status >= 400:
            code = str(acked.get("error") or ErrorCode.INTERNAL_ERROR.value)
            raise SchedulerError(code, str(acked.get("detail") or ""), job_id=job_id)
        slot = HeldSlot(job_id, lease_id, acked or record)
        _held[job_id] = slot
        interval = float(_session_info.get("heartbeat_interval_s") or 10.0)
        slot.heartbeat_task = asyncio.get_running_loop().create_task(
            _heartbeat_loop(slot, interval), name=f"eche-sched-hb-{job_id}",
        )
        emit_event(event_envelope(event="job.started", data={
            "job_id": job_id, "client_id": CLIENT_ID, "model": model, "resource": resource,
            "lease_id": lease_id,
        }))
        return slot
    finally:
        _job_waits.pop(job_id, None)


async def _wait_for_grant(job_id: str, queue: asyncio.Queue, record: dict) -> dict:
    deadline = None
    max_wait = record.get("max_wait_s")
    try:
        if max_wait is not None and float(max_wait) > 0:
            deadline = time.monotonic() + float(max_wait)
    except (TypeError, ValueError):
        deadline = None
    while True:
        timeout = 5.0
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise SchedulerError(ErrorCode.QUEUE_TIMEOUT.value, job_id=job_id, retryable=True)
            timeout = min(timeout, max(0.05, left))
        try:
            env = await asyncio.wait_for(queue.get(), timeout=min(timeout, 0.2))
        except asyncio.TimeoutError:
            transport = _active_transport()
            poll = getattr(transport, "poll", None) if transport is not None else None
            if poll is not None:
                try:
                    payload = await poll(since=0, timeout_s=0.2)
                    for item in list(payload.get("events") or []):
                        await _dispatch(item)
                except Exception:
                    pass
            status, latest = await _call("GET", f"/api/v1/jobs/{job_id}")
            if status == 200:
                state = str(latest.get("state") or "")
                if state in ("granted", "running"):
                    return latest
                if state in ("failed", "expired", "cancelled"):
                    code = str(latest.get("error_code") or ErrorCode.QUEUE_TIMEOUT.value)
                    raise SchedulerError(code, job_id=job_id)
            continue
        kind = str(env.get("event") or "")
        data = env.get("data") if isinstance(env.get("data"), dict) else {}
        if str(data.get("job_id") or "") != job_id:
            continue
        if kind in ("job.queued", "job.wait_timer"):
            continue
        if kind == "job.granted":
            merged = dict(record)
            merged.update(data)
            return merged
        if kind == "job.failed":
            code = str(data.get("error_code") or ErrorCode.INTERNAL_ERROR.value)
            raise SchedulerError(code, str(data.get("detail") or ""), job_id=job_id)


async def _heartbeat_loop(slot: HeldSlot, interval: float) -> None:
    pause = max(1.0, float(interval or 10.0))
    try:
        while slot.job_id in _held:
            await asyncio.sleep(pause)
            if slot.job_id not in _held:
                return
            try:
                await _call(
                    "POST",
                    f"/api/v1/jobs/{slot.job_id}/heartbeat",
                    json_body=job_heartbeat_request(lease_id=slot.lease_id, state="running"),
                )
            except Exception as exc:
                dprint(f"[scheduler] heartbeat failed: {type(exc).__name__}")
    except asyncio.CancelledError:
        return


async def release_slot(slot: HeldSlot | None, *, outcome: str = "completed",
                       error_code: str | None = None, detail: str = "") -> None:
    if slot is None:
        return
    _held.pop(slot.job_id, None)
    if slot.heartbeat_task is not None and not slot.heartbeat_task.done():
        slot.heartbeat_task.cancel()
    duration = max(0.0, time.monotonic() - slot.started)
    try:
        await _call(
            "POST",
            f"/api/v1/jobs/{slot.job_id}/release",
            json_body=job_release_request(
                lease_id=slot.lease_id, outcome=outcome, error_code=error_code,
                detail=detail, duration_s=duration,
            ),
        )
    except Exception as exc:
        dprint(f"[scheduler] release failed: {type(exc).__name__}")


async def cancel_job(job_id: str, *, user_stop: bool = False) -> None:
    """Cancel only when the user explicitly pressed Stop."""
    if not user_stop:
        return
    if waerhouse_configured() or _transport is not None:
        try:
            await _call("POST", f"/api/v1/jobs/{job_id}/cancel", json_body=job_cancel_request())
        except Exception as exc:
            dprint(f"[scheduler] cancel failed: {type(exc).__name__}")
        return
    await _LOCAL.cancel(job_id, user_stop=True)


async def submit(fn: Callable[[], Awaitable], *, kind: str = "chat", priority: str = "chat",
                 estimated_vram_bytes: int | None = None, model: str = "") -> Any:
    """Schedule work. Standalone uses the local scheduler; Waerhouse when configured."""
    if (waerhouse_configured() or _transport is not None) and kind != "local-only":
        slot = await acquire_slot(
            model=model, estimated_vram_bytes=estimated_vram_bytes, priority=priority, label=kind,
        )
        try:
            result = await fn()
        except Exception as exc:
            code = from_exception(exc)
            await release_slot(
                slot, outcome="failed",
                error_code=code.value if code is not None else ErrorCode.INTERNAL_ERROR.value,
            )
            raise
        await release_slot(slot, outcome="completed")
        return result
    return await _LOCAL.submit(
        fn, kind=kind, priority=priority, estimated_vram_bytes=estimated_vram_bytes, model=model,
    )


async def cancel(job_id: str, *, user_stop: bool = False) -> None:
    await cancel_job(job_id, user_stop=user_stop)


async def start_if_configured(bot=None) -> None:
    if bot is not None:
        set_bot(bot)
    if not waerhouse_configured() and _transport is None:
        return
    try:
        await ensure_registered()
    except Exception as exc:
        dprint(f"[scheduler] start skipped: {type(exc).__name__}")


# Back-compat names used by earlier Phase 1 drafts / local_queue event helpers.
def queued_event(*, job_id: str, client_req_id: str, position: int, eta_s: float) -> dict:
    return event_envelope(event="job.queued", data={
        "job_id": job_id, "client_id": CLIENT_ID, "client_req_id": client_req_id,
        "position": int(position), "eta_s": float(eta_s), "wait_s": 0.0,
        "channel_hint": current_channel_hint(), "model": "", "resource": "gpu", "state": "queued",
    })


def started_event(*, job_id: str, started_at: float | None = None) -> dict:
    return event_envelope(event="job.started", data={
        "job_id": job_id, "client_id": CLIENT_ID, "lease_id": f"lease-{job_id}",
        "model": "", "resource": "gpu",
    }, ts=started_at)


def done_event(*, job_id: str, result_ref: str | None = None) -> dict:
    data = {
        "job_id": job_id, "client_id": CLIENT_ID, "model": "", "resource": "gpu",
        "outcome": "completed", "duration_s": 0.0,
    }
    if result_ref:
        data["result_ref"] = str(result_ref)
    return event_envelope(event="job.released", data=data)


def error_event(*, job_id: str, code: str, message: str = "", retryable: bool | None = None) -> dict:
    parsed = str(code or ErrorCode.QUEUE_TIMEOUT.value)
    return event_envelope(event="job.failed", data={
        "job_id": job_id, "client_id": CLIENT_ID, "model": "", "resource": "gpu",
        "error_code": parsed, "detail": str(message or reply_for(parsed) or parsed),
        "channel_hint": current_channel_hint(),
    })


def origin_to_channel_hint(origin: dict | None) -> dict | None:
    """Map sketch origin fields onto protocol v1 ``channel_hint``."""
    if not isinstance(origin, dict) or not origin:
        return current_channel_hint()
    if origin.get("platform") and origin.get("channel_id"):
        return dict(origin)
    channel = origin.get("discord_channel_id") or origin.get("channel_id")
    message = origin.get("discord_message_id") or origin.get("message_id")
    thread = origin.get("discord_thread_id") or origin.get("thread_id")
    room = origin.get("room_id")
    hint: dict = {}
    if channel or message or thread:
        hint["platform"] = "discord"
        if channel:
            hint["channel_id"] = str(channel)
        if thread:
            hint["thread_id"] = str(thread)
        if message:
            hint["message_id"] = str(message)
        if origin.get("label"):
            hint["label"] = str(origin.get("label"))
    elif room:
        hint["platform"] = "waerhouse"
        hint["channel_id"] = str(room)
        hint["label"] = str(origin.get("label") or room)
    return hint or current_channel_hint()


# Eche local model work uses the GPU. The shared library maps asset/summary to
# cpu; protocol v1 does not require that mapping, and Eche's summary/asset
# paths run on the local GPU queue.
KIND_RESOURCE = {
    "chat": "gpu",
    "media": "gpu",
    "asset": "gpu",
    "summary": "gpu",
}


class Job:
    """High-level job handle, close to waerhouse.schedule_client.Job."""

    def __init__(self, client: "SchedulerClient", record: dict, *, client_req_id: str):
        self._client = client
        self.record = dict(record or {})
        self.job_id = str(self.record.get("job_id") or "")
        self.client_req_id = client_req_id
        self._queue: asyncio.Queue = asyncio.Queue()
        self._terminal: dict | None = None
        self._started = asyncio.Event()
        self.lease_id = self.record.get("lease_id")

    def _push(self, event: dict) -> None:
        if self._terminal is not None:
            return
        kind = event.get("type")
        if kind in {"done", "error"}:
            self._terminal = event
        if kind == "started":
            self._started.set()
        self._queue.put_nowait(event)

    async def events(self):
        while True:
            event = await self._queue.get()
            yield event
            if event.get("type") in {"done", "error"}:
                return

    async def wait_started(self, timeout: float | None = None) -> dict:
        await asyncio.wait_for(self._started.wait(), timeout=timeout)
        return {"type": "started", "job_id": self.job_id}

    async def cancel(self, *, user_stop: bool = False) -> None:
        await self._client.cancel(self, user_stop=user_stop)

    async def release(self, *, outcome: str = "completed", error_code: str | None = None,
                      detail: str = "") -> None:
        slot = _held.get(self.job_id)
        await release_slot(slot, outcome=outcome, error_code=error_code, detail=detail)
        self._push({"type": "done" if outcome == "completed" else "error", "job_id": self.job_id})


class SchedulerClient:
    """Eche-side client with the same sketch names as the shared library.

    Wire calls follow protocol v1. No dependency on waerhouse-dev.
    """

    def __init__(self, base_url: str = "", token: str = "", *, client_id: str = CLIENT_ID,
                 transport: SchedulerTransport | None = None):
        self.base_url = str(base_url or broker_url())
        self._token = str(token or "")
        self.client_id = client_id
        if transport is not None:
            set_transport(transport)
        self._wait_handlers = []
        self._clear_handlers = []
        self._jobs: dict[str, Job] = {}

    def __repr__(self) -> str:
        return f"SchedulerClient(base_url={self.base_url!r}, client_id={self.client_id!r})"

    def on_wait(self, handler) -> None:
        self._wait_handlers.append(handler)

    def on_clear_idle_weights(self, handler) -> None:
        self._clear_handlers.append(handler)

    async def start(self) -> dict:
        if self.base_url:
            os.environ.setdefault(ENV_URL, self.base_url)
        if self._token:
            os.environ.setdefault(ENV_TOKEN, self._token)
        on_event(self._on_wire_event)
        if waerhouse_configured() or _transport is not None:
            return await ensure_registered()
        return {}

    async def close(self) -> None:
        transport = _active_transport()
        if transport is not None:
            await transport.close()

    async def schedule(self, kind: str, origin: dict | None = None, priority: int = 0, *,
                       client_req_id: str | None = None, est_vram_mb=None, resource: str | None = None,
                       model: str = "", max_wait_s: float | None = 0, label: str = "") -> Job:
        req_id = str(client_req_id or new_req_id())
        job_kind = str(kind or "chat")
        hint = origin_to_channel_hint(origin)
        vram = None
        if est_vram_mb is not None:
            try:
                vram = int(float(est_vram_mb) * 1024 * 1024)
            except (TypeError, ValueError):
                vram = None
        if not waerhouse_configured() and _transport is None:
            record = {
                "job_id": f"local-{req_id}", "client_id": CLIENT_ID, "model": model,
                "resource": resource or KIND_RESOURCE.get(job_kind, "gpu"),
                "state": "granted", "position": 0, "wait_s": 0.0, "eta_s": 0.0,
                "enqueued_at": time.time(), "lease_id": f"lease-{req_id}",
                "channel_hint": hint, "error_code": None,
            }
            job = Job(self, record, client_req_id=req_id)
            self._jobs[job.job_id] = job
            job._push({"type": "started", "job_id": job.job_id})
            return job
        await ensure_registered()
        body = job_submit_request(
            resource=resource or KIND_RESOURCE.get(job_kind, "gpu"),
            model=model,
            estimated_vram_bytes=vram,
            priority=priority,
            label=label or job_kind,
            max_wait_s=0 if max_wait_s is None else max_wait_s,
            channel_hint=hint,
            idempotency_key=req_id,
        )
        status, record = await _call("POST", "/api/v1/jobs", json_body=body)
        if status >= 400:
            raise SchedulerError(str(record.get("error") or ErrorCode.INTERNAL_ERROR.value),
                                 str(record.get("detail") or ""))
        job = Job(self, record, client_req_id=req_id)
        self._jobs[job.job_id] = job
        _job_waits[job.job_id] = job._queue
        if str(record.get("state") or "") == "queued" or status == 202:
            queued = {
                "type": "queued", "job_id": job.job_id, "client_req_id": req_id,
                "position": record.get("position"), "eta_s": record.get("eta_s"),
                "channel_hint": record.get("channel_hint") or hint,
            }
            job._push(queued)
            await self._fire_wait(queued)
        elif str(record.get("state") or "") in ("granted", "running"):
            await self._ack_grant(job, record)
        return job

    async def cancel(self, job: Job | str, *, user_stop: bool = False) -> None:
        if not user_stop:
            return
        job_id = job.job_id if isinstance(job, Job) else str(job)
        await cancel_job(job_id, user_stop=True)
        target = job if isinstance(job, Job) else self._jobs.get(job_id)
        if isinstance(target, Job):
            target._push({"type": "error", "job_id": job_id, "code": "cancelled",
                          "message": "cancelled by user", "retryable": False})

    async def _ack_grant(self, job: Job, data: dict) -> None:
        lease_id = str(data.get("lease_id") or job.lease_id or "")
        job.lease_id = lease_id
        status, body = await _call(
            "POST", f"/api/v1/jobs/{job.job_id}/ack", json_body=job_ack_request(lease_id=lease_id),
        )
        if status >= 400:
            raise SchedulerError(str(body.get("error") or ErrorCode.INTERNAL_ERROR.value), job_id=job.job_id)
        slot = HeldSlot(job.job_id, lease_id, body or data)
        _held[job.job_id] = slot
        interval = float(_session_info.get("heartbeat_interval_s") or 10.0)
        slot.heartbeat_task = asyncio.get_running_loop().create_task(_heartbeat_loop(slot, interval))
        job._push({"type": "started", "job_id": job.job_id, "started_at": body.get("started_at")})

    def _on_wire_event(self, env: dict) -> None:
        name = str(env.get("event") or "")
        data = env.get("data") if isinstance(env.get("data"), dict) else {}
        job = self._jobs.get(str(data.get("job_id") or ""))
        if name in ("job.queued", "job.wait_timer"):
            event = {
                "type": "queued", "job_id": data.get("job_id"),
                "position": data.get("position"), "eta_s": data.get("eta_s"),
                "channel_hint": data.get("channel_hint"),
            }
            if job is not None:
                job._push(event)
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._fire_wait(event))
            except RuntimeError:
                pass
        elif name == "job.granted" and job is not None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._ack_grant(job, data))
            except RuntimeError:
                pass
        elif name == "job.failed" and job is not None:
            job._push({
                "type": "error", "job_id": job.job_id,
                "code": data.get("error_code"), "message": data.get("detail"),
            })
        elif name == "job.released" and job is not None:
            job._push({"type": "done", "job_id": job.job_id})
        elif name == "command.clear_idle_weights":
            for handler in list(self._clear_handlers):
                try:
                    handler(data)
                except Exception:
                    pass

    async def _fire_wait(self, event: dict) -> None:
        for handler in list(self._wait_handlers):
            try:
                outcome = handler(event)
                if asyncio.iscoroutine(outcome):
                    await outcome
            except Exception:
                pass


async def run_when_started(job: Job, fn: Callable, *args, **kwargs):
    """Run ``fn`` after the job starts. Never sends cancel."""
    await job.wait_started()
    result = fn(*args, **kwargs)
    if asyncio.iscoroutine(result):
        result = await result
    await job.release(outcome="completed")
    return result
