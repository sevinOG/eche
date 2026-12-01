# Written for Eche. Waerhouse carries its own copy of this protocol (waerhouse/gpu_share.py). No Waerhouse imports.
"""Take turns on one GPU with another app (Waerhouse): ask it to unload, and unload when it asks.

Eche and Waerhouse each run their own llama-server. On a 24 GB card Eche's
chat model and Waerhouse's big chat model do not fit together, so one side
has to unload before the other loads. This module is that handshake. It
builds on the files that already sit beside ``gpu.lock``
(``core.gpu_lock.lock_file_path().parent``, ``%LOCALAPPDATA%\\EcheGpu`` on
Windows):

* ``gpu.resident.<app>[-<pid>].json`` (existing): what each process holds.
  Each side now also writes ``busy`` (calls in flight) and ``last_active``.
  Those two fields are advisory and only feed status text.
* ``gpu.yield.<target>.<from>-<pid>.json`` (new): "please unload your idle
  models". One file per asking process. The asker refreshes ``expires`` while
  it waits and deletes the file when it has room, gives up, or exits. A file
  whose pid is dead or whose ``expires`` has passed is ignored and removed.

Rules every side follows:

* Never stop a server mid-request or mid-stream. Only stop servers this
  process started. Ignore requests addressed to another app.
* Honour a request only when nothing is in flight here, the model has been
  loaded for at least ``min_residency_s`` (anti ping-pong), and either this
  side has been idle for ``grace_s`` or the request has waited ``fair_wait_s``
  (so a steady trickle of work here cannot starve the other app).
* After yielding, do not load again while the asker's request is still
  pending (a hand-off, capped at ``handoff_s``). Then load on demand as usual,
  asking the other side in turn.
* The asker waits at most ``wait_s``, then fails clearly. No lock dir, an
  unreadable file, or no other app holding memory means "no information":
  the caller keeps its old behaviour.

Logs name apps, pids, aliases and byte counts only. Never keys.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from core.debuglog import dprint

APP = "eche"
PROTOCOL = 1
_YIELD_RE = re.compile(r"^gpu\.yield\.([a-z0-9_-]{1,32})\.([a-z0-9_-]{1,32})-([0-9]{1,10})\.json$")
_RESIDENT_RE = re.compile(r"^gpu\.resident\.([a-z0-9_-]{1,32})\.json$")
REQUEST_TTL_S = 20.0
REFRESH_S = 5.0
POLL_S = 1.0
GIB = 1024 ** 3
_NAMES = {"eche": "Eche", "waerhouse": "Waerhouse"}


def _env_float(key: str, default: float, low: float = 0.0, high: float = 3600.0) -> float:
    raw = os.environ.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def enabled() -> bool:
    """``ECHE_GPU_SHARE=off`` (0/false/no) turns the handshake off: the old behaviour."""
    return (os.environ.get("ECHE_GPU_SHARE") or "").strip().lower() not in ("0", "off", "false", "no")


def wait_s() -> float:
    """Longest wait for the other app to free the GPU. ``ECHE_GPU_SHARE_WAIT_S``, default 180."""
    return _env_float("ECHE_GPU_SHARE_WAIT_S", 180.0, 0.0, 1800.0)


def min_residency_s() -> float:
    return _env_float("ECHE_GPU_SHARE_MIN_RESIDENCY_S", 45.0, 0.0, 3600.0)


def grace_s() -> float:
    return _env_float("ECHE_GPU_SHARE_GRACE_S", 5.0, 0.0, 600.0)


def fair_wait_s() -> float:
    return _env_float("ECHE_GPU_SHARE_FAIR_WAIT_S", 30.0, 0.0, 3600.0)


def handoff_s() -> float:
    return _env_float("ECHE_GPU_SHARE_HANDOFF_S", 120.0, 0.0, 3600.0)


def idle_unload_s() -> float:
    """Unload our idle model after this long with no call. ``ECHE_IDLE_UNLOAD_S``, default 600; 0 = never.

    Without it an idle Eche held its chat model (VRAM, plus the mapped file in
    RAM) until another app asked for the card.
    """
    return _env_float("ECHE_IDLE_UNLOAD_S", 600.0, 0.0, 86400.0)


def idle_for() -> float:
    """Seconds since the last call here, or since the load when there was none. 0 when nothing loaded."""
    with _state.mu:
        last = max(float(_state.last_active or 0.0), float(_state.loaded_at or 0.0))
    if last <= 0.0:
        return 0.0
    return max(0.0, _now() - last)


def app_name(app: str) -> str:
    return _NAMES.get(str(app or ""), str(app or "another app"))


# ---- hooks and process state ---------------------------------------------------------------------


class _Hooks:
    def __init__(self):
        self.clock = time.time
        self.pid_alive = None  # None: core.gpu_lock's check
        self.same_process = None  # None: core.runtime.residency's start-time check
        self.sleep = time.sleep


_hooks = _Hooks()


def _now() -> float:
    return float(_hooks.clock())


def _alive(pid: int) -> bool:
    check = _hooks.pid_alive
    if check is None:
        from core.gpu_lock import _hooks as lock_hooks

        check = lock_hooks.pid_alive
    try:
        return bool(check(int(pid)))
    except Exception:
        return True  # cannot tell: keep it (a stale file only delays, it never frees memory)


def _same_process(pid: int, started) -> bool:
    check = _hooks.same_process
    if check is None:
        from core.runtime.residency import _same_process as check
    try:
        return bool(check(int(pid), started))
    except Exception:
        return True


class _State:
    def __init__(self):
        self.mu = threading.Lock()
        self.loaded_at = 0.0      # wall time the current model set finished loading here
        self.last_active = 0.0    # wall time a call last started or ended here
        self.handoff_to: dict = {}  # request file name -> wall time we yielded to it
        self.watcher: threading.Thread | None = None
        self.stop = threading.Event()
        self.waiting_for = ""     # app this process is waiting on, for status text


_state = _State()


def install_test_hooks(*, clock=None, pid_alive=None, sleep=None, same_process=None) -> None:
    if same_process is not None:
        _hooks.same_process = same_process
    if clock is not None:
        _hooks.clock = clock
    if pid_alive is not None:
        _hooks.pid_alive = pid_alive
    if sleep is not None:
        _hooks.sleep = sleep


def reset_for_tests() -> None:
    _state.stop.set()
    thread = _state.watcher
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=2)
    with _state.mu:
        _state.loaded_at = 0.0
        _state.last_active = 0.0
        _state.handoff_to.clear()
        _state.watcher = None
        _state.waiting_for = ""
    _state.stop = threading.Event()
    _hooks.clock = time.time
    _hooks.pid_alive = None
    _hooks.same_process = None
    _hooks.sleep = time.sleep


def note_loaded() -> None:
    """A model finished loading here: the minimum residency starts now."""
    with _state.mu:
        _state.loaded_at = _now()
        _state.last_active = _state.loaded_at


def note_activity() -> None:
    """A call started or ended here."""
    with _state.mu:
        _state.last_active = _now()


def state_fields(busy: int) -> dict:
    """Extra fields for this process's resident file."""
    with _state.mu:
        last = float(_state.last_active or 0.0)
    return {"busy": max(0, int(busy or 0)), "last_active": last, "share": PROTOCOL}


# ---- files ----------------------------------------------------------------------------------------


def share_dir() -> Path:
    from core.gpu_lock import lock_file_path

    return lock_file_path().parent


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, payload: dict) -> None:
    from core.runtime.residency import _atomic_write_text

    _atomic_write_text(path, json.dumps(payload, sort_keys=True))


def _remove(path: Path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


@dataclass
class Holder:
    """One other process's resident claim."""

    app: str
    pid: int
    nbytes: int
    models: tuple = ()
    busy: int = 0
    last_active: float = 0.0


@dataclass
class Holders:
    """Other apps' claims. ``unknown`` means a file could not be read: no information."""

    unknown: bool
    rows: list = field(default_factory=list)

    def by_app(self) -> dict:
        out: dict = {}
        for row in self.rows:
            out.setdefault(row.app, []).append(row)
        return out

    def bytes_for(self, app: str) -> int:
        return sum(int(row.nbytes) for row in self.rows if row.app == app)

    def total(self) -> int:
        return sum(int(row.nbytes) for row in self.rows)


def read_holders(*, me: str = APP, own_pid: int | None = None) -> Holders:
    """Every other process's resident file, grouped. Dead pids are skipped. Never raises."""
    own_pid = int(os.getpid() if own_pid is None else own_pid)
    try:
        folder = share_dir()
        if not folder.is_dir():
            return Holders(False, [])
        names = os.listdir(folder)
    except (OSError, ValueError):
        return Holders(True, [])
    rows: list = []
    unknown = False
    for name in sorted(names):
        if name.endswith(".tmp") or not _RESIDENT_RE.fullmatch(name):
            continue
        data = _read_json(folder / name)
        if data is None:
            unknown = True
            continue
        try:
            pid = int(data.get("pid"))
        except (TypeError, ValueError):
            unknown = True
            continue
        if pid == own_pid or not _alive(pid):
            continue
        if not _same_process(pid, data.get("started")):
            continue  # a crashed writer's pid now belongs to another process: no claim
        app = str(data.get("app") or "")
        if not app:
            app = _RESIDENT_RE.fullmatch(name).group(1).split("-", 1)[0]
        if app == me:
            continue  # Eche's other process is handled by Eche's one-chat-server rule
        models = data.get("models") or []
        if not isinstance(models, list):
            unknown = True
            continue
        total = 0
        aliases = []
        bad = False
        for row in models:
            try:
                size = int(row["bytes"])
                aliases.append(str(row.get("alias") or "?"))
            except (KeyError, TypeError, ValueError, AttributeError):
                bad = True
                break
            total += max(0, size)
        if bad:
            unknown = True
            continue
        if total <= 0:
            continue
        try:
            busy = int(data.get("busy") or 0)
        except (TypeError, ValueError):
            busy = 0
        try:
            last = float(data.get("last_active") or 0.0)
        except (TypeError, ValueError):
            last = 0.0
        rows.append(Holder(app, pid, total, tuple(aliases), busy, last))
    return Holders(unknown, rows)


def _request_name(target: str, me: str, pid: int) -> str:
    return f"gpu.yield.{target}.{me}-{int(pid)}.json"


def post_request(target: str, *, need_bytes: int, model: str, me: str = APP, first: float | None = None) -> Path | None:
    """Write or refresh our request to ``target``. Returns the path, or None when it could not be written."""
    try:
        path = share_dir() / _request_name(target, me, os.getpid())
        old = _read_json(path) if first is None else None
        requested = float(first if first is not None else (old or {}).get("requested") or _now())
        payload = {
            "v": PROTOCOL,
            "target": str(target),
            "from": str(me),
            "pid": int(os.getpid()),
            "model": str(model or "")[:120],
            "need_bytes": max(0, int(need_bytes or 0)),
            "requested": requested,
            "expires": _now() + REQUEST_TTL_S,
            "id": uuid.uuid4().hex[:12],
        }
        _write_json(path, payload)
        return path
    except (OSError, ValueError):
        dprint(f"[gpu-share] could not write a request to {target}")
        return None


def withdraw(target: str, *, me: str = APP) -> None:
    try:
        _remove(share_dir() / _request_name(target, me, os.getpid()))
    except (OSError, ValueError):
        pass


@dataclass
class Request:
    name: str
    sender: str
    pid: int
    model: str
    need_bytes: int
    requested: float


def pending_requests(me: str = APP) -> list:
    """Valid requests addressed to ``me``, oldest first. Stale ones are removed."""
    try:
        folder = share_dir()
        if not folder.is_dir():
            return []
        names = os.listdir(folder)
    except (OSError, ValueError):
        return []
    out = []
    now = _now()
    for name in names:
        hit = _YIELD_RE.fullmatch(name)
        if not hit or hit.group(1) != me:
            continue
        path = folder / name
        data = _read_json(path)
        if data is None:
            continue  # being written, or junk: never acted on
        try:
            pid = int(data.get("pid"))
            expires = float(data.get("expires"))
            requested = float(data.get("requested"))
        except (TypeError, ValueError):
            continue
        if pid != int(hit.group(3)) or str(data.get("target") or "") != me:
            continue
        if expires < now or not _alive(pid):
            _remove(path)  # the asker is gone or stopped refreshing
            continue
        out.append(Request(name, str(data.get("from") or hit.group(2)), pid, str(data.get("model") or ""),
                           int(data.get("need_bytes") or 0), requested))
    out.sort(key=lambda item: (item.requested, item.name))
    return out


# ---- the yielding side ----------------------------------------------------------------------------


def should_yield(*, inflight: int, resident: bool, me: str = APP, requests=None) -> Request | None:
    """The request to honour now, or None. ``inflight`` counts calls running here."""
    if not enabled() or not resident or int(inflight or 0) > 0:
        return None
    pending = pending_requests(me) if requests is None else list(requests)
    if not pending:
        return None
    now = _now()
    with _state.mu:
        loaded_at = float(_state.loaded_at or 0.0)
        last = float(_state.last_active or 0.0)
    if loaded_at and now - loaded_at < min_residency_s():
        return None
    oldest = pending[0]
    idle_for = now - last if last else float("inf")
    if idle_for >= grace_s() or now - oldest.requested >= fair_wait_s():
        return oldest
    return None


def mark_handoff(request: Request) -> None:
    with _state.mu:
        _state.handoff_to[request.name] = _now()
    dprint(f"[gpu-share] yielded the GPU to {request.sender} pid={request.pid}")


def handoff_pending(me: str = APP) -> str:
    """The app we just yielded to while its request is still open, else ''. Expired hand-offs are dropped."""
    with _state.mu:
        items = dict(_state.handoff_to)
    if not items:
        return ""
    open_names = {item.name: item.sender for item in pending_requests(me)}
    now = _now()
    waiting = ""
    for name, since in items.items():
        if name in open_names and now - since < handoff_s():
            waiting = waiting or open_names[name]
            continue
        with _state.mu:
            _state.handoff_to.pop(name, None)
    return waiting


def ensure_watcher(*, release, inflight, resident, publish=None, me: str = APP) -> bool:
    """Start the one background thread that honours requests. True when it runs.

    ``release(reason) -> bool`` stops this process's idle servers (and must
    itself re-check that nothing is in flight). ``inflight() -> int`` and
    ``resident() -> bool`` describe this process. ``publish()`` rewrites our
    resident file so the asker sees ``busy`` while it waits.
    """
    if not enabled() and idle_unload_s() <= 0:
        return False
    with _state.mu:
        if _state.watcher is not None and _state.watcher.is_alive():
            return True
        stop = _state.stop
        thread = threading.Thread(
            target=_watch, args=(stop, release, inflight, resident, publish, me),
            name="eche-gpu-share", daemon=True,
        )
        _state.watcher = thread
    thread.start()
    return True


def watch_once(*, release, inflight, resident, publish=None, me: str = APP, last_busy=None):
    """One watcher pass (the thread loops this). Returns the busy count it published, for the next pass.

    Yields to an open request (when sharing is on), unloads after
    ``idle_unload_s`` with no call, and republishes ``busy`` whenever it
    changes so the other app's status never shows a stale "busy".
    """
    if not resident():
        return last_busy
    busy = int(inflight() or 0)
    pending = pending_requests(me) if enabled() else []
    if publish is not None and last_busy != busy:
        try:
            publish()
            last_busy = busy
        except Exception:
            pass
    chosen = should_yield(inflight=busy, resident=True, me=me, requests=pending) if pending else None
    if chosen is not None and release(f"yield-to-{chosen.sender}"):
        mark_handoff(chosen)
        return None
    idle = idle_unload_s()
    if busy == 0 and idle > 0 and idle_for() >= idle and release("idle-unload"):
        dprint(f"[gpu-share] idle {int(idle)}s: model unloaded")
        return None
    return last_busy


def _watch(stop, release, inflight, resident, publish, me) -> None:
    last_busy = None
    while not stop.is_set():
        try:
            last_busy = watch_once(release=release, inflight=inflight, resident=resident, publish=publish,
                                   me=me, last_busy=last_busy)
        except Exception as exc:
            dprint(f"[gpu-share] watcher error {type(exc).__name__}")
        stop.wait(POLL_S)


# ---- the asking side ------------------------------------------------------------------------------


def wait_text(app: str, holders: Holders | None = None) -> str:
    name = app_name(app)
    busy = False
    if holders is not None:
        busy = any(row.busy > 0 for row in holders.rows if row.app == app)
    if busy:
        return f"Waiting for {name} to finish so it can free the GPU"
    return f"Asking {name} to unload its model to free the GPU"


def waiting_for() -> str:
    with _state.mu:
        return _state.waiting_for


def set_waiting(app: str) -> None:
    with _state.mu:
        _state.waiting_for = str(app or "")


def ask(holders: Holders, *, need_bytes: int, model: str, me: str = APP) -> list:
    """Post (or refresh) a request to every other app that holds memory. Returns the apps asked."""
    if not enabled():
        return []
    asked = []
    for app in sorted(holders.by_app()):
        if app == me:
            continue
        if post_request(app, need_bytes=need_bytes, model=model, me=me) is not None:
            asked.append(app)
    if asked:
        set_waiting(asked[0])
    return asked


def withdraw_all(apps, *, me: str = APP) -> None:
    for app in list(apps or []):
        withdraw(app, me=me)
    set_waiting("")
