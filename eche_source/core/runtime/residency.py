"""GPU memory math for the llama.cpp checker and chat servers.

``mutate`` (thread owner) and ``amutate`` (task owner) are **not mutually
reentrant**. Never nest one inside the other, never call a sync
``with mutate()`` on the event-loop thread while that task holds
``amutate``, and never call ``mutate()`` from a worker thread spawned
inside an ``amutate`` section — each of those deadlocks. Code that runs
inside the gate must take an "already holding the gate" parameter instead
of re-entering. Do not hold the gate across user-visible waits other than
a model load/stop.

``mutate`` is the in-process exclusive gate. Every fit-check, prepare,
evict, stop, load, and start of a managed server happens inside it, one at
a time. Inference itself stays outside the gate and may run concurrently
once both servers are up and the budget has been agreed. Chat must not
evict the checker while that checker is loading (``ensure``) or inferring.

Each app writes only its own advisory file beside the GPU lock:
``gpu.resident.<app>.json``. Those files never replace ``mutate`` or the
cross-process lock.

``read_resident_file`` (one path): a missing file is unknown, and a corrupt
or unreadable file is unknown. Unknown is not empty. Keep the reserve and
treat the GPU as possibly busy. A dead pid's entry is ignored.

``read_all_resident_files`` (a list of paths): a path that is absent
contributes nothing. No paths at all is a known-empty union, not unknown.
Any present file that cannot be trusted makes the whole union unknown, and
the models from the readable files are still returned. A dead pid
contributes nothing and stays known. The real cross-app protection is the
OS lock and the sidecar; these files are advisory.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

GIB = 1024 ** 3
# unmeasured, replace with a measured value
COMPUTE_ALLOWANCE = GIB // 2
CHECKER_CTX = 4096
CHECKER_KV = "f16"
# Missing layers or KV heads must not look like a free card.
_MISSING_KV = 64 * GIB

_HEADER_CAP = 8 * 1024 * 1024
_MAGIC = b"GGUF"
_STRING = 8
_ARRAY = 9
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# f16 = 2 bytes. q8_0 = 34/32. q4_0 = 18/32.
_KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

_mutate_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="eche-mutate")


def read_header(path) -> dict:
    """GGUF v2/v3 metadata, at most 8 MB. A bad or missing file returns {}."""
    try:
        with open(path, "rb") as handle:
            blob = handle.read(_HEADER_CAP)
    except OSError:
        return {}
    try:
        return _parse_header(blob)
    except Exception:
        return {}


def _parse_header(blob: bytes) -> dict:
    if len(blob) < 24 or blob[:4] != _MAGIC:
        return {}
    version = struct.unpack_from("<I", blob, 4)[0]
    if version not in (2, 3):
        return {}
    count = struct.unpack_from("<Q", blob, 16)[0]
    if count > 100_000:
        return {}
    buf = _Buf(blob, 24)
    out: dict = {}
    for _ in range(count):
        try:
            key = buf.string()
            kind = buf.u32()
        except EOFError:
            break
        if kind == _STRING:
            try:
                out[key] = buf.string()
            except EOFError:
                break
        elif kind in _SIZES and kind != _ARRAY:
            try:
                out[key] = buf.number(kind)
            except EOFError:
                break
        elif kind == _ARRAY:
            try:
                value = _small_array(buf)
            except EOFError:
                break
            if value is not None:
                out[key] = value
        else:
            try:
                buf.skip(kind)
            except EOFError:
                break
    return out


# Per-layer arrays (head_count_kv on hybrid or looped models) are short. Tokenizer arrays are not kept.
_SMALL_ARRAY = 4096


def _small_array(buf: "_Buf"):
    """A short numeric array as a tuple. Anything else is skipped and returns None."""
    inner = buf.u32()
    count = buf.u64()
    if count > 1_000_000:
        raise EOFError
    if inner in _SIZES and inner != 7 and count <= _SMALL_ARRAY:
        return tuple(buf.number(inner) for _ in range(count))
    for _ in range(count):
        buf.skip(inner)
    return None


class _Buf:
    def __init__(self, data: bytes, start: int):
        self.data = data
        self.i = start

    def _take(self, size: int) -> bytes:
        if size < 0 or self.i + size > len(self.data):
            raise EOFError
        chunk = self.data[self.i:self.i + size]
        self.i += size
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self._take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._take(8))[0]

    def string(self) -> str:
        length = self.u64()
        if length > _HEADER_CAP:
            raise EOFError
        return self._take(length).decode("utf-8", "replace")

    def number(self, kind: int):
        size = _SIZES[kind]
        raw = self._take(size)
        if kind == 7:
            return bool(raw[0])
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}[kind]
        return struct.unpack(fmt, raw)[0]

    def skip(self, kind: int) -> None:
        if kind == _STRING:
            length = self.u64()
            if length > _HEADER_CAP:
                raise EOFError
            self._take(length)
            return
        if kind == _ARRAY:
            inner = self.u32()
            count = self.u64()
            if count > 1_000_000:
                raise EOFError
            for _ in range(count):
                self.skip(inner)
            return
        if kind in _SIZES:
            self._take(_SIZES[kind])
            return
        raise EOFError


def _arch(header: dict) -> str:
    arch = header.get("general.architecture")
    if isinstance(arch, str) and arch.strip():
        return arch.strip()
    for key in header:
        if isinstance(key, str) and key.endswith(".block_count"):
            return key.split(".", 1)[0]
    return ""


def _num(header: dict, arch: str, leaf: str):
    keys = []
    if arch:
        keys.append(f"{arch}.{leaf}")
    keys.append(leaf)
    for key in keys:
        if key not in header:
            continue
        value = header[key]
        if isinstance(value, (tuple, list)):
            # Per-layer values: the largest one, so the estimate never comes out low.
            try:
                numbers = [float(item) for item in value]
            except (TypeError, ValueError):
                return None
            return max(numbers) if numbers else None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _loop_extra_layers(header: dict, arch: str) -> float:
    """Extra layer passes on a looped model (``loop.count`` over ``loop.start``..``loop.end``).

    Unmeasured: counted as if every pass keeps its own KV cache, which can only
    over-estimate. Missing or odd values add nothing.
    """
    count = _num(header, arch, "loop.count")
    start = _num(header, arch, "loop.start")
    end = _num(header, arch, "loop.end")
    if not count or count <= 1 or start is None or end is None or end <= start:
        return 0.0
    return (count - 1) * (end - start)


def kv_bytes(header: dict | None, ctx: int, kv_type: str) -> int:
    """KV cache bytes for one context.

    Uses ``<arch>.attention.key_length`` and ``value_length`` when they are
    present. ``embedding_length / head_count`` is the wrong head size for
    Qwen3-family models (80 instead of 128 on the checker, a 37% under-count).
    When a length is absent, fall back to ``embedding_length / head_count``
    and multiply by 1.25. Missing layers or KV heads returns a large estimate,
    never 0.
    """
    header = header or {}
    try:
        ctx_n = int(ctx)
    except (TypeError, ValueError):
        return _MISSING_KV
    if ctx_n <= 0:
        return _MISSING_KV
    arch = _arch(header)
    layers = _num(header, arch, "block_count")
    kv_heads = _num(header, arch, "attention.head_count_kv")
    if not layers or not kv_heads or layers <= 0 or kv_heads <= 0:
        return _MISSING_KV
    key_len = _num(header, arch, "attention.key_length")
    value_len = _num(header, arch, "attention.value_length")
    if key_len is None or value_len is None or key_len <= 0 or value_len <= 0:
        emb = _num(header, arch, "embedding_length")
        heads = _num(header, arch, "attention.head_count")
        if not emb or not heads or heads <= 0:
            return _MISSING_KV
        fallback = (emb / heads) * 1.25
        if key_len is None or key_len <= 0:
            key_len = fallback
        if value_len is None or value_len <= 0:
            value_len = fallback
    layers = layers + _loop_extra_layers(header, arch)
    each = _KV_BYTES.get(str(kv_type or "").strip().lower(), _KV_BYTES["f16"])
    # K plus V. When the lengths match this is 2 * layers * kv_heads * length * ctx * bytes.
    total = layers * kv_heads * (key_len + value_len) * ctx_n * each
    if total <= 0:
        return _MISSING_KV
    return int(total)


def footprint(
    weights_bytes: int,
    mmproj_bytes: int,
    ctx: int,
    kv_type: str,
    header: dict | None,
    allowance: int = COMPUTE_ALLOWANCE,
) -> int:
    """Weights + projector + KV cache + compute allowance."""
    try:
        weights = max(0, int(weights_bytes or 0))
        projector = max(0, int(mmproj_bytes or 0))
        extra = max(0, int(allowance))
    except (TypeError, ValueError):
        return _MISSING_KV
    return weights + projector + kv_bytes(header, ctx, kv_type) + extra


def _env_gb(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if value <= 0:
        return default
    return value


def _setting_gb(key: str, default: float) -> float:
    """Saved ``gpu_vram_gb`` / ``gpu_reserve_gb``. Blank, bad, or unreadable uses ``default``."""
    try:
        from core.runtime.config import public_value

        raw = public_value(key)
    except Exception:
        return default
    try:
        value = float(str(raw).strip()) if str(raw).strip() else 0.0
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class GpuBudget:
    """llama.cpp card budget. Ollama still uses ``ECHE_GPU_RESERVE_GB`` (default 4)."""

    total_bytes: int
    reserve_bytes: int

    @classmethod
    def from_env(cls) -> "GpuBudget":
        total_gb = _env_gb("ECHE_GPU_VRAM_GB", _setting_gb("gpu_vram_gb", 24.0))
        reserve_gb = _env_gb("ECHE_LLAMA_RESERVE_GB", _setting_gb("gpu_reserve_gb", 1.5))
        return cls(int(total_gb * GIB), int(reserve_gb * GIB))

    def fits(self, needed: int, resident_bytes_list) -> bool:
        """True when ``needed`` plus known residents plus the reserve fit on the card.

        ``None`` is unknown and fails closed (returns False). ``[]`` is a
        known-empty card, not unknown.
        """
        if resident_bytes_list is None:
            return False
        try:
            need = int(needed)
        except (TypeError, ValueError):
            return False
        if need < 0:
            return False
        used = 0
        for item in resident_bytes_list:
            try:
                size = int(item)
            except (TypeError, ValueError):
                return False
            if size < 0:
                return False
            used += size
        return need + used + int(self.reserve_bytes) <= int(self.total_bytes)

    def fits_view(self, needed, own_bytes, view: "ResidentView") -> bool:
        """False when ``view`` is unknown. Otherwise ``fits(needed, own + residents)``.

        B2 and C use this. Do not pass ``resident_bytes(view)`` straight to
        ``fits``: that helper is ``None`` when the view is unknown, and
        ``fits`` then fails closed. ``own_bytes`` is an int or a sequence of
        footprints this process already counts.
        """
        if view is None or view.unknown:
            return False
        others = resident_bytes(view)
        if others is None:
            return False
        if isinstance(own_bytes, int):
            owned = [own_bytes]
        elif own_bytes is None:
            return False
        else:
            try:
                owned = [int(item) for item in own_bytes]
            except (TypeError, ValueError):
                return False
        return self.fits(needed, owned + others)

    def plan_evictions(self, resident, needed: int) -> list:
        """LRU of evictable entries only, oldest first, until ``needed`` fits.

        A model that is in flight, still loading, or was not started by this
        process is never evictable. Returns the models to evict. If they are
        not enough, the list is every evictable model and ``fits`` is still false.

        ``resident is None`` means the resident set is unknown. The return is
        every evictable model (there are none to list) and it is not a
        successful fit: ``fits(needed, None)`` stays False.
        """
        if resident is None:
            return []
        rows = list(resident)
        victims = sorted((row for row in rows if _evictable(row)), key=lambda row: float(getattr(row, "since", 0.0)))
        dropped: list = []
        dropped_ids: set[int] = set()

        def staying() -> list[int]:
            out = []
            for row in rows:
                if id(row) in dropped_ids:
                    continue
                out.append(int(getattr(row, "nbytes", 0) or 0))
            return out

        while not self.fits(needed, staying()):
            if not victims:
                break
            row = victims.pop(0)
            dropped.append(row)
            dropped_ids.add(id(row))
        return dropped


@dataclass
class Resident:
    """One model this process knows about. ``nbytes`` is its footprint."""

    alias: str
    nbytes: int
    since: float = 0.0
    started_here: bool = True
    in_flight: bool = False
    loading: bool = False
    kind: str = "chat"


def _evictable(row) -> bool:
    if not getattr(row, "started_here", False):
        return False
    if getattr(row, "in_flight", False) or getattr(row, "loading", False):
        return False
    return True


@dataclass(frozen=True)
class ResidentView:
    """Advisory resident models from one file or from a union of per-app files.

    For ``read_resident_file``, ``unknown`` means that one file was missing
    or could not be parsed. That is not an empty card. ``models`` is empty
    when the pid is dead (ignored) or when a live pid listed nothing.

    For ``read_all_resident_files``, ``unknown`` means at least one present
    file could not be trusted. ``models`` still lists what the readable
    files contributed. An empty path list is known and empty.
    """

    unknown: bool
    models: tuple


def resident_bytes(view: ResidentView) -> list[int] | None:
    """Byte sizes, or None when the file is unknown (do not treat it as empty)."""
    if view.unknown:
        return None
    return [int(getattr(row, "nbytes", 0) or 0) for row in view.models]


def read_resident_file(path, *, pid_alive) -> ResidentView:
    """Read one app's advisory resident file. Never raises."""
    try:
        if not os.path.isfile(path):
            return ResidentView(True, ())
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return ResidentView(True, ())
    if not isinstance(data, dict):
        return ResidentView(True, ())
    try:
        pid = int(data["pid"])
    except (KeyError, TypeError, ValueError):
        return ResidentView(True, ())
    try:
        alive = bool(pid_alive(pid))
    except Exception:
        return ResidentView(True, ())
    if not alive:
        return ResidentView(False, ())
    if not _same_process(pid, data.get("started")):
        return ResidentView(False, ())  # the pid was reused: the writer is gone
    raw_models = data.get("models", [])
    if raw_models is None:
        raw_models = []
    if not isinstance(raw_models, list):
        return ResidentView(True, ())
    models = []
    for row in raw_models:
        if not isinstance(row, dict):
            return ResidentView(True, ())
        alias = row.get("alias")
        if not isinstance(alias, str) or not alias.strip():
            return ResidentView(True, ())
        try:
            nbytes = int(row["bytes"])
            since = float(row.get("since") or 0.0)
        except (KeyError, TypeError, ValueError):
            return ResidentView(True, ())
        if nbytes < 0:
            return ResidentView(True, ())
        models.append(Resident(alias=alias, nbytes=nbytes, since=since, started_here=False))
    return ResidentView(False, tuple(models))


def write_resident_file(path, *, app: str, pid: int, models, updated: float,
                        started: float | None = None, extra: dict | None = None) -> None:
    """Atomically write this process's advisory resident list. No secrets.

    ``started`` is the writer's process start time, so a reader can tell a
    reused pid from the writer.
    """
    payload = {
        "app": str(app or ""),
        "pid": int(pid),
        "models": [
            {
                "alias": str(getattr(row, "alias", "")),
                "bytes": int(getattr(row, "nbytes", 0) or 0),
                "since": float(getattr(row, "since", 0.0) or 0.0),
            }
            for row in (models or [])
        ],
        "updated": float(updated),
    }
    if started is not None:
        payload["started"] = float(started)
    for key, value in dict(extra or {}).items():
        # Advisory status only (core.gpu_share). Never overrides the claim itself.
        if key not in payload and isinstance(value, (int, float)) and not isinstance(value, bool):
            payload[str(key)] = value
    text = json.dumps(payload, sort_keys=True)
    _atomic_write_text(path, text)


def _same_process(pid: int, started) -> bool:
    """False only when the live pid provably started after the writer did."""
    if started is None:
        return True
    try:
        started = float(started)
        import psutil

        now = float(psutil.Process(int(pid)).create_time())
    except Exception:
        return True  # cannot tell: keep the claim (fail closed)
    return abs(now - started) <= 2.0


def read_all_resident_files(paths, *, pid_alive, exclude_app: str | None = None,
                            exclude_pid: int | None = None) -> ResidentView:
    """Union of per-app resident files addressed by ``paths``.

    An absent path contributes nothing (a missing file is not corruption).
    No paths at all is ``ResidentView(False, ())``. A dead pid contributes
    nothing and stays known. Any present file that is unreadable, not JSON,
    the wrong shape, has negative bytes, is missing a pid, or whose pid
    liveness check raises makes the whole view unknown. Models already
    parsed from the good files are kept. ``exclude_app`` drops that app's
    models; ``exclude_pid`` drops only that process's file (this process
    lists its own residents separately). A per-process Eche file
    (``gpu.resident.eche-<pid>.json``) whose pid is dead is skipped without
    being read, so a crash cannot leave a claim or an "unknown". Names ending
    in ``.tmp`` are leftover atomic writes and are ignored. This does not
    scan a directory; :func:`read_resident_directory` does that.
    """
    models: list = []
    unknown = False
    for path in list(paths or []):
        name = os.path.basename(os.fspath(path))
        if name.endswith(".tmp"):
            continue
        try:
            present = os.path.isfile(path)
        except OSError:
            unknown = True
            continue
        if not present:
            continue
        from core.gpu_lock import per_pid_of

        file_pid = per_pid_of(path)
        if file_pid is not None:
            if exclude_pid is not None and file_pid == int(exclude_pid):
                continue
            try:
                alive = bool(pid_alive(file_pid))
            except Exception:
                unknown = True
                continue
            if not alive:
                continue  # its process exited or crashed: no claim, not corrupt
        view = read_resident_file(path, pid_alive=pid_alive)
        if view.unknown:
            unknown = True
            continue
        payload_pid = _payload_pid(path)
        if file_pid is not None and payload_pid is not None and payload_pid != file_pid:
            unknown = True  # a per-process file that names another pid is not trusted
            continue
        if exclude_pid is not None and payload_pid == int(exclude_pid):
            continue
        if exclude_app is not None and _payload_app(path) == exclude_app:
            continue
        models.extend(view.models)
    return ResidentView(unknown, tuple(models))


def read_resident_directory(*, pid_alive, exclude_app: str | None = None,
                            exclude_pid: int | None = None) -> ResidentView:
    """Union every ``gpu.resident.*.json`` beside the lock file.

    A directory-listing error is unknown, not an empty card. Tests pass a
    path list to :func:`read_all_resident_files` instead of scanning.
    """
    from core.gpu_lock import resident_json_paths

    try:
        paths = resident_json_paths()
    except OSError:
        return ResidentView(True, ())
    return read_all_resident_files(paths, pid_alive=pid_alive, exclude_app=exclude_app,
                                   exclude_pid=exclude_pid)


def _payload_pid(path) -> int | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return int(data["pid"])
    except Exception:
        return None


def _payload_app(path) -> str | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    app = data.get("app")
    if not isinstance(app, str):
        return None
    return app


def _atomic_write_text(path, text: str) -> None:
    """Atomically replace ``path`` with ``text``.

    Each attempt uses a unique temp name in the same directory so concurrent
    writers (heartbeat, preempt, another app) do not share one ``.tmp``.
    ``os.replace`` is retried a few times. On failure the temp file is removed.
    Leftover ``*.tmp`` files are not resident data.
    """
    dest = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(dest)
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(
        parent,
        f"{os.path.basename(dest)}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp",
    )
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        last: Exception | None = None
        for attempt in range(5):
            try:
                os.replace(tmp, dest)
                return
            except OSError as exc:
                last = exc
                if attempt < 4:
                    time.sleep(0.02)
        if last is not None:
            raise last
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


class _Gate:
    """Reentrant exclusive gate. The owner token is a thread or a task, not an OS mutex.

    ``mutate`` (thread owner) and ``amutate`` (task owner) are not mutually
    reentrant. Never nest one inside the other, never call a sync
    ``with mutate()`` on the event-loop thread while that task holds
    ``amutate``, and never call ``mutate()`` from a worker thread spawned
    inside an ``amutate`` section — each of those deadlocks. Code that runs
    inside the gate must take an "already holding the gate" parameter instead
    of re-entering. Do not hold the gate across user-visible waits other than
    a model load/stop.
    """

    def __init__(self):
        self._cv = threading.Condition(threading.Lock())
        self._owner = None
        self._depth = 0

    def acquire(self, owner, cancelled=None) -> bool:
        """Take the gate. Return False when ``cancelled`` fires before ownership.

        Waits in short slices so a cancelled waiter leaves its worker thread
        instead of sitting until the current holder releases.
        """
        with self._cv:
            while self._owner is not None and self._owner != owner:
                if cancelled is not None and cancelled():
                    return False
                self._cv.wait(timeout=0.05)
            if cancelled is not None and cancelled() and self._owner != owner:
                return False
            if self._owner == owner:
                self._depth += 1
                return True
            if cancelled is not None and cancelled():
                return False
            self._owner = owner
            self._depth = 1
            return True

    def release(self, owner) -> None:
        """Drop one hold. A short non-blocking notify. Safe on the loop thread."""
        with self._cv:
            if self._owner != owner or self._depth <= 0:
                raise RuntimeError("residency.mutate released by a non-owner")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._cv.notify()


_gate = _Gate()


class mutate:
    """Exclusive section for fit / prepare / evict / stop / load / start.

    Reentrant on the same thread. Do not call this from the asyncio loop;
    use ``amutate`` there so the wait runs on a worker thread.

    ``mutate`` (thread owner) and ``amutate`` (task owner) are not mutually
    reentrant. Never nest one inside the other, never call a sync
    ``with mutate()`` on the event-loop thread while that task holds
    ``amutate``, and never call ``mutate()`` from a worker thread spawned
    inside an ``amutate`` section — each of those deadlocks. Code that runs
    inside the gate must take an "already holding the gate" parameter instead
    of re-entering. Do not hold the gate across user-visible waits other than
    a model load/stop.
    """

    def __enter__(self):
        self._owner = ("thread", threading.get_ident())
        _gate.acquire(self._owner)
        return self

    def __exit__(self, exc_type, exc, tb):
        _gate.release(self._owner)
        return False


class amutate:
    """``async with`` wrapper. The wait runs on a private executor, never on the loop.

    Release runs inline on the loop thread. It must not go through the same
    executor that blocked waiters are sitting on, or a full pool deadlocks.

    ``mutate`` (thread owner) and ``amutate`` (task owner) are not mutually
    reentrant. Never nest one inside the other, never call a sync
    ``with mutate()`` on the event-loop thread while that task holds
    ``amutate``, and never call ``mutate()`` from a worker thread spawned
    inside an ``amutate`` section — each of those deadlocks. Code that runs
    inside the gate must take an "already holding the gate" parameter instead
    of re-entering. Do not hold the gate across user-visible waits other than
    a model load/stop.
    """

    async def __aenter__(self):
        task = asyncio.current_task()
        self._owner = ("task", id(task) if task is not None else threading.get_ident())
        self._entered = False
        self._cancel = threading.Event()
        loop = asyncio.get_running_loop()
        worker = _mutate_executor.submit(_acquire_for_task, self._owner, self._cancel)
        future = asyncio.wrap_future(worker, loop=loop)
        try:
            ok = await future
        except asyncio.CancelledError:
            self._cancel.set()
            _release_when_acquired(worker, self._owner)
            raise
        if not ok:
            raise asyncio.CancelledError()
        self._entered = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if not self._entered:
            return False
        _gate.release(self._owner)
        return False


def _acquire_for_task(owner, cancel: threading.Event) -> bool:
    ok = _gate.acquire(owner, cancelled=cancel.is_set)
    if ok and cancel.is_set():
        _gate.release(owner)
        return False
    return bool(ok)


def _release_when_acquired(worker, owner) -> None:
    """If a cancelled wait still takes the gate, drop it when the worker finishes."""

    def _done(done) -> None:
        try:
            took = bool(done.result())
        except Exception:
            return
        if not took:
            return
        try:
            _gate.release(owner)
        except Exception:
            return

    if worker.done():
        _done(worker)
    else:
        worker.add_done_callback(_done)
