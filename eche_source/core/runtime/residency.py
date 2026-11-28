"""GPU memory math for the llama.cpp checker and chat servers.

``mutate`` is the in-process exclusive gate. Every fit-check, prepare,
evict, stop, load, and start of a managed server happens inside it, one at
a time. Inference itself stays outside the gate and may run concurrently
once both servers are up and the budget has been agreed. Chat must not
evict the checker while that checker is loading (``ensure``) or inferring.

``gpu.resident.json`` is advisory. It never replaces ``mutate`` or the
cross-process GPU lock. A file that was never written is unknown. A
corrupt, unreadable, or unparseable file is unknown. Unknown is not empty:
keep the reserve and treat the GPU as possibly busy. A dead pid's entry is
ignored.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import threading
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
        else:
            try:
                buf.skip(kind)
            except EOFError:
                break
    return out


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
        try:
            return float(header[key])
        except (TypeError, ValueError):
            return None
    return None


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


@dataclass(frozen=True)
class GpuBudget:
    """llama.cpp card budget. Ollama still uses ``ECHE_GPU_RESERVE_GB`` (default 4)."""

    total_bytes: int
    reserve_bytes: int

    @classmethod
    def from_env(cls) -> "GpuBudget":
        total_gb = _env_gb("ECHE_GPU_VRAM_GB", 24.0)
        reserve_gb = _env_gb("ECHE_LLAMA_RESERVE_GB", 1.5)
        return cls(int(total_gb * GIB), int(reserve_gb * GIB))

    def fits(self, needed: int, resident_bytes_list) -> bool:
        """True when ``needed`` plus known residents plus the reserve fit on the card."""
        try:
            need = int(needed)
        except (TypeError, ValueError):
            return False
        if need < 0:
            return False
        used = 0
        for item in resident_bytes_list or []:
            try:
                size = int(item)
            except (TypeError, ValueError):
                return False
            if size < 0:
                return False
            used += size
        return need + used + int(self.reserve_bytes) <= int(self.total_bytes)

    def plan_evictions(self, resident, needed: int) -> list:
        """LRU of evictable entries only, oldest first, until ``needed`` fits.

        A model that is in flight, still loading, or was not started by this
        process is never evictable. Returns the models to evict. If they are
        not enough, the list is every evictable model and ``fits`` is still false.
        """
        rows = list(resident or [])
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
    """What ``gpu.resident.json`` contributed.

    ``unknown`` means the file was missing or could not be parsed. That is
    not an empty card. ``models`` is empty when the pid is dead (ignored)
    or when a live pid listed nothing.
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


def write_resident_file(path, *, app: str, pid: int, models, updated: float) -> None:
    """Atomically write this process's advisory resident list. No secrets."""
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
    text = json.dumps(payload, sort_keys=True)
    _atomic_write(path, text)


def _atomic_write(path, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.abspath(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class _Gate:
    """Reentrant exclusive gate. The owner token is a thread or a task, not an OS mutex."""

    def __init__(self):
        self._cv = threading.Condition(threading.Lock())
        self._owner = None
        self._depth = 0

    def acquire(self, owner) -> None:
        with self._cv:
            while self._owner is not None and self._owner != owner:
                self._cv.wait()
            if self._owner == owner:
                self._depth += 1
            else:
                self._owner = owner
                self._depth = 1

    def release(self, owner) -> None:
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
    """

    def __enter__(self):
        self._owner = ("thread", threading.get_ident())
        _gate.acquire(self._owner)
        return self

    def __exit__(self, exc_type, exc, tb):
        _gate.release(self._owner)
        return False


class amutate:
    """``async with`` wrapper. The wait runs on a private executor, never on the loop."""

    async def __aenter__(self):
        task = asyncio.current_task()
        self._owner = ("task", id(task) if task is not None else threading.get_ident())
        self._entered = False
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(_mutate_executor, _gate.acquire, self._owner)
        try:
            await future
        except asyncio.CancelledError:
            _release_when_acquired(future, self._owner)
            raise
        self._entered = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if not self._entered:
            return False
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_mutate_executor, _gate.release, self._owner)
        return False


def _release_when_acquired(future, owner) -> None:
    def _done(done) -> None:
        try:
            done.result()
        except Exception:
            return
        try:
            _gate.release(owner)
        except Exception:
            return

    if future.done():
        _done(future)
    else:
        future.add_done_callback(_done)
