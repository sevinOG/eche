# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Plan a GPU swap. No processes, no HTTP, no lock file.

``fits_view`` is the only fit gate for a llama.cpp footprint. An unknown
size, an unknown other-app view, or a missing header never fits and never
names a victim. Evict cheapest first: queue-owned Ollama models (LRU), then
an idle checker, then another idle chat server this process started (LRU).
The chat model running this job is never a victim. Anything not started
here, still loading, or in flight is never a victim.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from core.runtime.config import chat_ctx, probe_flags
from core.runtime.residency import ResidentView, footprint, read_header, resident_bytes

_EMPTY_VIEW = ResidentView(False, ())


@dataclass(frozen=True)
class OllamaUse:
    """One model ``/api/ps`` listed. ``nbytes is None`` means the size is unknown."""

    name: str
    nbytes: int | None
    owned: bool = False
    since: float = 0.0


@dataclass(frozen=True)
class Victim:
    """Something this process may unload. ``kind`` is ``ollama``, ``checker``, or ``chat``."""

    kind: str
    key: str


@dataclass(frozen=True)
class SwapPlan:
    """``fits_now`` with an empty victim list, an ordered victim list, or ``blocked``.

    ``blocked`` is a reason code. ``checker-busy`` means a loading or in-flight
    checker is the only thing in the way. That is not permission to stop it.
    """

    fits_now: bool
    victims: tuple
    blocked: str | None = None


def chat_footprint(model_path, mmproj_path="", ctx=None, kv=None, exe=None):
    """Bytes for one chat model, or None when the size or the header is unreadable.

    ``kv`` is ``q8_0`` only when ``exe`` advertises ``-fa``, ``-ctk``, and
    ``-ctv``. Otherwise it is ``f16``. ``ctx`` defaults to ``chat_ctx()``.
    ``exe`` is optional because the flag probe needs the server binary; the
    published arguments did not include it.
    """
    weights = _weights_size(model_path)
    if weights is None or weights <= 0:
        return None
    projector = 0
    if mmproj_path:
        projector = _file_size(mmproj_path)
        if projector is None:
            return None
    header = read_header(model_path)
    if not _header_usable(header):
        return None
    try:
        ctx_n = int(chat_ctx() if ctx is None else ctx)
    except (TypeError, ValueError):
        return None
    kind = _kv_type(kv, exe)
    size = footprint(weights, projector, ctx_n, kind, header)
    if size <= 0:
        return None
    return int(size)


def plan_llama_job(needed, rows, ollama, view, budget, *, keep_alias: str = ""):
    """Llama.cpp fit. ``budget`` is a ``GpuBudget``. Unknown never fits."""
    return _plan(needed, rows, ollama, view, keep_alias=keep_alias, fits=_llama_fits(budget))


def plan_ollama_job(needed, rows, ollama, view, budget, *, keep_alias: str = ""):
    """Ollama fit beside managed servers. ``budget`` is ``local_queue.Budget`` (4 GiB reserve)."""
    return _plan(needed, rows, ollama, view, keep_alias=keep_alias, fits=_ollama_fits(budget))


def _plan(needed, rows, ollama, view, *, keep_alias: str, fits) -> SwapPlan:
    rows = list(rows or [])
    uses = [_as_use(item) for item in (ollama or [])]
    reason = _unknown_reason(needed, rows, uses, view)
    if reason:
        return SwapPlan(False, (), reason)
    keep = str(keep_alias or "")

    def ok(dropped: frozenset) -> bool:
        return bool(fits(int(needed), rows, uses, view, dropped, keep))

    if ok(frozenset()):
        return SwapPlan(True, (), None)
    victims: list[Victim] = []
    dropped: set[tuple[str, str]] = set()

    def take(victim: Victim) -> bool:
        victims.append(victim)
        dropped.add((victim.kind, victim.key))
        return ok(frozenset(dropped))

    owned = [item for item in uses if item.owned and item.name != keep and item.nbytes is not None]
    for item in sorted(owned, key=lambda row: (float(row.since), row.name)):
        if take(Victim("ollama", item.name)):
            return SwapPlan(False, tuple(victims), None)
    for row in _idle(rows, "checker", keep):
        if take(Victim("checker", row.alias)):
            return SwapPlan(False, tuple(victims), None)
    for row in _idle(rows, "chat", keep):
        if take(Victim("chat", row.alias)):
            return SwapPlan(False, tuple(victims), None)
    if _checker_is_the_blocker(rows, uses, view, needed, dropped, keep, fits):
        return SwapPlan(False, (), "checker-busy")
    if not fits(int(needed), [], [], _EMPTY_VIEW, frozenset(), keep):
        # Nothing else is to blame: the estimate alone is over the card budget.
        return SwapPlan(False, (), "model-too-big")
    return SwapPlan(False, (), "no-room")


def _checker_is_the_blocker(rows, uses, view, needed, dropped, keep, fits) -> bool:
    busy = [row for row in rows if str(getattr(row, "kind", "")) == "checker" and not _evictable(row)]
    if not busy:
        return False
    hypothetical = set(dropped)
    for row in busy:
        hypothetical.add(("checker", str(row.alias)))
    return bool(fits(int(needed), rows, uses, view, frozenset(hypothetical), keep))


def _llama_fits(budget):
    def fits(needed, rows, uses, view, dropped, keep) -> bool:
        own = _own_bytes(rows, uses, dropped, keep)
        if own is None:
            return False
        return bool(budget.fits_view(needed, own, view))

    return fits


def _ollama_fits(budget):
    def fits(needed, rows, uses, view, dropped, keep) -> bool:
        own = _own_bytes(rows, uses, dropped, keep)
        if own is None or view is None or view.unknown:
            return False
        others = resident_bytes(view)
        if others is None:
            return False
        used = int(needed) + sum(own) + sum(int(item) for item in others)
        return used <= int(budget.usable)

    return fits


def _own_bytes(rows, uses, dropped, keep):
    own = []
    for row in rows:
        alias = str(getattr(row, "alias", ""))
        if alias == keep or (str(getattr(row, "kind", "")), alias) in dropped:
            continue
        try:
            size = int(row.nbytes)
        except (TypeError, ValueError, AttributeError):
            return None
        if size < 0:
            return None
        own.append(size)
    for item in uses:
        if item.name == keep or ("ollama", item.name) in dropped:
            continue
        if item.nbytes is None:
            return None
        own.append(int(item.nbytes))
    return own


def _unknown_reason(needed, rows, uses, view) -> str | None:
    try:
        size = int(needed)
    except (TypeError, ValueError):
        return "residency-unknown"
    if size <= 0:
        return "residency-unknown"
    if view is None or getattr(view, "unknown", True):
        return "residency-unknown"
    for row in rows:
        try:
            nbytes = int(row.nbytes)
        except (TypeError, ValueError, AttributeError):
            return "residency-unknown"
        if nbytes <= 0:
            return "residency-unknown"
    for item in uses:
        if item.nbytes is None or int(item.nbytes) <= 0:
            return "residency-unknown"
    return None


def _idle(rows, kind: str, keep: str):
    chosen = [row for row in rows if str(getattr(row, "kind", "")) == kind and str(row.alias) != keep and _evictable(row)]
    return sorted(chosen, key=lambda row: (float(getattr(row, "since", 0.0) or 0.0), str(row.alias)))


def _evictable(row) -> bool:
    if not getattr(row, "started_here", False):
        return False
    if getattr(row, "in_flight", False) or getattr(row, "loading", False):
        return False
    return True


def _as_use(item) -> OllamaUse:
    if isinstance(item, OllamaUse):
        return item
    if isinstance(item, tuple):
        name = str(item[0])
        nbytes = item[1] if len(item) > 1 else None
        owned = bool(item[2]) if len(item) > 2 else False
        since = float(item[3]) if len(item) > 3 else 0.0
        return OllamaUse(name, _int_or_none(nbytes), owned, since)
    return OllamaUse(
        str(getattr(item, "name", "")),
        _int_or_none(getattr(item, "nbytes", None)),
        bool(getattr(item, "owned", False)),
        float(getattr(item, "since", 0.0) or 0.0),
    )


def _int_or_none(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _header_usable(header) -> bool:
    if not isinstance(header, dict) or not header:
        return False
    for key in header:
        if isinstance(key, str) and (key == "general.architecture" or key.endswith(".block_count")):
            return True
    return False


def _kv_type(kv, exe) -> str:
    if kv:
        return str(kv)
    if exe and _quant_flags(exe):
        return "q8_0"
    return "f16"


def _quant_flags(exe) -> bool:
    try:
        flags = probe_flags(exe)
    except Exception:
        return False
    return bool(getattr(flags, "fa", False) and getattr(flags, "ctk", False) and getattr(flags, "ctv", False))


def _weights_size(path):
    """Model weights on disk, every part of a split GGUF summed (LDS-122)."""
    if not path:
        return None
    try:
        from core.runtime.gguf import split_total_size

        return split_total_size(path)
    except Exception:
        return None


def _file_size(path):
    if not path:
        return None
    try:
        if not os.path.isfile(path):
            return None
        return int(os.path.getsize(path))
    except OSError:
        return None
