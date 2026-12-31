"""Per-stage voice receive counters, written to stderr so Waerhouse keeps them in eche.log.

One summary line per guild about every 10 s while audio is flowing, plus one line per
turn decision. Counters only; transcripts are clipped.
"""
from __future__ import annotations

import sys
import threading
import time

SUMMARY_EVERY_S = 10.0

_lock = threading.Lock()
_counts: dict[str, dict[str, float]] = {}
_last_summary: dict[str, float] = {}
_dirty: dict[str, bool] = {}


def _emit(line: str) -> None:
    try:
        print(line, file=sys.stderr, flush=True)
    except Exception:
        pass


def bump(stage: str, n: float = 1, guild: str = "all") -> None:
    now = time.monotonic()
    line = ""
    with _lock:
        counts = _counts.setdefault(guild, {})
        counts[stage] = counts.get(stage, 0) + n
        _dirty[guild] = True
        last = _last_summary.get(guild)
        if last is None:
            _last_summary[guild] = now
        elif now - last >= SUMMARY_EVERY_S:
            _last_summary[guild] = now
            line = _format(guild, counts)
            _dirty[guild] = False
    if line:
        _emit(line)


def _format(guild: str, counts: dict[str, float]) -> str:
    parts = " ".join(f"{k}={int(v) if float(v).is_integer() else round(v, 1)}" for k, v in sorted(counts.items()))
    return f"voice stages guild={guild}: {parts}"


def decision(guild, speaker, text: str, confidence: float, no_speech: float, action: str, reason: str) -> None:
    clipped = " ".join(str(text or "").split())[:80]
    _emit(
        f"voice turn guild={guild} speaker={speaker} action={action} reason={reason} "
        f"conf={float(confidence or 0):.2f} no_speech={float(no_speech or 0):.2f} text={clipped!r}"
    )


def event(message: str) -> None:
    _emit(f"voice: {message}")


def snapshot() -> dict[str, dict[str, float]]:
    with _lock:
        return {g: dict(c) for g, c in _counts.items()}


def reset_for_tests() -> None:
    with _lock:
        _counts.clear()
        _last_summary.clear()
        _dirty.clear()
