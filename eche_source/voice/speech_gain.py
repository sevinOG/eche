"""Stdlib-only gain and soft limiting for Discord voice-chat speech."""

from __future__ import annotations

import array
import audioop
import math
import os
import sys
from functools import lru_cache

DEFAULT_SPEECH_GAIN = 1.6
SPEECH_CEILING = int(32767 * 10 ** (-1.0 / 20.0))  # -1 dBFS
_KNEE = int(SPEECH_CEILING * 0.72)


def speech_gain() -> float:
    raw = os.environ.get("ECHE_VOICE_SPEECH_GAIN", "").strip()
    if not raw:
        return DEFAULT_SPEECH_GAIN
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_SPEECH_GAIN
    if not math.isfinite(value):
        return DEFAULT_SPEECH_GAIN
    return min(3.0, max(0.5, value))


@lru_cache(maxsize=1)
def _table(gain: float) -> array.array:
    """Map every s16 sample: linear below the knee, smooth tanh above it."""
    room = SPEECH_CEILING - _KNEE
    out = array.array("h", [0]) * 65536
    for i in range(65536):
        sample = i if i < 32768 else i - 65536
        x = sample * gain
        magnitude = abs(x)
        if magnitude > _KNEE:
            magnitude = _KNEE + room * math.tanh((magnitude - _KNEE) / room)
        value = int(round(magnitude))
        out[i] = -value if x < 0 else value
    return out


def amplify_speech(pcm: bytes) -> bytes:
    """Apply the configured speech gain once to an s16le utterance."""
    if not pcm:
        return pcm
    gain = speech_gain()
    if gain == 1.0:
        return pcm
    end = len(pcm) & ~1
    body, tail = (pcm, b"") if end == len(pcm) else (pcm[:end], pcm[end:])
    if not body:
        return pcm
    if gain < 1.0 or audioop.max(body, 2) * gain <= _KNEE:
        return audioop.mul(body, 2, gain) + tail

    samples = array.array("H")
    samples.frombytes(body)
    if sys.byteorder != "little":
        samples.byteswap()
    out = array.array("h", map(_table(gain).__getitem__, samples))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes() + tail
