"""Voice capability probe (owner: Rivet).

Reuses core.model_capabilities.detect_chat_capabilities (the same native
video/audio checks watch_video uses). Unknown or failed probes mean the
modality is not supported. Results are cached per (backend, model).
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from dataclasses import dataclass

# Cloud models whose names indicate spoken audio *output*, not just audio input.
# Local backends never get a name-only audio-out yes: unknown stays unsupported.
_AUDIO_OUT_RE = re.compile(
    r"(?:^|[/:_\-])(?:"
    r"gpt[_\-.]?4o[_\-.]?(?:mini[_\-.]?)?(?:audio|realtime)"
    r"|gpt[_\-.]?4o[_\-.]?mini[_\-.]?tts"
    r"|gemini[_\-.]?(?:2(?:\.\d+)?|3(?:\.\d+)?)[^\s/]*?(?:audio|tts|live)"
    r"|qwen(?:2\.5|3(?:\.\d+)?)?[_\-.]?omni"
    r")(?:$|[/:._\-])",
    re.I,
)

_CACHE_TTL_S = 60.0
_lock = threading.Lock()
_cache: dict[tuple[str, str], tuple[float, "VoiceCaps"]] = {}


@dataclass
class VoiceCaps:
    native_audio_in: bool
    native_audio_out: bool
    notes: str = ""


def reset_for_tests() -> None:
    """Drop the probe cache. Tests only."""
    with _lock:
        _cache.clear()


def _fail_closed(notes: str) -> VoiceCaps:
    return VoiceCaps(native_audio_in=False, native_audio_out=False, notes=notes)


def _active_backend_model() -> tuple[str, str]:
    backend = ""
    model = ""
    try:
        from core import client as C

        backend = str(C._provider_backend() or "")
        model = str(C._model() or "")
    except Exception:
        pass
    return backend, model


def _native_audio_out(backend: str, model: str, caps) -> bool:
    """True only with explicit evidence of spoken audio output. Unknown is False."""
    b = (backend or "").strip().lower()
    if b == "groq":
        b = "cloud"
    m = (model or "").strip()
    if not m:
        return False

    if b in ("llamacpp", "ollama"):
        # Local /props and /api/show "audio" flags mean input, matching
        # model_capabilities. Output stays unsupported unless a future probe
        # reports it explicitly.
        extra = _local_audio_out(b, m)
        return bool(extra)

    if _AUDIO_OUT_RE.search(m):
        return True
    # Audio-in alone is not audio-out.
    _ = caps
    return False


def _local_audio_out(backend: str, model: str) -> bool:
    """Best-effort local output probe. Any miss or error is False."""
    try:
        if backend == "ollama":
            from core.model_capabilities import _ollama_show_capabilities

            show_caps = _ollama_show_capabilities(model)
            if not show_caps:
                return False
            lowered = {str(c).strip().lower() for c in show_caps}
            return bool(lowered & {"audio-out", "audio_out", "tts", "speech", "audio-output"})
        if backend == "llamacpp":
            from core.model_capabilities import _llamacpp_props_modalities

            # Existing helper only returns (vision, audio-in). No output flag.
            _ = _llamacpp_props_modalities
            return False
    except Exception:
        return False
    return False


def _probe_sync() -> VoiceCaps:
    backend, model = _active_backend_model()
    key = ((backend or "").strip().lower(), (model or "").strip())
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < _CACHE_TTL_S:
            return hit[1]

    try:
        from core.model_capabilities import detect_chat_capabilities

        caps = detect_chat_capabilities(backend or None, model or None)
    except Exception as exc:
        result = _fail_closed(f"probe failed: {type(exc).__name__}")
        with _lock:
            _cache[key] = (now, result)
        return result

    try:
        audio_in = bool(getattr(caps, "audio", False))
        audio_out = _native_audio_out(
            getattr(caps, "backend", backend) or backend,
            getattr(caps, "model", model) or model,
            caps,
        )
        source = str(getattr(caps, "source", "") or "unknown")
        notes = (
            f"backend={getattr(caps, 'backend', backend) or backend or '?'} "
            f"model={getattr(caps, 'model', model) or model or '?'} "
            f"source={source} in={int(audio_in)} out={int(audio_out)}"
        )
        result = VoiceCaps(native_audio_in=audio_in, native_audio_out=audio_out, notes=notes)
    except Exception as exc:
        result = _fail_closed(f"probe failed: {type(exc).__name__}")

    with _lock:
        _cache[key] = (time.monotonic(), result)
    return result


async def probe_voice_caps(bot, guild_id) -> VoiceCaps:
    """Native audio-in / audio-out of the active chat model. Never raises.

    ``bot`` and ``guild_id`` are accepted for the contract; capability is a
    property of the configured model/provider, not of a guild.
    """
    _ = (bot, guild_id)
    try:
        return await asyncio.to_thread(_probe_sync)
    except Exception as exc:
        return _fail_closed(f"probe failed: {type(exc).__name__}")
