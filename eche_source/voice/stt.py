"""Speech-to-text backend (owner: Rivet).

When the chat model lacks native audio-in, Discord 48 kHz stereo PCM is
resampled to 16 kHz mono and transcribed with faster-whisper ``small``
(the same model family, folder, CPU int8 settings and VAD defaults as
core.watch_listen). The model loads on first need and is fully released
on unload. Native audio-in skips Whisper entirely.
"""

from __future__ import annotations

import asyncio
import gc
import io
import math
import os
import struct
import subprocess
import threading
import time
import wave
from dataclasses import dataclass

from voice.capabilities import VoiceCaps

try:
    import numpy as _np
except Exception:  # optional until faster-whisper is installed
    _np = None

WHISPER_RATE = 16000
MIN_SECONDS = 0.12
NO_SPEECH_PROB = 0.6
TRANSCRIBE_DEADLINE_S = 30.0
LOAD_WAIT_S = 45.0

_lock = threading.Lock()
_model = None
_model_name = ""
_load_error = ""
_loading: threading.Thread | None = None
_backend_native: "STTBackend | None" = None
_backend_whisper: "STTBackend | None" = None


@dataclass
class Transcript:
    text: str
    confidence: float
    no_speech_prob: float
    language: str | None
    duration_s: float


def reset_for_tests() -> None:
    """Drop cached backends and any loaded model. Tests only."""
    global _backend_native, _backend_whisper
    _unload_model()
    _backend_native = None
    _backend_whisper = None


def _empty(duration_s: float = 0.0, no_speech: float = 1.0) -> Transcript:
    return Transcript(text="", confidence=0.0, no_speech_prob=no_speech, language=None, duration_s=duration_s)


def _whisper_name() -> str:
    """Voice STT always uses faster-whisper small, matching Eche's default listen model."""
    return "small"


def _whisper_folder() -> str:
    try:
        from core.watch_listen import model_folder

        return model_folder()
    except Exception:
        try:
            from core.paths import user_dir

            root = user_dir()
        except Exception:
            root = os.path.join(os.path.expanduser("~"), ".eche")
        return os.path.join(root, "models", "whisper")


def _whisper_threads() -> int:
    try:
        from core.watch_listen import _threads

        return int(_threads())
    except Exception:
        return 8


def _compute_type() -> str:
    try:
        from core.watch_listen import COMPUTE_TYPE

        return COMPUTE_TYPE
    except Exception:
        return "int8"


def _looks_like_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _looks_like_ogg(data: bytes) -> bool:
    return len(data) >= 4 and data[:4] == b"OggS"


def _looks_like_opus_head(data: bytes) -> bool:
    return b"OpusHead" in data[:64]


def _decode_wav(data: bytes) -> tuple[bytes, int, int]:
    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError("wav sample width")
    return frames, rate, channels


def _decode_compressed(data: bytes) -> tuple[bytes, int, int]:
    """OGG/Opus (or other ffmpeg-readable audio) -> 48 kHz stereo s16le PCM."""
    import tempfile

    try:
        from core.paths import find_ffmpeg
        ffmpeg = find_ffmpeg() or ""
    except Exception:
        ffmpeg = ""
    if not ffmpeg:
        import shutil

        ffmpeg = shutil.which("ffmpeg") or ""
    if not ffmpeg:
        raise RuntimeError("ffmpeg missing")
    suffix = ".ogg" if _looks_like_ogg(data) else ".audio"
    with tempfile.TemporaryDirectory(prefix="eche-stt-") as folder:
        src = os.path.join(folder, "in" + suffix)
        with open(src, "wb") as handle:
            handle.write(data)
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", src,
             "-ac", "2", "-ar", "48000", "-f", "s16le", "-"],
            capture_output=True, timeout=20, check=False, **kwargs,
        )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("decode failed")
    return proc.stdout, 48000, 2


def _as_pcm(data: bytes, sample_rate: int, channels: int) -> tuple[bytes, int, int]:
    raw = bytes(data or b"")
    if not raw:
        return b"", sample_rate, channels
    if _looks_like_wav(raw):
        return _decode_wav(raw)
    if _looks_like_ogg(raw) or _looks_like_opus_head(raw):
        return _decode_compressed(raw)
    return raw, int(sample_rate or 48000), int(channels or 2)


def _s16_samples(pcm: bytes) -> list[int]:
    n = len(pcm) // 2
    if n <= 0:
        return []
    return list(struct.unpack("<" + "h" * n, pcm[: n * 2]))


def _downmix_mono(samples: list[int], channels: int) -> list[float]:
    ch = max(1, int(channels or 1))
    if ch == 1:
        return [s / 32768.0 for s in samples]
    frames = len(samples) // ch
    out: list[float] = []
    for i in range(frames):
        acc = 0
        base = i * ch
        for c in range(ch):
            acc += samples[base + c]
        out.append((acc / ch) / 32768.0)
    return out


def _channel_mono(samples: list[int], channels: int, index: int) -> list[float]:
    ch = max(1, int(channels or 1))
    frames = len(samples) // ch
    return [samples[i * ch + index] / 32768.0 for i in range(frames)]


def _rms(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _channels_differ(samples: list[int], channels: int) -> bool:
    if channels < 2 or len(samples) < 4:
        return False
    left = _channel_mono(samples, channels, 0)
    right = _channel_mono(samples, channels, 1)
    if _rms(left) < 0.01 or _rms(right) < 0.01:
        return False
    n = min(len(left), len(right), 48000)
    if n <= 0:
        return False
    diff = sum(abs(left[i] - right[i]) for i in range(n)) / n
    return diff > 0.04


def resample_linear(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    if not samples or src_rate <= 0 or dst_rate <= 0:
        return []
    if src_rate == dst_rate:
        return list(samples)
    n_src = len(samples)
    n_dst = max(1, int(round(n_src * (dst_rate / float(src_rate)))))
    if n_src == 1:
        return [samples[0]] * n_dst
    out: list[float] = []
    scale = (n_src - 1) / float(max(1, n_dst - 1))
    for i in range(n_dst):
        pos = i * scale
        left = int(pos)
        right = min(left + 1, n_src - 1)
        frac = pos - left
        out.append(samples[left] * (1.0 - frac) + samples[right] * frac)
    return out


def pcm_to_whisper_audio(
    pcm: bytes, sample_rate: int = 48000, channels: int = 2
) -> tuple[list[float], float, list[list[float]]]:
    """Discord PCM/WAV/Opus -> (mixed 16 kHz mono, duration_s, optional per-channel 16 kHz)."""
    raw, rate, ch = _as_pcm(pcm, sample_rate, channels)
    samples = _s16_samples(raw)
    ch = max(1, ch)
    frames = len(samples) // ch if ch else 0
    duration = (frames / float(rate)) if rate else 0.0
    mixed = _downmix_mono(samples, ch)
    mixed_16 = resample_linear(mixed, rate, WHISPER_RATE)
    extras: list[list[float]] = []
    if _channels_differ(samples, ch):
        extras.append(resample_linear(_channel_mono(samples, ch, 0), rate, WHISPER_RATE))
        extras.append(resample_linear(_channel_mono(samples, ch, 1), rate, WHISPER_RATE))
    return mixed_16, duration, extras


def _is_silent(samples: list[float]) -> bool:
    if not samples:
        return True
    peak = max(abs(s) for s in samples)
    return peak < 0.008 and _rms(samples) < 0.003


def _load_model(name: str) -> None:
    global _model, _model_name, _load_error
    try:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from faster_whisper import WhisperModel

        folder = _whisper_folder()
        os.makedirs(folder, exist_ok=True)
        model = WhisperModel(
            name,
            device="cpu",
            compute_type=_compute_type(),
            cpu_threads=_whisper_threads(),
            num_workers=1,
            download_root=folder,
        )
        with _lock:
            _model, _model_name, _load_error = model, name, ""
    except Exception as exc:
        with _lock:
            _load_error = type(exc).__name__
            _model = None
            _model_name = ""


def _get_model(name: str, wait_s: float = LOAD_WAIT_S):
    global _loading, _load_error
    with _lock:
        if _model is not None and _model_name == name:
            return _model
        if _loading is None or not _loading.is_alive():
            _load_error = ""
            _loading = threading.Thread(target=_load_model, args=(name,), name="eche-voice-whisper", daemon=True)
            _loading.start()
        thread = _loading
    thread.join(max(0.0, wait_s))
    with _lock:
        if _model is not None and _model_name == name:
            return _model
        if _load_error:
            raise RuntimeError(_load_error)
    return None


def _unload_model() -> None:
    global _model, _model_name, _load_error, _loading
    with _lock:
        model = _model
        _model = None
        _model_name = ""
        _load_error = ""
        thread = _loading
        _loading = None
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=0.1)
    if model is not None:
        close = getattr(model, "close", None) or getattr(getattr(model, "model", None), "unload_model", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        del model
    gc.collect()
    try:
        import torch

        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _confidence_from_logprob(avg_logprob: float) -> float:
    # avg_logprob is typically in [-1, 0]; map to 0..1 without claiming calibration.
    try:
        value = math.exp(float(avg_logprob))
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return max(0.0, min(1.0, value))


def _transcribe_samples(model, samples: list[float]) -> Transcript:
    if not samples:
        return _empty()
    audio = samples
    if _np is not None:
        audio = _np.asarray(samples, dtype=_np.float32)
    segments, info = model.transcribe(
        audio,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
        without_timestamps=False,
    )
    texts: list[str] = []
    confs: list[float] = []
    nsp_vals: list[float] = []
    stop = time.monotonic() + TRANSCRIBE_DEADLINE_S
    for seg in segments:
        if time.monotonic() > stop:
            break
        text = " ".join(str(getattr(seg, "text", "") or "").split())
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        nsp_vals.append(nsp)
        if not text or nsp > NO_SPEECH_PROB:
            continue
        texts.append(text)
        confs.append(_confidence_from_logprob(getattr(seg, "avg_logprob", -1.0)))
    language = None
    if info is not None:
        language = getattr(info, "language", None) or None
        if language is not None:
            language = str(language)
    duration = float(getattr(info, "duration", 0.0) or 0.0) if info is not None else (len(samples) / float(WHISPER_RATE))
    if not texts:
        nsp = max(nsp_vals) if nsp_vals else 1.0
        return Transcript(text="", confidence=0.0, no_speech_prob=nsp, language=language, duration_s=duration)
    confidence = sum(confs) / len(confs) if confs else 0.0
    nsp = min(nsp_vals) if nsp_vals else 0.0
    return Transcript(
        text=" ".join(texts),
        confidence=confidence,
        no_speech_prob=nsp,
        language=language,
        duration_s=duration,
    )


def _merge_transcripts(parts: list[Transcript], duration: float) -> Transcript:
    kept = [p for p in parts if p.text]
    if not kept:
        nsp = max((p.no_speech_prob for p in parts), default=1.0)
        lang = next((p.language for p in parts if p.language), None)
        return Transcript(text="", confidence=0.0, no_speech_prob=nsp, language=lang, duration_s=duration)
    # Prefer the mixed transcript when it already captured speech; otherwise join unique channel texts.
    mixed = parts[0]
    if mixed.text:
        mixed.duration_s = duration or mixed.duration_s
        return mixed
    seen: list[str] = []
    for part in kept:
        if part.text not in seen:
            seen.append(part.text)
    best = max(kept, key=lambda p: p.confidence)
    return Transcript(
        text=" ".join(seen),
        confidence=best.confidence,
        no_speech_prob=min(p.no_speech_prob for p in kept),
        language=best.language,
        duration_s=duration or best.duration_s,
    )


class STTBackend:
    async def transcribe(
        self, pcm: bytes, sample_rate: int = 48000, channels: int = 2
    ) -> Transcript:
        raise NotImplementedError("Implemented by Rivet")

    async def unload(self) -> None:
        raise NotImplementedError("Implemented by Rivet")


class NativeSTTBackend(STTBackend):
    """Native audio-in: do not load Whisper. Callers send audio to the model."""

    async def transcribe(
        self, pcm: bytes, sample_rate: int = 48000, channels: int = 2
    ) -> Transcript:
        def _work() -> Transcript:
            try:
                _samples, duration, _extra = pcm_to_whisper_audio(pcm or b"", sample_rate, channels)
            except Exception:
                duration = 0.0
            return Transcript(
                text="",
                confidence=0.0,
                no_speech_prob=0.0,
                language=None,
                duration_s=duration,
            )

        return await asyncio.to_thread(_work)

    async def unload(self) -> None:
        return None


class WhisperSTTBackend(STTBackend):
    """Local faster-whisper fallback. Loads on first transcribe that needs it."""

    def __init__(self) -> None:
        self._loaded = False

    async def transcribe(
        self, pcm: bytes, sample_rate: int = 48000, channels: int = 2
    ) -> Transcript:
        return await asyncio.to_thread(self._transcribe_sync, pcm, sample_rate, channels)

    def _transcribe_sync(self, pcm: bytes, sample_rate: int, channels: int) -> Transcript:
        try:
            mixed, duration, extras = pcm_to_whisper_audio(pcm or b"", sample_rate, channels)
        except Exception:
            return _empty()
        if duration < MIN_SECONDS or not mixed or _is_silent(mixed):
            return _empty(duration_s=duration)
        name = _whisper_name() or "small"
        try:
            model = _get_model(name)
        except Exception:
            return _empty(duration_s=duration)
        if model is None:
            return _empty(duration_s=duration)
        self._loaded = True
        try:
            parts = [_transcribe_samples(model, mixed)]
            if extras and not parts[0].text:
                for channel in extras:
                    if channel and not _is_silent(channel):
                        parts.append(_transcribe_samples(model, channel))
            result = _merge_transcripts(parts, duration)
            if not result.duration_s:
                result.duration_s = duration
            return result
        except Exception:
            return _empty(duration_s=duration)

    async def unload(self) -> None:
        await asyncio.to_thread(_unload_model)
        self._loaded = False


def get_stt(caps: VoiceCaps) -> STTBackend:
    """Lazy backend: native path when audio-in exists, otherwise Whisper."""
    global _backend_native, _backend_whisper
    native = bool(getattr(caps, "native_audio_in", False))
    if native:
        if _backend_native is None:
            _backend_native = NativeSTTBackend()
        return _backend_native
    if _backend_whisper is None:
        _backend_whisper = WhisperSTTBackend()
    return _backend_whisper
