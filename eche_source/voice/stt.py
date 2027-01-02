"""Speech-to-text backend (owner: Rivet).

Discord 48 kHz stereo PCM is resampled to 16 kHz mono and transcribed
with faster-whisper ``small`` (the same model family, folder, CPU int8
settings and VAD defaults as core.watch_listen). The model loads on first
need and is fully released on unload. ``transcribe()`` always runs Whisper
when asked for text, even if the capability probe reports native audio-in:
live VC turns still need a transcript. Native-in can still attach raw
audio for voice messages in the session layer.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import io
import math
import os
import struct
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass

from voice.capabilities import VoiceCaps

_np = None
_np_checked = False
_np_lock = threading.Lock()
_warmup_lock = threading.Lock()
_warmup_thread: threading.Thread | None = None
_warmup_started = False
_subprocess_prewarm_done = threading.Event()
_warmup_done = threading.Event()
_WARMUP_MODULES = ("numpy", "onnxruntime", "kokoro_onnx")
_SUBPROCESS_PREWARM_MODULES = ("numpy", "onnxruntime", "kokoro_onnx", "ctranslate2", "faster_whisper")
_SUBPROCESS_PREWARM_TIMEOUT_S = 180.0
_SUBPROCESS_PREWARM_CODE = (
    "import importlib, time\n"
    "out = []\n"
    f"for name in {_SUBPROCESS_PREWARM_MODULES!r}:\n"
    "    t0 = time.monotonic()\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "        out.append(f'{name}:{time.monotonic() - t0:.2f}s')\n"
    "    except Exception:\n"
    "        pass\n"
    "print(', '.join(out))\n"
)


def _hidden_subprocess_kwargs() -> dict:
    """Suppress console window popup on Windows when spawning helper processes."""
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        return {"creationflags": flags}
    return {}


def _prewarm_command_and_env() -> tuple[list[str], dict | None]:
    """Child command and environment for the pre-warm.

    On Windows a venv Scripts python.exe is a redirector that starts the base
    interpreter as a second process. Launch the base interpreter directly and
    point it at this venv with __PYVENV_LAUNCHER__ (what multiprocessing does),
    so there is one child, it sees the venv's packages, and a timeout kills it.
    """
    exe = sys.executable
    env = None
    base = getattr(sys, "_base_executable", None)
    if (
        os.name == "nt"
        and base
        and sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        and not getattr(sys, "frozen", False)
        and os.path.normcase(os.path.abspath(base)) != os.path.normcase(os.path.abspath(exe))
    ):
        exe = base
        env = dict(os.environ)
        env["__PYVENV_LAUNCHER__"] = sys.executable
    return [exe, "-c", _SUBPROCESS_PREWARM_CODE], env


def _prewarm_in_subprocess(timeout: float = _SUBPROCESS_PREWARM_TIMEOUT_S) -> bool:
    """Import heavy native voice modules in a child process so LoadLibrary/AV scans do not hold our GIL."""
    if (os.environ.get("ECHE_SKIP_SUBPROCESS_PREWARM") or "").strip() == "1":
        return True
    t0 = time.monotonic()
    try:
        cmd, env = _prewarm_command_and_env()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            **_hidden_subprocess_kwargs(),
        )
        elapsed = time.monotonic() - t0
        detail = (proc.stdout or "").strip() or "none"
        _log_warmup(
            f"[voice] subprocess pre-warm exited {proc.returncode} in {elapsed:.2f}s (loaded: {detail})"
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        _log_warmup(f"[voice] subprocess pre-warm timed out after {elapsed:.2f}s")
        return False
    except Exception as exc:
        elapsed = time.monotonic() - t0
        _log_warmup(f"[voice] subprocess pre-warm failed after {elapsed:.2f}s: {exc}")
        return False


def _get_np():
    """Return numpy, sharing the single-flight import with startup warm-up."""
    global _np, _np_checked
    if _np is not None or _np_checked:
        return _np
    # If startup warm-up is running its out-of-process pre-warm, wait for it so a voice
    # turn does not race it and trigger a GIL-holding cold DLL load in-process.
    if _warmup_started and not _subprocess_prewarm_done.is_set():
        _subprocess_prewarm_done.wait(timeout=LOAD_WAIT_S)
    # A cold numpy DLL load on the event loop thread can stall the loop (and hold
    # the Windows loader lock). If we are on the loop and the pool exists, load it
    # on a pre-started worker instead.
    pool = None
    try:
        from core import worker_pool

        if worker_pool.on_event_loop_thread():
            pool = worker_pool.get_pool()
    except Exception:
        pool = None
    if pool is not None:
        try:
            return pool.submit(_import_np_locked).result()
        except RuntimeError:
            pass
    return _import_np_locked()


def _import_np_locked():
    global _np, _np_checked
    with _np_lock:
        if _np is not None or _np_checked:
            return _np
        try:
            import numpy as _mod
            _np = _mod
        except Exception:  # optional until faster-whisper is installed
            _np = None
        finally:
            _np_checked = True
    return _np


def _log_warmup(message: str) -> None:
    try:
        from core.debuglog import dprint
        dprint(message)
    except Exception:
        pass


def _run_startup_warmup() -> None:
    t0 = time.monotonic()
    _log_warmup("[voice] startup warm-up started")
    loaded: list[str] = []
    if "numpy" in sys.modules:
        # Loaded on the main thread before bot.run() (core/native_preload). Nothing
        # to import here, so no native DLL load races a thread start on the loop.
        _subprocess_prewarm_done.set()
        _warmup_done.set()
        _log_warmup("[voice] startup warm-up skipped: native modules already loaded")
        return
    try:
        try:
            _prewarm_in_subprocess()
        finally:
            _subprocess_prewarm_done.set()
        t_np = time.monotonic()
        if _get_np() is not None:
            loaded.append(f"numpy:{time.monotonic() - t_np:.2f}s")
        for mod_name in _WARMUP_MODULES[1:]:
            tm = time.monotonic()
            try:
                __import__(mod_name)
                loaded.append(f"{mod_name}:{time.monotonic() - tm:.2f}s")
            except Exception:
                pass
    finally:
        _subprocess_prewarm_done.set()
        _warmup_done.set()
        total = time.monotonic() - t0
        summary = ", ".join(loaded) if loaded else "none"
        _log_warmup(f"[voice] startup warm-up finished in {total:.2f}s (loaded: {summary})")


class _PoolWarmupHandle:
    """Looks like the warm-up thread to callers (join / is_alive), but runs on a pool worker."""

    name = "voice-startup-warmup"

    def __init__(self, future: "concurrent.futures.Future") -> None:
        self._future = future

    def join(self, timeout: float | None = None) -> None:
        try:
            self._future.result(timeout=timeout)
        except Exception:
            pass

    def is_alive(self) -> bool:
        return not self._future.done()


def _start_warmup_runner():
    """Run the warm-up on a pre-started pool worker when the pool exists.

    Starting a new thread here runs on the event loop (voice cog setup), and the
    warm-up is exactly the code that loads native DLLs. Without a pool (tests,
    standalone tools) fall back to a dedicated thread.
    """
    try:
        from core import worker_pool

        pool = worker_pool.get_pool()
    except Exception:
        pool = None
    if pool is not None:
        try:
            return _PoolWarmupHandle(pool.submit(_run_startup_warmup))
        except RuntimeError:
            pass
    t = threading.Thread(
        target=_run_startup_warmup,
        name="voice-startup-warmup",
        daemon=True,
    )
    t.start()
    return t


def start_startup_warmup():
    """Warm up voice native deps in a child process first, then in-process on a daemon thread.

    Running LoadLibrary in a child process releases our GIL while Windows Defender scans
    fresh venv DLLs, so Discord setup_hook and gateway connect never stall. Single-flight:
    repeated calls return the same thread.
    """
    global _warmup_thread, _warmup_started
    if _warmup_done.is_set():
        return _warmup_thread
    with _warmup_lock:
        if _warmup_done.is_set():
            return _warmup_thread
        if _warmup_thread is not None and _warmup_thread.is_alive():
            return _warmup_thread
        _warmup_started = True
        t = _start_warmup_runner()
        _warmup_thread = t
        return t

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
_device = ""            # "cuda" or "cpu" for the loaded model
_compute = ""
_cuda_failed = False    # CUDA tried and failed this process; stay on CPU
# One worker: segments are transcribed one at a time, in arrival order.
# Concurrent Whisper calls on the CPU fight over the same cores and finish
# later than running them back to back (and can finish out of order).
_executor: concurrent.futures.ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()

ALLOWED_MODELS = (
    "tiny", "tiny.en", "base", "base.en", "small", "small.en",
    "distil-small.en", "distil-medium.en", "medium", "medium.en",
    "large-v3", "large-v3-turbo", "turbo", "distil-large-v3",
)


def _executor_get() -> concurrent.futures.ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="eche-voice-stt")
        return _executor


def _requested_backend() -> str:
    """STT engine preference: auto | whispercpp | faster_whisper (default auto)."""
    raw = (os.environ.get("ECHE_VOICE_STT_BACKEND") or "auto").strip().lower()
    return raw if raw in ("auto", "whispercpp", "faster_whisper") else "auto"


def stt_status() -> dict[str, str]:
    try:
        from voice.whispercpp_stt import get_whispercpp_server

        srv = get_whispercpp_server()
        if srv.is_ready():
            return {
                "backend": "whispercpp",
                "model": srv.model_key,
                "device": srv.device,
                "compute_type": "ggml",
            }
    except Exception:
        pass
    return {
        "backend": "faster_whisper",
        "model": _model_name,
        "device": _device,
        "compute_type": _compute,
    }


@dataclass
class Transcript:
    text: str
    confidence: float
    no_speech_prob: float
    language: str | None
    duration_s: float
    # Timing for this one clip: model time only, time spent waiting for the
    # single STT worker, and the clip length in seconds.
    stt_segment_ms: float = 0.0
    stt_queue_ms: float = 0.0
    audio_s: float = 0.0
    device: str = ""
    backend: str = ""


def reset_for_tests() -> None:
    """Drop cached backends and any loaded model. Tests only."""
    global _backend_native, _backend_whisper
    _unload_model()
    try:
        from voice import whispercpp_stt

        whispercpp_stt.reset_for_tests()
    except Exception:
        pass
    _backend_native = None
    _backend_whisper = None


def _empty(duration_s: float = 0.0, no_speech: float = 1.0) -> Transcript:
    return Transcript(text="", confidence=0.0, no_speech_prob=no_speech, language=None, duration_s=duration_s)


def _whisper_name() -> str:
    """Voice STT model. Default stays faster-whisper small (already downloaded).

    ECHE_VOICE_STT_MODEL can pick another faster-whisper model, e.g. small.en,
    distil-small.en, base.en, or large-v3-turbo (worth it on a CUDA GPU).
    Weights download from Hugging Face on first use into the whisper model folder.
    """
    name = (os.environ.get("ECHE_VOICE_STT_MODEL") or "").strip()
    if name and name in ALLOWED_MODELS:
        return name
    return "small"


def _name_hint() -> dict:
    """Bias Whisper toward the bot's name so "Eche" is not written as Edgy/Edgey/Itchy.

    ECHE_VOICE_STT_HINT overrides the hint text; set it to "off" to disable.
    """
    from core.bot_identity import whisper_initial_prompt

    raw = os.environ.get("ECHE_VOICE_STT_HINT")
    hint = whisper_initial_prompt() if raw is None else raw.strip()
    if not hint or hint.lower() in ("off", "none", "0"):
        return {}
    # initial_prompt, not hotwords: in faster-whisper hotwords switch decoding to
    # the prompt path, which dropped or repeated words in testing.
    return {"initial_prompt": hint}


def _language_for(name: str) -> str | None:
    """Language hint. Default English: skips Whisper's language-detection pass.

    ECHE_VOICE_STT_LANGUAGE=auto restores detection; any other code forces it.
    English-only models (*.en) never detect language.
    """
    if name.endswith(".en"):
        return "en"
    raw = (os.environ.get("ECHE_VOICE_STT_LANGUAGE") or "en").strip().lower()
    if raw in ("auto", "detect", "none"):
        return None
    return raw or "en"


def _requested_device() -> str:
    raw = (os.environ.get("ECHE_VOICE_STT_DEVICE") or "auto").strip().lower()
    return raw if raw in ("auto", "cpu", "cuda") else "auto"


def _cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def _prepare_cuda_dlls() -> None:
    """Windows: let CTranslate2 find pip-installed CUDA DLLs (nvidia-* wheels), if any."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    try:
        import site

        roots = list(site.getsitepackages())
    except Exception:
        return
    for root in roots:
        nvidia = os.path.join(root, "nvidia")
        if not os.path.isdir(nvidia):
            continue
        for dirpath, _dirs, files in os.walk(nvidia):
            if any(f.lower().endswith(".dll") for f in files):
                try:
                    os.add_dll_directory(dirpath)
                except Exception:
                    pass
                os.environ["PATH"] = dirpath + os.pathsep + os.environ.get("PATH", "")


def _pick_device() -> tuple[str, str]:
    """(device, compute_type). CUDA only when requested/available and not failed before."""
    want = _requested_device()
    if want == "cpu" or _cuda_failed:
        return "cpu", _compute_type()
    if want == "cuda" or _cuda_device_count() > 0:
        compute = (os.environ.get("ECHE_VOICE_STT_COMPUTE") or "int8_float16").strip() or "int8_float16"
        return "cuda", compute
    return "cpu", _compute_type()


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


def _build_model(name: str, device: str, compute: str):
    from faster_whisper import WhisperModel

    folder = _whisper_folder()
    os.makedirs(folder, exist_ok=True)
    kwargs = dict(
        device=device,
        compute_type=compute,
        cpu_threads=_whisper_threads(),
        num_workers=1,
        download_root=folder,
    )
    model = WhisperModel(name, **kwargs)
    if device == "cuda":
        # Loading can succeed while the CUDA runtime DLLs are missing; the failure
        # then shows up on the first inference. Probe with a short silent clip.
        np_mod = _get_np()
        if np_mod is not None:
            list(model.transcribe(np_mod.zeros(WHISPER_RATE // 2, dtype=np_mod.float32), beam_size=1, language="en")[0])
    return model


def _load_model(name: str) -> None:
    global _model, _model_name, _load_error, _device, _compute, _cuda_failed
    try:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        device, compute = _pick_device()
        model = None
        if device == "cuda":
            _prepare_cuda_dlls()
            try:
                model = _build_model(name, "cuda", compute)
            except Exception as exc:
                _cuda_failed = True
                model = None
                _log(f"voice stt: CUDA unavailable ({type(exc).__name__}: {exc}); using CPU")
                device, compute = "cpu", _compute_type()
        if model is None:
            model = _build_model(name, "cpu", compute)
            device = "cpu"
        with _lock:
            _model, _model_name, _load_error = model, name, ""
            _device, _compute = device, compute
        _log(f"voice stt model ready model={name} device={device} compute_type={compute} "
             f"language={_language_for(name) or 'auto'}")
    except Exception as exc:
        with _lock:
            _load_error = type(exc).__name__
            _model = None
            _model_name = ""


def _log(message: str) -> None:
    try:
        from voice import stage_log

        stage_log.event(message)
    except Exception:
        pass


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
    global _model, _model_name, _load_error, _loading, _device, _compute
    try:
        from voice.whispercpp_stt import get_whispercpp_server

        get_whispercpp_server().stop()
    except Exception:
        pass
    _device, _compute = "", ""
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


def _transcribe_samples(model, samples: list[float], language: str | None = None) -> Transcript:
    if not samples:
        return _empty()
    audio = samples
    np_mod = _get_np()
    if np_mod is not None:
        audio = np_mod.asarray(samples, dtype=np_mod.float32)
    segments, info = model.transcribe(
        audio,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
        without_timestamps=False,
        language=language,
        **_name_hint(),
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


def _transcribe_via_whispercpp(
    srv,
    mixed: list[float],
    extras: list[list[float]],
    duration: float,
    language: str | None,
    prompt: str,
) -> Transcript | None:
    """Run one segment through the isolated whisper.cpp server; None -> fallback."""
    first = srv.transcribe_samples(mixed, language=language, prompt=prompt)
    if first is None:
        return None
    dev = srv.device
    parts = [
        Transcript(
            text=first["text"],
            confidence=first["confidence"],
            no_speech_prob=first["no_speech_prob"],
            language=first["language"],
            duration_s=first["duration_s"],
            device=dev,
            backend="whispercpp",
        )
    ]
    if extras and not parts[0].text:
        for channel in extras:
            if channel and not _is_silent(channel):
                ch_res = srv.transcribe_samples(channel, language=language, prompt=prompt)
                if ch_res is None:
                    return None
                parts.append(
                    Transcript(
                        text=ch_res["text"],
                        confidence=ch_res["confidence"],
                        no_speech_prob=ch_res["no_speech_prob"],
                        language=ch_res["language"],
                        duration_s=ch_res["duration_s"],
                        device=dev,
                        backend="whispercpp",
                    )
                )
    result = _merge_transcripts(parts, duration)
    if not result.duration_s:
        result.duration_s = duration
    result.audio_s = duration
    result.backend = "whispercpp"
    result.device = dev
    return result


class STTBackend:
    def warm_up(self) -> None:
        """Lazily start the whisper.cpp GPU STT server in the background."""
        if _requested_backend() in ("auto", "whispercpp"):
            try:
                from voice.whispercpp_stt import get_whispercpp_server

                get_whispercpp_server().ensure_ready_background()
            except Exception as exc:
                _log(f"voice stt whispercpp warm-up skipped ({type(exc).__name__})")

    async def transcribe(
        self, pcm: bytes, sample_rate: int = 48000, channels: int = 2
    ) -> Transcript:
        queued = time.monotonic()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_executor_get(), self._transcribe_sync, pcm, sample_rate, channels, queued)

    def _transcribe_sync(
        self, pcm: bytes, sample_rate: int, channels: int, queued: float | None = None
    ) -> Transcript:
        started = time.monotonic()
        queue_ms = max(0.0, (started - queued) * 1000.0) if queued is not None else 0.0
        result = self._transcribe_inner(pcm, sample_rate, channels)
        result.stt_queue_ms = queue_ms
        result.stt_segment_ms = (time.monotonic() - started) * 1000.0
        if not result.device:
            result.device = _device
        return result

    def _transcribe_inner(self, pcm: bytes, sample_rate: int, channels: int) -> Transcript:
        try:
            mixed, duration, extras = pcm_to_whisper_audio(pcm or b"", sample_rate, channels)
        except Exception:
            return _empty()
        if duration < MIN_SECONDS or not mixed or _is_silent(mixed):
            out = _empty(duration_s=duration)
            out.audio_s = duration
            return out

        want_backend = _requested_backend()
        prompt = _name_hint().get("initial_prompt", "")
        if want_backend in ("auto", "whispercpp"):
            try:
                from voice.whispercpp_stt import get_whispercpp_server

                srv = get_whispercpp_server()
                if want_backend == "whispercpp" and not srv.is_ready():
                    srv.ensure_ready_sync(wait_s=LOAD_WAIT_S)
                elif want_backend == "auto" and not srv.is_ready():
                    srv.ensure_ready_background()
                if srv.is_ready():
                    wcpp_lang = _language_for(srv.model_key or "small.en")
                    wcpp_res = _transcribe_via_whispercpp(
                        srv, mixed, extras, duration, wcpp_lang, prompt
                    )
                    if wcpp_res is not None:
                        self._loaded = True
                        return wcpp_res
            except Exception as exc:
                _log(f"voice stt whispercpp error ({type(exc).__name__}: {exc}); falling back to faster-whisper")

        name = _whisper_name() or "small"
        try:
            model = _get_model(name)
        except Exception:
            model = None
        if model is None:
            out = _empty(duration_s=duration)
            out.audio_s = duration
            out.backend = "faster_whisper"
            return out
        self._loaded = True
        language = _language_for(name)
        try:
            parts = [_transcribe_samples(model, mixed, language)]
            if extras and not parts[0].text:
                for channel in extras:
                    if channel and not _is_silent(channel):
                        parts.append(_transcribe_samples(model, channel, language))
            result = _merge_transcripts(parts, duration)
            if not result.duration_s:
                result.duration_s = duration
            result.audio_s = duration
            result.backend = "faster_whisper"
            result.device = _device
            return result
        except Exception as exc:
            if _device == "cuda" and _fallback_to_cpu(name, exc):
                try:
                    model = _get_model(name)
                    if model is not None:
                        parts = [_transcribe_samples(model, mixed, language)]
                        result = _merge_transcripts(parts, duration)
                        result.audio_s = duration
                        result.backend = "faster_whisper"
                        result.device = _device
                        return result
                except Exception:
                    pass
            out = _empty(duration_s=duration)
            out.audio_s = duration
            out.backend = "faster_whisper"
            return out



class WhisperSTTBackend(STTBackend):
    def __init__(self) -> None:
        self._loaded = False

    async def unload(self) -> None:
        await asyncio.to_thread(_unload_model)
        self._loaded = False


def _fallback_to_cpu(name: str, exc: Exception) -> bool:
    """A CUDA model failed mid-run (e.g. out of memory): drop it and reload on CPU."""
    global _cuda_failed
    _cuda_failed = True
    _log(f"voice stt: CUDA inference failed ({type(exc).__name__}: {exc}); reloading on CPU")
    _unload_model()
    return True


class NativeSTTBackend(WhisperSTTBackend):
    """Native audio-in still transcribes: live VC turns need text."""


def get_stt(caps: VoiceCaps) -> STTBackend:
    """Lazy Whisper backend. Native audio-in does not skip transcription."""
    global _backend_native, _backend_whisper
    native = bool(getattr(caps, "native_audio_in", False))
    if native:
        if _backend_native is None:
            _backend_native = NativeSTTBackend()
        return _backend_native
    if _backend_whisper is None:
        _backend_whisper = WhisperSTTBackend()
    return _backend_whisper
