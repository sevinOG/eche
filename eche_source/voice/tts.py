"""Text-to-speech backend (owner: Rivet).

When the chat model lacks native audio-out, speech is made with Kokoro-82M
ONNX on the CPU, matching Waerhouse's dialog/voice generator (same default
voice ``af_heart``, same preset catalog). Output is Discord-native s16le
48 kHz stereo PCM. Heavy work runs in a worker thread. The engine loads on
first need and is released on unload. Native audio-out skips Kokoro.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import re
import struct
import subprocess
import tempfile
import threading
from pathlib import Path

from voice.capabilities import VoiceCaps
from voice.voices import default_voice_id, resolve_voice_id

KOKORO_RATE = 24000
DISCORD_RATE = 48000
DISCORD_CHANNELS = 2
MAX_TOKENS = 510
PAUSE_S = 0.18
MAX_CHARS = 2000

_E2K = [
    ("ʔˌn\u0329", "tn"), ("ʔn\u0329", "tn"), ("ʔn", "tn"), ("ʔ", "t"),
    ("d\u0361ʒ", "ʤ"), ("t\u0361ʃ", "ʧ"), ("a\u0361ɪ", "I"), ("a\u0361ʊ", "W"), ("e\u0361ɪ", "A"),
    ("ɔ\u0361ɪ", "Y"), ("ə\u0361ʊ", "O"), ("o\u0361ʊ", "O"),
    ("dʒ", "ʤ"), ("tʃ", "ʧ"), ("aɪ", "I"), ("aʊ", "W"), ("eɪ", "A"), ("ɔɪ", "Y"), ("əʊ", "O"), ("oʊ", "O"),
    ("ɚ", "əɹ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɐ", "ə"), ("ɑː", "ɑ"), ("ɔː", "ɔ"), ("iː", "i"), ("uː", "u"),
    ("ᵻ", "ɪ"), ("ɬ", "l"), ("ʲ", ""), ("ː", ""), ("\u0361", ""), ("\u0329", ""), ("\u032a", ""),
]
_PUNCT = ".,!?;:…—\"()“”"
_PIECES = re.compile(r"[^.,!?;:…—\"()“”]+|[.,!?;:…—\"()“”]")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")

_lock = threading.Lock()
_runner = None
_backend_native: "TTSBackend | None" = None
_backend_local: "TTSBackend | None" = None


def reset_for_tests() -> None:
    global _backend_native, _backend_local
    _unload_runner()
    _backend_native = None
    _backend_local = None


def kokoro_dir() -> str:
    try:
        from core.paths import user_dir

        root = user_dir()
    except Exception:
        root = os.path.join(os.path.expanduser("~"), ".eche")
    return os.path.join(root, "models", "kokoro")


def _kokoro_files() -> tuple[Path, Path, Path] | None:
    base = Path(kokoro_dir())
    model = base / "onnx" / "model.onnx"
    tokens = base / "tokenizer.json"
    voices = base / "voices"
    if model.is_file() and tokens.is_file() and voices.is_dir():
        return model, tokens, voices
    # Hugging Face cache layout used by onnx-community/Kokoro-82M-v1.0-ONNX
    cache = base / "models--onnx-community--Kokoro-82M-v1.0-ONNX" / "snapshots"
    try:
        snaps = list(cache.iterdir()) if cache.is_dir() else []
    except OSError:
        snaps = []
    for snap in snaps:
        model = snap / "onnx" / "model.onnx"
        tokens = snap / "tokenizer.json"
        voices = snap / "voices"
        if model.is_file() and tokens.is_file() and voices.is_dir():
            return model, tokens, voices
    return None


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


def mono_f32_to_discord_pcm(samples, src_rate: int = KOKORO_RATE) -> bytes:
    """Mono float samples -> s16le 48 kHz stereo PCM."""
    seq = [float(x) for x in (samples if samples is not None else [])]
    up = resample_linear(seq, int(src_rate or KOKORO_RATE), DISCORD_RATE)
    out = bytearray()
    for value in up:
        clipped = max(-1.0, min(1.0, value))
        s = int(round(clipped * 32767.0))
        out += struct.pack("<hh", s, s)
    return bytes(out)


def pcm_to_ogg_opus(pcm: bytes, sample_rate: int = DISCORD_RATE, channels: int = DISCORD_CHANNELS) -> bytes:
    """s16le PCM -> OGG/Opus bytes for Discord voice messages. Empty on failure."""
    raw = bytes(pcm or b"")
    if not raw:
        return b""
    try:
        from core.paths import find_ffmpeg
        ffmpeg = find_ffmpeg() or ""
    except Exception:
        ffmpeg = ""
    if not ffmpeg:
        import shutil

        ffmpeg = shutil.which("ffmpeg") or ""
    if not ffmpeg:
        return b""
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="eche-tts-") as folder:
        src = os.path.join(folder, "in.pcm")
        dst = os.path.join(folder, "out.ogg")
        with open(src, "wb") as handle:
            handle.write(raw)
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-y",
             "-f", "s16le", "-ar", str(int(sample_rate)), "-ac", str(int(channels)),
             "-i", src, "-c:a", "libopus", "-b:a", "64k", dst],
            capture_output=True, timeout=20, check=False, **kwargs,
        )
        if proc.returncode != 0 or not os.path.isfile(dst):
            return b""
        with open(dst, "rb") as handle:
            return handle.read()


def _to_kokoro(ipa: str) -> str:
    for old, new in _E2K:
        ipa = ipa.replace(old, new)
    return ipa


def _sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(re.sub(r"\s+", " ", text or "").strip()) if p.strip()]
    return parts or []


class _Espeak:
    def __init__(self):
        import ctypes
        import espeakng_loader

        self.lib = ctypes.cdll.LoadLibrary(str(espeakng_loader.get_library_path()))
        self.lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        self.lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        self.lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        self.lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        rate = self.lib.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode("utf-8"), 0)
        if rate <= 0:
            raise RuntimeError("espeak-ng could not start")
        if self.lib.espeak_SetVoiceByName(b"en-us") != 0:
            raise RuntimeError("espeak-ng has no US English voice")
        self._ctypes = ctypes

    def ipa(self, text: str) -> str:
        data = self._ctypes.c_char_p(text.encode("utf-8"))
        pointer = self._ctypes.pointer(data)
        out = []
        while pointer.contents.value:
            part = self.lib.espeak_TextToPhonemes(pointer, 1, 2)
            if part:
                out.append(part.decode("utf-8", "replace"))
        return " ".join(out)


def _phonemize(espeak, text: str) -> str:
    out = []
    for piece in _PIECES.findall(text):
        if piece in _PUNCT or (len(piece) == 1 and piece in _PUNCT):
            out.append(piece)
        elif piece.strip():
            ipa = espeak.ipa(piece.strip()) if espeak is not None else piece.strip()
            out.append(_to_kokoro(ipa))
    return re.sub(r" +([.,!?;:…—])", r"\1", " ".join(out)).strip()


def _load_vocab(tokens_file: Path) -> dict[str, int]:
    data = json.loads(Path(tokens_file).read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data["model"]["vocab"].items()}


def _tokenize(phonemes: str, vocab: dict[str, int]) -> list[int]:
    return [vocab[ch] for ch in phonemes if ch in vocab]


def _load_style(voices_dir: Path, name: str):
    import numpy as np

    raw = np.fromfile(Path(voices_dir) / f"{name}.bin", dtype=np.float32)
    return raw.reshape(-1, 1, 256)


def _trim_silence(samples, threshold: float = 0.005, keep: int = 1200):
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    loud = np.flatnonzero(np.abs(arr) > threshold)
    if loud.size == 0:
        return arr
    return arr[max(0, int(loud[0]) - keep): int(loud[-1]) + keep]


class KokoroRunner:
    """CPU Kokoro runner. Tests replace this; production loads ONNX lazily."""

    def __init__(self, files: tuple[Path, Path, Path] | None = None):
        self.files = files
        self.session = None
        self.espeak = None
        self.vocab: dict[str, int] = {}

    def load(self) -> None:
        import onnxruntime as ort

        files = self.files or _kokoro_files()
        if files is None:
            raise RuntimeError("kokoro model missing")
        self.files = files
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(files[0]), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.vocab = _load_vocab(files[1])
        try:
            self.espeak = _Espeak()
        except Exception:
            self.espeak = None

    def close(self) -> None:
        self.session = None
        self.espeak = None
        self.vocab = {}

    def say(self, text: str, voice: str) -> list[float]:
        import numpy as np

        if self.session is None:
            self.load()
        files = self.files
        if files is None:
            return []
        styles = _load_style(files[2], voice)
        pieces = []
        for sentence in _sentences(text):
            tokens = _tokenize(_phonemize(self.espeak, sentence), self.vocab)
            for start in range(0, len(tokens), MAX_TOKENS):
                chunk = tokens[start:start + MAX_TOKENS]
                if not chunk:
                    continue
                style = styles[min(len(chunk), len(styles) - 1)]
                wave = self.session.run(None, {
                    "input_ids": np.array([[0, *chunk, 0]], dtype=np.int64),
                    "style": np.asarray(style, dtype=np.float32),
                    "speed": np.array([1.0], dtype=np.float32),
                })[0]
                pieces.append(np.asarray(wave, dtype=np.float32).reshape(-1))
                pieces.append(np.zeros(int(PAUSE_S * KOKORO_RATE), dtype=np.float32))
        if not pieces:
            return []
        trimmed = _trim_silence(np.concatenate(pieces[:-1]))
        return [float(x) for x in trimmed]


def _get_runner() -> KokoroRunner:
    global _runner
    with _lock:
        if _runner is not None:
            return _runner
    runner = KokoroRunner()
    runner.load()
    with _lock:
        if _runner is None:
            _runner = runner
        else:
            runner.close()
        return _runner


def _unload_runner() -> None:
    global _runner
    with _lock:
        runner = _runner
        _runner = None
    if runner is not None:
        try:
            runner.close()
        except Exception:
            pass
        del runner
    gc.collect()
    try:
        import torch

        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class TTSBackend:
    async def synthesize(self, text: str, voice_id: str) -> bytes:
        """Synthesize text to s16le 48 kHz stereo PCM bytes."""
        raise NotImplementedError("Implemented by Rivet")

    async def unload(self) -> None:
        raise NotImplementedError("Implemented by Rivet")


class NativeTTSBackend(TTSBackend):
    """Native audio-out: do not load Kokoro. The model emits speech itself."""

    async def synthesize(self, text: str, voice_id: str) -> bytes:
        _ = (text, voice_id)
        return b""

    async def unload(self) -> None:
        return None


class KokoroTTSBackend(TTSBackend):
    def __init__(self) -> None:
        self._loaded = False

    async def synthesize(self, text: str, voice_id: str) -> bytes:
        return await asyncio.to_thread(self._synthesize_sync, text, voice_id)

    def _synthesize_sync(self, text: str, voice_id: str) -> bytes:
        words = " ".join(str(text or "").split())
        if not words:
            return b""
        words = words[:MAX_CHARS]
        voice = resolve_voice_id(voice_id or default_voice_id())
        try:
            runner = _get_runner()
            self._loaded = True
            samples = runner.say(words, voice)
        except Exception:
            return b""
        return mono_f32_to_discord_pcm(samples, KOKORO_RATE)

    async def synthesize_ogg(self, text: str, voice_id: str) -> bytes:
        """OGG/Opus for Discord voice messages. PCM is produced first."""
        pcm = await self.synthesize(text, voice_id)
        return await asyncio.to_thread(pcm_to_ogg_opus, pcm)

    async def unload(self) -> None:
        await asyncio.to_thread(_unload_runner)
        self._loaded = False


def get_tts(caps: VoiceCaps) -> TTSBackend:
    """Lazy backend: native path when audio-out exists, otherwise Kokoro."""
    global _backend_native, _backend_local
    native = bool(getattr(caps, "native_audio_out", False))
    if native:
        if _backend_native is None:
            _backend_native = NativeTTSBackend()
        return _backend_native
    if _backend_local is None:
        _backend_local = KokoroTTSBackend()
    return _backend_local
