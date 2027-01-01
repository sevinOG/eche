"""Isolated whisper.cpp (Vulkan GPU) speech-to-text server for Discord voice.

Runs a prebuilt whisper-server binary on a localhost ephemeral port as a
private subprocess tied to Discord voice lifecycle (starts lazily when voice
turns on, stops when voice is off everywhere). Never touches Eche's main
llama-server or core.runtime.server_manager.

On Windows with an AMD (or any Vulkan-capable) GPU, this offloads Whisper STT
off the CPU without requiring NVIDIA CUDA. Any download, launch, health-check
or inference failure marks the server unhealthy with a cooldown so
voice.stt falls back seamlessly to faster-whisper on CPU.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import ctypes
import hashlib
import io
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from voice import stage_log

# ---------------------------------------------------------------------------
# Curated third-party binary & model catalogs (SHA-256 + exact byte sizes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinarySourceSpec:
    name: str
    url: str
    filename: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    size: int
    sha256: str
    est_vram_mb: int
    english_only: bool


# ggml-org/whisper.cpp official releases do not ship a Windows Vulkan asset
# (CPU, BLAS, and CUDA only). We pin two self-contained Windows x64 Vulkan
# whisper-server bundles with verified SHA-256 digests: primary + mirror.
WINDOWS_VULKAN_BIN_SOURCES: tuple[BinarySourceSpec, ...] = (
    BinarySourceSpec(
        name="jerryshell/whisper.cpp-windows-vulkan-bin@v1.0.0",
        url="https://github.com/jerryshell/whisper.cpp-windows-vulkan-bin/releases/download/v1.0.0/whisper.cpp-windows-vulkan.zip",
        filename="whisper.cpp-windows-vulkan.zip",
        size=18_340_920,
        sha256="a5d408c72e460433b39875f74a0b6e27e60a3724301d478fe9873db7ff4098e0",
    ),
    BinarySourceSpec(
        name="nyancodex/whisper-server-vulkan-windows@v0.1.0",
        url="https://github.com/nyancodex/whisper-server-vulkan-windows/releases/download/v0.1.0/whisper-server-bundle.zip",
        filename="whisper-server-bundle.zip",
        size=19_616_442,
        sha256="587d04a2805737436d134ab9e02c80437f41a7cb64018a7cd4d8f65a76a56af1",
    ),
)

_HF_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"

# Default is small.en-q5_1: ~190 MB download, ~550 MB total VRAM (weights + KV
# + compute buffers), fits comfortably beside a ~22 GB main LLM on a 24 GB GPU.
DEFAULT_WHISPERCPP_MODEL = "small.en-q5_1"

WHISPERCPP_MODELS: dict[str, ModelSpec] = {
    "small.en-q5_1": ModelSpec(
        key="small.en-q5_1",
        filename="ggml-small.en-q5_1.bin",
        url=f"{_HF_BASE}/ggml-small.en-q5_1.bin",
        size=190_098_681,
        sha256="bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30",
        est_vram_mb=550,
        english_only=True,
    ),
    "small.en-q8_0": ModelSpec(
        key="small.en-q8_0",
        filename="ggml-small.en-q8_0.bin",
        url=f"{_HF_BASE}/ggml-small.en-q8_0.bin",
        size=264_477_561,
        sha256="67a179f608ea6114bd3fdb9060e762b588a3fb3bd00c4387971be4d177958067",
        est_vram_mb=650,
        english_only=True,
    ),
    "small.en": ModelSpec(
        key="small.en",
        filename="ggml-small.en.bin",
        url=f"{_HF_BASE}/ggml-small.en.bin",
        size=487_614_201,
        sha256="c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d",
        est_vram_mb=900,
        english_only=True,
    ),
    "small-q5_1": ModelSpec(
        key="small-q5_1",
        filename="ggml-small-q5_1.bin",
        url=f"{_HF_BASE}/ggml-small-q5_1.bin",
        size=190_085_487,
        sha256="ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
        est_vram_mb=550,
        english_only=False,
    ),
    "small-q8_0": ModelSpec(
        key="small-q8_0",
        filename="ggml-small-q8_0.bin",
        url=f"{_HF_BASE}/ggml-small-q8_0.bin",
        size=264_464_607,
        sha256="49c8fb02b65e6049d5fa6c04f81f53b867b5ec9540406812c643f177317f779f",
        est_vram_mb=650,
        english_only=False,
    ),
    "base.en-q5_1": ModelSpec(
        key="base.en-q5_1",
        filename="ggml-base.en-q5_1.bin",
        url=f"{_HF_BASE}/ggml-base.en-q5_1.bin",
        size=59_721_011,
        sha256="4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f",
        est_vram_mb=240,
        english_only=True,
    ),
    "base.en-q8_0": ModelSpec(
        key="base.en-q8_0",
        filename="ggml-base.en-q8_0.bin",
        url=f"{_HF_BASE}/ggml-base.en-q8_0.bin",
        size=81_781_811,
        sha256="a4d4a0768075e13cfd7e19df3ae2dbc4a68d37d36a7dad45e8410c9a34f8c87e",
        est_vram_mb=280,
        english_only=True,
    ),
    "base.en": ModelSpec(
        key="base.en",
        filename="ggml-base.en.bin",
        url=f"{_HF_BASE}/ggml-base.en.bin",
        size=147_964_211,
        sha256="a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
        est_vram_mb=360,
        english_only=True,
    ),
    "large-v3-turbo-q5_0": ModelSpec(
        key="large-v3-turbo-q5_0",
        filename="ggml-large-v3-turbo-q5_0.bin",
        url=f"{_HF_BASE}/ggml-large-v3-turbo-q5_0.bin",
        size=574_041_195,
        sha256="394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        est_vram_mb=1050,
        english_only=False,
    ),
}

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_CHUNK_BYTES = 1024 * 1024
_DOWNLOAD_TIMEOUT_S = (15.0, 60.0)
_HEALTH_POLL_S = 0.25
_HEALTH_REQ_TIMEOUT_S = 1.5
STARTUP_TIMEOUT_S = 60.0
INFERENCE_TIMEOUT_S = 30.0
RETRY_COOLDOWN_S = 120.0
NO_SPEECH_PROB = 0.6

_LANG_NAME_TO_CODE = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "russian": "ru",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "dutch": "nl",
}

_SECRET_PAT = re.compile(r"(Bearer\s+\S+|api[_-]?key[=:\s]+\S+)", re.IGNORECASE)


def _redact(text: str) -> str:
    return _SECRET_PAT.sub("[REDACTED]", text or "")


def selected_model_spec() -> ModelSpec:
    raw = (os.environ.get("ECHE_VOICE_STT_WHISPERCPP_MODEL") or "").strip()
    if raw and raw in WHISPERCPP_MODELS:
        return WHISPERCPP_MODELS[raw]
    return WHISPERCPP_MODELS[DEFAULT_WHISPERCPP_MODEL]


def whispercpp_root_dir() -> Path:
    """Data folder for whisper.cpp binaries and models inside Eche's models dir."""
    try:
        from core.watch_listen import model_folder

        base = Path(model_folder())
    except Exception:
        try:
            from core.paths import user_dir

            base = Path(user_dir()) / "models" / "whisper"
        except Exception:
            base = Path(os.path.expanduser("~")) / ".eche" / "models" / "whisper"
    return base / "whispercpp"


def vulkan_runtime_available() -> bool:
    """True when the Vulkan loader DLL is present on Windows."""
    if os.name != "nt":
        return False
    sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
    dll_path = Path(sysroot) / "System32" / "vulkan-1.dll"
    if dll_path.is_file():
        return True
    try:
        ctypes.WinDLL("vulkan-1.dll")
        return True
    except Exception:
        return False


def _sha256_file(path: Path, cancel: threading.Event | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if cancel is not None and cancel.is_set():
                return ""
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def download_verified_file(
    *,
    url: str,
    dest: Path,
    expected_size: int = 0,
    expected_sha256: str = "",
    label: str = "whispercpp",
    cancel: threading.Event | None = None,
    http_get: Callable | None = None,
) -> tuple[bool, Path | None, str]:
    """Download url to dest with .part resume, size and SHA-256 verification."""
    if dest.is_file():
        try:
            got = int(dest.stat().st_size)
        except OSError:
            got = -1
        if (expected_size <= 0 or got == expected_size) and (
            not expected_sha256 or _sha256_file(dest, cancel=cancel) == expected_sha256.lower()
        ):
            return True, dest, ""
        try:
            dest.unlink()
        except OSError:
            pass

    if http_get is None:
        import requests

        http_get = requests.get

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    restarted = False

    while True:
        if cancel is not None and cancel.is_set():
            return False, None, f"{label}_download_cancelled"

        existing = 0
        if part.is_file():
            try:
                existing = int(part.stat().st_size)
            except OSError:
                existing = 0
        if expected_size > 0 and existing > expected_size:
            try:
                part.unlink()
            except OSError:
                pass
            existing = 0

        if expected_size <= 0 or existing < expected_size:
            headers = {"User-Agent": "Eche-Voice-STT/2.2"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            try:
                resp = http_get(
                    url,
                    headers=headers,
                    stream=True,
                    timeout=_DOWNLOAD_TIMEOUT_S,
                    allow_redirects=True,
                )
            except Exception as exc:
                return False, None, f"{label}_download_net_{type(exc).__name__}"

            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 416 and existing > 0:
                try:
                    resp.close()
                except Exception:
                    pass
                try:
                    part.unlink()
                except OSError:
                    pass
                if not restarted:
                    restarted = True
                    continue
                return False, None, f"{label}_download_http_416"
            if status == 206 and existing > 0:
                mode = "ab"
            elif status == 200:
                mode = "wb"
                existing = 0
            else:
                try:
                    resp.close()
                except Exception:
                    pass
                return False, None, f"{label}_download_http_{status}"

            written = existing
            next_pct = 25
            if expected_size > 0 and written > 0:
                while next_pct <= int((written * 100) // expected_size):
                    next_pct += 25
            try:
                with part.open(mode) as handle:
                    for chunk in resp.iter_content(chunk_size=_CHUNK_BYTES):
                        if cancel is not None and cancel.is_set():
                            return False, None, f"{label}_download_cancelled"
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        if expected_size > 0 and next_pct <= 100:
                            pct = int((written * 100) // expected_size)
                            if pct >= next_pct:
                                stage_log.event(
                                    f"voice stt {label} download {pct}% ({written}/{expected_size} bytes)"
                                )
                                while next_pct <= pct:
                                    next_pct += 25
            except Exception as exc:
                return False, None, f"{label}_download_io_{type(exc).__name__}"
            finally:
                try:
                    resp.close()
                except Exception:
                    pass

        if cancel is not None and cancel.is_set():
            return False, None, f"{label}_download_cancelled"

        try:
            got_size = int(part.stat().st_size)
        except OSError:
            return False, None, f"{label}_download_missing_part"

        if expected_size > 0 and got_size != expected_size:
            try:
                part.unlink()
            except OSError:
                pass
            if not restarted:
                restarted = True
                continue
            return False, None, f"{label}_download_size_mismatch:{got_size}!={expected_size}"

        if expected_sha256:
            digest = _sha256_file(part, cancel=cancel)
            if cancel is not None and cancel.is_set():
                return False, None, f"{label}_download_cancelled"
            if digest != expected_sha256.strip().lower():
                try:
                    part.unlink()
                except OSError:
                    pass
                if not restarted:
                    restarted = True
                    stage_log.event(f"voice stt {label} checksum mismatch; retrying download once")
                    continue
                return False, None, f"{label}_download_sha256_mismatch"

        try:
            os.replace(part, dest)
        except OSError as exc:
            return False, None, f"{label}_download_replace_{type(exc).__name__}"
        return True, dest, ""


def extract_whisper_bundle(archive_path: Path, bin_dir: Path) -> tuple[bool, Path | None, str]:
    """Safely extract whisper-server.exe and its DLLs into bin_dir."""
    stage_dir = bin_dir.parent / f".{bin_dir.name}.extract.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/")
                parts = [p for p in norm.split("/") if p and p != "."]
                if not parts or any(p == ".." for p in parts):
                    return False, None, "whispercpp_zip_unsafe_path"
                leaf = parts[-1]
                lower = leaf.lower()
                if not (lower.endswith(".exe") or lower.endswith(".dll")):
                    continue
                target = stage_dir / leaf
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

        server_exe = stage_dir / "whisper-server.exe"
        if not server_exe.is_file():
            return False, None, "whispercpp_zip_missing_server_exe"
        vulkan_dll = stage_dir / "ggml-vulkan.dll"
        if not vulkan_dll.is_file():
            return False, None, "whispercpp_zip_missing_vulkan_dll"

        bin_dir.mkdir(parents=True, exist_ok=True)
        for item in stage_dir.iterdir():
            if item.is_file():
                os.replace(item, bin_dir / item.name)
        return True, bin_dir / "whisper-server.exe", ""
    except zipfile.BadZipFile:
        return False, None, "whispercpp_zip_corrupt"
    except Exception as exc:
        return False, None, f"whispercpp_zip_{type(exc).__name__}"
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def ensure_whisper_server_exe(
    *,
    root_dir: Path | None = None,
    cancel: threading.Event | None = None,
    http_get: Callable | None = None,
    has_vulkan: Callable[[], bool] | None = None,
    sources: tuple[BinarySourceSpec, ...] = WINDOWS_VULKAN_BIN_SOURCES,
) -> tuple[bool, Path | None, str]:
    """Locate or download the whisper-server binary."""
    override = (os.environ.get("ECHE_VOICE_STT_WHISPER_SERVER_EXE") or "").strip()
    if override:
        p = Path(override)
        if p.is_file():
            return True, p, ""
        return False, None, "whispercpp_override_exe_missing"

    root = root_dir or whispercpp_root_dir()
    bin_dir = root / "bin"
    exe_name = "whisper-server.exe" if os.name == "nt" else "whisper-server"
    existing = bin_dir / exe_name
    if existing.is_file():
        if os.name != "nt" or (bin_dir / "ggml-vulkan.dll").is_file():
            return True, existing, ""

    if os.name != "nt":
        return False, None, "whispercpp_no_local_binary"

    check_vk = has_vulkan or vulkan_runtime_available
    if not check_vk():
        return False, None, "whispercpp_no_vulkan_runtime"

    dl_dir = root / "downloads"
    last_err = "whispercpp_bin_download_failed"
    for src in sources:
        if cancel is not None and cancel.is_set():
            return False, None, "whispercpp_bin_download_cancelled"
        stage_log.event(f"voice stt downloading Vulkan whisper-server ({src.name})")
        ok, archive_path, err = download_verified_file(
            url=src.url,
            dest=dl_dir / src.filename,
            expected_size=src.size,
            expected_sha256=src.sha256,
            label="whispercpp_bin",
            cancel=cancel,
            http_get=http_get,
        )
        if not ok or archive_path is None:
            last_err = err or last_err
            continue
        ok_ex, exe_path, ex_err = extract_whisper_bundle(archive_path, bin_dir)
        if ok_ex and exe_path is not None:
            try:
                archive_path.unlink()
            except OSError:
                pass
            return True, exe_path, ""
        last_err = ex_err or last_err
        try:
            archive_path.unlink()
        except OSError:
            pass
    return False, None, last_err


def ensure_whisper_model(
    *,
    spec: ModelSpec | None = None,
    root_dir: Path | None = None,
    cancel: threading.Event | None = None,
    http_get: Callable | None = None,
) -> tuple[bool, Path | None, str]:
    """Locate or download the ggml Whisper model weights with SHA-256 verification."""
    model_spec = spec or selected_model_spec()
    root = root_dir or whispercpp_root_dir()
    dest = root / "models" / model_spec.filename
    if not dest.is_file():
        stage_log.event(
            f"voice stt downloading ggml model {model_spec.key} ({model_spec.size // (1024 * 1024)} MB)"
        )
    return download_verified_file(
        url=model_spec.url,
        dest=dest,
        expected_size=model_spec.size,
        expected_sha256=model_spec.sha256,
        label=f"whispercpp_model({model_spec.key})",
        cancel=cancel,
        http_get=http_get,
    )


def _bind_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_whisper_server_argv(
    exe: Path,
    model_path: Path,
    port: int,
    *,
    language: str = "en",
    threads: int = 4,
    flash_attn: bool = True,
    gpu_device: int | None = None,
) -> list[str]:
    argv = [
        str(exe),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "-l", language or "en",
        "-bs", "1",
        "-bo", "1",
        "-nth", f"{NO_SPEECH_PROB:.2f}",
        "-sns",
        "-t", str(max(1, int(threads))),
        "-fa" if flash_attn else "-nfa",
    ]
    if gpu_device is not None and gpu_device >= 0:
        argv.extend(["-dev", str(int(gpu_device))])
    return argv


def samples_to_wav_bytes(samples: list[float], sample_rate: int = 16000) -> bytes:
    """Encode 16 kHz mono float samples in [-1, 1] into a standard PCM16 WAV."""
    n = len(samples)
    pcm_ints = [
        max(-32768, min(32767, int(round(s * 32767.0))))
        for s in samples
    ]
    pcm_bytes = struct.pack("<" + "h" * n, *pcm_ints) if n else b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _confidence_from_logprob(avg_logprob: float) -> float:
    try:
        value = math.exp(float(avg_logprob))
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return max(0.0, min(1.0, value))


def _normalize_language(raw: object) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    return _LANG_NAME_TO_CODE.get(s, s)


def parse_verbose_json(
    payload: dict,
    *,
    fallback_duration_s: float = 0.0,
) -> dict:
    """Map whisper.cpp verbose_json output into Transcript fields."""
    if not isinstance(payload, dict):
        raise ValueError("whispercpp response is not a JSON object")

    language = _normalize_language(payload.get("language"))
    raw_dur = payload.get("duration")
    try:
        duration_s = float(raw_dur) if raw_dur is not None and float(raw_dur) > 0 else float(fallback_duration_s)
    except (TypeError, ValueError):
        duration_s = float(fallback_duration_s)

    segments = payload.get("segments")
    texts: list[str] = []
    confs: list[float] = []
    nsp_vals: list[float] = []

    if isinstance(segments, list) and segments:
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            text = " ".join(str(seg.get("text") or "").split())
            try:
                nsp = float(seg.get("no_speech_prob", 0.0) or 0.0)
            except (TypeError, ValueError):
                nsp = 0.0
            nsp = max(0.0, min(1.0, nsp))
            nsp_vals.append(nsp)
            if not text or nsp > NO_SPEECH_PROB:
                continue
            texts.append(text)
            if seg.get("avg_logprob") is not None:
                confs.append(_confidence_from_logprob(seg["avg_logprob"]))
            else:
                words = seg.get("words")
                if isinstance(words, list) and words:
                    probs = [
                        float(w["probability"])
                        for w in words
                        if isinstance(w, dict) and w.get("probability") is not None
                    ]
                    confs.append(max(0.0, min(1.0, sum(probs) / len(probs))) if probs else 0.5)
                else:
                    confs.append(0.5)

        if not texts:
            return {
                "text": "",
                "confidence": 0.0,
                "no_speech_prob": max(nsp_vals) if nsp_vals else 1.0,
                "language": language,
                "duration_s": duration_s,
            }
        return {
            "text": " ".join(texts),
            "confidence": sum(confs) / len(confs) if confs else 0.0,
            "no_speech_prob": min(nsp_vals) if nsp_vals else 0.0,
            "language": language,
            "duration_s": duration_s,
        }

    top_text = " ".join(str(payload.get("text") or "").split())
    if not top_text:
        return {
            "text": "",
            "confidence": 0.0,
            "no_speech_prob": 1.0,
            "language": language,
            "duration_s": duration_s,
        }
    return {
        "text": top_text,
        "confidence": 0.6,
        "no_speech_prob": 0.0,
        "language": language,
        "duration_s": duration_s,
    }


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=4.0)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5.0,
                check=False,
                creationflags=_CREATE_NO_WINDOW,
            )
        except Exception:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


class WhisperCppSTTServer:
    """Lifecycle manager and HTTP client for an isolated whisper-server."""

    def __init__(
        self,
        *,
        resolve_exe: Callable | None = None,
        resolve_model: Callable | None = None,
        popen: Callable = subprocess.Popen,
        bind_port: Callable[[], int] = _bind_ephemeral_port,
        http_get: Callable | None = None,
        http_post: Callable | None = None,
        clock: Callable[[], float] = time.monotonic,
        startup_timeout_s: float = STARTUP_TIMEOUT_S,
        retry_cooldown_s: float = RETRY_COOLDOWN_S,
    ) -> None:
        self._resolve_exe = resolve_exe or ensure_whisper_server_exe
        self._resolve_model = resolve_model or ensure_whisper_model
        self._popen = popen
        self._bind_port = bind_port
        self._http_get = http_get
        self._http_post = http_post
        self._clock = clock
        self._startup_timeout_s = float(startup_timeout_s)
        self._retry_cooldown_s = float(retry_cooldown_s)

        self._lock = threading.Lock()
        self._state: str = "idle"  # idle | downloading | loading | ready | error
        self._proc: subprocess.Popen | None = None
        self._port: int = 0
        self._model_key: str = ""
        self._device: str = ""  # "vulkan" or "cpu"
        self._last_error: str = ""
        self._last_error_ts: float = 0.0
        self._cancel = threading.Event()
        self._worker: threading.Thread | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self._atexit_registered = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def device(self) -> str:
        with self._lock:
            return self._device

    @property
    def model_key(self) -> str:
        with self._lock:
            return self._model_key

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def status(self) -> dict[str, str]:
        with self._lock:
            return {
                "state": self._state,
                "model": self._model_key or selected_model_spec().key,
                "device": self._device,
                "error": self._last_error,
            }

    def is_ready(self) -> bool:
        with self._lock:
            if self._state != "ready" or self._proc is None or self._port <= 0:
                return False
            if self._proc.poll() is not None:
                self._state = "error"
                self._last_error = f"whispercpp_exited_{self._proc.returncode}"
                self._last_error_ts = self._clock()
                self._proc = None
                self._port = 0
                return False
            return True

    def _in_cooldown(self) -> bool:
        with self._lock:
            if self._state != "error" or self._last_error_ts <= 0.0:
                return False
            return (self._clock() - self._last_error_ts) < self._retry_cooldown_s

    def ensure_ready_background(self, *, force_retry: bool = False) -> None:
        """Start downloading/launching whisper-server on a daemon thread."""
        with self._lock:
            if self._state == "ready" and self._proc is not None and self._proc.poll() is None:
                return
            if self._worker is not None and self._worker.is_alive():
                return
            if not force_retry and self._state == "error":
                if (self._clock() - self._last_error_ts) < self._retry_cooldown_s:
                    return
            self._cancel.clear()
            self._worker = threading.Thread(
                target=self._ensure_ready_sync,
                name="eche-voice-whispercpp",
                daemon=True,
            )
            self._worker.start()

    def ensure_ready_sync(self, *, wait_s: float | None = None, force_retry: bool = False) -> bool:
        """Wait for the server to become ready (used when backend=whispercpp)."""
        if self.is_ready():
            return True
        if not force_retry and self._in_cooldown():
            return False
        self.ensure_ready_background(force_retry=force_retry)
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout=wait_s if wait_s is not None else self._startup_timeout_s)
        return self.is_ready()

    def _set_error(self, reason: str) -> None:
        with self._lock:
            self._state = "error"
            self._last_error = reason
            self._last_error_ts = self._clock()
        stage_log.event(f"voice stt whispercpp unavailable ({reason}); falling back to faster-whisper")

    def _ensure_ready_sync(self) -> bool:
        if self._cancel.is_set():
            return False

        with self._lock:
            self._state = "downloading"
            self._last_error = ""

        ok_exe, exe_path, exe_err = self._resolve_exe(cancel=self._cancel)
        if not ok_exe or exe_path is None:
            if self._cancel.is_set():
                with self._lock:
                    self._state = "idle"
                return False
            self._set_error(exe_err or "whispercpp_exe_failed")
            return False

        spec = selected_model_spec()
        ok_mod, model_path, mod_err = self._resolve_model(spec=spec, cancel=self._cancel)
        if not ok_mod or model_path is None:
            if self._cancel.is_set():
                with self._lock:
                    self._state = "idle"
                return False
            self._set_error(mod_err or "whispercpp_model_failed")
            return False

        if self._cancel.is_set():
            with self._lock:
                self._state = "idle"
            return False

        with self._lock:
            self._state = "loading"
            self._model_key = spec.key

        return self._spawn_and_wait(exe_path, model_path, spec)

    def _drain_stderr(self, stream) -> None:
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                if not raw:
                    break
                line = _redact(raw.decode("utf-8", errors="replace").strip())
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass

    def _detect_device_from_stderr(self) -> str:
        joined = "\n".join(self._stderr_tail).lower()
        if "no gpu found" in joined:
            return "cpu"
        if "vulkan" in joined or "ggml_vulkan" in joined:
            return "vulkan"
        return "vulkan" if os.name == "nt" else "cpu"

    def _check_health(self, port: int) -> bool:
        get_fn = self._http_get
        if get_fn is None:
            import requests

            get_fn = requests.get
        try:
            resp = get_fn(f"http://127.0.0.1:{port}/health", timeout=_HEALTH_REQ_TIMEOUT_S)
            if int(getattr(resp, "status_code", 0) or 0) != 200:
                return False
            data = resp.json()
            return isinstance(data, dict) and str(data.get("status", "")).lower() == "ok"
        except Exception:
            return False

    def _spawn_and_wait(self, exe: Path, model_path: Path, spec: ModelSpec) -> bool:
        if not self._atexit_registered and self._popen is subprocess.Popen:
            self._atexit_registered = True
            atexit.register(self.stop)

        bind_retry = False
        fa_retry = False
        flash_attn = True
        gpu_dev_raw = (os.environ.get("ECHE_VOICE_STT_GPU_DEVICE") or "").strip()
        gpu_device = int(gpu_dev_raw) if gpu_dev_raw.isdigit() else None

        while True:
            if self._cancel.is_set():
                with self._lock:
                    self._state = "idle"
                return False

            try:
                port = int(self._bind_port())
            except Exception as exc:
                self._set_error(f"whispercpp_port_{type(exc).__name__}")
                return False

            argv = build_whisper_server_argv(
                exe,
                model_path,
                port,
                language="en",
                threads=4,
                flash_attn=flash_attn,
                gpu_device=gpu_device,
            )

            env = dict(os.environ)
            if os.name != "nt":
                exe_dir = str(exe.parent)
                prev_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{exe_dir}:{prev_ld}" if prev_ld else exe_dir

            popen_kwargs: dict = {
                "cwd": str(exe.parent),
                "env": env,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = _CREATE_NO_WINDOW
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = 0
                popen_kwargs["startupinfo"] = si

            self._stderr_tail.clear()
            try:
                proc = self._popen(argv, **popen_kwargs)
            except Exception as exc:
                self._set_error(f"whispercpp_spawn_{type(exc).__name__}")
                return False

            if getattr(proc, "stderr", None) is not None:
                t = threading.Thread(
                    target=self._drain_stderr,
                    args=(proc.stderr,),
                    name="eche-voice-whispercpp-stderr",
                    daemon=True,
                )
                t.start()

            deadline = self._clock() + self._startup_timeout_s
            healthy = False
            while self._clock() < deadline:
                if self._cancel.is_set():
                    _kill_process_tree(proc)
                    with self._lock:
                        self._state = "idle"
                    return False
                if proc.poll() is not None:
                    break
                if self._check_health(port):
                    healthy = True
                    break
                time.sleep(_HEALTH_POLL_S)

            if healthy:
                dev = self._detect_device_from_stderr()
                with self._lock:
                    if self._cancel.is_set():
                        _kill_process_tree(proc)
                        self._state = "idle"
                        return False
                    self._proc = proc
                    self._port = port
                    self._device = dev
                    self._model_key = spec.key
                    self._state = "ready"
                    self._last_error = ""
                stage_log.event(
                    f"voice stt whispercpp ready model={spec.key} device={dev} "
                    f"est_vram_mb={spec.est_vram_mb} port={port}"
                )
                return True

            _kill_process_tree(proc)
            tail = " | ".join(list(self._stderr_tail)[-6:])
            low = tail.lower()
            if not fa_retry and flash_attn and ("flash" in low or "-fa" in low or "unknown argument" in low):
                fa_retry = True
                flash_attn = False
                continue
            if not bind_retry and ("bind" in low or "address already in use" in low):
                bind_retry = True
                continue
            rc = proc.poll()
            reason = f"whispercpp_start_failed_rc_{rc}" if rc is not None else "whispercpp_start_timeout"
            if tail:
                reason = f"{reason}: {tail[:180]}"
            self._set_error(reason)
            return False

    def stop(self) -> bool:
        """Stop the whisper-server subprocess and release its VRAM."""
        self._cancel.set()
        with self._lock:
            proc = self._proc
            self._proc = None
            self._port = 0
            self._device = ""
            was_active = proc is not None or self._state in ("ready", "loading", "downloading")
            self._state = "idle"
            worker = self._worker
            self._worker = None
        if proc is not None:
            _kill_process_tree(proc)
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.0)
        if was_active:
            stage_log.event("voice stt whispercpp stopped")
        return was_active

    async def astop(self) -> bool:
        return await asyncio.to_thread(self.stop)

    def transcribe_samples(
        self,
        samples: list[float],
        *,
        language: str | None = "en",
        prompt: str = "",
        timeout_s: float = INFERENCE_TIMEOUT_S,
    ) -> dict | None:
        """Send 16 kHz mono float samples to /inference and return parsed fields.

        Returns None on any failure (and marks the server unhealthy so the
        caller falls back to faster-whisper).
        """
        if not self.is_ready():
            return None
        with self._lock:
            port = self._port
        if port <= 0:
            return None

        wav_bytes = samples_to_wav_bytes(samples, sample_rate=16000)
        duration_s = len(samples) / 16000.0
        post_fn = self._http_post
        if post_fn is None:
            import requests

            post_fn = requests.post

        data = {
            "temperature": "0.0",
            "response_format": "verbose_json",
            "language": language or "auto",
        }
        if prompt:
            data["prompt"] = prompt
        files = {
            "file": ("audio.wav", wav_bytes, "audio/wav"),
        }

        try:
            resp = post_fn(
                f"http://127.0.0.1:{port}/inference",
                data=data,
                files=files,
                timeout=timeout_s,
            )
            status = int(getattr(resp, "status_code", 0) or 0)
            if status != 200:
                self._handle_inference_failure(f"whispercpp_http_{status}")
                return None
            payload = resp.json()
            return parse_verbose_json(payload, fallback_duration_s=duration_s)
        except Exception as exc:
            self._handle_inference_failure(f"whispercpp_infer_{type(exc).__name__}")
            return None

    def _handle_inference_failure(self, reason: str) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._port = 0
            self._device = ""
            self._state = "error"
            self._last_error = reason
            self._last_error_ts = self._clock()
        if proc is not None:
            _kill_process_tree(proc)
        stage_log.event(f"voice stt whispercpp inference failed ({reason}); falling back to faster-whisper")


_server_lock = threading.Lock()
_server: WhisperCppSTTServer | None = None


def get_whispercpp_server() -> WhisperCppSTTServer:
    global _server
    with _server_lock:
        if _server is None:
            _server = WhisperCppSTTServer()
        return _server


def reset_for_tests() -> None:
    global _server
    with _server_lock:
        srv = _server
        _server = None
    if srv is not None:
        srv.stop()
