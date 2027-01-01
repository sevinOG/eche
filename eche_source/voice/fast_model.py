"""Dedicated fast local LLM server for Discord voice replies.

Downloads and serves a small abliterated Gemma 3 4B Instruct GGUF on the GPU
using the installed ``llama-server`` binary (Vulkan/ROCm/HIP via
``core.runtime.config.find_server_exe``), completely isolated from the main
chat model's ``ServerManager``, ``proc_guard``, ``residency``, and
``local_queue``.

- Never touches, stops, or reconfigures the user's main ``llama-server``.
- Uses its own ephemeral loopback port on ``127.0.0.1`` and per-process API key.
- Downloads lazily into ``<user_dir>/models/voice_llm/`` (outside
  ``models/gguf/`` so it never appears in or alters the main model picker).
- Starts lazily when voice turns on for a guild using ``voice_model == "fast"``
  and stops when voice is turned off in all guilds (``VoiceManager.unload_models``).
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import os
import re
import secrets
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from voice import stage_log

# Pinned third-party Hugging Face GGUF (Bartowski imatrix Q4_K_M of
# mlabonne/gemma-3-4b-it-abliterated). Never committed to the repo.
VOICE_MODEL_REPO = "bartowski/mlabonne_gemma-3-4b-it-abliterated-GGUF"
VOICE_MODEL_REV = "main"
VOICE_MODEL_FILENAME = "mlabonne_gemma-3-4b-it-abliterated-Q4_K_M.gguf"
VOICE_MODEL_SIZE = 2489894304
VOICE_MODEL_SHA256 = "1b18347ba3e998aa2fd4e21172369daa2f772aa0a228e3ed9136378346ccf3b7"
VOICE_MODEL_ALIAS = "gemma-3-4b-it-abliterated"
VOICE_MODEL_URL = (
    f"https://huggingface.co/{VOICE_MODEL_REPO}/resolve/{VOICE_MODEL_REV}/{VOICE_MODEL_FILENAME}"
)

VOICE_MODEL_CTX = 4096
VOICE_MODEL_NGL = 99
VOICE_MODEL_PARALLEL = 1

_HOST = "127.0.0.1"
_FORBIDDEN_PORTS = frozenset({11434, 8090})
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_BIND_RACE = re.compile(r"(?i)(address already in use|eaddrinuse)")
_CHUNK_BYTES = 1024 * 1024
_HEALTH_TIMEOUT_S = 60.0
_HEALTH_POLL_S = 0.25
_RETRY_COOLDOWN_S = 60.0
_STOP_WAIT_S = 5.0
_LOG_TAIL_LINES = 80


def voice_model_dir() -> Path:
    """Folder under Eche's data dir for the dedicated voice LLM weights."""
    try:
        from core.paths import user_dir

        root = user_dir()
    except Exception:
        root = os.path.join(os.path.expanduser("~"), ".eche")
    return Path(root) / "models" / "voice_llm"


def voice_model_path() -> Path:
    """Resolved path to the voice LLM GGUF (env override or pinned file)."""
    override = (os.environ.get("ECHE_VOICE_MODEL_PATH") or "").strip().strip('"')
    if override:
        p = Path(override)
        if p.is_file():
            return p
    return voice_model_dir() / VOICE_MODEL_FILENAME


def _loopback_session():
    import requests

    sess = requests.Session()
    sess.trust_env = False
    sess.proxies = {"http": "", "https": ""}
    return sess


def _pick_ephemeral_port() -> int:
    for _ in range(4):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((_HOST, 0))
            port = int(sock.getsockname()[1])
        if port > 0 and port not in _FORBIDDEN_PORTS:
            return port
    raise RuntimeError("no ephemeral loopback port available")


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


def _scrub(text: str, secret: str) -> str:
    if not text or not secret:
        return text or ""
    return text.replace(secret, "***")


def _redact_argv(argv: list[str], secret: str) -> list[str]:
    out = list(argv)
    for i, item in enumerate(out):
        if item == "--api-key" and i + 1 < len(out):
            out[i + 1] = "***"
        elif secret and secret in item:
            out[i] = item.replace(secret, "***")
    return out


def download_voice_model(
    *,
    dest_path: Path | None = None,
    url: str = VOICE_MODEL_URL,
    expected_size: int = VOICE_MODEL_SIZE,
    expected_sha256: str = VOICE_MODEL_SHA256,
    cancel: threading.Event | None = None,
    session=None,
) -> tuple[bool, Path | None, str]:
    """Ensure the pinned voice GGUF is downloaded and verified. Runs synchronously.

    Returns ``(ok, path, reason)``. Safe to call from a worker thread only.
    """
    final = dest_path or voice_model_path()
    override = (os.environ.get("ECHE_VOICE_MODEL_PATH") or "").strip().strip('"')
    if override and dest_path is None and final == Path(override) and final.is_file():
        return True, final, "override"

    if final.is_file():
        try:
            if expected_size <= 0 or final.stat().st_size == expected_size:
                return True, final, "cached"
        except OSError:
            pass

    try:
        final.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, None, f"fast_mkdir_failed:{type(exc).__name__}"

    part = final.with_name(final.name + ".part")
    own_session = session is None
    http = session
    if http is None:
        import requests

        http = requests.Session()

    try:
        restarted = False
        while True:
            if cancel is not None and cancel.is_set():
                return False, None, "fast_download_cancelled"
            existing = 0
            try:
                if part.is_file():
                    existing = int(part.stat().st_size)
            except OSError:
                existing = 0
            if expected_size > 0 and existing > expected_size:
                try:
                    part.unlink()
                except OSError:
                    pass
                existing = 0

            headers: dict[str, str] = {}
            mode = "wb"
            if existing > 0 and (expected_size <= 0 or existing < expected_size):
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            elif existing > 0 and expected_size > 0 and existing == expected_size:
                mode = ""

            if mode:
                if existing == 0:
                    stage_log.event(
                        f"fast voice model download starting repo={VOICE_MODEL_REPO} "
                        f"file={final.name} bytes={expected_size}"
                    )
                else:
                    stage_log.event(
                        f"fast voice model download resuming file={final.name} "
                        f"offset={existing}/{expected_size}"
                    )
                try:
                    resp = http.get(url, headers=headers, stream=True, timeout=(20, 60))
                except Exception as exc:
                    return False, None, f"fast_download_{type(exc).__name__}"

                status = int(getattr(resp, "status_code", 0) or 0)
                if status == 416 and existing > 0:
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    continue
                if status == 200 and mode == "ab":
                    mode = "wb"
                    existing = 0
                elif status not in (200, 206):
                    return False, None, f"fast_download_http_{status}"

                written = existing
                next_pct = 25
                if expected_size > 0 and written > 0:
                    while next_pct <= int((written * 100) // expected_size):
                        next_pct += 25
                try:
                    with part.open(mode) as handle:
                        for chunk in resp.iter_content(chunk_size=_CHUNK_BYTES):
                            if cancel is not None and cancel.is_set():
                                return False, None, "fast_download_cancelled"
                            if not chunk:
                                continue
                            handle.write(chunk)
                            written += len(chunk)
                            if expected_size > 0 and next_pct <= 100:
                                pct = int((written * 100) // expected_size)
                                if pct >= next_pct:
                                    stage_log.event(
                                        f"fast voice model download {pct}% ({written}/{expected_size} bytes)"
                                    )
                                    while next_pct <= pct:
                                        next_pct += 25
                except Exception as exc:
                    return False, None, f"fast_download_io_{type(exc).__name__}"
                finally:
                    try:
                        resp.close()
                    except Exception:
                        pass

            if cancel is not None and cancel.is_set():
                return False, None, "fast_download_cancelled"

            try:
                got_size = int(part.stat().st_size)
            except OSError:
                return False, None, "fast_download_missing_part"

            if expected_size > 0 and got_size != expected_size:
                if not restarted:
                    restarted = True
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    continue
                return False, None, f"fast_download_size_mismatch:{got_size}!={expected_size}"

            if expected_sha256:
                digest = _sha256_file(part, cancel=cancel)
                if cancel is not None and cancel.is_set():
                    return False, None, "fast_download_cancelled"
                if digest != expected_sha256.strip().lower():
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    if not restarted:
                        restarted = True
                        stage_log.event("fast voice model checksum mismatch; retrying download once")
                        continue
                    return False, None, "fast_download_sha256_mismatch"

            try:
                os.replace(str(part), str(final))
            except OSError as exc:
                return False, None, f"fast_download_rename_{type(exc).__name__}"
            stage_log.event(f"fast voice model ready on disk path={final.name} bytes={got_size}")
            return True, final, "downloaded"
    finally:
        if own_session:
            try:
                http.close()
            except Exception:
                pass


def build_voice_server_argv(
    exe: str | Path,
    model_path: str | Path,
    port: int,
    api_key: str,
    *,
    fa_mode: str = "on",
    ctx: int = VOICE_MODEL_CTX,
    ngl: int = VOICE_MODEL_NGL,
) -> list[str]:
    """Build llama-server launch arguments matching Eche's GPU offload conventions."""
    from core.runtime.config import probe_flags, validate_server_path

    exe_path = str(validate_server_path(exe))
    flags = probe_flags(exe_path)
    argv = [
        exe_path,
        "-m", str(model_path),
        "--alias", VOICE_MODEL_ALIAS,
        "--host", _HOST,
        "--port", str(int(port)),
        "--api-key", str(api_key),
        "-ngl", str(int(ngl)),
        "-c", str(int(ctx)),
        "--parallel", str(VOICE_MODEL_PARALLEL),
    ]
    kv = "q8_0" if fa_mode == "on" and flags.fa else "f16"
    if fa_mode == "auto":
        kv = "f16"
    if flags.fa:
        argv.extend(["-fa", "auto" if fa_mode == "auto" else "on"])
    if flags.ctk:
        argv.extend(["-ctk", kv])
    if flags.ctv:
        argv.extend(["-ctv", kv])
    if flags.jinja:
        argv.append("--jinja")
    if flags.no_webui:
        argv.append("--no-webui")
    if flags.reasoning:
        argv.extend(["--reasoning", "off"])
    if getattr(flags, "no_reasoning_preserve", False):
        argv.append("--no-reasoning-preserve")
    return argv


class FastVoiceModelServer:
    """Dedicated, self-contained llama-server lifecycle for fast voice replies."""

    def __init__(
        self,
        *,
        popen=None,
        bind_port=None,
        find_exe=None,
        downloader=None,
        health_session_factory=None,
        clock=None,
        sleep=None,
        health_timeout_s: float = _HEALTH_TIMEOUT_S,
        retry_cooldown_s: float = _RETRY_COOLDOWN_S,
    ) -> None:
        self._popen = popen or subprocess.Popen
        self._bind_port = bind_port or _pick_ephemeral_port
        self._find_exe = find_exe
        self._downloader = downloader or download_voice_model
        self._health_session_factory = health_session_factory or _loopback_session
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._health_timeout_s = float(health_timeout_s)
        self._retry_cooldown_s = float(retry_cooldown_s)

        self._lock = threading.Lock()
        self._state: str = "idle"  # idle | downloading | loading | ready | error
        self._last_error: str = ""
        self._last_error_ts: float = 0.0
        self._proc: Any = None
        self._port: int = 0
        self._api_key: str = ""
        self._log_lines: deque[str] = deque(maxlen=_LOG_TAIL_LINES)
        self._cancel = threading.Event()
        self._bg_task: asyncio.Task | None = None
        self._atexit_registered = False

    @property
    def state(self) -> str:
        with self._lock:
            self._check_proc_locked()
            return self._state

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def alias(self) -> str:
        return VOICE_MODEL_ALIAS

    def status_summary(self) -> str:
        with self._lock:
            self._check_proc_locked()
            if self._state == "ready":
                return "ready"
            if self._state in ("downloading", "loading"):
                return self._state
            if self._state == "error" and self._last_error:
                return f"error ({self._last_error})"
            return "idle"

    def _check_proc_locked(self) -> None:
        if self._state == "ready" and self._proc is not None:
            try:
                if self._proc.poll() is not None:
                    self._proc = None
                    self._port = 0
                    self._api_key = ""
                    self._state = "error"
                    self._last_error = "fast_server_exited"
                    self._last_error_ts = self._clock()
            except Exception:
                pass

    def get_target(self) -> tuple[str, dict[str, str], Any, str] | str:
        """Return ``(chat_url, headers, session, alias)`` when ready, else a reason string."""
        with self._lock:
            self._check_proc_locked()
            if self._state == "ready" and self._port > 0 and self._api_key:
                url = f"http://{_HOST}:{self._port}/v1/chat/completions"
                headers = {
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                }
                return (url, headers, self._health_session_factory(), VOICE_MODEL_ALIAS)
            if self._state == "downloading":
                return "fast_downloading"
            if self._state == "loading":
                return "fast_loading"
            return self._last_error or "fast_not_loaded"

    def ensure_ready_background(self, *, force_retry: bool = False) -> asyncio.Task | None:
        """Start downloading/loading the fast voice model in the background if not already live."""
        with self._lock:
            self._check_proc_locked()
            if self._state in ("ready", "downloading", "loading"):
                return self._bg_task
            if (
                not force_retry
                and self._state == "error"
                and (self._clock() - self._last_error_ts) < self._retry_cooldown_s
            ):
                return None
            if self._bg_task is not None and not self._bg_task.done():
                return self._bg_task
            self._cancel.clear()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        async def _fast_voice_model_warmup() -> None:
            try:
                await asyncio.to_thread(self._ensure_ready_sync)
            except asyncio.CancelledError:
                self._cancel.set()
                raise
            except Exception as exc:
                with self._lock:
                    self._state = "error"
                    self._last_error = f"fast_init_{type(exc).__name__}"
                    self._last_error_ts = self._clock()
                stage_log.event(f"fast voice model startup error: {type(exc).__name__}: {exc}")

        task = loop.create_task(_fast_voice_model_warmup())
        with self._lock:
            self._bg_task = task
        return task

    def _resolve_exe(self) -> Path | None:
        if self._find_exe is not None:
            res = self._find_exe()
            return Path(res) if res else None
        from core.runtime.config import find_server_exe

        try:
            return find_server_exe()
        except Exception:
            return None

    def _ensure_ready_sync(self) -> bool:
        """Discover llama-server, download GGUF if needed, spawn & health-check."""
        if self._cancel.is_set():
            return False

        # Check for llama-server BEFORE downloading 2.5 GB of weights.
        exe = self._resolve_exe()
        if exe is None:
            with self._lock:
                self._state = "error"
                self._last_error = "fast_no_llama_server"
                self._last_error_ts = self._clock()
            stage_log.event("fast voice model unavailable: llama-server binary not found")
            return False

        with self._lock:
            self._state = "downloading"
            self._last_error = ""

        ok, model_path, dl_reason = self._downloader(cancel=self._cancel)
        if not ok or model_path is None:
            with self._lock:
                self._state = "idle" if self._cancel.is_set() else "error"
                self._last_error = "" if self._cancel.is_set() else (dl_reason or "fast_download_failed")
                self._last_error_ts = self._clock()
            if not self._cancel.is_set():
                stage_log.event(f"fast voice model download failed: {dl_reason}")
            return False

        if self._cancel.is_set():
            with self._lock:
                self._state = "idle"
            return False

        with self._lock:
            self._state = "loading"

        return self._spawn_and_wait(exe, model_path)

    def _spawn_and_wait(self, exe: Path, model_path: Path) -> bool:
        if not self._atexit_registered and self._popen is subprocess.Popen:
            self._atexit_registered = True
            atexit.register(self.stop)

        bind_retry = False
        fa_retry = False
        fa_mode = "on"

        while True:
            if self._cancel.is_set():
                with self._lock:
                    self._state = "idle"
                return False

            try:
                port = int(self._bind_port())
            except Exception as exc:
                self._set_error(f"fast_port_{type(exc).__name__}")
                return False

            api_key = secrets.token_urlsafe(24)
            try:
                argv = build_voice_server_argv(exe, model_path, port, api_key, fa_mode=fa_mode)
            except Exception as exc:
                self._set_error(f"fast_argv_{type(exc).__name__}")
                return False

            startupinfo = None
            creationflags = 0
            if os.name == "nt":
                creationflags = _CREATE_NO_WINDOW
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            self._log_lines.clear()
            try:
                proc = self._popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                    startupinfo=startupinfo,
                )
            except Exception as exc:
                self._set_error(f"fast_spawn_{type(exc).__name__}")
                return False

            with self._lock:
                self._proc = proc
                self._port = port
                self._api_key = api_key

            self._start_log_drainer(proc, api_key)
            stage_log.event(
                f"fast voice model starting alias={VOICE_MODEL_ALIAS} port={port} fa={fa_mode} "
                f"exe={Path(exe).name}"
            )

            status = self._wait_health(port, api_key, proc, self._clock() + self._health_timeout_s)
            log_text = "\n".join(self._log_lines)

            if status == "ok":
                offload_note = ""
                try:
                    from core.runtime.server import parse_offload

                    info = parse_offload(log_text)
                    if info.pairs:
                        n, m = info.pairs[-1]
                        offload_note = f" offload={n}/{m}"
                except Exception:
                    pass
                with self._lock:
                    self._state = "ready"
                    self._last_error = ""
                stage_log.event(
                    f"fast voice model ready alias={VOICE_MODEL_ALIAS} port={port}{offload_note}"
                )
                return True

            self._terminate_proc(proc)
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._port = 0
                    self._api_key = ""

            if self._cancel.is_set():
                with self._lock:
                    self._state = "idle"
                return False

            if status == "exit" and not bind_retry and _BIND_RACE.search(log_text):
                bind_retry = True
                stage_log.event(f"fast voice model port {port} busy; retrying new port")
                continue

            if status == "exit" and not fa_retry and fa_mode == "on" and "-fa" in argv:
                fa_retry = True
                fa_mode = "auto"
                stage_log.event("fast voice model exited with -fa on; retrying with -fa auto and f16 KV")
                continue

            reason = f"fast_load_{status}"
            self._set_error(reason)
            stage_log.event(f"fast voice model failed to start ({status}) cmd={_redact_argv(argv, api_key)[:6]}")
            return False

    def _set_error(self, reason: str) -> None:
        with self._lock:
            self._state = "error"
            self._last_error = reason
            self._last_error_ts = self._clock()

    def _start_log_drainer(self, proc, api_key: str) -> None:
        pipe = getattr(proc, "stdout", None)
        if pipe is None:
            return

        def _drain() -> None:
            try:
                for raw in iter(pipe.readline, b""):
                    if not raw:
                        break
                    text = (
                        raw.decode("utf-8", "replace")
                        if isinstance(raw, (bytes, bytearray))
                        else str(raw)
                    ).rstrip()
                    if text:
                        self._log_lines.append(_scrub(text, api_key))
            except Exception:
                pass

        t = threading.Thread(target=_drain, name="eche-fast-voice-log", daemon=True)
        t.start()

    def _wait_health(self, port: int, api_key: str, proc, deadline: float) -> str:
        url = f"http://{_HOST}:{port}/health"
        headers = {"Authorization": f"Bearer {api_key}"}
        sess = self._health_session_factory()
        try:
            while self._clock() < deadline:
                if self._cancel.is_set():
                    return "cancelled"
                if proc.poll() is not None:
                    return "exit"
                try:
                    resp = sess.get(url, headers=headers, timeout=2.0, allow_redirects=False)
                    if int(getattr(resp, "status_code", 0) or 0) == 200:
                        return "ok"
                except Exception:
                    pass
                self._sleep(_HEALTH_POLL_S)
            return "timeout"
        finally:
            try:
                sess.close()
            except Exception:
                pass

    def _terminate_proc(self, proc) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
        except Exception:
            return
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=_STOP_WAIT_S)
            return
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass

    def stop(self) -> bool:
        """Stop the dedicated voice llama-server subprocess if running."""
        self._cancel.set()
        with self._lock:
            proc = self._proc
            was_active = proc is not None or self._state in ("downloading", "loading", "ready")
            self._proc = None
            self._port = 0
            self._api_key = ""
            self._state = "idle"
            self._last_error = ""
            task = self._bg_task
            self._bg_task = None
        if task is not None and not task.done():
            try:
                task.cancel()
            except Exception:
                pass
        if proc is not None:
            self._terminate_proc(proc)
            stage_log.event(f"fast voice model unloaded alias={VOICE_MODEL_ALIAS}")
        return was_active

    async def astop(self) -> bool:
        """Async wrapper around ``stop()`` so unloading never blocks the event loop."""
        return await asyncio.to_thread(self.stop)


_singleton: FastVoiceModelServer | None = None
_singleton_lock = threading.Lock()


def get_fast_voice_server() -> FastVoiceModelServer:
    """Process-wide dedicated fast voice LLM server."""
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = FastVoiceModelServer()
        return _singleton


def reset_fast_voice_server_for_tests() -> None:
    """Stop and forget the singleton (for tests)."""
    global _singleton
    with _singleton_lock:
        old = _singleton
        _singleton = None
    if old is not None:
        try:
            old.stop()
        except Exception:
            pass
