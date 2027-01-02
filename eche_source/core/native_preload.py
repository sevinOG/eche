# core/native_preload.py
# Load the native voice/STT libraries on the main thread before the bot starts.
#
# Live 2027-01-02 00:43 ET (backend d3d3e5a, fresh venv-d3d3e5a29c68): the background
# voice warm-up imported numpy on a pool thread while the event loop was running.
# The numpy DLL load holds the Windows loader lock while Defender scans the new
# venv, and the loop then blocked in thread.start() (audit writer) for minutes.
# Importing here, before bot.run() and before Eche's own threads start, means the
# slow first load happens while nothing needs to start a thread. The warm-up and
# _get_np then find the modules already loaded.

from __future__ import annotations

import importlib
import sys
import time

NATIVE_MODULES = (
    "numpy",
    "onnxruntime",
    "kokoro_onnx",
    "ctranslate2",
    "faster_whisper",
    "av",  # faster-whisper audio decoding
    "PIL.Image",  # image attachments
    "nacl",  # voice encryption
    "nacl.secret",
    "nacl.public",
    "discord.opus",
    "davey",  # DAVE voice encryption
    "discord.ext.voice_recv",  # voice receive
    "espeakng_loader",  # Kokoro phonemes
)

PROGRESS_LINE = "Loading voice libraries (first start after an update can take a few minutes)…"

_done = False


def _say(line: str) -> None:
    try:
        print(line, flush=True)
    except Exception:
        pass


def preload_native_modules(modules=NATIVE_MODULES, log=_say) -> dict:
    """Import each native module synchronously. Missing or broken ones are skipped.

    Returns {name: seconds}. Never raises.
    """
    global _done
    log(PROGRESS_LINE)
    t0 = time.monotonic()
    timings: dict[str, float] = {}
    loaded: list[str] = []
    for name in modules:
        tm = time.monotonic()
        try:
            importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - optional packages must never stop startup
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            continue
        timings[name] = time.monotonic() - tm
        loaded.append(f"{name}:{timings[name]:.2f}s")
    total = time.monotonic() - t0
    _done = True
    log(f"native imports took {total:.1f}s (loaded: {', '.join(loaded) if loaded else 'none'})")
    return timings


def preload_done() -> bool:
    return _done


def already_loaded(name: str) -> bool:
    return name in sys.modules


def start_boot_threads() -> None:
    """Start Eche threads that would otherwise start lazily from the event loop."""
    try:
        from core.audit import start_writer

        start_writer()
    except Exception as exc:
        _say(f">>> audit writer prestart skipped: {type(exc).__name__}")
