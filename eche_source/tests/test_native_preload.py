"""Native voice libraries load on the main thread before the loop (startup hang, 2027-01-02 00:43)."""

from __future__ import annotations

import sys
import threading

from core import native_preload
from voice import stt


def test_preload_imports_available_and_skips_missing_and_logs(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(native_preload, "_done", False)
    timings = native_preload.preload_native_modules(("json", "eche_no_such_native_module"), log=lines.append)
    assert "json" in timings
    assert "eche_no_such_native_module" not in timings
    assert lines[0].startswith("Loading voice libraries")
    assert any(line.startswith("native imports took") for line in lines)
    assert native_preload.preload_done()


def test_start_boot_threads_starts_audit_writer():
    from core import audit

    native_preload.start_boot_threads()
    assert audit._writer_thread is not None and audit._writer_thread.is_alive()
    assert audit._writer_thread.name == "eche-audit-writer"


def test_warmup_is_noop_when_numpy_already_loaded(monkeypatch):
    monkeypatch.setattr(stt, "_subprocess_prewarm_done", threading.Event())
    monkeypatch.setattr(stt, "_warmup_done", threading.Event())
    monkeypatch.setitem(sys.modules, "numpy", object())
    called: list[str] = []
    monkeypatch.setattr(stt, "_prewarm_in_subprocess", lambda *a, **k: called.append("subprocess"))
    monkeypatch.setattr(stt, "_get_np", lambda: called.append("numpy"))
    stt._run_startup_warmup()
    assert called == []
    assert stt._warmup_done.is_set()
    assert stt._subprocess_prewarm_done.is_set()


def test_launchers_preload_before_bot_run():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "core" / "eche.py").read_text(encoding="utf-8")
    assert src.index("preload_native_modules()") < src.index("bot.run(token)")
