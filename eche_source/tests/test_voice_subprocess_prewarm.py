"""Tests for out-of-process voice native library pre-warm (releases GIL on Windows)."""

from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from voice import stt


def _reset_stt(monkeypatch):
    monkeypatch.setattr(stt, "_np", None)
    monkeypatch.setattr(stt, "_np_checked", False)
    monkeypatch.setattr(stt, "_warmup_thread", None)
    monkeypatch.setattr(stt, "_warmup_started", False)
    monkeypatch.setattr(stt, "_subprocess_prewarm_done", threading.Event())
    monkeypatch.setattr(stt, "_warmup_done", threading.Event())


def test_startup_warmup_runs_subprocess_prewarm_before_in_process_import(monkeypatch):
    _reset_stt(monkeypatch)
    order: list[str] = []
    sub_release = threading.Event()
    sub_entered = threading.Event()

    def fake_prewarm(timeout=stt._SUBPROCESS_PREWARM_TIMEOUT_S):
        order.append("subprocess_start")
        sub_entered.set()
        sub_release.wait(timeout=5.0)
        order.append("subprocess_end")
        return True

    fake_np = object()

    def fake_get_np():
        order.append("in_process_np")
        stt._np = fake_np
        stt._np_checked = True
        return fake_np

    monkeypatch.setattr(stt, "_prewarm_in_subprocess", fake_prewarm)
    monkeypatch.setattr(stt, "_get_np", fake_get_np)

    t = stt.start_startup_warmup()
    assert t is not None
    assert sub_entered.wait(timeout=2.0)
    # In-process import must NOT have run yet while subprocess pre-warm is in flight
    assert "in_process_np" not in order
    assert not stt._subprocess_prewarm_done.is_set()

    sub_release.set()
    t.join(timeout=3.0)

    assert stt._subprocess_prewarm_done.is_set()
    assert stt._warmup_done.is_set()
    assert order == ["subprocess_start", "subprocess_end", "in_process_np"]


def test_get_np_waits_for_subprocess_prewarm_when_warmup_active(monkeypatch):
    _reset_stt(monkeypatch)
    sub_entered = threading.Event()
    sub_release = threading.Event()
    events: list[str] = []

    def fake_prewarm(timeout=stt._SUBPROCESS_PREWARM_TIMEOUT_S):
        sub_entered.set()
        sub_release.wait(timeout=5.0)
        events.append("prewarm_done")
        return True

    monkeypatch.setattr(stt, "_prewarm_in_subprocess", fake_prewarm)

    t = stt.start_startup_warmup()
    assert sub_entered.wait(timeout=2.0)

    got = []

    def voice_turn():
        res = stt._get_np()
        events.append("voice_got_np")
        got.append(res)

    vt = threading.Thread(target=voice_turn)
    vt.start()
    time.sleep(0.05)
    # Voice turn should still be waiting for subprocess prewarm to finish
    assert "voice_got_np" not in events

    sub_release.set()
    vt.join(timeout=3.0)
    if t is not None:
        t.join(timeout=3.0)

    assert events.index("prewarm_done") < events.index("voice_got_np")
    assert len(got) == 1


def test_prewarm_in_subprocess_runs_child_and_tolerates_timeout_and_errors(monkeypatch):
    logs: list[str] = []
    monkeypatch.setattr(stt, "_log_warmup", logs.append)
    monkeypatch.delenv("ECHE_SKIP_SUBPROCESS_PREWARM", raising=False)

    # 1. Real subprocess call succeeds and returns True
    seen_cmd = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        seen_cmd.append((cmd, kwargs))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    assert stt._prewarm_in_subprocess(timeout=30.0) is True
    assert seen_cmd[0][0][0] == sys.executable
    assert seen_cmd[0][0][1] == "-c"
    assert "numpy" in seen_cmd[0][0][2]
    assert any("subprocess pre-warm exited 0" in m for m in logs)

    # 2. Timeout returns False without raising
    def fake_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="python", timeout=1.0)

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    assert stt._prewarm_in_subprocess(timeout=1.0) is False
    assert any("timed out" in m for m in logs)

    # 3. Unexpected OSError returns False without raising
    def fake_err(*args, **kwargs):
        raise OSError("boom")

    monkeypatch.setattr(subprocess, "run", fake_err)
    assert stt._prewarm_in_subprocess(timeout=1.0) is False
    assert any("failed" in m for m in logs)


def test_hidden_subprocess_kwargs_sets_create_no_window_on_windows(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    kw = stt._hidden_subprocess_kwargs()
    assert kw.get("creationflags", 0) != 0


def test_event_loop_stays_responsive_during_subprocess_prewarm(monkeypatch):
    _reset_stt(monkeypatch)
    monkeypatch.delenv("ECHE_SKIP_SUBPROCESS_PREWARM", raising=False)

    async def runner():
        t = stt.start_startup_warmup()
        ticks = 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.15:
            await asyncio.sleep(0.01)
            ticks += 1
        if t is not None:
            t.join(timeout=10.0)
        return ticks

    ticks = asyncio.run(runner())
    assert ticks >= 5


def test_no_module_level_heavy_native_imports_in_startup_paths():
    """Audit voice/, core/bot.py, and cogs/ for module-level imports of heavy native deps."""
    root = Path(__file__).resolve().parent.parent
    forbidden = {"numpy", "onnxruntime", "kokoro_onnx", "faster_whisper", "ctranslate2", "scipy", "soundfile"}
    targets = [root / "core" / "bot.py"]
    for sub in ("voice", "cogs"):
        targets.extend(sorted((root / sub).rglob("*.py")))

    offenders: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        offenders.append(f"{path.relative_to(root)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}: from {node.module}")
    assert offenders == [], f"Eager native imports found: {offenders}"
