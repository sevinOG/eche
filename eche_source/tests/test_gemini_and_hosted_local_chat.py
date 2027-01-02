"""Regression tests for Gemini tool schema, HTTP error logging, hosted local chat without dotenv, and lazy numpy in voice.stt."""

from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

SRC = Path(__file__).resolve().parents[1]


def test_hosted_gui_and_local_chat_import_without_optional_deps():
    """Waerhouse's Python process lacks python-dotenv, discord, psutil, and groq."""
    code = """
import sys
for blocked in ("dotenv", "discord", "psutil", "groq", "yt_dlp", "faster_whisper", "nacl"):
    sys.modules[blocked] = None
for mod in (
    "gui.hosted",
    "gui.main",
    "gui.widgets.settingswindow",
    "core.local_chat",
    "core.client",
    "core.providers.registry",
):
    __import__(mod)
print("ALL_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SRC),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ALL_OK" in proc.stdout


def test_gemini_request_body_strips_empty_object_tool_parameters(monkeypatch):
    from core import client

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    empty_tool = {
        "type": "function",
        "function": {
            "name": "waerhouse_channels",
            "description": "List rooms",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    rich_tool = {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
    payload = {
        "model": "gemini-4-carbon",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [empty_tool, rich_tool],
        "reasoning_effort": "none",
    }
    body = client._request_body(payload)
    assert "reasoning_effort" not in body
    assert "parameters" not in body["tools"][0]["function"]
    assert body["tools"][1]["function"]["parameters"]["required"] == ["query"]
    # Original caller dict is untouched
    assert "parameters" in empty_tool["function"]


def test_public_error_preserves_http_status_and_redacts_secrets(monkeypatch):
    from core import client

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySecretKey1234567890")
    long_err = (
        "Gemini auth failed (HTTP 401). Check the Gemini API Key in Settings -> Provider & Model. "
        "model=`gemini-4-carbon`. Body: " + ("x" * 300) + " AIzaSySecretKey1234567890"
    )
    pub = client._public_error(long_err)
    assert "HTTP 401" in pub
    assert "the provider returned an error" not in pub
    assert "AIzaSySecretKey1234567890" not in pub


def test_sync_post_logs_http_error_status_and_records_status_code(monkeypatch):
    from core import client

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestSecret99999999")

    fake_resp = SimpleNamespace(
        status_code=400,
        text='{"error":{"code":400,"message":"Invalid argument for AIzaSyTestSecret99999999"}}',
    )
    gui_lines: list[tuple[str, str]] = []
    audit_calls: list[dict] = []

    with (
        mock.patch.object(client.requests, "post", return_value=fake_resp),
        mock.patch("core.gui_bridge.log", side_effect=lambda msg, channel="bot": gui_lines.append((channel, msg))),
        mock.patch("core.audit.api_from_http", side_effect=lambda *a, **kw: audit_calls.append(kw)),
    ):
        out = client._sync_post(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            {"model": "gemini-4-carbon", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128},
            {"Authorization": "Bearer AIzaSyTestSecret99999999"},
        )

    assert "error" in out
    assert "400" in out["error"]
    assert "AIzaSyTestSecret99999999" not in out["error"]
    assert any(ch == "errors" and "HTTP 400" in msg and "gemini-4-carbon" in msg for ch, msg in gui_lines)
    assert all("AIzaSyTestSecret99999999" not in msg for _, msg in gui_lines)
    assert audit_calls and audit_calls[-1].get("status_code") == 400
    assert audit_calls[-1].get("outcome") == "error"


def test_ollama_post_logs_http_error_status_and_records_status_code(monkeypatch):
    from core import client

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyAsyncSecret88888888")

    class _FakeResp:
        status = 404
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def text(self):
            return '{"error":{"code":404,"message":"models/gemini-4-carbon is not found"}}'

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return _FakeResp()

    gui_lines: list[tuple[str, str]] = []
    audit_calls: list[dict] = []

    with (
        mock.patch.object(client.aiohttp, "ClientSession", return_value=_FakeSession()),
        mock.patch("core.gui_bridge.log", side_effect=lambda msg, channel="bot": gui_lines.append((channel, msg))),
        mock.patch("core.audit.api_from_http", side_effect=lambda *a, **kw: audit_calls.append(kw)),
    ):
        out = asyncio.run(
            client._async_post(
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                {"model": "gemini-4-carbon", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128},
                {"Authorization": "Bearer AIzaSyAsyncSecret88888888"},
            )
        )

    assert "error" in out
    assert "not found" in out["error"].lower()
    assert any(ch == "errors" and "HTTP 404" in msg and "gemini-4-carbon" in msg for ch, msg in gui_lines)
    assert audit_calls and audit_calls[-1].get("status_code") == 404


def test_voice_stt_does_not_eagerly_import_numpy():
    code = """
import sys
import voice.stt
assert "numpy" not in sys.modules, "numpy was eagerly imported by voice.stt"
print("LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SRC),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAZY_OK" in proc.stdout


def test_voice_commands_setup_starts_warmup_without_blocking(monkeypatch):
    import threading
    import time
    from voice import commands as vcmd
    from voice import stt

    started = threading.Event()
    release = threading.Event()
    logs: list[str] = []

    monkeypatch.setattr(stt, "_np", None)
    monkeypatch.setattr(stt, "_np_checked", False)
    monkeypatch.setattr(stt, "_warmup_thread", None)
    monkeypatch.setattr(stt, "_warmup_done", threading.Event())
    monkeypatch.setattr(stt, "_WARMUP_MODULES", ("numpy",))
    monkeypatch.setattr(stt, "_log_warmup", lambda msg: logs.append(msg))

    fake_np = SimpleNamespace(name="fake_numpy")
    import_count = 0

    orig_get_np = stt._get_np

    def slow_get_np():
        nonlocal import_count
        with stt._np_lock:
            if stt._np is not None or stt._np_checked:
                return stt._np
            import_count += 1
            started.set()
            release.wait(timeout=5.0)
            stt._np = fake_np
            stt._np_checked = True
            return stt._np

    monkeypatch.setattr(stt, "_get_np", slow_get_np)

    class _FakeBot:
        def __init__(self):
            self.cogs_added = []

        async def add_cog(self, cog):
            self.cogs_added.append(cog)

    bot = _FakeBot()
    t0 = time.monotonic()
    asyncio.run(vcmd.setup(bot))
    elapsed = time.monotonic() - t0

    # setup() must return immediately without waiting for the slow import
    assert elapsed < 1.0
    assert len(bot.cogs_added) == 1
    assert started.wait(timeout=2.0), "warm-up thread did not start"

    # Single-flight: calling start_startup_warmup() again returns the same thread
    t1 = stt.start_startup_warmup()
    t2 = stt.start_startup_warmup()
    assert t1 is t2

    # A concurrent _get_np() call waits on the same import (no double import)
    got = []

    def waiter():
        got.append(stt._get_np())

    wt = threading.Thread(target=waiter)
    wt.start()
    time.sleep(0.05)
    release.set()
    wt.join(timeout=2.0)
    if t1 is not None:
        t1.join(timeout=2.0)

    assert got == [fake_np]
    assert import_count == 1
    assert any("startup warm-up started" in line for line in logs)
    assert any("startup warm-up finished in" in line for line in logs)
