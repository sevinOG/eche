"""Tests for the Google Gemini chat provider (mocked HTTP only, no real keys)."""

from __future__ import annotations

import asyncio
import json
import os
from unittest import mock

import pytest

FAKE_KEY = "AIzaSyMockTestKeyForUnitTestsOnly123456"


class _FakeResponse:
    def __init__(self, status: int, body: dict | str):
        self.status = status
        self.status_code = status
        self._body = body

    def json(self):
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body


class _FakeAsyncResponse:
    def __init__(self, status: int, body: dict | str):
        self.status = status
        self.status_code = status
        self._body = body

    async def text(self) -> str:
        if isinstance(self._body, str):
            return self._body
        return json.dumps(self._body)

    async def json(self, content_type=None):
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeStreamContent:
    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._lines:
            raise StopAsyncIteration
        return self._lines.pop(0)

    async def iter_any(self):
        for chunk in self._lines:
            yield chunk


class _FakeStreamResponse:
    def __init__(self, status: int, lines: list[bytes]):
        self.status = status
        self.content = _FakeStreamContent(lines)

    async def text(self) -> str:
        return b"".join(self.content._lines).decode("utf-8", "replace")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def test_registry_gemini_slot_and_fetch_models(tmp_path, monkeypatch):
    from core.providers.registry import (
        SLOTS,
        backend_for_slot,
        base_for,
        fetch_models,
        is_openai_rest,
        key_for,
        slot_for_backend,
    )

    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    by_id = {s.id: s for s in SLOTS}
    assert "gemini" in by_id
    slot = by_id["gemini"]
    assert slot.base == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert slot.family == "openai"
    assert slot.backend == "gemini"
    assert slot.needs_key is True
    assert slot.key_label == "GEMINI_API_KEY"
    assert slot_for_backend("gemini").id == "gemini"
    assert slot_for_backend("google").id == "gemini"
    assert backend_for_slot("gemini") == "gemini"
    assert is_openai_rest("gemini")
    assert base_for("gemini") == "https://generativelanguage.googleapis.com/v1beta/openai"

    # Env override takes precedence
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert key_for("gemini") == FAKE_KEY

    # Mocked /models strips leading "models/" prefix and filters non-chat ids
    captured = {}

    class _Session:
        def get(self, url, headers=None, timeout=None, allow_redirects=None):
            captured["url"] = url
            captured["headers"] = dict(headers or {})
            return _FakeResponse(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "models/gemini-helium"},
                        {"id": "models/gemini-4-neon"},
                        {"id": "gemini-3.8-flash"},
                        {"id": "models/text-embedding-004"},
                        {"id": "models/imagen-3.0-generate-002"},
                    ],
                },
            )

    ids = fetch_models("gemini", FAKE_KEY, _Session())
    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/models"
    assert captured["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert ids == ["gemini-3.8-flash", "gemini-4-neon", "gemini-helium"]


def test_client_config_ctx_and_defaults_unchanged(monkeypatch):
    from core import client as c
    from core.ctx_budget import CLOUD_CTX_DEFAULT, cloud_ctx
    from gui.theme import APP_VERSION

    assert APP_VERSION == "2.2.0"

    # Default provider must stay cloud (Groq)
    monkeypatch.delenv("ECHE_PROVIDER", raising=False)
    monkeypatch.delenv("PROVIDER_BACKEND", raising=False)
    assert c._provider_backend() == "cloud"

    # Gemini config
    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert c._provider_backend() == "gemini"
    assert c._provider_label() == "Gemini"
    assert c._api_url() == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert c._api_key() == FAKE_KEY
    assert c._needs_key("gemini") is True
    assert c._model() == "gemini-helium"
    assert "gemini" in c.CLOUD_REPLY_BACKENDS
    assert cloud_ctx() == CLOUD_CTX_DEFAULT
    assert FAKE_KEY not in c._redact_secrets(f"err with {FAKE_KEY}")
    assert "[redacted]" in c._redact_secrets(f"err with {FAKE_KEY}")


def test_client_text_tools_and_vision_mocked(monkeypatch):
    from core import client as c

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_MODEL", "gemini-helium")
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)

    sent_requests = []

    class _FakeSession:
        def post(self, url, json=None, headers=None, timeout=None):
            sent_requests.append({"url": url, "json": json, "headers": dict(headers or {})})
            if json and json.get("tools"):
                return _FakeAsyncResponse(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "play_music",
                                                "arguments": '{"query": "snow level"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                )
            return _FakeAsyncResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Hello from Gemini!"},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def _run():
        with mock.patch("aiohttp.ClientSession", return_value=_FakeSession()):
            # 1. Text chat
            payload = await c._build_payload([{"role": "user", "content": "hi"}], "gemini-helium", max_tokens=128, temperature=0.7)
            assert "reasoning_effort" not in payload
            assert "reasoning" not in payload
            data = await c._async_post(c._api_url(), payload, c._headers())
            assert data["choices"][0]["message"]["content"] == "Hello from Gemini!"

            # 2. Tool calls
            tool_payload = await c._build_payload([{"role": "user", "content": "play snow level"}], "gemini-helium", max_tokens=128, temperature=0.7)
            tool_payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "play_music",
                        "description": "Play a song",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                    },
                }
            ]
            tool_data = await c._async_post(c._api_url(), tool_payload, c._headers())
            assert tool_data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "play_music"

            # 3. Vision / image input
            img_msg = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
                    ],
                }
            ]
            img_payload = await c._build_payload(img_msg, "gemini-helium", max_tokens=128, temperature=0.7)
            img_data = await c._async_post(c._api_url(), img_payload, c._headers())
            assert img_data["choices"][0]["message"]["content"] == "Hello from Gemini!"

    asyncio.run(_run())
    assert len(sent_requests) == 3
    for req in sent_requests:
        assert req["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        assert req["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
        assert "safety_settings" not in req["json"]
        assert "reasoning_effort" not in req["json"]
    # Vision request preserved the image_url part
    vision_user = [m for m in sent_requests[2]["json"]["messages"] if m.get("role") == "user"][-1]
    assert any(p.get("type") == "image_url" for p in vision_user["content"])


def test_client_gemini_429_and_quota_handling(monkeypatch):
    from core import client as c

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)

    assert c.is_quota_error("RESOURCE_EXHAUSTED: You exceeded your current quota")
    msg = c._format_http_error(
        429,
        '{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}',
        "gemini-helium",
        c._api_url(),
    )
    assert "429" in msg
    assert "Gemini" in msg
    assert FAKE_KEY not in msg
    assert len(msg) < 200


def test_voice_streaming_gemini_mocked(monkeypatch):
    from voice import llm_stream

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_MODEL", "gemini-helium")
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)

    sse_lines = [
        b'data: {"choices":[{"delta":{"content":"Hey "}}]}\n',
        b'data: {"choices":[{"delta":{"content":"there!"}}]}\n',
        b"data: [DONE]\n",
    ]
    seen = {}

    class _FakeStreamSession:
        def post(self, url, json=None, headers=None, timeout=None):
            seen["url"] = url
            seen["body"] = json
            seen["headers"] = dict(headers or {})
            return _FakeStreamResponse(200, sse_lines)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def _run():
        with mock.patch("aiohttp.ClientSession", return_value=_FakeStreamSession()):
            stream = llm_stream.VoiceStream()
            chunks = []
            async for delta in llm_stream._dispatch(
                "hi", [{"role": "user", "content": "hi"}], 64, "gemini", "gemini-helium", stream
            ):
                chunks.append(delta)
            return chunks

    chunks = asyncio.run(_run())
    assert "".join(chunks) == "Hey there!"
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert seen["body"]["stream"] is True
    assert seen["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"


def test_apply_provider_env_and_local_chat_and_summarizer(monkeypatch):
    from gui.main import apply_provider_env
    from core import local_chat, summarizer_prompt

    env = {}
    apply_provider_env(env, {"provider_backend": "gemini", "gemini_model": "gemini-4-neon"})
    assert env["ECHE_PROVIDER"] == "gemini"
    assert env["GROQ_MODEL"] == "gemini-4-neon"

    env2 = {}
    apply_provider_env(env2, {"provider_backend": "gemini"})
    assert env2["ECHE_PROVIDER"] == "gemini"
    assert env2["GROQ_MODEL"] == "gemini-helium"

    monkeypatch.setenv("ECHE_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_MODEL", "gemini-4-neon")
    monkeypatch.delenv("SUMMARIZER_MODEL", raising=False)
    assert summarizer_prompt.get_summarizer_model() == "gemini-4-neon"

    out_backend = local_chat.apply_local_provider({"provider_backend": "gemini", "gemini_model": "gemini-3.8-flash"})
    assert out_backend == "gemini"
    assert os.environ["ECHE_PROVIDER"] == "gemini"
    assert os.environ["GROQ_MODEL"] == "gemini-3.8-flash"


def test_settings_window_gemini_ui(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    from PySide6.QtWidgets import QApplication
    from gui.widgets.settingswindow import SettingsWindow

    app = QApplication.instance() or QApplication([])
    win = SettingsWindow()
    try:
        # Default stays Groq (cloud)
        assert win.provider_combo.currentData() == "cloud"
        idx = win.provider_combo.findData("gemini")
        assert idx >= 0
        win.provider_combo.setCurrentIndex(idx)
        app.processEvents()

        # Key field mirrors Web Search gemini_api_key both ways
        win.gemini_chat_key_edit.setText(FAKE_KEY)
        assert win._secret_edits["gemini_api_key"].text() == FAKE_KEY

        # Default model is gemini-helium
        assert win._public_edits["gemini_model"].text() == "gemini-helium"
        assert win._typed_slot_key("gemini") == FAKE_KEY
    finally:
        win.close()
