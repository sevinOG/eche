# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Cloud, Ollama, and OpenRouter stay on the 16eca2b shapes."""
from __future__ import annotations

import asyncio
import sys
import types

import pytest

from core import client

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CLOUD_MODEL = "qwen/qwen3.8-27b"
OLLAMA_MODEL = "llama3"
OPENROUTER_MODEL = "openrouter/free"


@pytest.fixture
def clean_env(monkeypatch):
    for name in (
        "ECHE_PROVIDER", "PROVIDER_BACKEND", "GROQ_MODEL", "GROQ_API_KEY",
        "OPENROUTER_API_KEY", "GROQ_API_URL", "OPENROUTER_API_URL", "OLLAMA_API_URL",
        "META_API_KEY", "META_API_URL", "ECHE_RUNTIME_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_ollama_num_ctx_constant_untouched():
    # A never edits this line. 8192 is main; 4096 is D0's own change once merged.
    assert client._OLLAMA_NUM_CTX in (8192, 4096)


def test_cloud_shapes(clean_env):
    clean_env.setenv("GROQ_API_KEY", "gsk_cloud_key_12345678")
    assert client._provider_backend() == "cloud"
    assert client._provider_label() == "Groq (cloud)"
    assert client._api_url() == GROQ_URL
    assert client._api_key() == "gsk_cloud_key_12345678"
    assert client._model() == CLOUD_MODEL
    headers = client._headers()
    assert headers["Authorization"] == "Bearer gsk_cloud_key_12345678"
    assert headers["Content-Type"] == "application/json"
    assert "HTTP-Referer" not in headers
    clean_env.setenv("ECHE_PROVIDER", "cloud")
    assert client._provider_backend() == "cloud"
    assert client._api_url() == GROQ_URL


def test_ollama_shapes(clean_env):
    clean_env.setenv("ECHE_PROVIDER", "ollama")
    assert client._provider_backend() == "ollama"
    assert client._provider_label() == "Ollama (local)"
    assert client._api_url() == OLLAMA_URL
    assert client._api_key() == "ollama"
    assert client._model() == OLLAMA_MODEL
    headers = client._headers()
    assert headers["Authorization"] == "Bearer ollama"
    assert "HTTP-Referer" not in headers
    clean_env.setenv("ECHE_PROVIDER", "local")
    assert client._provider_backend() == "ollama"


def test_openrouter_shapes(clean_env):
    clean_env.setenv("ECHE_PROVIDER", "openrouter")
    clean_env.setenv("OPENROUTER_API_KEY", "or-key-12345678")
    assert client._provider_backend() == "openrouter"
    assert client._provider_label() == "OpenRouter"
    assert client._api_url() == OPENROUTER_URL
    assert client._api_key() == "or-key-12345678"
    assert client._model() == OPENROUTER_MODEL
    headers = client._headers()
    assert headers["HTTP-Referer"] == "https://github.com/sevinOG/eche"
    assert headers["X-Title"] == "Eche"
    clean_env.setenv("ECHE_PROVIDER", "open-router")
    assert client._provider_backend() == "openrouter"


def test_groq_sdk_kwargs(clean_env, monkeypatch):
    clean_env.setenv("ECHE_PROVIDER", "cloud")
    clean_env.setenv("GROQ_API_KEY", "gsk_cloud_key_12345678")
    clean_env.setenv("GROQ_MODEL", CLOUD_MODEL)
    captured = {}

    class Completions:
        async def create(self, **kwargs):
            captured["kwargs"] = kwargs
            message = types.SimpleNamespace(content="ok", reasoning="", tool_calls=None)
            choice = types.SimpleNamespace(message=message, finish_reason="stop")
            return types.SimpleNamespace(choices=[choice], id="c1")

    class AsyncGroq:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.chat = types.SimpleNamespace(completions=Completions())

    fake = types.ModuleType("groq")
    fake.AsyncGroq = AsyncGroq
    monkeypatch.setitem(sys.modules, "groq", fake)

    async def same(messages):
        return messages

    async def allow(*_a, **_k):
        return False

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "_output_blocked", allow)
    messages = [{"role": "user", "content": "hi"}]
    result = asyncio.run(client._groq_sdk_call(
        messages, model=CLOUD_MODEL, max_completion_tokens=64, temperature=0.6, top_p=0.95,
    ))
    assert result["content"] == "ok"
    kwargs = captured["kwargs"]
    assert kwargs["model"] == CLOUD_MODEL
    assert kwargs["messages"] == messages
    assert kwargs["temperature"] == 0.6
    assert kwargs["max_completion_tokens"] == 64
    assert kwargs["top_p"] == 0.95
    assert kwargs["stream"] is False
    assert kwargs["stop"] is None
    assert kwargs["reasoning_effort"] == "none"
    assert "gsk_cloud_key_12345678" not in repr(kwargs)


def test_ollama_native_body(clean_env, monkeypatch):
    clean_env.setenv("ECHE_PROVIDER", "ollama")
    monkeypatch.setattr(client, "_ollama_num_ctx", lambda: 8192)
    monkeypatch.setattr(client, "_ollama_think_value", lambda url, payload: None)
    payload = {
        "model": "llama3",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.4,
        "max_tokens": 32,
    }
    url, body = client._ollama_request("http://localhost:11434/v1/chat/completions", payload)
    assert url.endswith("/api/chat")
    assert body["model"] == "llama3"
    assert body["messages"][0]["content"] == "hi"
    assert body["stream"] is False
    assert body["options"]["num_ctx"] == 8192
    assert body["options"]["temperature"] == 0.4
    assert body["options"]["num_predict"] == 32
    assert "think" not in body


def test_openrouter_still_sends_reasoning_object(clean_env, monkeypatch):
    clean_env.setenv("ECHE_PROVIDER", "openrouter")
    clean_env.setenv("GROQ_MODEL", OPENROUTER_MODEL)

    async def same(messages):
        return messages

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)
    payload = asyncio.run(client._build_payload(
        [{"role": "user", "content": "hi"}], OPENROUTER_MODEL, 32, 0.2,
    ))
    assert payload["reasoning_effort"] == "none"
    assert payload["reasoning"] == {"effort": "none", "exclude": True}
