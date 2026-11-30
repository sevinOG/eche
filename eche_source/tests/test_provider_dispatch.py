# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Dispatch for xAI, Meta, and llama.cpp. ECHE_PROVIDER is set directly."""
from __future__ import annotations

import asyncio
import sys

import pytest

from core import client
from core.secrets import CURRENT_XAI_KEY_EPOCH

SENTINEL = "sk-sentinel-dispatch-key-42bc"
XAI_NEEDED = (
    "xAI key needed. Add your xAI key in Settings -> Imagine "
    "(chat uses the same key)."
)
META_NEEDED = "Meta key needed. Add it in Settings -> Provider & Model."


def _patch(monkeypatch, target, value):
    import importlib

    module_name, _, attr = target.rpartition(".")
    module = importlib.import_module(module_name)
    parent, _, child = module_name.rpartition(".")
    package = sys.modules.get(parent) if parent else None
    if package is not None and getattr(package, child, None) is not module:
        setattr(package, child, module)
    monkeypatch.setattr(module, attr, value)


@pytest.fixture
def clean_env(monkeypatch):
    for name in (
        "ECHE_PROVIDER", "PROVIDER_BACKEND", "GROQ_MODEL", "GROQ_API_KEY",
        "OPENROUTER_API_KEY", "META_API_KEY", "META_API_URL", "ECHE_RUNTIME_URL",
        "ECHE_RUNTIME_KEY", "GROQ_API_URL", "OPENROUTER_API_URL", "OLLAMA_API_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _no_http(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("http")

    monkeypatch.setattr(client.requests, "post", boom)
    monkeypatch.setattr(client.aiohttp, "ClientSession", boom)


async def _same(messages):
    return messages


def test_xai_meta_llamacpp_shapes(clean_env):
    _patch(clean_env, "core.secrets.load_all", lambda *_a, **_k: {
        "xai_api_key": SENTINEL,
        "xai_key_epoch": CURRENT_XAI_KEY_EPOCH,
    })
    clean_env.setenv("ECHE_PROVIDER", "xai")
    clean_env.setenv("GROQ_MODEL", "grok-3")
    assert client._provider_backend() == "xai"
    assert client._provider_label() == "xAI"
    assert client._api_url() == "https://api.x.ai/v1/chat/completions"
    assert client._api_key() == SENTINEL
    headers = client._headers()
    assert set(headers) == {"Authorization", "Content-Type"}
    assert headers["Authorization"] == "Bearer " + SENTINEL
    assert "HTTP-Referer" not in headers
    assert "X-Title" not in headers
    assert client._model() == "grok-3"
    assert SENTINEL not in client._config_snapshot()

    clean_env.setenv("ECHE_PROVIDER", "grok")
    assert client._provider_backend() == "xai"

    clean_env.setenv("ECHE_PROVIDER", "meta")
    clean_env.setenv("META_API_KEY", SENTINEL)
    clean_env.delenv("META_API_URL", raising=False)
    assert client._provider_label() == "Meta"
    assert client._api_url() == "https://api.meta.ai/v1/chat/completions"
    assert client._api_key() == SENTINEL
    assert set(client._headers()) == {"Authorization", "Content-Type"}
    clean_env.setenv("META_API_URL", "https://api.llama.com/compat/v1/")
    assert client._api_url() == "https://api.llama.com/compat/v1/chat/completions"
    clean_env.setenv("META_API_URL", "http://evil.example/v1")
    assert client._api_url() == "https://api.meta.ai/v1/chat/completions"

    clean_env.setenv("ECHE_PROVIDER", "llama.cpp")
    assert client._provider_backend() == "llamacpp"
    assert client._provider_label() == "llama.cpp (local)"
    assert client._api_key() == ""
    assert client._api_url() == ""
    clean_env.setenv("ECHE_PROVIDER", "llama-cpp")
    assert client._provider_backend() == "llamacpp"
    clean_env.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:8080")
    assert client._api_url() == "http://127.0.0.1:8080/v1/chat/completions"
    clean_env.setenv("ECHE_RUNTIME_URL", "http://8.8.8.8:1")
    assert client._api_url() == ""


def test_blank_and_epoch_xai_key(clean_env):
    clean_env.setenv("ECHE_PROVIDER", "xai")

    def load_all(*_a, **_k):
        out = {"xai_api_key": SENTINEL, "xai_key_epoch": "not-the-current-epoch"}
        if str(out.get("xai_key_epoch") or "").strip() != CURRENT_XAI_KEY_EPOCH:
            out["xai_api_key"] = ""
        return out

    _patch(clean_env, "core.secrets.load_all", load_all)
    assert client._api_key() == ""
    assert client._missing_key_error() == XAI_NEEDED
    assert SENTINEL not in client._missing_key_error()

    _patch(clean_env, "core.secrets.load_all", lambda *_a, **_k: {"xai_api_key": "   "})
    assert client._api_key() == ""
    assert client._missing_key_error() == XAI_NEEDED


def test_meta_missing_key(clean_env):
    clean_env.setenv("ECHE_PROVIDER", "meta")
    assert client._missing_key_error() == META_NEEDED
    assert client._needs_key("llamacpp") is False
    assert client._needs_key("ollama") is False
    assert client._needs_key("xai") is True


def test_blank_model_makes_no_http_call(clean_env, monkeypatch):
    _no_http(monkeypatch)
    clean_env.setenv("ECHE_PROVIDER", "xai")
    clean_env.setenv("META_API_KEY", SENTINEL)
    _patch(clean_env, "core.secrets.load_all", lambda *_a, **_k: {
        "xai_api_key": SENTINEL,
        "xai_key_epoch": CURRENT_XAI_KEY_EPOCH,
    })
    assert client._model() == ""
    assert client._chat_fallback() == ""
    result = client._sync_post("https://example.invalid", {"messages": []}, {}, 5)
    assert result["error"].startswith("No model is chosen for xAI.")
    assert "Settings -> Provider & Model." in result["error"]
    assert SENTINEL not in result["error"]
    again = asyncio.run(client._async_post("https://example.invalid", {"messages": []}, {}, 5))
    assert "No model is chosen" in again["error"]
    simple = asyncio.run(client.call_groq_simple("hi"))
    assert simple[0] == "error"
    assert "No model is chosen" in simple[1]
    raw = asyncio.run(client.call_groq_raw("hi"))
    assert raw.startswith("ERROR: No model is chosen")


def test_payload_omits_reasoning_and_private_keys(clean_env, monkeypatch):
    monkeypatch.setattr(client, "_outgoing_messages_async", _same)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)
    clean_env.setenv("ECHE_PROVIDER", "xai")
    clean_env.setenv("GROQ_MODEL", "grok-3")
    payload = asyncio.run(client._build_payload(
        [{"role": "user", "content": "hi"}], "grok-3", 32, 0.2,
    ))
    assert "reasoning_effort" not in payload
    assert "reasoning" not in payload
    payload["_secret"] = SENTINEL
    payload["reasoning_effort"] = "none"
    body = client._request_body(payload)
    assert "_secret" not in body
    assert "reasoning_effort" not in body
    assert SENTINEL not in repr(body)

    clean_env.setenv("ECHE_PROVIDER", "meta")
    payload = asyncio.run(client._build_payload(
        [{"role": "user", "content": "hi"}], "meta-model", 32, 0.2,
    ))
    # Muse models always reason; thinking off asks for the shortest pass
    # (never "none", which is HTTP 400) and leaves room for it.
    assert payload["reasoning_effort"] == "minimal"
    assert payload["max_tokens"] == 32 + client.META_REASONING_ROOM
    assert "reasoning" not in payload

    monkeypatch.setattr(client, "reasoning_enabled", lambda: True)
    clean_env.setenv("ECHE_PROVIDER", "llamacpp")
    clean_env.setenv("GROQ_MODEL", "local-alias")
    payload = asyncio.run(client._build_payload(
        [{"role": "user", "content": "hi"}], "local-alias", 32, 0.2,
    ))
    # reasoning_effort goes to the template (Inkling 2 reads it), not the top level.
    assert payload["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert "reasoning_effort" not in payload
    body = client._request_body(payload)
    assert body["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert not any(str(key).startswith("_") for key in body)


def test_errors_and_snapshot_hide_the_key(clean_env):
    clean_env.setenv("ECHE_PROVIDER", "meta")
    clean_env.setenv("META_API_KEY", SENTINEL)
    clean_env.setenv("GROQ_MODEL", "meta-model")
    text = client._format_http_error(401, "bad " + SENTINEL, "meta-model", "https://example.invalid")
    assert SENTINEL not in text
    assert "401" in text
    transport = client._format_transport_error(RuntimeError("down " + SENTINEL), "https://example.invalid")
    assert SENTINEL not in transport
    assert SENTINEL not in client._config_snapshot()
    clean_env.setenv("ECHE_PROVIDER", "xai")
    _patch(clean_env, "core.secrets.load_all", lambda *_a, **_k: {
        "xai_api_key": SENTINEL,
        "xai_key_epoch": CURRENT_XAI_KEY_EPOCH,
    })
    assert SENTINEL not in client._format_http_error(404, "model " + SENTINEL, "grok-3", "https://example.invalid")
    assert SENTINEL not in client._config_snapshot()
