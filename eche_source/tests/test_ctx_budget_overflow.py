# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Context-overflow wording becomes one plain settings hint. Other 400s stay."""
from __future__ import annotations

import os

import pytest

from core import client
from core.ctx_budget import is_overflow_error

PLAIN = "Chat context too small - raise it in Settings (max 8192)."


@pytest.fixture
def provider(monkeypatch):
    for name in ("ECHE_PROVIDER", "PROVIDER_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "text",
    (
        "context_length_exceeded",
        "This model's maximum context length is 8192 tokens",
        "the request exceeds the available context size",
        "exceed_context_size_error",
        "prompt is too long for this model",
        "n_ctx is 4096",
        "too many tokens in the prompt",
        "the context window is full",
        "request exceeds the context size",
    ),
)
def test_overflow_detector_matches(text):
    assert is_overflow_error(text)


@pytest.mark.parametrize(
    "text",
    ("", "exceeds", "request too large", "bad api key", "invalid json", "rate limit"),
)
def test_overflow_detector_ignores_other_errors(text):
    assert is_overflow_error(text) is False


@pytest.mark.parametrize("backend", ("llamacpp", "xai", "meta", "ollama"))
def test_format_http_error_plain_text_for_local_and_slot_overflow(provider, backend):
    provider.setenv("ECHE_PROVIDER", backend)
    body = "maximum context length exceeded for secret-token-value"
    text = client._format_http_error(400, body, "some-model", "http://127.0.0.1")
    assert text == PLAIN
    assert "secret-token-value" not in text
    assert "some-model" not in text
    lowered = text.lower()
    assert "memory_" not in lowered
    assert "ollama_num" not in lowered
    assert "api_key" not in lowered


@pytest.mark.parametrize("backend", ("cloud", "openrouter"))
def test_format_http_error_unchanged_for_cloud_overflow(provider, backend):
    provider.setenv("ECHE_PROVIDER", backend)
    text = client._format_http_error(
        400, "maximum context length is 8192", "demo-model", "http://example"
    )
    assert "prompt too long" in text
    assert "demo-model" in text
    assert PLAIN not in text


@pytest.mark.parametrize("backend", ("llamacpp", "xai", "meta", "ollama", "cloud", "openrouter"))
def test_other_400_stays_a_bad_request(provider, backend):
    provider.setenv("ECHE_PROVIDER", backend)
    text = client._format_http_error(400, "invalid parameter foo", "demo-model", "http://example")
    assert "bad request" in text
    assert PLAIN not in text


def test_request_too_large_keeps_the_old_wording(provider):
    provider.setenv("ECHE_PROVIDER", "ollama")
    text = client._format_http_error(400, "request too large", "demo-model", "http://example")
    assert "prompt too long" in text
    assert PLAIN not in text
    assert "demo-model" in text
