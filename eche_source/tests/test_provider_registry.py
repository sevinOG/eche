# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Slot table, base rules, and /models fetching. No real network."""
from __future__ import annotations

import json
import sys

import pytest

from core.providers.registry import (
    SLOT_ORDER,
    SLOTS,
    base_for,
    fetch_models,
    is_chat_id,
    is_openai_rest,
    slot_for_backend,
    backend_for_slot,
)

SENTINEL = "sk-sentinel-registry-key-9f3a"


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
def user_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    return tmp_path


def test_slot_table():
    assert SLOT_ORDER == ("xai", "meta", "groq", "openrouter", "gemini", "llamacpp", "ollama")
    assert tuple(slot.id for slot in SLOTS) == SLOT_ORDER
    by_id = {slot.id: slot for slot in SLOTS}
    assert by_id["xai"].base == "https://api.x.ai/v1"
    assert by_id["xai"].family == "openai"
    assert by_id["xai"].backend == "xai"
    assert by_id["xai"].needs_key is True
    assert by_id["meta"].base == "https://api.meta.ai/v1"
    assert by_id["meta"].alternates == ("https://api.llama.com/compat/v1",)
    assert by_id["meta"].family == "openai"
    assert by_id["groq"].base == "https://api.groq.com/openai/v1"
    assert by_id["groq"].family == "groq_sdk"
    assert by_id["groq"].backend == "cloud"
    assert by_id["openrouter"].base == "https://openrouter.ai/api/v1"
    assert by_id["openrouter"].family == "openai"
    assert by_id["llamacpp"].base == ""
    assert by_id["llamacpp"].family == "openai"
    assert by_id["llamacpp"].needs_key is False
    assert by_id["ollama"].family == "ollama"
    assert by_id["ollama"].backend == "ollama"
    assert slot_for_backend("cloud").id == "groq"
    assert slot_for_backend("groq").id == "groq"
    assert backend_for_slot("groq") == "cloud"
    assert backend_for_slot("xai") == "xai"
    assert is_openai_rest("xai")
    assert is_openai_rest("meta")
    assert is_openai_rest("openrouter")
    assert is_openai_rest("gemini")
    assert is_openai_rest("llamacpp")
    assert not is_openai_rest("cloud")
    assert not is_openai_rest("ollama")


def test_base_for_accepts_base_and_alternate_only():
    meta = "https://api.meta.ai/v1"
    alt = "https://api.llama.com/compat/v1"
    assert base_for("meta", "") == meta
    assert base_for("meta", meta + "/") == meta
    assert base_for("meta", alt) == alt
    assert base_for("meta", alt + "/") == alt
    assert base_for("meta", "http://evil") == meta
    assert base_for("meta", "https://evil.example/v1") == meta
    assert base_for("no-such", "http://evil/") == "http://evil"
    assert base_for("xai", "http://evil") == "https://api.x.ai/v1"


def test_is_chat_id_drops_non_chat():
    assert is_chat_id("") is False
    assert is_chat_id("   ") is False
    assert is_chat_id("llama-3.1-8b") is True
    for bad in (
        "whisper-large",
        "tts-1",
        "llama-guard-3",
        "text-embedding-3",
        "omni-moderation",
        "flux-image",
        "grok-imagine-image",
        "video-gen",
        "Whisper-Tiny",
    ):
        assert is_chat_id(bad) is False


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _Session:
    def __init__(self, status=200, payload=None, boom=None):
        self.status = status
        self.payload = payload if payload is not None else {"data": []}
        self.boom = boom
        self.calls = []

    def get(self, url, headers=None, timeout=None, allow_redirects=None):
        self.calls.append({
            "url": url,
            "headers": dict(headers or {}),
            "timeout": timeout,
            "allow_redirects": allow_redirects,
        })
        if self.boom:
            raise self.boom
        return _Resp(self.status, self.payload)


def _scan(blob: str) -> None:
    assert SENTINEL not in blob


def test_fetch_models_sorts_dedupes_and_drops_non_chat(user_root, monkeypatch):
    rows = []

    def api(service, **kwargs):
        rows.append((service, kwargs))

    _patch(monkeypatch, "core.audit.api", api)
    session = _Session(payload={"data": [
        {"id": "zeta"},
        {"id": "alpha"},
        {"id": "alpha"},
        {"id": "whisper-1"},
        {"id": "  beta "},
        "skip",
        {"id": ""},
    ]})
    found = fetch_models("xai", SENTINEL, session)
    assert found == ["alpha", "beta", "zeta"]
    call = session.calls[0]
    assert call["headers"]["Authorization"] == "Bearer " + SENTINEL
    assert call["headers"]["Accept"] == "application/json"
    assert call["timeout"] == 15
    assert call["allow_redirects"] is False
    assert call["url"].endswith("/models")
    rest = {k: v for k, v in call.items() if k != "headers"}
    _scan(repr(rest))
    _scan(repr(found))
    assert rows and rows[0][0] == "models"
    assert rows[0][1]["slot"] == "xai"
    assert rows[0][1]["outcome"] == "success"
    assert rows[0][1]["status_code"] == 200
    _scan(repr(rows))
    log = user_root
    for path in log.rglob("*"):
        if path.is_file():
            _scan(path.read_text(encoding="utf-8", errors="replace"))


@pytest.mark.parametrize("status", [401, 403])
def test_fetch_models_key_refused(status, user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    session = _Session(status=status, payload={"error": SENTINEL})
    with pytest.raises(PermissionError) as caught:
        fetch_models("meta", SENTINEL, session)
    assert str(caught.value) == "The key was refused. Check it and try again."
    _scan(str(caught.value))
    _scan(repr(caught.value))


@pytest.mark.parametrize("status,boom,payload", [
    (500, None, {"error": SENTINEL}),
    (200, TimeoutError(SENTINEL), None),
    (200, None, ["not", "a", "dict"]),
    (200, None, {"data": "nope"}),
])
def test_fetch_models_plain_failure(status, boom, payload, user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    session = _Session(status=status, payload=payload, boom=boom)
    with pytest.raises(RuntimeError) as caught:
        fetch_models("openrouter", SENTINEL, session)
    assert str(caught.value) == "The model list could not be fetched. Try again."
    _scan(str(caught.value))


def test_fetch_models_unknown_slot(user_root):
    with pytest.raises(ValueError) as caught:
        fetch_models("nope", SENTINEL, _Session())
    assert str(caught.value) == "Unknown provider."
    _scan(str(caught.value))


def test_fetch_models_bad_json_method(user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    session = _Session(payload=json.JSONDecodeError(SENTINEL, "x", 0))
    with pytest.raises(RuntimeError) as caught:
        fetch_models("groq", SENTINEL, session)
    assert SENTINEL not in str(caught.value)
