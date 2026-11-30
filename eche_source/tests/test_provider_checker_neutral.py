# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""The image checker stays on today's resolution. A does not edit it."""
from __future__ import annotations

from pathlib import Path

import pytest

from core import classifier

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated(monkeypatch):
    monkeypatch.setattr(classifier, "_checker_setting", lambda *_a, **_k: "")
    monkeypatch.setattr(classifier, "_FORCE_BACKEND", None)
    monkeypatch.delenv("ECHE_PROVIDER", raising=False)
    monkeypatch.delenv("ECHE_RUNTIME_URL", raising=False)
    return monkeypatch


@pytest.mark.parametrize("name", ["xai", "meta", "llamacpp"])
def test_new_backends_fall_through_to_cloud(name, isolated):
    isolated.setenv("ECHE_PROVIDER", name)
    assert classifier._chat_provider() == "cloud"
    isolated.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9")
    assert classifier._chat_provider() == "cloud"
    isolated.setenv("ECHE_RUNTIME_URL", "http://evil.example/v1")
    assert classifier._chat_provider() == "cloud"


def test_checker_provider_set_is_unchanged():
    assert classifier._CHECKER_PROVIDERS == frozenset({"cloud", "openrouter", "ollama"})


def test_known_backends_still_resolve(isolated):
    isolated.setenv("ECHE_PROVIDER", "openrouter")
    assert classifier._chat_provider() == "openrouter"
    isolated.setenv("ECHE_PROVIDER", "ollama")
    assert classifier._chat_provider() == "ollama"
    isolated.setenv("ECHE_PROVIDER", "cloud")
    assert classifier._chat_provider() == "cloud"


def test_checker_and_watch_do_not_import_providers():
    for relative in ("core/classifier.py", "core/tools_watch.py"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "core.providers" not in text
        assert "providers.llamacpp" not in text
        assert "providers.registry" not in text
