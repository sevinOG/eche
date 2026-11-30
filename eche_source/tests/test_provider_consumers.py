# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Summariser, desktop chat, and the GUI env block."""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

from core.local_chat import apply_local_provider
from core.summarizer_prompt import DEFAULT_SUMMARIZER_MODEL, get_summarizer_model

ROOT = Path(__file__).resolve().parents[1]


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
def clean(monkeypatch):
    for name in ("ECHE_PROVIDER", "GROQ_MODEL", "SUMMARIZER_MODEL", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _patch(monkeypatch, "core.secrets.load_all", lambda *_a, **_k: {})
    return monkeypatch


@pytest.mark.parametrize("backend", ["ollama", "llamacpp", "xai", "meta"])
def test_summarizer_uses_chat_model(backend, clean):
    clean.setenv("ECHE_PROVIDER", backend)
    clean.setenv("GROQ_MODEL", "desk-model")
    assert get_summarizer_model() == "desk-model"


@pytest.mark.parametrize("backend", ["cloud", "openrouter"])
def test_summarizer_keeps_the_default(backend, clean):
    clean.setenv("ECHE_PROVIDER", backend)
    clean.setenv("GROQ_MODEL", "desk-model")
    assert get_summarizer_model() == DEFAULT_SUMMARIZER_MODEL


def test_local_chat_six_ids(clean, monkeypatch):
    before = os.environ.get("XAI_API_KEY")
    assert apply_local_provider({"provider_backend": "xai", "xai_model": ""}) == "xai"
    assert os.environ["ECHE_PROVIDER"] == "xai"
    assert os.environ["GROQ_MODEL"] == ""
    assert os.environ.get("XAI_API_KEY") == before
    assert apply_local_provider({"provider_backend": "meta", "meta_model": "m"}) == "meta"
    assert os.environ["GROQ_MODEL"] == "m"
    assert apply_local_provider({"provider_backend": "llamacpp", "llamacpp_model": ""}) == "llamacpp"
    assert os.environ["GROQ_MODEL"] == ""
    assert apply_local_provider({"provider_backend": "ollama", "ollama_model": "llama3"}) == "ollama"
    assert os.environ["GROQ_MODEL"] == "llama3"
    assert os.environ["GROQ_API_KEY"] == "ollama"
    assert apply_local_provider({
        "provider_backend": "openrouter",
        "openrouter_model": "openrouter/free",
        "openrouter_api_key": "or-key",
    }) == "openrouter"
    assert os.environ["OPENROUTER_API_KEY"] == "or-key"
    assert apply_local_provider({"provider_backend": "cloud", "cloud_model": "qwen"}) == "cloud"
    assert os.environ["ECHE_PROVIDER"] == "cloud"
    assert os.environ["GROQ_MODEL"] == "qwen"
    assert apply_local_provider({"provider_backend": "nope"}) == "cloud"


def _function(name: str):
    path = ROOT / "gui" / "main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            module = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(module)
            namespace = {}
            exec(compile(module, str(path), "exec"), namespace)
            return namespace[name]
    raise AssertionError(name)


def test_gui_env_block():
    apply_provider_env = _function("apply_provider_env")
    source = (ROOT / "gui" / "main.py").read_text(encoding="utf-8")
    start = source.index("def apply_provider_env")
    end = source.index("\nclass ", start)
    assert "XAI_API_KEY" not in source[start:end]
    cases = {
        "xai": ("xai_model", "grok-3"),
        "meta": ("meta_model", "meta-m"),
        "llamacpp": ("llamacpp_model", ""),
        "cloud": ("cloud_model", "qwen/qwen3.8-27b"),
        "openrouter": ("openrouter_model", "openrouter/free"),
        "ollama": ("ollama_model", "llama3"),
    }
    for backend, (key, model) in cases.items():
        env = {"ECHE_RUNTIME_URL": "http://127.0.0.1:9", "GROQ_MODEL": "leftover"}
        apply_provider_env(env, {"provider_backend": backend, key: model})
        assert env["ECHE_PROVIDER"] == backend
        assert env["GROQ_MODEL"] == model
        assert env["ECHE_RUNTIME_URL"] == "http://127.0.0.1:9"
        assert "XAI_API_KEY" not in env
