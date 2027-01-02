# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Provider card: static checks always, offscreen Qt when PySide6 is installed."""
from __future__ import annotations

import ast
import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WINDOW = ROOT / "gui" / "widgets" / "settingswindow.py"
BASE = "16eca2b207f5c26341a641112fb316d18c470940"


def _text() -> str:
    return WINDOW.read_text(encoding="utf-8")


def _fn(source: str, name: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node) or ""
    raise AssertionError(name)


def test_static_provider_card():
    text = _text()
    for label, data in (
        ("Cloud — Groq (default)", "cloud"),
        ("OpenRouter", "openrouter"),
        ("xAI", "xai"),
        ("Meta", "meta"),
        ("llama.cpp", "llamacpp"),
        ("Local — Ollama", "ollama"),
    ):
        assert label in text
        assert f'"{data}"' in text or f"'{data}'" in text
    assert '"xai": "reasoning_cloud"' in text
    assert '"meta": "reasoning_cloud"' in text
    assert '"llamacpp": "reasoning_ollama"' in text
    assert 'key="meta_api_key"' in text
    # The Imagine card already stores this key. The provider card must not add another.
    xai_key_lines = [line for line in text.splitlines() if 'key="xai_api_key"' in line]
    assert len(xai_key_lines) == 1
    assert 'key="xai_chat_api_key"' not in text
    assert "One stored key: the same key Imagine uses." in text
    assert "No local models found." in text
    from core.audit_hooks import QT_SLOT_ALLOWLIST
    assert "model list" in QT_SLOT_ALLOWLIST["_refresh_provider_models"]
    assert "key is not shown" in QT_SLOT_ALLOWLIST["_on_provider_models"]


def test_context_blocks_match_main():
    current = _text()
    if 'for key in ("reasoning_budget", "chat_ctx")' in current:
        pytest.skip("D0 owns the Context-window and caps-card blocks once merged")
    # The runner may leave GIT_CONFIG_COUNT set without every VALUE_n.
    # Drop those so this comparison uses the repo's own git config.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_CONFIG_")}
    try:
        shown = subprocess.check_output(
            ["git", "show", f"{BASE}:eche_source/gui/widgets/settingswindow.py"],
            cwd=str(ROOT.parent),
            env=env,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8")
    except Exception:
        pytest.skip("16eca2b is not in this checkout")
    marker = '            "Context window (Ollama)",'
    assert marker in current and marker in shown

    def block(source: str) -> str:
        start = source.index(marker)
        end = source.index("        ))", start)
        return source[start:end]

    def digest(source: str) -> str:
        return hashlib.sha256(block(source).encode("utf-8")).hexdigest()

    assert digest(current) == digest(shown)
    assert _fn(current, "_context_caps_card") == _fn(shown, "_context_caps_card")
    assert 'for key in ("reasoning_budget", "ollama_num_ctx")' in current
    assert 'for key in ("reasoning_budget", "chat_ctx")' not in current


def test_settings_window_round_trip():
    pytest.importorskip("PySide6")
    # A windows platform value is already in the environment here, and a real
    # window is killed in this session. Force offscreen before Qt starts.
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication, QWidget
    import gui.widgets.settingswindow as sw

    app = QApplication.instance() or QApplication([])
    if app.platformName() != "offscreen":
        pytest.skip("Qt platform is " + app.platformName())
    QWidget()

    def saved():
        return {
            "provider_backend": "cloud",
            "cloud_model": "qwen/qwen3.8-27b",
            "openrouter_model": "openrouter/free",
            "ollama_model": "llama3",
            "xai_model": "",
            "meta_model": "",
            "llamacpp_model": "",
        }

    def refuse(*_a, **_k):
        raise AssertionError("save")

    original = sw.load_settings
    sw.load_settings = saved
    sw.save_settings = refuse
    try:
        window = sw.SettingsWindow()
    finally:
        sw.load_settings = original
    ids = [window.provider_combo.itemData(i) for i in range(window.provider_combo.count())]
    assert ids == ["cloud", "openrouter", "xai", "meta", "gemini", "llamacpp", "ollama"]
    assert "meta_api_key" in window._secret_edits
    # Imagine keeps its one key field. Chat does not add a second one.
    assert "xai_api_key" in window._secret_edits
    assert "xai_chat_api_key" not in window._secret_edits
    assert window._xai_only and not any(
        edit is window._secret_edits["xai_api_key"]
        for edit in window._xai_only[0].findChildren(type(window._secret_edits["xai_api_key"]))
    )
    assert sw._REASONING_KEYS["xai"] == "reasoning_cloud"
    assert sw._REASONING_KEYS["meta"] == "reasoning_cloud"
    assert sw._REASONING_KEYS["llamacpp"] == "reasoning_ollama"
    for backend, key in (
        ("xai", "xai_model"),
        ("meta", "meta_model"),
        ("llamacpp", "llamacpp_model"),
    ):
        window.data = saved()
        window.data["provider_backend"] = backend
        window.data[key] = ""
        window._populate_fields()
        assert window.provider_combo.currentData() == backend
        assert window._model_text(key) == ""
        payload = window._collect_payload()
        assert payload["provider_backend"] == backend
        assert payload[key] == ""
        assert payload["groq_model"] == ""
    window.data = saved()
    window.data["provider_backend"] = "cloud"
    window._populate_fields()
    cloud = window._collect_payload()
    assert cloud["provider_backend"] == "cloud"
    assert cloud["groq_model"] == "qwen/qwen3.8-27b"
