# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""One chat context spin. The live line reads the budget."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from core.ollama_thinking import DEFAULT_NUM_CTX, NUM_CTX_MAX, NUM_CTX_MIN


def _window(monkeypatch):
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication, QSpinBox
    import gui.widgets.settingswindow as sw

    app = QApplication.instance() or QApplication([])
    if app.platformName() != "offscreen":
        pytest.skip("Qt platform is " + app.platformName())

    def saved():
        return {
            "provider_backend": "cloud",
            "cloud_model": "qwen/qwen3.8-27b",
            "openrouter_model": "openrouter/free",
            "ollama_model": "llama3",
            "chat_ctx": "",
            "reasoning_budget": "1024",
        }

    monkeypatch.setattr(sw, "load_settings", saved)
    monkeypatch.setattr(sw, "save_settings", lambda *_a, **_k: None)
    window = sw.SettingsWindow()
    window._keep_app = app
    return window, QSpinBox


def test_spin_range_step_and_default(monkeypatch):
    window, spin_type = _window(monkeypatch)
    spins = [spin for spin in window.findChildren(spin_type) if spin.objectName() == "chat_ctx"]
    assert len(spins) == 1
    spin = spins[0]
    assert spin.minimum() == NUM_CTX_MIN == 2048
    assert spin.maximum() == NUM_CTX_MAX == 8192
    assert spin.singleStep() == 256
    assert spin.value() == DEFAULT_NUM_CTX == 4096
    assert window._int_spins["chat_ctx"][0] is spin
    window.close()


def test_room_label_follows_the_budget_and_turns_red(monkeypatch):
    state = {"tight": False}

    def budget(**_kwargs):
        return SimpleNamespace(available_tokens=999, memory_chars=888, tight=state["tight"])

    monkeypatch.setattr("core.ctx_budget.current_budget", budget)
    window, _spin_type = _window(monkeypatch)
    label = window._chat_ctx_room
    assert "room left for memory" in label.text()
    assert "999" in label.text()
    assert "888" in label.text()
    assert "f0c0c8" not in label.styleSheet()
    state["tight"] = True
    window._int_spins["chat_ctx"][0].setValue(8192)
    assert "room left for memory" in label.text()
    assert "999" in label.text()
    assert "Warning: the context window is tight." in label.text()
    assert "f0c0c8" in label.styleSheet()
    window.close()


def test_save_payload_carries_chat_ctx_once(monkeypatch):
    monkeypatch.setattr(
        "core.ctx_budget.current_budget",
        lambda **_kwargs: SimpleNamespace(available_tokens=1, memory_chars=2, tight=False),
    )
    window, spin_type = _window(monkeypatch)
    window._int_spins["chat_ctx"][0].setValue(6144)
    payload = window._collect_payload()
    assert payload["chat_ctx"] == "6144"
    named = [spin for spin in window.findChildren(spin_type) if spin.objectName() == "chat_ctx"]
    assert len(named) == 1
    window.close()
