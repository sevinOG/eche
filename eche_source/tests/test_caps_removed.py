# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""The retired cap module and its Settings UI are gone. chat_ctx stays."""
from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_module_is_gone():
    assert importlib.util.find_spec("core.context_caps") is None


def test_settings_window_has_no_cap_controls():
    source = (ROOT / "gui" / "widgets" / "settingswindow.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_context_caps_card" not in names
    assert "_reset_context_caps" not in names
    assert "_cap_controls" not in source
    assert 'for key in ("reasoning_budget", "chat_ctx"):' in source


def test_help_has_chat_ctx_and_no_caps_topic():
    from gui.widgets.settings_help import FIELD_HELP

    assert "chat_ctx" in FIELD_HELP
    assert "context_memory" not in FIELD_HELP
    titles = [pair[0] for pair in FIELD_HELP.values()]
    assert "Context & Memory" not in titles


def test_slot_allowlist_has_no_cap_reset():
    from core.audit_hooks import QT_SLOT_ALLOWLIST

    assert "_reset_context_caps" not in QT_SLOT_ALLOWLIST


def test_save_payload_still_carries_chat_ctx():
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    import gui.widgets.settingswindow as sw

    app = QApplication.instance() or QApplication([])
    if app.platformName() != "offscreen":
        pytest.skip("Qt platform is " + app.platformName())

    def saved():
        return {"provider_backend": "cloud", "chat_ctx": "4096"}

    original_load = sw.load_settings
    original_save = sw.save_settings
    sw.load_settings = saved
    sw.save_settings = lambda *_a, **_k: None
    window = None
    try:
        window = sw.SettingsWindow()
        payload = window._collect_payload()
    finally:
        sw.load_settings = original_load
        sw.save_settings = original_save
        if window is not None:
            window.close()
    assert "chat_ctx" in payload
    assert payload["chat_ctx"] == "4096"
