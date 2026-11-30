# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Cloud model combos: empty state, refused key, Refresh, kept selection."""
from __future__ import annotations

import os

import pytest

_EMPTY = "No models found. Check the key, then Refresh."
_REFUSED = "The provider refused this key."
_KEY = "sk-test-secret-value-12345678"


def _window(monkeypatch):
    pytest.importorskip("PyQt6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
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
            "xai_model": "",
            "meta_model": "",
        }

    monkeypatch.setattr(sw, "load_settings", saved)
    monkeypatch.setattr(sw, "save_settings", lambda *_a, **_k: None)
    return sw.SettingsWindow(), sw, app


def test_empty_state_and_refused_key_hide_the_secret(monkeypatch):
    window, _sw, _app = _window(monkeypatch)
    combo = window._model_combos["groq"]
    combo.setEditText("")
    window._apply_model_list("groq", [], "")
    label = window._model_errors["groq"]
    assert label.text() == _EMPTY
    assert combo.currentText() == _EMPTY
    window._apply_model_list(
        "groq",
        [],
        "The key was refused. Check it and try again. " + _KEY,
    )
    assert label.text() == _REFUSED
    assert _KEY not in label.text()
    assert _KEY not in window._model_combos["groq"].currentText()
    raw = '{"error":"nope","api_key":"' + _KEY + '"}'
    window._apply_model_list("groq", [], raw)
    assert _KEY not in label.text()
    assert label.text() != raw
    assert "api_key" not in label.text()
    window.close()


def test_refresh_reenables_and_keeps_the_selected_model(monkeypatch):
    window, sw, app = _window(monkeypatch)
    from PyQt6.QtCore import QThread, pyqtSignal

    notes = []

    class FakeWorker(QThread):
        done = pyqtSignal(str, list, str)

        def __init__(self, slot_id, key):
            super().__init__()
            self._slot_id = slot_id
            self._key = key

        def run(self):
            button = next(
                item for item in window._refresh_buttons if item.property("slot_id") == "groq"
            )
            notes.append(button.isEnabled())
            self.done.emit(self._slot_id, ["kept-model", "other"], "")

    monkeypatch.setattr(sw, "ProviderModelWorker", FakeWorker)
    combo = window._model_combos["groq"]
    combo.setEditText("kept-model")
    button = next(item for item in window._refresh_buttons if item.property("slot_id") == "groq")
    button.click()
    window._model_worker.wait(3000)
    app.processEvents()
    assert notes == [False]
    assert button.isEnabled()
    assert combo.currentText() == "kept-model"

    class RefusedWorker(QThread):
        done = pyqtSignal(str, list, str)

        def __init__(self, slot_id, key):
            super().__init__()
            self._slot_id = slot_id

        def run(self):
            self.done.emit(self._slot_id, ["kept-model"], "The key was refused. Check it and try again.")

    monkeypatch.setattr(sw, "ProviderModelWorker", RefusedWorker)
    button.click()
    window._model_worker.wait(3000)
    app.processEvents()
    assert button.isEnabled()
    assert window._model_errors["groq"].text() == _REFUSED
    assert _KEY not in window._model_errors["groq"].text()
    assert combo.currentText() == "kept-model"
    window.close()
