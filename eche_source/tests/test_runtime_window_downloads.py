# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Confirmed downloads run off the UI thread. A decline does not fetch."""
from __future__ import annotations

import asyncio
import json
import os
import threading

import pytest

from core.runtime.download import DownloadResult


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    lock = os.environ.get("ECHE_GPU_LOCK", "")
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    if lock:
        monkeypatch.setenv("ECHE_GPU_LOCK", lock)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setattr("core.runtime.gguf._ollama_refs", lambda root=None: [])
    from core.secrets import clear_load_cache

    clear_load_cache()
    config = tmp_path / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "settings.json").write_text("{}", encoding="utf-8")
    yield tmp_path
    clear_load_cache()


def _qt():
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from gui.widgets.runtimewindow import RuntimeWindow

    app = QApplication.instance() or QApplication([])
    if app.platformName() != "offscreen":
        pytest.skip("Qt platform is " + app.platformName())
    return app, RuntimeWindow


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _wait(app, window) -> None:
    thread = window._thread
    if thread is not None:
        thread.join(3)
    app.processEvents()


def test_decline_does_not_call(isolated, monkeypatch):
    del isolated
    calls = []
    monkeypatch.setattr(
        "core.runtime.download.download_model",
        lambda *args, **kwargs: calls.append(("model", args, kwargs)),
    )
    monkeypatch.setattr(
        "core.runtime.llama_release.download_release",
        lambda *args, **kwargs: calls.append(("release", args, kwargs)),
    )
    app, runtime_window = _qt()
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(
        "gui.widgets.runtimewindow.QMessageBox.question",
        lambda *_a, **_k: QMessageBox.StandardButton.Cancel,
    )
    window = runtime_window()
    window.download_chat_btn.click()
    window.download_checker_btn.click()
    window.download_release_btn.click()
    _wait(app, window)
    assert calls == []
    assert window._thread is None
    window.close()


def test_accept_uses_the_pinned_values_off_the_ui_thread(isolated, monkeypatch):
    del isolated
    from PySide6.QtCore import QThread
    from core.runtime import checker_catalog, llama_release
    from core.runtime.catalog import chat_model

    app, runtime_window = _qt()
    qt_thread = app.thread()
    model_calls = []
    release_calls = []
    dialogs = []

    def fake_model(confirm, *, progress=None, cancel=None, session=None, clock=None):
        del session, clock
        model_calls.append({
            "confirm": confirm,
            "cancel": cancel,
            "main": threading.current_thread() is threading.main_thread(),
            "qt": QThread.currentThread() is qt_thread,
            "loop": _on_loop(),
        })
        if progress is not None:
            progress(1, 2)
        return DownloadResult("saved", message="saved")

    def fake_release(asset, dest, confirm, *, session=None, clock=None, cancel=None):
        del session, clock
        release_calls.append({
            "asset": asset,
            "dest": dest,
            "confirm": confirm,
            "cancel": cancel,
            "main": threading.current_thread() is threading.main_thread(),
            "qt": QThread.currentThread() is qt_thread,
            "loop": _on_loop(),
        })
        return DownloadResult("saved", message="saved")

    def question(_parent, _title, text, *_args, **_kwargs):
        from PySide6.QtWidgets import QMessageBox

        dialogs.append(text)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr("core.runtime.download.download_model", fake_model)
    monkeypatch.setattr("core.runtime.llama_release.download_release", fake_release)
    monkeypatch.setattr("gui.widgets.runtimewindow.QMessageBox.question", question)
    window = runtime_window()
    window.download_chat_btn.click()
    _wait(app, window)
    window.download_checker_btn.click()
    _wait(app, window)
    window.download_release_btn.click()
    _wait(app, window)

    pin = chat_model()
    assert len(model_calls) == 3
    chat = model_calls[0]["confirm"]
    assert chat.repo == pin["repo"]
    assert chat.filename == pin["filename"]
    assert chat.size == pin["size"]
    assert chat.sha256 == pin["sha256"]
    assert chat.rev == "main"
    names = {call["confirm"].filename for call in model_calls[1:]}
    assert names == {checker_catalog.WEIGHTS_NAME, checker_catalog.MMPROJ_NAME}
    for call in model_calls:
        assert call["main"] is False
        assert call["qt"] is False
        assert call["loop"] is False
        assert isinstance(call["cancel"], threading.Event)
    assert len(release_calls) == 1
    got = release_calls[0]
    assert got["confirm"].repo == llama_release.REPO
    assert got["confirm"].tag == llama_release.TAG
    assert got["confirm"].asset == llama_release.VULKAN_ASSET
    assert got["asset"] == llama_release.VULKAN_ASSET
    assert got["confirm"].size == llama_release.VULKAN_SIZE
    assert got["confirm"].sha256 == llama_release.VULKAN_SHA256
    assert got["main"] is False and got["qt"] is False and got["loop"] is False
    assert isinstance(got["cancel"], threading.Event)
    blob = "\n".join(dialogs)
    for needle in (pin["repo"], pin["filename"], str(pin["size"]), pin["sha256"], "main"):
        assert needle in blob
    assert llama_release.TAG in blob
    assert llama_release.REPO in blob
    window.close()


def test_cancel_sets_the_event(isolated, monkeypatch):
    del isolated
    app, runtime_window = _qt()
    started = threading.Event()
    seen = {}

    def fake_model(confirm, *, progress=None, cancel=None, session=None, clock=None):
        del confirm, progress, session, clock
        seen["cancel"] = cancel
        started.set()
        cancel.wait(3)
        return DownloadResult("cancelled", message="cancelled")

    def yes(*_args, **_kwargs):
        from PySide6.QtWidgets import QMessageBox

        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr("core.runtime.download.download_model", fake_model)
    monkeypatch.setattr("gui.widgets.runtimewindow.QMessageBox.question", yes)
    window = runtime_window()
    window.download_chat_btn.click()
    assert started.wait(3)
    window.cancel_btn.click()
    _wait(app, window)
    assert seen["cancel"].is_set()
    assert window.status_label.text().endswith(".")
    window.close()


def test_refused_and_failed_are_sentences_and_save_nothing(isolated, monkeypatch):
    settings = isolated / "config" / "settings.json"
    saves = []
    monkeypatch.setattr(
        "core.secrets.save_all",
        lambda *args, **kwargs: saves.append((args, kwargs)),
    )
    app, runtime_window = _qt()

    def yes(*_args, **_kwargs):
        from PySide6.QtWidgets import QMessageBox

        return QMessageBox.StandardButton.Yes

    outcomes = iter(("refused", "failed"))

    def fake_model(confirm, *, progress=None, cancel=None, session=None, clock=None):
        del confirm, progress, cancel, session, clock
        outcome = next(outcomes)
        message = "The download was refused" if outcome == "refused" else "The download failed"
        return DownloadResult(outcome, message=message)

    monkeypatch.setattr("core.runtime.download.download_model", fake_model)
    monkeypatch.setattr("gui.widgets.runtimewindow.QMessageBox.question", yes)
    window = runtime_window()
    before = settings.read_bytes()
    window.download_chat_btn.click()
    _wait(app, window)
    assert "refused" in window.status_label.text().lower()
    assert window.status_label.text().endswith(".")
    window.download_chat_btn.click()
    _wait(app, window)
    assert "failed" in window.status_label.text().lower()
    assert window.status_label.text().endswith(".")
    assert saves == []
    assert settings.read_bytes() == before
    assert json.loads(settings.read_text(encoding="utf-8")) == {}
    window.close()
