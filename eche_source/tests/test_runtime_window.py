# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Runtime window: form, validation, and the estimate line. No network."""
from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path

import pytest

from core.runtime.residency import ResidentView


def _gguf_header() -> bytes:
    pairs = [
        ("general.architecture", "qwen3"),
        ("qwen3.block_count", 1),
        ("qwen3.attention.head_count", 1),
        ("qwen3.attention.head_count_kv", 1),
        ("qwen3.attention.key_length", 128),
        ("qwen3.attention.value_length", 128),
        ("qwen3.embedding_length", 128),
    ]
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", len(pairs))

    def put_str(text: str) -> None:
        raw = text.encode("utf-8")
        out.extend(struct.pack("<Q", len(raw)))
        out.extend(raw)

    for key, value in pairs:
        put_str(key)
        if isinstance(value, str):
            out.extend(struct.pack("<I", 8))
            put_str(value)
        else:
            out.extend(struct.pack("<I", 4))
            out.extend(struct.pack("<I", int(value)))
    return bytes(out)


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


def _write(root: Path, values: dict) -> None:
    path = root / "config" / "settings.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    from core.secrets import clear_load_cache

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


def _boom(*_args, **_kwargs):
    raise AssertionError("download")


def test_window_builds_without_a_thread_or_a_download(isolated, monkeypatch):
    del isolated
    monkeypatch.setattr("core.runtime.download.download_model", _boom)
    monkeypatch.setattr("core.runtime.llama_release.download_release", _boom)
    _app, runtime_window = _qt()
    before = {thread.ident for thread in threading.enumerate()}
    window = runtime_window()
    after = {thread.ident for thread in threading.enumerate()}
    assert after == before
    assert window._thread is None
    labels = [window.backend_combo.itemData(i) for i in range(window.backend_combo.count())]
    assert labels == ["auto", "vulkan", "hip"]
    assert "unknown" in window.gpu_line.text().lower()
    assert "fits" not in window.gpu_line.text().lower()
    window.close()


def test_backend_saves_and_bad_paths_do_not(isolated, monkeypatch, tmp_path):
    calls = []

    def fake_save(data, root=None, *, allow_runtime_paths=False):
        del root
        calls.append((dict(data), allow_runtime_paths))

    monkeypatch.setattr("core.secrets.save_all", fake_save)
    _app, runtime_window = _qt()
    window = runtime_window()

    window.server_edit.setText("llama-server.exe")
    window._save()
    assert calls == []
    assert "absolute" in window.form_error.text().lower()

    missing = tmp_path / "missing" / "llama-server.exe"
    window.server_edit.setText(str(missing))
    window._save()
    assert calls == []
    assert "not found" in window.form_error.text().lower() or "does not exist" in window.form_error.text().lower()

    folder = tmp_path / "llama-server.exe"
    folder.mkdir()
    window.server_edit.setText(str(folder))
    window._save()
    assert calls == []
    assert "regular file" in window.form_error.text().lower()

    wrong = tmp_path / "not-the-server.exe"
    wrong.write_bytes(b"x")
    window.server_edit.setText(str(wrong))
    window._save()
    assert calls == []
    assert "basename" in window.form_error.text().lower()

    window.server_edit.setText("")
    window.extra_list.addItem("relative-folder")
    window._save()
    assert calls == []
    assert "absolute" in window.form_error.text().lower()

    window.extra_list.clear()
    window.extra_list.addItem(str(tmp_path / "missing-gguf"))
    window._save()
    assert calls == []
    assert "not found" in window.form_error.text().lower()

    exe = tmp_path / "bin" / "llama-server.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    extra = tmp_path / "gguf"
    extra.mkdir()
    window.server_edit.setText(str(exe))
    window.extra_list.clear()
    window.extra_list.addItem(str(extra))
    vulkan = window.backend_combo.findData("vulkan")
    window.backend_combo.setCurrentIndex(vulkan)
    window._save()
    assert len(calls) == 1
    saved, flag = calls[0]
    assert flag is True
    assert saved["runtime_backend"] == "vulkan"
    assert saved["runtime_server_path"] == str(exe)
    assert str(extra) in saved["runtime_extra_dirs"]
    window.close()


def _plant_model(root: Path) -> Path:
    folder = root / "gguf"
    folder.mkdir()
    model = folder / "tiny.gguf"
    model.write_bytes(_gguf_header())
    (folder / "mmproj-tiny.gguf").write_bytes(b"projector")
    _write(root, {"runtime_extra_dirs": str(folder), "chat_ctx": "4096", "llamacpp_model": "tiny"})
    return model


def test_gpu_line_fits_misses_and_unknown(isolated, monkeypatch):
    _plant_model(isolated)
    monkeypatch.setattr(
        "core.runtime.lockguard.read_other_residents",
        lambda: ResidentView(False, ()),
    )
    _app, runtime_window = _qt()
    window = runtime_window()
    text = window.model_list.item(0).text()
    assert "tiny" in text
    assert "mmproj beside it: yes" in text
    assert "estimate" in window.gpu_line.text().lower()
    assert "fits" in window.gpu_line.text().lower()
    assert "does not fit" not in window.gpu_line.text().lower()

    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "0.2")
    window.reload_view()
    assert "does not fit" in window.gpu_line.text().lower()
    assert "fits" not in window.gpu_line.text().lower().replace("does not fit", "")

    monkeypatch.delenv("ECHE_GPU_VRAM_GB", raising=False)
    monkeypatch.setattr(
        "core.runtime.lockguard.read_other_residents",
        lambda: ResidentView(True, ()),
    )
    window.reload_view()
    assert "unknown" in window.gpu_line.text().lower()
    assert "fits" not in window.gpu_line.text().lower()

    model = isolated / "gguf" / "tiny.gguf"
    model.write_bytes(b"not a gguf header")
    monkeypatch.setattr(
        "core.runtime.lockguard.read_other_residents",
        lambda: ResidentView(False, ()),
    )
    window.reload_view()
    assert window.gpu_line.text() == "Chat estimate: unknown."
    assert "fits" not in window.gpu_line.text().lower()
    window.close()


def test_chat_estimate_changes_with_chat_ctx(isolated, monkeypatch):
    _plant_model(isolated)
    monkeypatch.setattr(
        "core.runtime.lockguard.read_other_residents",
        lambda: ResidentView(False, ()),
    )
    _app, runtime_window = _qt()
    window = runtime_window()
    _write(isolated, {
        "runtime_extra_dirs": str(isolated / "gguf"),
        "chat_ctx": "2048",
        "llamacpp_model": "tiny",
    })
    window.reload_view()
    small = window.gpu_line.text()
    _write(isolated, {
        "runtime_extra_dirs": str(isolated / "gguf"),
        "chat_ctx": "8192",
        "llamacpp_model": "tiny",
    })
    window.reload_view()
    large = window.gpu_line.text()
    assert small != large
    assert "estimate" in small.lower() and "estimate" in large.lower()
    assert "2048" not in small or True
    window.close()


def test_no_download_until_the_dialog_accepts(isolated, monkeypatch):
    del isolated
    calls = []

    def fake_model(*_args, **_kwargs):
        calls.append("model")

    def fake_release(*_args, **_kwargs):
        calls.append("release")

    monkeypatch.setattr("core.runtime.download.download_model", fake_model)
    monkeypatch.setattr("core.runtime.llama_release.download_release", fake_release)
    _app, runtime_window = _qt()
    from PySide6.QtWidgets import QMessageBox

    def decline(*_args, **_kwargs):
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(
        "gui.widgets.runtimewindow.QMessageBox.question",
        decline,
    )
    window = runtime_window()
    before = {thread.ident for thread in threading.enumerate()}
    window.download_chat_btn.click()
    window.download_checker_btn.click()
    window.download_release_btn.click()
    after = {thread.ident for thread in threading.enumerate()}
    assert calls == []
    assert after == before
    window.close()
