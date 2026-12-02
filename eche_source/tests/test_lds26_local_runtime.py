"""LDS-26: llama.cpp local chat without Ollama, honest fit messages, auto paths, wheel guard.

No GPU, no llama-server, no Ollama, no network, no download.
"""

from __future__ import annotations

import asyncio
import os
import struct
from pathlib import Path

import pytest

from core.runtime import config, gguf, residency, swap
from core.runtime.residency import GIB, GpuBudget, Resident, ResidentView


# ---------------------------------------------------------------- GGUF header


def _gguf(pairs) -> bytes:
    """pairs: (key, kind, value). kind 'u32' | 'str' | ('arr', inner_type, values) | ('strarr', values)."""
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(pairs))

    def put_str(text: str) -> None:
        raw = text.encode("utf-8")
        out.extend(struct.pack("<Q", len(raw)) + raw)

    for key, kind, value in pairs:
        put_str(key)
        if kind == "u32":
            out.extend(struct.pack("<I", 4) + struct.pack("<I", int(value)))
        elif kind == "str":
            out.extend(struct.pack("<I", 8))
            put_str(value)
        elif kind == "i32arr":
            out.extend(struct.pack("<I", 9) + struct.pack("<I", 5) + struct.pack("<Q", len(value)))
            for item in value:
                out.extend(struct.pack("<i", int(item)))
        elif kind == "strarr":
            out.extend(struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(value)))
            for item in value:
                put_str(item)
        else:
            raise AssertionError(kind)
    return bytes(out)


def _inkling_like(arch="inkling2_loop", loop=True) -> bytes:
    """Same shape as the live Inkling 2 Mini header: per-layer head counts are arrays."""
    pairs = [
        ("general.architecture", "str", arch),
        ("general.tags", "strarr", ["a", "b"]),
        (f"{arch}.block_count", "u32", 24),
        (f"{arch}.embedding_length", "u32", 2304),
        (f"{arch}.attention.key_length", "u32", 128),
        (f"{arch}.attention.value_length", "u32", 128),
        (f"{arch}.attention.head_count", "i32arr", [24] * 24),
        (f"{arch}.attention.head_count_kv", "i32arr", [8] * 24),
        ("tokenizer.ggml.tokens", "strarr", [f"t{i}" for i in range(5000)]),
    ]
    if loop:
        pairs += [
            (f"{arch}.loop.count", "u32", 3),
            (f"{arch}.loop.start", "u32", 6),
            (f"{arch}.loop.end", "u32", 18),
        ]
    return _gguf(pairs)


def test_per_layer_head_counts_are_read_and_long_arrays_are_not_kept():
    header = residency._parse_header(_inkling_like(loop=False))
    assert header["inkling2_loop.attention.head_count_kv"] == tuple([8] * 24)
    assert "tokenizer.ggml.tokens" not in header
    assert "general.tags" not in header
    # 24 layers * 8 kv heads * (128 + 128) * 4096 ctx * 2 bytes (f16) = 0.375 GiB, not the 64 GiB fallback.
    assert residency.kv_bytes(header, 4096, "f16") == 24 * 8 * 256 * 4096 * 2


def test_mixed_per_layer_counts_use_the_largest_value():
    blob = _gguf([
        ("general.architecture", "str", "hybrid"),
        ("hybrid.block_count", "u32", 4),
        ("hybrid.attention.key_length", "u32", 64),
        ("hybrid.attention.value_length", "u32", 64),
        ("hybrid.attention.head_count_kv", "i32arr", [0, 4, 0, 8]),
    ])
    header = residency._parse_header(blob)
    assert residency.kv_bytes(header, 1000, "f16") == 4 * 8 * 128 * 1000 * 2


def test_loop_passes_only_add_to_the_estimate():
    plain = residency._parse_header(_inkling_like(loop=False))
    looped = residency._parse_header(_inkling_like(loop=True))
    # 24 layers + (3 - 1) * (18 - 6) extra passes = 48 layer caches.
    assert residency.kv_bytes(looped, 4096, "f16") == 2 * residency.kv_bytes(plain, 4096, "f16")


def test_missing_kv_heads_still_fails_closed():
    blob = _gguf([
        ("general.architecture", "str", "x"),
        ("x.block_count", "u32", 10),
    ])
    assert residency.kv_bytes(residency._parse_header(blob), 4096, "f16") == residency._MISSING_KV


def test_inkling_sized_model_fits_an_empty_24gb_card(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    model = tmp_path / "Inkling-2-Mini.gguf"
    model.write_bytes(_inkling_like())
    with model.open("r+b") as handle:  # sparse: the live file is 16525559776 bytes
        handle.truncate(16525559776)
    projector = tmp_path / "mmproj-Inkling.gguf"
    with projector.open("wb") as handle:
        handle.truncate(639348448)
    size = swap.chat_footprint(str(model), str(projector), ctx=4096, kv="f16")
    assert size is not None
    assert 16 * GIB < size < 19 * GIB
    plan = swap.plan_llama_job(size, [], [], ResidentView(False, ()), GpuBudget.from_env(), keep_alias="chat")
    assert plan.fits_now is True


# ---------------------------------------------------------------- honest no-room


def test_empty_card_over_budget_is_model_too_big_and_a_real_occupant_is_no_room(monkeypatch):
    from core.runtime.messages import plain_message

    card = GpuBudget(24 * GIB, int(1.5 * GIB))
    empty = ResidentView(False, ())
    too_big = swap.plan_llama_job(30 * GIB, [], [], empty, card)
    assert too_big.blocked == "model-too-big"
    assert "another model" not in plain_message("model-too-big")
    other = ResidentView(False, (Resident("waerhouse-27b", 17 * GIB, 1.0, started_here=False),))
    busy = swap.plan_llama_job(10 * GIB, [], [], other, card)
    assert busy.blocked == "no-room"


def test_budget_reads_saved_vram_when_env_is_unset(monkeypatch):
    monkeypatch.delenv("ECHE_GPU_VRAM_GB", raising=False)
    monkeypatch.delenv("ECHE_LLAMA_RESERVE_GB", raising=False)
    values = {"gpu_vram_gb": "16", "gpu_reserve_gb": "2"}
    monkeypatch.setattr(config, "public_value", lambda key: values.get(key, ""))
    card = GpuBudget.from_env()
    assert card.total_bytes == 16 * GIB and card.reserve_bytes == 2 * GIB
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    assert GpuBudget.from_env().total_bytes == 24 * GIB
    values.clear()
    monkeypatch.delenv("ECHE_GPU_VRAM_GB", raising=False)
    assert GpuBudget.from_env().total_bytes == 24 * GIB
    assert GpuBudget.from_env().reserve_bytes == int(1.5 * GIB)


# ---------------------------------------------------------------- queue without Ollama


def test_llama_job_runs_when_ollama_is_down_but_a_corrupt_resident_file_still_blocks(tmp_path):
    from core import gpu_lock
    from core.local_queue import ResidencyUnknown
    from tests.test_local_queue_llamacpp import World, _ok

    world = World(tmp_path)

    async def down(base):
        return None

    world.queue.ps = down

    async def main():
        assert await world.queue.run(
            "m", _ok, base="b", engine="llamacpp", chat=world.handle("chat"), footprint_bytes=GIB,
        ) == "ok"

    asyncio.run(main())
    assert world.popen.calls
    parent = gpu_lock.lock_file_path().parent
    bad = parent / "gpu.resident.other.json"
    bad.write_text("{", encoding="utf-8")
    pops = len(world.popen.calls)

    async def corrupt():
        with pytest.raises(ResidencyUnknown):
            await world.queue.run(
                "m", _ok, base="b", engine="llamacpp", chat=world.handle("second"), footprint_bytes=GIB,
            )

    try:
        asyncio.run(corrupt())
    finally:
        bad.unlink()
    assert len(world.popen.calls) == pops


# ---------------------------------------------------------------- auto llama-server


def _build(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    exe = folder / ("llama-server.exe" if os.name == "nt" else "llama-server")
    exe.write_bytes(b"x")
    return exe


def _paths(monkeypatch, tmp_path, *, saved=""):
    install = tmp_path / "eche"
    home = tmp_path / "home"
    install.mkdir()
    home.mkdir()
    monkeypatch.setattr(config, "_user_dir", lambda: str(install))
    monkeypatch.setattr(config, "_package_root", lambda: str(install))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(config, "public_value", lambda key: saved if key == "runtime_server_path" else "")
    return install, home


def test_server_prefers_the_eche_install_then_the_shared_folder(tmp_path, monkeypatch):
    install, home = _paths(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="llama-server not found"):
        config.find_server_exe()
    shared = _build(home / "llama.cpp", "b12628-vulkan")
    assert config.find_server_exe() == shared
    own = _build(install / "llama.cpp", "b12628-vulkan")
    assert config.find_server_exe() == own


def test_a_saved_server_path_still_wins(tmp_path, monkeypatch):
    install, _home = _paths(monkeypatch, tmp_path)
    _build(install / "llama.cpp", "b12628-vulkan")
    chosen = _build(tmp_path / "custom", "b1-vulkan")
    monkeypatch.setattr(config, "public_value", lambda key: str(chosen) if key == "runtime_server_path" else "")
    assert config.find_server_exe() == chosen.resolve()
    monkeypatch.setattr(config, "public_value", lambda key: str(tmp_path / "gone.exe") if key == "runtime_server_path" else "")
    with pytest.raises(RuntimeError):
        config.find_server_exe()


def test_release_installs_into_the_folder_find_server_searches(tmp_path, monkeypatch):
    from core.runtime import llama_release

    install, _home = _paths(monkeypatch, tmp_path)
    monkeypatch.setattr("core.paths.user_dir", lambda: str(install))
    target = llama_release.install_dir(llama_release.VULKAN_ASSET)
    assert target.parent in config.default_server_roots()[0]


# ---------------------------------------------------------------- auto models folder


def test_model_roots_are_automatic_and_keep_extra_folders(tmp_path, monkeypatch):
    data = tmp_path / "data"
    package = tmp_path / "pkg"
    home = tmp_path / "home"
    extra = tmp_path / "extra"
    for folder in (data, package, home, extra):
        folder.mkdir()
    monkeypatch.setattr("core.paths.user_dir", lambda: str(data))
    monkeypatch.setattr("core.paths.package_root", lambda: str(package))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(config, "public_value", lambda key: str(extra) if key == "runtime_extra_dirs" else "")
    roots = gguf.roots()
    assert roots[:3] == [data / "models" / "gguf", package / "models" / "gguf", home / "models"]
    assert extra.resolve() in roots
    (home / "models" / "inkling").mkdir(parents=True)
    (home / "models" / "inkling" / "Inkling-2-Mini.gguf").write_bytes(b"GGUF")
    (home / "models" / "inkling" / "mmproj-Inkling.gguf").write_bytes(b"GGUF")
    (extra / "other.gguf").write_bytes(b"GGUF")
    aliases = sorted(entry.alias for entry in gguf.discover(include_ollama=False))
    assert aliases == ["Inkling-2-Mini", "other"]


def test_roots_include_waerhouse_models_and_env_extra_dirs(tmp_path, monkeypatch):
    """Managed <home>/eche/data also scans <home>/models/gguf. Standalone paths do not."""
    home = tmp_path / "home"
    data = home / "eche" / "data"
    package = tmp_path / "pkg"
    user_home = tmp_path / "user-home"
    extra = tmp_path / "from-env"
    missing = tmp_path / "missing"
    for folder in (data, package, user_home, extra):
        folder.mkdir(parents=True)
    (home / "models" / "gguf" / "inkling2-mini-uncensored").mkdir(parents=True)
    (home / "models" / "gguf" / "inkling2-mini-uncensored" / "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf").write_bytes(b"GGUF")
    (home / "models" / "gguf" / "inkling2-mini-uncensored" / "mmproj-Inkling-2-Mini-Uncensored-F16.gguf").write_bytes(b"GGUF")
    (extra / "env-model.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("core.paths.user_dir", lambda: str(data))
    monkeypatch.setattr("core.paths.package_root", lambda: str(package))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user_home))
    monkeypatch.setattr(config, "public_value", lambda key: "")
    monkeypatch.delenv("ECHE_EXTRA_MODEL_DIRS", raising=False)

    roots = gguf.roots()
    managed = home / "models" / "gguf"
    assert roots[:4] == [data / "models" / "gguf", package / "models" / "gguf", user_home / "models", managed]
    aliases = sorted(entry.alias for entry in gguf.discover(include_ollama=False))
    assert aliases == ["Inkling-2-Mini-Uncensored-AD-Q4_K"]

    monkeypatch.setenv("ECHE_EXTRA_MODEL_DIRS", os.pathsep.join([str(extra), "relative", str(missing), str(extra)]))
    roots = gguf.roots()
    assert extra.resolve() in roots
    assert all(Path(item).name != "missing" and Path(item).name != "relative" for item in roots)
    aliases = sorted(entry.alias for entry in gguf.discover(include_ollama=False))
    assert aliases == ["Inkling-2-Mini-Uncensored-AD-Q4_K", "env-model"]

    standalone = tmp_path / "standalone-data"
    standalone.mkdir()
    monkeypatch.setattr("core.paths.user_dir", lambda: str(standalone))
    monkeypatch.delenv("ECHE_EXTRA_MODEL_DIRS", raising=False)
    roots = gguf.roots()
    assert standalone / "models" / "gguf" in roots
    assert managed not in roots
    assert extra.resolve() not in roots


# ---------------------------------------------------------------- Qt: wheel guard and Settings


def _app():
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    global _APP
    app = QApplication.instance() or QApplication([])
    _APP = app  # keep it alive for the whole session
    if app.platformName() != "offscreen":
        pytest.skip("Qt platform is " + app.platformName())
    return app


_APP = None


def _wheel(widget, up=True):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    centre = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(
        centre, QPointF(widget.mapToGlobal(centre.toPoint())), QPoint(0, 0), QPoint(0, 120 if up else -120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.sendEvent(widget, event)


def test_wheel_does_not_change_an_unfocused_field():
    app = _app()
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLineEdit, QScrollArea, QSpinBox, QVBoxLayout, QWidget

    from gui.widgets.wheel_guard import install

    install(app)
    area = QScrollArea()
    page = QWidget()
    layout = QVBoxLayout(page)
    other = QLineEdit()
    layout.addWidget(other)
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(50)
    dspin = QDoubleSpinBox()
    dspin.setValue(1.0)
    combo = QComboBox()
    combo.addItems(["a", "b", "c"])
    combo.setCurrentIndex(1)
    for widget in (spin, dspin, combo):
        layout.addWidget(widget)
    area.setWidget(page)
    area.show()
    app.processEvents()
    other.setFocus()
    app.processEvents()
    assert not spin.hasFocus()
    assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    for widget in (spin, dspin, combo):
        _wheel(widget)
    app.processEvents()
    assert spin.value() == 50 and dspin.value() == 1.0 and combo.currentIndex() == 1
    spin.setFocus()
    app.processEvents()
    if spin.hasFocus():
        _wheel(spin)
        assert spin.value() == 51
    area.close()


def test_settings_has_refresh_extra_folders_and_one_mirrored_grok_key(monkeypatch):
    _app()
    from PySide6.QtWidgets import QLineEdit, QPushButton
    import gui.widgets.settingswindow as sw

    monkeypatch.setattr(sw, "load_settings", lambda: {"provider_backend": "xai"})

    def refuse(*_a, **_k):
        raise AssertionError("save")

    monkeypatch.setattr(sw, "save_settings", refuse, raising=False)
    window = sw.SettingsWindow()
    labels = [button.text() for button in window.findChildren(QPushButton)]
    assert "Runtime" not in labels
    assert "Refresh" in labels
    assert "Additional model folders" in labels
    main = window._secret_edits["xai_api_key"]
    mirror = window.grok_key_edit
    assert mirror is not main
    assert mirror.echoMode() == QLineEdit.EchoMode.Password
    fake = "placeholder-not-a-key-1234"
    main.setText(fake)
    assert mirror.text() == fake
    mirror.setText(fake + "x")
    assert main.text() == fake + "x"
    assert window._collect_payload()["xai_api_key"] == fake + "x"
    assert list(window._secret_edits).count("xai_api_key") == 1
    window.close()
