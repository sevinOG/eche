# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""/models and /props stay off the event-loop thread."""
from __future__ import annotations

import ast
import asyncio
import os
import sys
import threading
from pathlib import Path

import pytest

from core.providers import registry

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "sk-sentinel-thread-key-19de"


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


class _Session:
    def __init__(self):
        self.calls = []

    def get(self, *args, **kwargs):
        self.calls.append(threading.current_thread())
        raise AssertionError("session used on the loop")


def test_models_for_refuses_the_event_loop(user_root):
    session = _Session()

    async def go():
        return registry.models_for("xai", SENTINEL, session, refresh=True)

    with pytest.raises(RuntimeError):
        asyncio.run(go())
    assert session.calls == []


def test_fetch_models_refuses_the_event_loop(user_root):
    session = _Session()

    async def go():
        return registry.fetch_models("xai", SENTINEL, session)

    with pytest.raises(RuntimeError):
        asyncio.run(go())
    assert session.calls == []


def test_client_never_calls_fetch_models():
    text = (ROOT / "core" / "client.py").read_text(encoding="utf-8")
    assert "fetch_models" not in text
    assert "models_for" not in text


def _calls(fn: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def test_gui_refresh_slot_does_not_fetch():
    path = ROOT / "gui" / "widgets" / "settingswindow.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    refresh = None
    worker = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_refresh_provider_models":
            refresh = node
        if isinstance(node, ast.ClassDef) and node.name == "ProviderModelWorker":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "run":
                    worker = item
    assert refresh is not None and worker is not None
    assert "fetch_models" not in _calls(refresh)
    assert "models_for" not in _calls(refresh)
    assert "models_for" in _calls(worker)


def test_worker_fetches_off_the_main_thread(user_root, monkeypatch):
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from gui.widgets.settingswindow import ProviderModelWorker

    QApplication.instance() or QApplication([])
    seen = {}

    def fake_models_for(slot, key, session, *, refresh=False, base_url=""):
        seen["thread"] = threading.current_thread()
        seen["refresh"] = refresh
        seen["key"] = key
        return {"models": ["m1"], "fetched_at": "", "error": "", "key_set": True}

    _patch(monkeypatch, "core.providers.registry.models_for", fake_models_for)
    from PySide6.QtCore import Qt

    worker = ProviderModelWorker("xai", SENTINEL)
    box = {}

    def take(slot, models, error):
        box["args"] = (slot, models, error)

    # The worker emits from its own thread. A direct connection records the
    # payload before wait() returns; a queued connection would need the UI loop.
    worker.done.connect(take, Qt.ConnectionType.DirectConnection)
    worker.start()
    assert worker.wait(5000)
    assert seen["thread"] is not threading.main_thread()
    assert seen["refresh"] is True
    assert box["args"] == ("xai", ["m1"], "")
    assert SENTINEL not in repr(box["args"])
