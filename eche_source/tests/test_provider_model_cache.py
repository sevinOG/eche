# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Model cache: atomic replace, corrupt files, and no keys on disk."""
from __future__ import annotations

import json
import os
import sys
import threading

import pytest

from core.paths import user_dir
from core.providers import registry

SENTINEL = "sk-sentinel-cache-key-77aa"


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


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


class _Session:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status
        self.calls = 0

    def get(self, url, headers=None, timeout=None, allow_redirects=None):
        self.calls += 1
        if isinstance(self.payload, Exception):
            raise self.payload
        return _Resp(self.status, self.payload)


def test_cache_path_is_under_user_config(user_root):
    path = registry.cache_path()
    assert path == os.path.join(user_dir(), "config", "model_cache.json")
    assert os.path.normcase(path).startswith(os.path.normcase(str(user_root)))


def test_success_stores_utc_and_never_the_key(user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    session = _Session({"data": [{"id": "m1"}, {"id": "m2"}]})
    view = registry.models_for("xai", SENTINEL, session, refresh=True)
    assert view["error"] == ""
    assert view["models"] == ["m1", "m2"]
    assert view["key_set"] is True
    assert view["fetched_at"].endswith("Z")
    assert len(view["fetched_at"]) == 20
    raw = open(registry.cache_path(), encoding="utf-8").read()
    assert SENTINEL not in raw
    data = json.loads(raw)
    assert set(data["xai"]) == {"fetched_at", "models"}
    assert "key" not in json.dumps(data)


def test_no_key_and_failed_refresh_keep_the_cache(user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    registry._store_models("meta", ["kept"])
    quiet = _Session({"data": [{"id": "new"}]})
    view = registry.models_for("meta", "", quiet, refresh=True)
    assert quiet.calls == 0
    assert view["models"] == ["kept"]
    assert view["key_set"] is False
    failed = _Session({"error": SENTINEL}, status=500)
    again = registry.models_for("meta", SENTINEL, failed, refresh=True)
    assert again["models"] == ["kept"]
    assert again["error"] == "The model list could not be fetched. Try again."
    assert SENTINEL not in again["error"]
    raw = open(registry.cache_path(), encoding="utf-8").read()
    assert SENTINEL not in raw
    assert json.loads(raw)["meta"]["models"] == ["kept"]


@pytest.mark.parametrize("text", ["{", "[]", "null", "\"hello\"", ""])
def test_corrupt_cache_is_ignored(text, user_root):
    path = registry.cache_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    view = registry.models_for("xai", "", None, refresh=False)
    assert view["models"] == []
    assert view["fetched_at"] == ""


def test_replace_failure_leaves_the_old_file(user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    registry._store_models("groq", ["old-model"])
    before = open(registry.cache_path(), "rb").read()

    def _boom(*_a, **_k):
        raise OSError("replace failed " + SENTINEL)

    monkeypatch.setattr(registry.os, "replace", _boom)
    session = _Session({"data": [{"id": "new-model"}]})
    view = registry.models_for("groq", SENTINEL, session, refresh=True)
    assert view["models"] == ["old-model"]
    assert view["error"] == "The model list could not be fetched. Try again."
    assert open(registry.cache_path(), "rb").read() == before
    assert SENTINEL not in view["error"]
    folder = os.path.dirname(registry.cache_path())
    temps = [
        name for name in os.listdir(folder)
        if name.startswith("model_cache.") and name != "model_cache.json"
    ]
    assert temps == []


def test_two_threads_keep_both_slots(user_root, monkeypatch):
    _patch(monkeypatch, "core.audit.api", lambda *a, **k: None)
    barrier = threading.Barrier(2)

    class _Gate(_Session):
        def __init__(self, model_id):
            super().__init__({"data": [{"id": model_id}]})
            self.model_id = model_id

        def get(self, url, headers=None, timeout=None, allow_redirects=None):
            barrier.wait(timeout=5)
            return super().get(url, headers=headers, timeout=timeout, allow_redirects=allow_redirects)

    errors = []

    def _run(slot, model_id):
        try:
            registry.models_for(slot, SENTINEL, _Gate(model_id), refresh=True)
        except Exception as exc:
            errors.append(repr(exc))

    threads = [
        threading.Thread(target=_run, args=("xai", "xai-model")),
        threading.Thread(target=_run, args=("openrouter", "or-model")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    data = json.loads(open(registry.cache_path(), encoding="utf-8").read())
    assert data["xai"]["models"] == ["xai-model"]
    assert data["openrouter"]["models"] == ["or-model"]
    assert SENTINEL not in json.dumps(data)
