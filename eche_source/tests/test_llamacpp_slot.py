# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""llama.cpp slot seam. Fakes only: no server, no GPU, no model file."""
from __future__ import annotations

import asyncio
import inspect
import sys
import threading
import types

import pytest

from core import client
from core.providers import llamacpp

SENTINEL = "runtime-sentinel-key-0001"
BEARER = "managed-bearer-key-0002"
NOT_INSTALLED = "The built-in llama.cpp runtime is not installed in this build."
LOOPBACK = "ECHE_RUNTIME_URL must be a loopback address."
QUEUE_OFF = (
    "ECHE_LOCAL_QUEUE is off, and the built-in llama.cpp runtime needs the "
    "local queue to share the GPU safely. Turn it back on."
)


def _patch(monkeypatch, target, value):
    """Patch a core attribute even if an earlier test dropped it off the package."""
    import importlib

    module_name, _, attr = target.rpartition(".")
    module = importlib.import_module(module_name)
    parent, _, child = module_name.rpartition(".")
    package = sys.modules.get(parent) if parent else None
    if package is not None and getattr(package, child, None) is not module:
        setattr(package, child, module)
    monkeypatch.setattr(module, attr, value)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("ECHE_RUNTIME_URL", raising=False)
    monkeypatch.delenv("ECHE_RUNTIME_KEY", raising=False)
    monkeypatch.delenv("ECHE_PROVIDER", raising=False)
    llamacpp._PROPS.update(url="", at=0.0, n_ctx=None)
    llamacpp._HOST_SEM = None
    llamacpp._HOST_SEM_LOOP = None
    yield
    llamacpp._PROPS.update(url="", at=0.0, n_ctx=None)


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


class _Session:
    def __init__(self, n_ctx=4096):
        self.n_ctx = n_ctx
        self.gets = []
        self.posts = []

    def get(self, url, headers=None, timeout=None, allow_redirects=None):
        self.gets.append({
            "url": url,
            "headers": dict(headers or {}),
            "thread": threading.current_thread(),
            "timeout": timeout,
            "allow_redirects": allow_redirects,
        })
        return _Resp(200, {"n_ctx": self.n_ctx})

    def post(self, url, json=None, headers=None, timeout=None, allow_redirects=None, stream=None):
        self.posts.append({
            "url": url,
            "json": json,
            "headers": dict(headers or {}),
            "thread": threading.current_thread(),
            "allow_redirects": allow_redirects,
            "stream": stream,
        })
        return _Resp(200, {"choices": [{"message": {"content": "ok"}}], "echo": json})


def test_import_and_runtime_absent(monkeypatch):
    # Force "not installed" so this holds with or without B2 and C merged.
    monkeypatch.delenv("ECHE_RUNTIME_URL", raising=False)
    monkeypatch.setattr(llamacpp, "_runtime_parts", lambda: (False, NOT_INSTALLED))
    monkeypatch.setitem(sys.modules, "core.runtime.gguf", None)
    assert llamacpp.post is not None
    ok, reason = llamacpp.status()
    assert ok is False
    assert reason == NOT_INSTALLED
    result = asyncio.run(llamacpp.post({"model": "x", "messages": []}, 5))
    assert result == {"error": NOT_INSTALLED}
    assert llamacpp.list_models() == []


def test_host_rejects_non_loopback(monkeypatch):
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://evil.example/v1")
    session = _Session()
    monkeypatch.setattr(llamacpp, "_open_session", lambda: session)
    result = asyncio.run(llamacpp.post({"model": "x", "max_tokens": 8}, 5))
    assert result == {"error": LOOPBACK}
    assert session.posts == []
    assert session.gets == []
    assert llamacpp.host_chat_url() == ""


def test_host_posts_full_payload_off_the_main_thread(monkeypatch):
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ECHE_RUNTIME_KEY", SENTINEL)
    monkeypatch.setattr(llamacpp, "_base_ctx", lambda: 4096)
    session = _Session(n_ctx=2048)
    monkeypatch.setattr(llamacpp, "_open_session", lambda: session)
    touched = {"manager": 0}

    def _no_manager():
        touched["manager"] += 1
        raise AssertionError("manager")

    monkeypatch.setattr(llamacpp, "_runtime_parts", lambda: (False, NOT_INSTALLED))
    payload = {
        "model": "alias",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 40,
        "temperature": 0.3,
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "_secret": SENTINEL,
        "reasoning_effort": "none",
    }
    result = asyncio.run(llamacpp.post(payload, 5))
    assert result["choices"][0]["message"]["content"] == "ok"
    assert session.posts
    post = session.posts[0]
    assert post["thread"] is not threading.main_thread()
    assert post["allow_redirects"] is False
    body = post["json"]
    assert body["max_tokens"] == 40
    assert body["temperature"] == 0.3
    assert body["tools"][0]["function"]["name"] == "ping"
    assert "_secret" not in body
    assert "reasoning_effort" not in body
    assert post["headers"].get("Authorization") == "Bearer " + SENTINEL
    assert session.gets
    assert session.gets[0]["thread"] is not threading.main_thread()
    assert SENTINEL not in repr(result)
    assert touched["manager"] == 0
    assert llamacpp.effective_ctx() == 2048
    del _no_manager


def test_props_smaller_lowers_ctx_and_larger_does_not(monkeypatch):
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(llamacpp, "_base_ctx", lambda: 4096)
    small = _Session(n_ctx=2048)
    monkeypatch.setattr(llamacpp, "_open_session", lambda: small)
    assert llamacpp.effective_ctx() == 2048
    assert small.gets
    assert small.gets[0]["thread"] is not threading.main_thread()
    llamacpp._PROPS.update(url="", at=0.0, n_ctx=None)
    large = _Session(n_ctx=16000)
    monkeypatch.setattr(llamacpp, "_open_session", lambda: large)
    assert llamacpp.effective_ctx() == 4096


def test_props_not_called_on_the_event_loop(monkeypatch):
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(llamacpp, "_base_ctx", lambda: 4096)

    def boom():
        raise AssertionError("props")

    monkeypatch.setattr(llamacpp, "_open_session", boom)

    async def go():
        return llamacpp.effective_ctx()

    assert asyncio.run(go()) == 4096


def test_runtime_key_optional_and_not_logged(monkeypatch, capsys):
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://localhost:9")
    session = _Session()
    monkeypatch.setattr(llamacpp, "_open_session", lambda: session)
    monkeypatch.setattr(llamacpp, "_base_ctx", lambda: 4096)
    asyncio.run(llamacpp.post({"model": "m", "messages": []}, 3))
    assert "Authorization" not in session.posts[0]["headers"]
    monkeypatch.setenv("ECHE_RUNTIME_KEY", SENTINEL)
    session2 = _Session()
    monkeypatch.setattr(llamacpp, "_open_session", lambda: session2)
    llamacpp._PROPS.update(url="", at=0.0, n_ctx=None)
    result = asyncio.run(llamacpp.post({"model": "m", "messages": []}, 3))
    assert session2.posts[0]["headers"]["Authorization"] == "Bearer " + SENTINEL
    assert SENTINEL not in repr(result)
    assert SENTINEL not in capsys.readouterr().out


def _install_runtime(monkeypatch, *, queue_on=True, alias="m1", footprint=128, discover_rows=None, exe="llama-server"):
    calls = {"run_local": [], "manager": [], "handle": [], "http": [], "discover": 0}

    class GgufEntry:
        def __init__(self, alias, path, mmproj=""):
            self.alias = alias
            self.path = path
            self.mmproj = mmproj

    gguf = types.ModuleType("core.runtime.gguf")
    gguf.GgufEntry = GgufEntry
    rows = discover_rows if discover_rows is not None else [GgufEntry(alias, "C:/models/m.gguf", "")]

    def discover():
        calls["discover"] += 1
        return rows

    gguf.discover = discover
    config = types.ModuleType("core.runtime.config")
    config.chat_ctx = lambda: 4096
    config.find_server_exe = lambda: exe
    chat_client = types.ModuleType("core.runtime.chat_client")

    class ChatHandle:
        def __init__(self, *args, **kwargs):
            calls["handle"].append(("init", args, kwargs))
            self.args = args
            self.kwargs = kwargs

        def prepare(self, *_a, **_k):
            calls["handle"].append("prepare")

        def aprepare(self, *_a, **_k):
            calls["handle"].append("aprepare")

        def complete(self, *_a, **_k):
            calls["handle"].append("complete")

    chat_client.ChatHandle = ChatHandle
    chat_client.assert_loopback = lambda url: None if "127.0.0.1" in url else (_ for _ in ()).throw(ValueError("loop"))
    server = types.ModuleType("core.runtime.server")

    class ServerManager:
        def live(self, name):
            calls["manager"].append(("live", name))
            return types.SimpleNamespace(alias=name, port=8080, api_key=BEARER)

        def start_locked(self, *_a, **_k):
            calls["manager"].append("start_locked")

        def stop_locked(self, *_a, **_k):
            calls["manager"].append("stop_locked")

    manager = types.ModuleType("core.runtime.manager")
    manager.get_manager = lambda: ServerManager()
    swap = types.ModuleType("core.runtime.swap")

    def chat_footprint(*_a, **_k):
        return footprint

    swap.chat_footprint = chat_footprint
    http = _Session()

    def loopback_session():
        calls["http"].append("session")
        return http

    server.loopback_session = loopback_session
    modules = {
        "core.runtime.gguf": gguf,
        "core.runtime.config": config,
        "core.runtime.chat_client": chat_client,
        "core.runtime.server": server,
        "core.runtime.swap": swap,
        "core.runtime.manager": manager,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    async def run_local(url, model, fn, *, label="chat", run_timeout=0, engine="ollama",
                        footprint_bytes=None, resident_key=None, chat=None, **kwargs):
        calls["run_local"].append({
            "url": url,
            "model": model,
            "label": label,
            "run_timeout": run_timeout,
            "engine": engine,
            "footprint_bytes": footprint_bytes,
            "resident_key": resident_key,
            "chat": chat,
        })
        return await fn()

    import importlib
    import core as core_pkg
    local_queue = importlib.import_module("core.local_queue")
    if getattr(core_pkg, "local_queue", None) is not local_queue:
        setattr(core_pkg, "local_queue", local_queue)
    monkeypatch.setattr(local_queue, "run_local", run_local)
    monkeypatch.setattr(local_queue, "enabled", lambda: queue_on)
    calls["http_session"] = http
    return calls


def test_managed_forwards_payload_through_the_queue(monkeypatch):
    calls = _install_runtime(monkeypatch)
    _patch(monkeypatch, "core.secrets.public_value", lambda key: "m1" if key == "llamacpp_model" else "")
    payload = {
        "model": "ignored",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 11,
        "temperature": 0.2,
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "_hidden": "nope",
    }
    result = asyncio.run(llamacpp.post(payload, 10))
    assert len(calls["run_local"]) == 1
    job = calls["run_local"][0]
    assert job["engine"] == "llamacpp"
    assert job["resident_key"] == "m1"
    assert job["chat"] is not None
    assert job["run_timeout"] == 10 * 3 + 30
    assert job["label"] == "chat"
    post = calls["http_session"].posts[0]
    assert post["json"]["max_tokens"] == 11
    assert post["json"]["temperature"] == 0.2
    assert post["json"]["tools"][0]["function"]["name"] == "ping"
    assert post["json"]["model"] == "m1"
    assert "_hidden" not in post["json"]
    assert post["headers"]["Authorization"] == "Bearer " + BEARER
    assert BEARER not in repr(result)
    assert "prepare" not in calls["handle"]
    assert "start_locked" not in calls["manager"]


@pytest.mark.parametrize("name,plain,expect", [
    ("GpuBusy", "GPU is busy.", "GPU is busy."),
    ("ResidencyUnknown", "", "I couldn't tell what is loaded on the GPU, so my local model wasn't loaded. Try again shortly."),
    ("RuntimeLoadFailed", "Could not load.", "Could not load."),
    ("QueueTimeout", "", client.LOCAL_QUEUE_TIMEOUT),
])
def test_queue_errors_are_plain(name, plain, expect, monkeypatch):
    calls = _install_runtime(monkeypatch)
    _patch(monkeypatch, "core.secrets.public_value", lambda key: "m1" if key == "llamacpp_model" else "")

    class Boom(Exception):
        pass

    Boom.__name__ = name

    async def run_local(*_a, engine="llamacpp", **_k):
        calls["run_local"].append(True)
        exc = Boom("secret " + BEARER)
        if plain:
            exc.plain = plain
        raise exc

    monkeypatch.setattr(sys.modules["core.local_queue"], "run_local", run_local)
    result = asyncio.run(llamacpp.post({"messages": []}, 4))
    assert result["error"] == expect
    assert BEARER not in result["error"]


def test_blank_and_unknown_alias(monkeypatch):
    calls = _install_runtime(monkeypatch, discover_rows=[])
    _patch(monkeypatch, "core.secrets.public_value", lambda key: "")
    result = asyncio.run(llamacpp.post({"messages": []}, 4))
    assert "No model is chosen" in result["error"]
    assert calls["discover"] == 0
    assert calls["run_local"] == []
    _patch(monkeypatch, "core.secrets.public_value", lambda key: "missing" if key == "llamacpp_model" else "")
    result = asyncio.run(llamacpp.post({"messages": []}, 4))
    assert "was not found" in result["error"]
    assert "missing" in result["error"]
    assert calls["run_local"] == []


def test_queue_off_refuses_before_any_manager_or_http(monkeypatch):
    calls = _install_runtime(monkeypatch, queue_on=False)

    def discover():
        calls["discover"] += 1
        raise AssertionError("discover")

    sys.modules["core.runtime.gguf"].discover = discover

    def get_manager():
        calls["manager"].append("get")
        raise AssertionError("manager")

    sys.modules["core.runtime.manager"].get_manager = get_manager
    result = asyncio.run(llamacpp.post({"model": "m1", "messages": []}, 4))
    assert result == {"error": QUEUE_OFF}
    assert calls["discover"] == 0
    assert calls["manager"] == []
    assert calls["handle"] == []
    assert calls["http_session"].posts == []
    assert calls["run_local"] == []


def test_checker_ignores_this_module_and_the_host_url(monkeypatch):
    from core import classifier
    monkeypatch.setattr(classifier, "_checker_setting", lambda *_a, **_k: "")
    monkeypatch.setattr(classifier, "_FORCE_BACKEND", None)
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9")
    assert classifier._chat_provider() == "cloud"
    text = open(classifier.__file__, encoding="utf-8").read()
    assert "core.providers" not in text
    assert "providers.llamacpp" not in text


def test_b2_c_symbols_when_present():
    pytest.importorskip("core.runtime.chat_client")
    pytest.importorskip("core.runtime.server")
    pytest.importorskip("core.runtime.swap")
    pytest.importorskip("core.runtime.gguf")
    pytest.importorskip("core.runtime.config")
    pytest.importorskip("core.runtime.manager")
    local_queue = pytest.importorskip("core.local_queue")
    if "engine" not in inspect.signature(local_queue.run_local).parameters:
        pytest.skip("run_local has no engine argument yet")
    import core.runtime.chat_client as chat_client
    import core.runtime.gguf as gguf
    import core.runtime.server as server
    import core.runtime.swap as swap
    ok, reason = llamacpp._runtime_parts()
    assert ok, reason
    assert hasattr(chat_client, "ChatHandle")
    assert hasattr(chat_client, "assert_loopback")
    assert hasattr(server, "loopback_session")
    assert hasattr(swap, "chat_footprint")
    fields = set(getattr(gguf.GgufEntry, "__dataclass_fields__", {}))
    if not fields:
        fields = set(inspect.signature(gguf.GgufEntry).parameters)
    assert {"alias", "path", "mmproj"} <= fields
