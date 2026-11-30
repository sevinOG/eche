"""LDS-26: the chat budget matches the running llama-server's -c, tools count, idle restart on a ctx change."""

from __future__ import annotations

import pytest

from core import client
from core import ctx_budget as budget
from core.runtime import chat_client, config
from core.runtime import manager as manager_mod
from core.runtime.server import ManagedServer, ServerManager, _argv_ctx


class _Proc:
    def poll(self):
        return None


def _server(alias="chat", ctx=6144, kind="chat", calls=0, loading=False):
    server = ManagedServer(alias, kind, 25000, "sk-test-not-logged", _Proc(), 1024, 1.0)
    server.ctx = ctx
    server.calls = calls
    server.loading = loading
    return server


@pytest.fixture
def mgr(monkeypatch):
    # The local window applies to llama.cpp; cloud providers get their own budget.
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    manager_mod.reset_manager_for_tests()
    manager = manager_mod.get_manager()
    budget.clear_state()
    yield manager
    manager_mod.reset_manager_for_tests()
    budget.clear_state()


def test_argv_ctx_reads_dash_c():
    assert _argv_ctx(["x", "-m", "m.gguf", "-c", "6144", "--api-key", "k"]) == 6144
    assert _argv_ctx(["x"]) == 0


def test_budget_is_capped_at_a_smaller_live_server(mgr, monkeypatch):
    monkeypatch.setattr(config, "chat_ctx", lambda: 8192)
    assert budget.chat_ctx() == 8192
    mgr._servers["chat"] = _server(ctx=4096)
    assert budget.chat_ctx() == 4096
    assert budget.current_budget(fixed_tokens=1000, reply_tokens=64).ctx == 4096


def test_budget_follows_settings_when_the_live_server_is_bigger(mgr, monkeypatch):
    monkeypatch.setattr(config, "chat_ctx", lambda: 4096)
    mgr._servers["chat"] = _server(ctx=6144)
    assert budget.chat_ctx() == 4096


def test_checker_and_stopped_servers_do_not_cap(mgr, monkeypatch):
    monkeypatch.setattr(config, "chat_ctx", lambda: 8192)
    mgr._servers["checker"] = _server("checker", ctx=4096, kind="checker")
    stopped = _server(ctx=2048)
    stopped.stopped = True
    mgr._servers["chat"] = stopped
    assert budget.chat_ctx() == 8192


def test_override_still_wins(mgr, monkeypatch):
    monkeypatch.setattr(config, "chat_ctx", lambda: 8192)
    mgr._servers["chat"] = _server(ctx=4096)
    token = budget._ctx_override.set(3072)
    try:
        assert budget.chat_ctx() == 3072
    finally:
        budget._ctx_override.reset(token)


def _handle(manager):
    return chat_client.ChatHandle(manager, "chat", "llama-server.exe", "m.gguf", nbytes=1024)


def test_idle_server_with_old_ctx_is_restarted_not_duplicated(monkeypatch):
    manager = ServerManager(popen=lambda *a, **k: None, http_get=lambda *a, **k: 200, bind_port=lambda: 1)
    old = _server(ctx=6144)
    manager._servers["chat"] = old
    stops = []
    monkeypatch.setattr(manager, "stop_locked", lambda alias, reason: (stops.append((alias, reason)),
                                                                      setattr(old, "stopped", True)))
    monkeypatch.setattr(chat_client, "_wanted_ctx", lambda: 4096)
    handle = _handle(manager)
    new = _server(ctx=4096)
    monkeypatch.setattr(chat_client, "read_other_residents", lambda: type("V", (), {"unknown": False})())
    monkeypatch.setattr(chat_client.GpuBudget, "from_env", classmethod(lambda cls: type(
        "B", (), {"fits_view": lambda self, *a: True})()))
    monkeypatch.setattr("core.runtime.config.validate_server_path", lambda p: p)
    launches = []
    monkeypatch.setattr(manager, "launch_locked", lambda launch: (launches.append(launch), (new, "ok"))[1])
    got = handle._prepare_locked(1e12)
    assert got is new
    assert stops == [("chat", "ctx-changed")]
    assert len(launches) == 1  # stopped first, then one start


def test_busy_server_is_kept_and_same_ctx_is_reused(monkeypatch):
    manager = ServerManager(popen=lambda *a, **k: None, http_get=lambda *a, **k: 200, bind_port=lambda: 1)
    monkeypatch.setattr(chat_client, "_wanted_ctx", lambda: 4096)
    handle = _handle(manager)
    busy = _server(ctx=6144, calls=1)
    manager._servers["chat"] = busy
    assert handle._prepare_locked(1e12) is busy
    same = _server(ctx=4096)
    manager._servers["chat"] = same
    assert handle._prepare_locked(1e12) is same


def test_tool_schemas_count_against_the_window(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    tools = [{"type": "function", "function": {"name": f"t{i}", "description": "x" * 400,
                                               "parameters": {"type": "object", "properties": {}}}}
             for i in range(8)]
    assert client.tool_schema_tokens(None) == 0
    assert client.tool_schema_tokens(tools) > 800
    seen = {}
    real = budget.bind_fixed

    def bind(tokens):
        seen.setdefault("fixed", []).append(tokens)
        return real(tokens)

    monkeypatch.setattr(budget, "bind_fixed", bind)
    client.chat_messages("USER:\nhi", tools=None, include_tool_note=False, job="plain")
    client.chat_messages("USER:\nhi", tools=tools, include_tool_note=False, job="plain")
    plain, with_tools = seen["fixed"]
    assert with_tools - plain == client.tool_schema_tokens(tools)


def test_start_marker_and_snapshot_show_ctx(tmp_path):
    manager = ServerManager(popen=lambda *a, **k: None, http_get=lambda *a, **k: 200, bind_port=lambda: 1,
                            log_path=tmp_path / "llama-server.log")
    server = _server(ctx=4096)
    server.proc = type("P", (), {"stdout": None, "poll": lambda self: None})()
    manager._servers["chat"] = server
    manager._absorb(server)
    text = (tmp_path / "llama-server.log").read_text(encoding="utf-8")
    assert "ctx=4096" in text
    assert "sk-test-not-logged" not in text
    diag = manager.diagnostics()
    assert diag["servers"][0]["ctx"] == 4096
    assert "sk-test-not-logged" not in repr(diag)
