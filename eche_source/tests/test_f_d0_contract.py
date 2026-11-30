# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""What F needs from D0, checked without editing that branch's files."""
from __future__ import annotations

import json
import os

import pytest

D0 = "needs D0 secrets.py commit 842eeee (eche-llamacpp-d0)"


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    from core.ctx_budget import clear_state

    clear_state()
    yield tmp_path
    from core.ctx_budget import clear_state as again

    again()


def _write_chat_ctx(root, value: str) -> None:
    from core.secrets import settings_path

    path = settings_path(str(root))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"chat_ctx": value}, handle)
    stamp = os.path.getmtime(path) + 1
    os.utime(path, (stamp, stamp))


@pytest.mark.xfail(strict=False, reason=D0)
@pytest.mark.parametrize(
    "saved,expect",
    (
        ("2048", 2048),
        ("4096", 4096),
        ("8192", 8192),
        ("9000", 8192),
        ("abc", 4096),
    ),
)
def test_num_ctx_matches_chat_ctx(isolated, saved, expect):
    _write_chat_ctx(isolated, saved)
    from core import ctx_budget, ollama_thinking

    ctx_budget.clear_cache()
    assert ollama_thinking.num_ctx() == ctx_budget.chat_ctx() == expect


@pytest.mark.xfail(strict=False, reason=D0)
def test_ollama_window_constant_is_4096():
    from core import client

    assert client._OLLAMA_NUM_CTX == 4096


@pytest.mark.xfail(strict=False, reason=D0)
def test_caps_are_retired():
    from core import context_caps

    assert context_caps.caps_enabled() is False


def test_budget_never_reads_a_retired_key(isolated, monkeypatch):
    from core import context_caps, ctx_budget

    def boom(key):
        raise AssertionError(key)

    monkeypatch.setattr(context_caps, "get", boom)
    ctx_budget.clear_state()
    ctx_budget.current_budget(reply_tokens=64)
    ctx_budget.memory_chars()
    ctx_budget.summary_chars()
    ctx_budget.episode_chars()


def test_runtime_chat_ctx_agrees(isolated, monkeypatch):
    runtime = pytest.importorskip("core.runtime.config")
    from core import ctx_budget

    for raw in ("2047", "2048", "4096", "8192", "9000", "abc", ""):
        monkeypatch.setenv("ECHE_CHAT_CTX", raw)
        _write_chat_ctx(isolated, raw)
        ctx_budget.clear_cache()
        clearer = getattr(runtime, "clear_cache", None)
        if callable(clearer):
            clearer()
        assert ctx_budget.chat_ctx() == runtime.chat_ctx()
