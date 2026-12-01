# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""What F needs from D0, checked without editing that branch's files."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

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


def test_caps_are_retired():
    import importlib.util

    assert importlib.util.find_spec("core.context_caps") is None


def test_budget_never_reads_a_retired_key(isolated, monkeypatch):
    from core import ctx_budget

    del monkeypatch
    source = Path(ctx_budget.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "context_caps" in node.module:
            raise AssertionError(node.module)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "context_caps" in alias.name:
                    raise AssertionError(alias.name)
    retired = {
        "memory_prompt_chars": "11",
        "memory_summary_prompt_chars": "12",
        "episode_prompt_chars": "13",
        "memory_recent_messages": "14",
        "memory_message_chars": "15",
        "media_prompt_chars": "16",
        "attachment_text_chars": "17",
        "media_memory_chars": "18",
        "memory_fold_every": "19",
        "memory_summary_chars": "20",
        "episode_fold_after": "21",
        "episode_summary_chars": "22",
        "thread_notes_chars": "23",
        "thread_posted_chars": "24",
        "thread_topic_scan": "25",
        "local_history_turns": "26",
        "ollama_num_ctx": "8192",
        "chat_ctx": "4096",
    }
    path = Path(isolated) / "config" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(retired), encoding="utf-8")
    from core.secrets import clear_load_cache

    clear_load_cache()
    ctx_budget.clear_state()
    ctx_budget.clear_cache()
    budget = ctx_budget.current_budget(reply_tokens=64)
    assert budget.ctx == 4096
    # Retired keys must not change the budget. Compare like-for-like: the
    # helper uses the live channel default, which may differ from 64.
    assert ctx_budget.current_budget(reply_tokens=64).memory_chars == budget.memory_chars
    assert ctx_budget.memory_chars() == ctx_budget.current_budget().memory_chars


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
