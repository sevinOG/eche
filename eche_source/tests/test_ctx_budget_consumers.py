# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Moved callers read the chat-context accessors and not the old cap module."""
from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from core import ctx_budget as budget

ROOT = Path(__file__).resolve().parents[1]
MOVED = (
    "core/builder.py",
    "core/personal_recent.py",
    "core/episodic.py",
    "core/memory_store.py",
    "core/context_manager.py",
    "core/context_summarizer.py",
    "core/message_media.py",
    "core/tools_thread.py",
    "core/local_chat.py",
    "core/client.py",
    "cogs/events/on_message.py",
)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    budget.clear_state()
    yield
    budget.clear_state()


def _set_ctx(monkeypatch, ctx: int) -> None:
    monkeypatch.setattr(budget, "chat_ctx", lambda: ctx)


def test_moved_callers_do_not_import_the_old_module():
    offenders = []
    for rel in MOVED:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "context_caps" in node.module:
                offenders.append(rel)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "context_caps" in alias.name:
                        offenders.append(rel)
    assert offenders == []


def test_accessor_table_is_stable(isolated, monkeypatch):
    _set_ctx(monkeypatch, 4096)
    first = budget.current_budget(reply_tokens=64)
    second = budget.current_budget(reply_tokens=64)
    assert first == second
    assert first.summary_chars == 983
    assert first.message_chars == 655
    assert first.media_chars == 1638
    assert first.file_chars == 819
    assert first.topic_scan == 10
    assert first.summary_pin_chars == 983
    assert budget.fold_every() == 8
    assert budget.fold_after_turns() == 25


def test_block_sizes_move_with_the_window(isolated, monkeypatch):
    from core import builder, context_manager, context_summarizer, episodic, memory_store
    from core import message_media, personal_recent, tools_thread
    from cogs.events.on_message import _remember_clip

    def sizes():
        profile = memory_store.empty("user")
        profile["sections"]["identity"] = [
            {"id": 1, "text": "Lives by the river.", "hits": 2, "last": 2},
            {
                "id": 2,
                "text": ("Reads the same long novel every winter. " * 8).strip(),
                "hits": 1,
                "last": 1,
            },
        ]
        user_rows = [(float(i), "them " + "t" * 300) for i in range(8)]
        turns = [{"role": "user", "content": "h " * 200} for _ in range(30)]
        return {
            "summary": builder.summary_prompt_chars(),
            "episode": episodic.prompt_chars(),
            "store": episodic.max_store(),
            "turns": episodic.max_turns(),
            "fold": personal_recent.fold_every(),
            "pin": context_manager.pin_cap(),
            "memory": len(memory_store.prompt_text(profile, "user")),
            "talk": len(context_summarizer.conversation_text(user_rows, [])),
            "file": message_media._file_limit(),
            "media": message_media._media_limit(),
            "note": message_media._note_limit(),
            "notes": len(tools_thread.append_notes("", "n" * 4000)),
            "scan": tools_thread._topic_scan(),
            "history": len(budget.history_rows(turns)),
            "remember": len(_remember_clip("r" * 4000)),
            "one": len(personal_recent.clip_message("c" * 4000)),
        }

    _set_ctx(monkeypatch, 2048)
    small = sizes()
    _set_ctx(monkeypatch, 8192)
    large = sizes()
    moving = (
        "summary", "episode", "store", "pin", "memory", "talk", "file", "media",
        "note", "notes", "scan", "history", "remember", "one",
    )
    for name in moving:
        assert small[name] < large[name], name
    assert small["turns"] == large["turns"] == 25
    assert small["fold"] == large["fold"] == 8
    assert large["file"] >= 1000
    assert large["media"] >= 1600
    assert large["note"] >= 500
    assert large["summary"] >= 600
    assert large["episode"] >= 600


def test_prompt_lines_shrink_when_the_window_shrinks(isolated, monkeypatch):
    from core import personal_recent as pr

    _set_ctx(monkeypatch, 8192)
    for i in range(12):
        pr.push(4242, "user", f"m{i} " + "q" * 200)
    wide = pr.prompt_lines(4242, "user")
    _set_ctx(monkeypatch, 2048)
    narrow = pr.prompt_lines(4242, "user")
    assert len(wide) == 12
    assert len(narrow) < len(wide)
    assert narrow[-1].startswith("m11")


def test_local_chat_reads_history_rows():
    tree = ast.parse((ROOT / "core" / "local_chat.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "core.ctx_budget":
            names.update(alias.name for alias in node.names)
    assert "history_rows" in names


def test_nothing_under_eche_source_imports_the_old_module():
    offenders = []
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts or ".venv" in path.parts or "venv" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            imported = False
            if isinstance(node, ast.ImportFrom) and node.module and "context_caps" in node.module:
                imported = True
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "context_caps" in alias.name:
                        imported = True
            if imported:
                offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []
