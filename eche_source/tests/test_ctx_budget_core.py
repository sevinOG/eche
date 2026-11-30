# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Chat-context clamp, token estimate, and the share table."""
from __future__ import annotations

import os

import pytest

from core import ctx_budget as budget


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    budget.clear_state()
    yield
    budget.clear_state()


def test_chat_ctx_default_and_clamp(isolated, monkeypatch):
    # Force the inline path so this holds with or without B2's runtime config.
    import sys

    monkeypatch.setitem(sys.modules, "core.runtime.config", None)
    budget.clear_cache()
    assert budget.chat_ctx() == 4096

    def saved(value):
        def _public(key, root=None):
            del root
            return value if key == "chat_ctx" else ""

        monkeypatch.setattr("core.secrets.public_value", _public)
        budget.clear_cache()

    saved("3000")
    monkeypatch.setenv("ECHE_CHAT_CTX", "8192")
    budget.clear_cache()
    assert budget.chat_ctx() == 3000

    saved("2047")
    assert budget.chat_ctx() == 2048
    saved("9000")
    assert budget.chat_ctx() == 8192
    saved("abc")
    assert budget.chat_ctx() == 4096
    saved("8192")
    assert budget.chat_ctx() == 8192

    monkeypatch.setattr("core.secrets.public_value", lambda key, root=None: "")
    for raw, expect in (
        ("2047", 2048),
        ("2048", 2048),
        ("4096", 4096),
        ("8192", 8192),
        ("9000", 8192),
        ("abc", 4096),
        ("", 4096),
    ):
        monkeypatch.setenv("ECHE_CHAT_CTX", raw)
        budget.clear_cache()
        assert budget.chat_ctx() == expect


def test_est_tokens_and_ratio_bounds(isolated):
    assert budget.est_tokens("") == 0
    assert budget.est_tokens("abcd") == 2
    assert budget.est_tokens("x" * 32) == 10
    assert budget.chars_per_token() == 3.2
    budget.observe(0, 10)
    budget.observe(10, 0)
    assert budget.chars_per_token() == 3.2
    budget.observe(45, 10)
    assert budget.chars_per_token() == 4.5
    budget.observe(1, 10**9)
    assert 2.5 <= budget.chars_per_token() <= 4.5
    assert budget.chars_for_tokens(10) >= 1
    assert budget.est_tokens("y" * budget.chars_for_tokens(10)) <= 10


def test_reply_tokens_clamp_to_quarter(isolated):
    assert budget.clamp_reply_tokens(64, ctx=4096) == 64
    assert budget.clamp_reply_tokens(8192, ctx=4096) == 1024
    assert budget.clamp_reply_tokens(100, ctx=2048) == 100
    assert budget.clamp_reply_tokens(9000, ctx=8192) == 2048
    assert budget.clamp_reply_tokens(1, ctx=2048) == 1


_GOLDEN = {
    2048: {
        "memory_chars": 1638,
        "summary_chars": 196,
        "episode_chars": 196,
        "recent_chars": 393,
        "message_chars": 131,
        "media_chars": 327,
        "file_chars": 163,
        "media_note_chars": 49,
        "history_chars": 573,
        "notes_chars": 196,
        "posted_chars": 1638,
        "latest_chars": 655,
        "topic_scan": 2,
        "summary_pin_chars": 300,
        "episode_store_chars": 300,
        "input_chars": 1638,
        "summary_target_tokens": 91,
        "reply_cap": 512,
    },
    4096: {
        "memory_chars": 8192,
        "summary_chars": 983,
        "episode_chars": 983,
        "recent_chars": 1966,
        "message_chars": 655,
        "media_chars": 1638,
        "file_chars": 819,
        "media_note_chars": 245,
        "history_chars": 2867,
        "notes_chars": 983,
        "posted_chars": 8192,
        "latest_chars": 3276,
        "topic_scan": 10,
        "summary_pin_chars": 983,
        "episode_store_chars": 983,
        "input_chars": 8192,
        "summary_target_tokens": 261,
        "reply_cap": 1024,
    },
    8192: {
        "memory_chars": 21299,
        "summary_chars": 2555,
        "episode_chars": 2555,
        "recent_chars": 5111,
        "message_chars": 1703,
        "media_chars": 4259,
        "file_chars": 2129,
        "media_note_chars": 638,
        "history_chars": 7454,
        "notes_chars": 2555,
        "posted_chars": 21299,
        "latest_chars": 8519,
        "topic_scan": 26,
        "summary_pin_chars": 1900,
        "episode_store_chars": 1900,
        "input_chars": 21299,
        "summary_target_tokens": 491,
        "reply_cap": 2048,
    },
}


def _live(ctx: int) -> dict:
    got = budget.current_budget(reply_tokens=64)
    assert got.ctx == ctx
    assert got.fixed_tokens == budget.DEFAULT_FIXED_TOKENS
    assert got.margin == budget.MARGIN
    assert got.fixed_tokens + got.reply_tokens + got.margin + got.available_tokens == ctx
    assert budget.est_tokens("x" * got.available_chars) <= got.available_tokens
    return {
        "memory_chars": budget.memory_chars(),
        "summary_chars": budget.summary_chars(),
        "episode_chars": budget.episode_chars(),
        "recent_chars": got.recent_chars,
        "message_chars": budget.message_chars(),
        "media_chars": budget.media_chars(),
        "file_chars": budget.file_chars(),
        "media_note_chars": budget.media_note_chars(),
        "history_chars": got.history_chars,
        "notes_chars": budget.notes_chars(),
        "posted_chars": budget.posted_chars(),
        "latest_chars": got.latest_chars,
        "topic_scan": budget.topic_scan(),
        "summary_pin_chars": budget.summary_pin_chars(),
        "episode_store_chars": budget.episode_store_chars(),
        "input_chars": budget.input_chars(),
        "summary_target_tokens": budget.summary_target_tokens(),
        "reply_cap": budget.clamp_reply_tokens(10**6, ctx=ctx),
    }


@pytest.mark.parametrize("ctx", (2048, 4096, 8192))
def test_share_table(isolated, monkeypatch, ctx):
    monkeypatch.setattr(budget, "chat_ctx", lambda: ctx)
    first = _live(ctx)
    second = _live(ctx)
    assert first == second == _GOLDEN[ctx]
    assert budget.fold_every() == 8
    assert budget.fold_after_turns() == 25
    assert budget.recent_row_ceiling() == 12


def test_8192_meets_old_defaults_and_4096_fits(isolated, monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 8192)
    wide = budget.current_budget(reply_tokens=64)
    assert wide.memory_chars >= 3500
    assert wide.summary_chars >= 600
    assert wide.episode_chars >= 600
    assert wide.media_chars >= 1600
    assert wide.file_chars >= 1000
    assert wide.media_note_chars >= 500
    assert wide.notes_chars >= 2000
    assert wide.message_chars >= 700
    assert wide.topic_scan >= 8
    assert wide.summary_pin_chars >= 1900
    assert wide.episode_store_chars >= 1900
    assert budget.recent_row_ceiling() >= 3
    turns = [{"role": "user", "content": "hi"} for _ in range(20)]
    assert len(budget.history_rows(turns)) == 20

    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    mid = budget.current_budget(reply_tokens=64)
    assert mid.fixed_tokens + mid.reply_tokens + mid.margin + mid.available_tokens == 4096
    assert budget.est_tokens("m" * mid.memory_chars) + mid.reply_tokens + mid.margin <= 4096


def test_fit_user_turn_keeps_latest_when_reply_eats_the_window(isolated, monkeypatch):
    # Live 2026-11-30: a 1024-token thinking reservation plus a large fixed
    # estimate left 0 user-turn chars, so history and the latest message were
    # dropped and the model replied only from the system prompt.
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    latest = "Did you see what I just said about the build?"
    header = "=== MOST RECENT MESSAGE ==="
    # Same shape as the live clip: 3104 chars of memory/history + latest.
    prefix = "old channel lines and memory\n"
    body = prefix + ("x" * (3104 - len(prefix) - len(header) - len(latest) - 2))
    prompt = f"{body}\n{header}\n{latest}"
    assert len(prompt) == 3104
    # 4096 - 3008 - 1024 - 64 = 0 if the reservation is not shrunk.
    out = budget.fit_user_turn(prompt, fixed_tokens=3008, reply_tokens=1024)
    assert out
    assert latest in out
    assert header in out
    assert len(out) < len(prompt)


def test_fit_user_turn_keeps_latest_when_fixed_fills_the_window(isolated, monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    latest = "Stay with this question even if the system is huge."
    prompt = f"history that cannot fit\n=== MOST RECENT MESSAGE ===\n{latest}"
    # 4096 - 4032 - 64 margin = 0 even with no reply reserved.
    out = budget.fit_user_turn(prompt, fixed_tokens=4032, reply_tokens=1024)
    assert out
    assert out != ""
    # The start of the latest block is kept, even if the line is clipped.
    assert "MOST RECENT MESSAGE" in out or latest[:10] in out


def test_fit_user_turn_unchanged_when_there_is_room(isolated, monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    prompt = "=== MOST RECENT MESSAGE ===\nhello there"
    out = budget.fit_user_turn(prompt, fixed_tokens=200, reply_tokens=64)
    assert out == prompt
