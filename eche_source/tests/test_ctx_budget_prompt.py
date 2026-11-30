# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""One fake turn fits the window and keeps the safety footer."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

from core import builder, client, ctx_budget, episodic, personal_recent
from core.safety import USER_GUARD, chat_footer, message_text, prepare_llm_messages


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    ctx_budget.clear_state()
    yield
    ctx_budget.clear_state()


def _joined(messages) -> str:
    return "\n".join(message_text(row) for row in messages)


async def _turn(monkeypatch, ctx: int, user_text: str, media_note: str, rows: list[str], summary: str, episode: str):
    monkeypatch.setattr(ctx_budget, "chat_ctx", lambda: ctx)

    async def user_ctx(bot, user_id, username):
        del bot, user_id, username
        return summary, []

    async def bot_ctx(bot, user_id, username):
        del bot, user_id, username
        return summary, []

    async def recall(bot, guild_id, speaker_id=None, channel_id=None, message=""):
        del bot, guild_id, speaker_id, channel_id, message
        return episode

    monkeypatch.setattr(builder, "load_user_context", user_ctx)
    monkeypatch.setattr(builder, "load_bot_context", bot_ctx)
    monkeypatch.setattr(episodic, "recall_for_prompt", recall)
    monkeypatch.setattr(personal_recent, "prompt_lines", lambda uid, side: list(rows))
    prompt = await builder.build_prompt(
        SimpleNamespace(),
        SimpleNamespace(id=1),
        5,
        "sam",
        user_text,
        media_note=media_note,
        server_id=9,
        channel_id=3,
    )
    messages = client.chat_messages(prompt, job="channel", reply_tokens=64)
    prepared = prepare_llm_messages(messages)
    return prompt, messages, prepared


def test_fake_turn_fits_at_4096_and_keeps_the_footer(isolated, monkeypatch):
    rows = [f"recent {i} " + ("y" * 180) for i in range(12)]
    summary = "Long memory. " + ("m" * 2500)
    episode = "Server episode. " + ("e" * 1800)
    prompt, messages, prepared = asyncio.run(
        _turn(
            monkeypatch,
            4096,
            "USERTOKEN " + ("z" * 8000),
            "ATTACHNOTE " + ("a" * 1500),
            rows,
            summary,
            episode,
        )
    )
    footer = chat_footer()
    assert prepared[0]["content"] == footer
    assert prepared[-1]["content"] == footer
    assert message_text(prepared[2]) == USER_GUARD or USER_GUARD in _joined(prepared)
    assert prepared[1]["content"] == messages[0]["content"]
    assert messages[0]["content"] == prepared[1]["content"]
    user = messages[1]["content"]
    assert "USERTOKEN" in user
    assert ctx_budget.CLIP_MARKER in user
    assert "=== MOST RECENT MESSAGE ===" in prompt
    got = ctx_budget.current_budget(reply_tokens=64)
    assert ctx_budget.est_tokens(_joined(prepared)) + got.reply_tokens + got.margin <= 4096
    assert footer in prepared[0]["content"]
    assert len(prepared[0]["content"]) == len(footer)


def test_fake_turn_at_8192_keeps_old_default_amounts(isolated, monkeypatch):
    summary = "Summary kept. " + ("s" * 560)
    assert len(summary) >= 570
    episode = "Episode kept. " + ("p" * 560)
    rows = [f"row{i} short" for i in range(12)]
    note = "NOTE500 " + ("n" * 492)
    assert len(note) >= 500
    prompt, messages, prepared = asyncio.run(
        _turn(monkeypatch, 8192, "hello from the desktop test", note, rows, summary, episode)
    )
    assert summary in prompt
    assert episode in prompt
    for row in rows:
        assert row in prompt
    assert "NOTE500" in prompt
    footer = chat_footer()
    assert prepared[0]["content"] == footer
    assert prepared[-1]["content"] == footer
    got = ctx_budget.current_budget(reply_tokens=64)
    assert ctx_budget.est_tokens(_joined(prepared)) + got.reply_tokens + got.margin <= 8192
    assert messages[1]["content"] == prompt or "hello from the desktop test" in messages[1]["content"]
