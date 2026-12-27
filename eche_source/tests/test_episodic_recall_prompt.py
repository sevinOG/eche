"""Episodic recall framing, relevance floor, cap, and prompt section order.

Mocks only: no Discord, no model, no network.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from core import builder, ctx_budget, episodic as ep
from core import personal_recent as pr

GUILD = 4242
DAY = 86400.0

BACKGROUND = (
    "=== BACKGROUND MEMORY (retrieved automatically; often not relevant — "
    "use only if the latest message needs it, never recite it) ==="
)
RECENT = "=== RECENT CONVERSATION (live, in order) ==="
UNTIMED = builder._UNTIMED_HEADER
LATEST = "=== MOST RECENT MESSAGE ==="


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    os.makedirs(tmp_path / "config", exist_ok=True)
    ctx_budget.clear_state()
    yield tmp_path
    ctx_budget.clear_state()


def _rec(rid, days_ago, salience, topics, participants=(1,), channel=10, now=None, summary=None):
    now = time.time() if now is None else now
    end = now - days_ago * DAY
    return {
        "id": rid,
        "level": 0,
        "guild": GUILD,
        "channel": channel,
        "start": ep._iso(end - 600),
        "end": ep._iso(end),
        "participants": list(participants),
        "labels": {f"P{i + 1}": p for i, p in enumerate(participants)},
        "turns": 4,
        "summary": summary or f"P1 talked about {' and '.join(topics)}.",
        "outcome": "resolved",
        "tone": "calm",
        "topics": list(topics),
        "salience": salience,
        "related": [],
        "sources": [],
    }


def test_prompt_section_order_and_background_framing():
    episode = "- yesterday here: this person talked about music."
    out = builder.render_memory_prompt(
        "today",
        "- Likes tea.",
        ["sam: hey"],
        "- I promised a song.",
        ["Eche: on it"],
        episode,
        f"{LATEST}\nsam:\nplay something",
    )
    assert BACKGROUND in out
    assert UNTIMED in out
    assert "never recite it" in out
    assert "often not relevant" in out
    assert "This server:" not in out
    assert out.index("Today:") < out.index(BACKGROUND)
    assert out.index(BACKGROUND) < out.index("About this person:")
    assert out.index("About this person:") < out.index("Your own past outputs")
    assert out.index("Your own past outputs") < out.index("Past episodes on this server:")
    assert out.index("Past episodes on this server:") < out.index(episode)
    assert out.index(episode) < out.index(UNTIMED)
    assert out.index(UNTIMED) < out.index("Recent messages from them:")
    assert out.index("Your own recent replies") < out.index(LATEST)
    assert "Timestamps were not available" in out


def test_empty_episode_omits_the_past_episodes_block():
    out = builder.render_memory_prompt(
        "today",
        "none",
        [],
        "none",
        [],
        "",
        f"{LATEST}\nsam:\nhi",
    )
    assert BACKGROUND in out
    assert "Past episodes on this server:" not in out
    assert RECENT not in out


def test_standing_sits_between_recent_and_latest():
    standing = "=== STANDING INSTRUCTIONS ===\n- call them captain"
    out = builder.render_memory_prompt(
        "today",
        "none",
        ["hello"],
        "none",
        ["hi"],
        "",
        f"{LATEST}\nsam:\nhey",
        standing=standing,
    )
    assert out.index(UNTIMED) < out.index("=== STANDING INSTRUCTIONS ===")
    assert out.index("=== STANDING INSTRUCTIONS ===") < out.index(LATEST)


def test_chrono_list_is_one_named_exchange():
    out = builder.render_memory_prompt(
        "today",
        "none",
        ["ignored user"],
        "none",
        ["ignored bot"],
        "",
        f"{LATEST}\nsam:\nnext",
        recent_chrono=["sam: first", "Eche: second", "sam: third"],
    )
    assert RECENT in out
    assert "sam: first\nEche: second\nsam: third" in out
    assert "Recent messages from them:" not in out
    assert "Timestamps were not available" not in out
    assert out.index("sam: first") < out.index("Eche: second") < out.index("sam: third")


def test_record_note_stays_on_chrono_tool_lines():
    out = builder.render_memory_prompt(
        "today",
        "none",
        [],
        "none",
        [],
        "",
        f"{LATEST}\nsam:\nthanks",
        recent_chrono=["Eche: [I used watch_video] a clip of rain."],
    )
    assert "[I used watch_video]" in out
    assert "Never write one yourself" in out


def test_recent_header_is_what_fit_keeps():
    out = builder.fit_memory_prompt(
        "today",
        "x" * 3000,
        ["older user line"],
        "y" * 3000,
        ["older bot line"],
        "- old episode about pasta",
        f"{LATEST}\nsam:\nhi",
        limit=900,
    )
    assert len(out) <= 900
    assert UNTIMED in out
    assert LATEST in out
    assert "older user line" in out or "older bot line" in out
    assert builder._recent_at(out) == out.index(UNTIMED)


def test_recall_requires_overlap_or_score_floor(isolated):
    now = time.time()
    ep.write_records(
        GUILD,
        [
            _rec("cook", 1, 0.9, ["cooking", "pasta"], participants=(9,), now=now),
            _rec("music", 2, 0.4, ["music", "volume"], participants=(9,), channel=10, now=now),
            _rec("weather", 0, 1.0, ["weather"], participants=(9,), channel=10, now=now),
        ],
    )
    text = ep.recall(GUILD, speaker_id=9, channel_id=10, message="the music volume is too low", now=now)
    assert "music and volume" in text
    assert "cooking" not in text
    assert "weather" not in text
    assert text.count("\n") + 1 <= ep.recall_cap()


def test_recall_injects_nothing_when_nothing_passes(isolated):
    now = time.time()
    ep.write_records(
        GUILD,
        [
            _rec("cook", 1, 0.3, ["cooking"], participants=(5,), now=now),
            _rec("weather", 1, 0.2, ["weather"], participants=(5,), now=now),
        ],
    )
    assert ep.recall(GUILD, speaker_id=9, channel_id=10, message="hello there", now=now) == ""
    prompt = builder.render_memory_prompt(
        "today", "none", [], "none", [], "", f"{LATEST}\nsam:\nhello there"
    )
    assert "Past episodes on this server:" not in prompt


def test_recall_cap_and_threshold_are_configurable(isolated, monkeypatch):
    now = time.time()
    rows = [
        _rec(f"m{i}", 1, 0.5, ["music", f"track{i}"], participants=(9,), now=now)
        for i in range(5)
    ]
    ep.write_records(GUILD, rows)
    monkeypatch.setenv("ECHE_EPISODE_RECALL_CAP", "2")
    text = ep.recall(GUILD, 9, 10, "music please", now=now)
    assert len([line for line in text.splitlines() if line.strip()]) == 2

    # No overlap: default floor drops a fresh high-salience episode.
    ep.write_records(GUILD, [_rec("hot", 0, 1.0, ["weather"], participants=(9,), channel=10, now=now)])
    assert ep.recall(GUILD, 9, 10, "hello there", now=now) == ""
    # Lowering the floor lets a high score through even without overlap.
    monkeypatch.setenv("ECHE_EPISODE_RECALL_MIN_SCORE", "0.5")
    kept = ep.recall(GUILD, 9, 10, "hello there", now=now)
    assert "weather" in kept


def test_defaults_for_floor_and_cap(isolated):
    assert ep.recall_min_score() == 1.45
    assert ep.recall_cap() == 3
    assert ep.RECALL_MIN_SCORE == 1.45
    assert ep.RECALL_CAP == 3


def test_build_prompt_interleaves_when_timestamps_exist(isolated, monkeypatch):
    pr.push(5, "user", "first question")
    time.sleep(0.01)
    pr.push(5, "bot", "first answer")
    time.sleep(0.01)
    pr.push(5, "user", "second question")

    async def user_ctx(bot, user_id, username):
        del bot, user_id, username
        return "likes tea", []

    async def bot_ctx(bot, user_id, username):
        del bot, user_id, username
        return "promised a song", []

    async def recall(bot, guild_id, speaker_id=None, channel_id=None, message=""):
        del bot, guild_id, speaker_id, channel_id, message
        return "- yesterday: this person talked about tea."

    monkeypatch.setattr(builder, "load_user_context", user_ctx)
    monkeypatch.setattr(builder, "load_bot_context", bot_ctx)
    monkeypatch.setattr(ep, "recall_for_prompt", recall)

    import asyncio

    prompt = asyncio.run(
        builder.build_prompt(
            SimpleNamespace(),
            SimpleNamespace(id=1),
            5,
            "sam",
            "what tea",
            server_id=GUILD,
            channel_id=3,
        )
    )
    assert BACKGROUND in prompt
    assert "Past episodes on this server:" in prompt
    assert "this person talked about tea." in prompt
    assert RECENT in prompt
    recent = prompt[prompt.index(RECENT) : prompt.index(LATEST)]
    assert "sam: first question" in recent
    assert "Eche: first answer" in recent
    assert "sam: second question" in recent
    assert recent.index("sam: first question") < recent.index("Eche: first answer")
    assert recent.index("Eche: first answer") < recent.index("sam: second question")
    assert "Recent messages from them:" not in recent
    assert prompt.index(BACKGROUND) < prompt.index(RECENT) < prompt.index(LATEST)


def test_build_prompt_omits_episode_block_when_recall_is_empty(isolated, monkeypatch):
    async def user_ctx(bot, user_id, username):
        del bot, user_id, username
        return "none", []

    async def bot_ctx(bot, user_id, username):
        del bot, user_id, username
        return "none", []

    async def recall(bot, guild_id, speaker_id=None, channel_id=None, message=""):
        del bot, guild_id, speaker_id, channel_id, message
        return ""

    monkeypatch.setattr(builder, "load_user_context", user_ctx)
    monkeypatch.setattr(builder, "load_bot_context", bot_ctx)
    monkeypatch.setattr(ep, "recall_for_prompt", recall)

    import asyncio

    prompt = asyncio.run(
        builder.build_prompt(
            SimpleNamespace(),
            SimpleNamespace(id=1),
            5,
            "sam",
            "hello",
            server_id=GUILD,
            channel_id=3,
        )
    )
    assert BACKGROUND in prompt
    assert "Past episodes on this server:" not in prompt
