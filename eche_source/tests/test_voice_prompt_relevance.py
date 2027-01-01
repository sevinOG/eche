"""Voice turns are laid out like text turns, so Eche answers the latest speech."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice.context_store import VoiceContextStore  # noqa: E402
from voice.session import (  # noqa: E402
    VoiceManager,
    _VOICE_EARLIER_CHARS,
    _VOICE_RECENT_CHARS,
    _VOICE_RECENT_LINES,
    _VOICE_SYSTEM_HINT,
)
from voice.turns import Utterance  # noqa: E402

GUILD = 77


def _utt(name, text, uid=1):
    return Utterance(speaker_id=uid, speaker_name=name, text=text, confidence=0.9,
                     no_speech_prob=0.0, duration_s=1.0, ts=1.0, addressed=True)


def _manager(store):
    bot = MagicMock()
    bot.user = SimpleNamespace(id=999)
    return VoiceManager(bot, context_store=store)


def _store_with(events, replies=()):
    store = VoiceContextStore()
    store._state(GUILD)  # create the guild state
    t = 1.0
    for kind, name, text in events:
        if kind == "r":
            store.add_reply(GUILD, text, t)
        else:
            store.add_utterance(GUILD, 1, name, text, t)
        t += 1.0
    return store


def test_latest_speech_is_under_most_recent_message_header():
    store = _store_with([])
    mgr = _manager(store)
    prompt, uid = mgr._voice_prompt(GUILD, (_utt("Sam", "Eche what time is it", 42),))
    assert prompt.startswith("=== MOST RECENT MESSAGE ===\n")
    assert prompt.endswith("Sam: Eche what time is it")
    assert uid == 42
    assert "Latest speech:" not in prompt
    assert "Recent voice channel context:" not in prompt


def test_multi_speaker_labels_kept_and_latest_not_duplicated():
    store = _store_with([
        ("u", "Ana", "did anyone watch the game"),
        ("u", "Sam", "Eche tell a joke"),
        ("u", "Ana", "Eche make it a short one"),
    ])
    mgr = _manager(store)
    turn = (_utt("Sam", "Eche tell a joke"), _utt("Ana", "Eche make it a short one"))
    prompt, _ = mgr._voice_prompt(GUILD, turn)
    latest = prompt.split("=== MOST RECENT MESSAGE ===\n", 1)[1]
    assert latest == "Sam: Eche tell a joke\nAna: Eche make it a short one"
    before = prompt.split("=== MOST RECENT MESSAGE ===", 1)[0]
    assert "Ana: did anyone watch the game" in before
    assert "Eche tell a joke" not in before
    assert "make it a short one" not in before
    assert "=== RECENT CONVERSATION" in before


def test_recent_context_is_capped():
    events = [("u", "Bob", f"older line number {i} about pizza toppings") for i in range(12)]
    store = _store_with(events)
    mgr = _manager(store)
    store.add_utterance(GUILD, 1, "Sam", "Eche how are you", 99.0)
    prompt, _ = mgr._voice_prompt(GUILD, (_utt("Sam", "Eche how are you"),))
    before = prompt.split("=== MOST RECENT MESSAGE ===", 1)[0]
    recent = [ln for ln in before.splitlines() if ln.startswith("Bob:")]
    assert 0 < len(recent) <= _VOICE_RECENT_LINES
    assert sum(len(ln) + 1 for ln in recent) <= _VOICE_RECENT_CHARS
    assert "older line number 11" in before  # newest kept
    assert "older line number 0" not in before  # oldest dropped


def test_earlier_summary_only_when_relevant():
    store = _store_with([])
    state = store._state(GUILD)
    state.summary = "Alice said the volcano trip was amazing; Bob said the lava was orange"
    mgr = _manager(store)

    unrelated, _ = mgr._voice_prompt(GUILD, (_utt("Sam", "Eche what is two plus two"),))
    assert "volcano" not in unrelated
    assert "BACKGROUND MEMORY" not in unrelated

    related, _ = mgr._voice_prompt(GUILD, (_utt("Sam", "Eche remember the volcano trip"),))
    assert "BACKGROUND MEMORY" in related
    assert "volcano trip was amazing" in related
    assert related.index("BACKGROUND MEMORY") < related.index("=== MOST RECENT MESSAGE ===")
    bg = related.split("\n", 2)[1]
    assert len(bg) <= _VOICE_EARLIER_CHARS


def test_voice_hint_says_answer_only_latest_and_keeps_spoken_rules():
    hint = _VOICE_SYSTEM_HINT
    assert "Respond only to the latest addressed utterance" in hint
    assert "MOST RECENT MESSAGE" in hint
    assert "Do not recap" in hint
    assert "unless the speaker asks" in hint
    assert "1 or 2 short" in hint
    assert "markdown" in hint and "emojis" in hint and "links" in hint


def test_voice_system_message_reuses_text_persona_and_rules():
    from core.client import chat_messages
    from core.personality import get_personality_prompt

    store = _store_with([("u", "Ana", "random chatter about weather")])
    mgr = _manager(store)
    prompt, uid = mgr._voice_prompt(GUILD, (_utt("Sam", "Eche how are you"),))
    voice_msgs = chat_messages(prompt, tools=None, extra_system=_VOICE_SYSTEM_HINT,
                               include_tool_note=True, concise=True, job=None)
    text_msgs = chat_messages("=== MOST RECENT MESSAGE ===\nSam:\nhi", tools=None,
                              include_tool_note=True, concise=True, job=None)
    v_sys = voice_msgs[0]["content"]
    t_sys = text_msgs[0]["content"]
    persona = get_personality_prompt().strip()
    if persona:
        assert persona in v_sys
    assert "Answer the message under MOST RECENT MESSAGE." in v_sys
    assert "do not bring up their earlier requests" in v_sys
    # Every text-path system paragraph is also in the voice system message.
    for para in t_sys.split("\n\n"):
        assert para in v_sys
    assert "Respond only to the latest addressed utterance" in v_sys


def test_stream_prepare_uses_same_system_rules():
    from voice.llm_stream import _prepare

    store = _store_with([])
    mgr = _manager(store)
    prompt, uid = mgr._voice_prompt(GUILD, (_utt("Sam", "Eche how are you"),))
    messages = _prepare(prompt, uid, 160, _VOICE_SYSTEM_HINT)[0]
    assert "Answer the message under MOST RECENT MESSAGE." in messages[0]["content"]
    assert "Respond only to the latest addressed utterance" in messages[0]["content"]
    assert "=== MOST RECENT MESSAGE ===" in messages[-1]["content"]


def test_default_voice_model_is_main():
    from voice.context_store import VoiceSettings, normalize_settings

    assert VoiceSettings().voice_model == "main"
    assert normalize_settings({}).voice_model == "main"
    assert normalize_settings({"voice_model": "fast"}).voice_model == "fast"
