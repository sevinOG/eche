"""Voice wake words bot, robot and Echelon."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from tests import test_voice_name_only_tools as gated
from voice import voice_music as vm
from voice.stt import Transcript
from voice.turns import TurnConfig, TurnCoordinator, is_addressed_to_bot, is_bare_wake_name


def _t(text):
    return Transcript(text=text, confidence=0.95, no_speech_prob=0.01, language="en", duration_s=1.5)


def _run(utterances, mode="name"):
    items = iter(utterances)
    with patch.object(gated, "_utt", lambda _text: next(items)):
        return gated._turn([u.text for u in utterances], mode)


@pytest.mark.parametrize(
    "text",
    [
        "Bot!", "bot.", "Robot?", "Echelon,", "Echelin", "Eschelon", "Echolon",
        "BOT", "ROBOT!", "echelon", '"Robot"',
        "hey bot", "yo robot", "hey, bot play jazz",
        "bot, play X", "robot skip", "skip it, bot", "skip it bot",
        "what do you think robot?", "no thanks. Echelon play jazz",
        "alright; robot pause", "okay, Echelon, what time is it?",
        "Echelon can you hear me?", "bot, is this song playing?",
    ],
)
def test_nickname_direct_addresses(text):
    assert is_addressed_to_bot(text), text


@pytest.mark.parametrize(
    "text",
    [
        "your bot's demonic", "your bot’s demonic", "bot's voice is weird", "robot’s broken",
        "echelon's voice", "the bot is broken", "is the robot listening",
        "this bot", "that bot", "my bot", "music bot", "a robot", "bots", "robots",
        "hey music bot", "hey, the bot is broken", "I was talking about bot",
        "did the robot skip that song", "bot is broken", "robot was offline",
        "bot accounts are everywhere", "echelons", "the Echelon server",
        "botty", "bots!", "bat", "boty", "robbot", "robo", "b.o.t",
        "I think bot is asleep",
    ],
)
def test_nickname_third_person_possessives_and_nonmatches(text):
    assert not is_addressed_to_bot(text), text
    assert not is_bare_wake_name(text), text


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
@pytest.mark.parametrize(
    "text, action",
    [
        ("bot, play violent lullaby by young leads", None),
        ("robot skip", "skip"),
        ("skip it, bot", "skip"),
        ("skip it robot", "skip"),
        ("yo robot pause", "pause"),
        ("Echelin play", "play"),
        ("play, robot", "play"),
        ("Eschelon, search for the weather in Boston", None),
    ],
)
def test_nicknames_reach_music_and_tools(mode, text, action):
    coord = TurnCoordinator(TurnConfig(addressing=mode))
    utt = coord.on_transcript(1, "Sam", _t(text), now=1.0).utterances[0]
    assert utt.addressed
    ran, offered = _run([utt], mode)
    if action:
        assert ran == [action], (text, vm.named_clauses_text([utt]), ran)
    else:
        assert any(offered), (text, vm.named_clauses_text([utt]), offered)


@pytest.mark.parametrize("name", ["Bot!", "bot.", "Robot?", "Echelon,", "Echelin", "Eschelon", "Echolon"])
@pytest.mark.parametrize("mode", ["name", "auto", "always"])
def test_bare_nickname_opens_followup_window(name, mode):
    coord = TurnCoordinator(TurnConfig(addressing=mode))
    first = coord.on_transcript(1, "Sam", _t(name), now=1.0)
    assert (first.action, first.reason) == ("buffer", "debouncing")
    coord.flush_ready(now=1.5)
    other = coord.on_transcript(2, "Alex", _t("pause"), now=2.0).utterances[0]
    assert not other.addressed
    second = coord.on_transcript(1, "Sam", _t("play"), now=9.0).utterances[0]
    assert second.addressed and second.followup_to_name
    assert _run([second], mode)[0] == ["play"]

    coord.reset()
    coord.on_transcript(1, "Sam", _t(name), now=1.0)
    coord.flush_ready(now=1.5)
    late = coord.on_transcript(1, "Sam", _t("skip this"), now=9.1).utterances[0]
    assert not late.addressed


@pytest.mark.parametrize(
    "text",
    ["the bot is broken", "skip this, music bot", "bot's skipping", "your bot's demonic",
     "Bot, what time is it? skip this", "skip this. The robot is broken"],
)
def test_name_only_does_not_run_unaddressed_nickname_commands(text):
    assert gated._turn([text], "name")[0] == []


def test_voice_prompt_keeps_name_eche_and_explains_nicknames():
    from core.personality import DEFAULT_PERSONALITY
    from voice.session import _VOICE_SYSTEM_HINT
    from voice.voice_tools import capabilities_line

    assert "You are Eche" in DEFAULT_PERSONALITY
    assert "Your name is Eche" in _VOICE_SYSTEM_HINT
    assert "bot, robot, or Echelon" in _VOICE_SYSTEM_HINT
    assert "Your tools:" in capabilities_line(set())
