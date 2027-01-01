"""Leading "Actually" as a transcription of "Ecchi" while music is playing."""
from __future__ import annotations

import pytest

from tests.test_voice_name_only_tools import _turn
from voice import voice_music as vm
from voice.stt import Transcript
from voice.turns import TurnConfig, TurnCoordinator, Utterance, is_addressed_to_bot

LOGGED = [
    "Actually play Rock and Roll McDonalds.",
    "Actually, what tools can you use?",
    "Actually, why are you ignoring me?",
]
NEGATIVES = [
    "Actually I think that's wrong",
    "I actually like it",
    "Actually, we like to party by then",
    "Actually, I got two rolls",
    "I actually play guitar",
    "Can you actually play that song",
    "No actually, what tools can you use?",
    "We should actually skip this",
    "Actually",
    "Actually, I want you to play music",
    "Actually stop talking to him",
    "Actually playing games is fun",
]

COMMANDS = [
    "play", "skip", "next", "pause", "resume", "stop the music", "queue",
    "search", "look up", "google", "check", "kick", "ban", "mute", "timeout",
    "show", "draw", "make",
]
QUESTIONS = [
    "can you hear me?", "could you help?", "will you help?", "would you help?",
    "are you there?", "do you know this?", "did you hear that?",
    "why are you ignoring me?", "what can you do?", "what tools do you have?",
    "tell me a joke", "say hello", "what's the time?", "what’s the time?",
    "what is the time?",
]


def _u(text, speaker=1):
    return Utterance(speaker_id=speaker, speaker_name="Sam", text=text, confidence=0.9,
                     no_speech_prob=0.01, duration_s=1.5, ts=1.0,
                     addressed=is_addressed_to_bot(text))


def _transcript(text):
    return Transcript(text=text, confidence=0.95, no_speech_prob=0.01, language="en", duration_s=1.5)


@pytest.mark.parametrize("text", LOGGED)
def test_logged_actually_lines_are_addressed(text):
    assert is_addressed_to_bot(text)
    coord = TurnCoordinator(TurnConfig(addressing="name", debounce_s=0.0))
    decision = coord.on_transcript(1, "Sam", _transcript(text))
    assert decision.action == "respond"
    assert decision.utterances[0].addressed
    assert vm.named_clauses_text([_u(text)]) == text


@pytest.mark.parametrize("text", NEGATIVES)
def test_conversational_actually_is_not_addressed(text):
    assert not is_addressed_to_bot(text)
    coord = TurnCoordinator(TurnConfig(addressing="name", debounce_s=0.0))
    decision = coord.on_transcript(1, "Sam", _transcript(text))
    assert decision.action == "ignore"
    assert decision.reason == "not_addressed"
    assert vm.named_clauses_text([_u(text)]) == ""


@pytest.mark.parametrize("request_text", COMMANDS + QUESTIONS)
@pytest.mark.parametrize("prefix", ["Actually ", "Actually, ", "actually,", "No way. Actually, ", "No way\nActually "])
def test_leading_actually_with_directed_requests(prefix, request_text):
    assert is_addressed_to_bot(prefix + request_text)


@pytest.mark.parametrize("request_text", COMMANDS + QUESTIONS)
def test_mid_sentence_actually_never_addresses(request_text):
    assert not is_addressed_to_bot("I think actually " + request_text)


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
@pytest.mark.parametrize("text", LOGGED + NEGATIVES[:4])
def test_actually_matches_direct_address_in_every_mode(mode, text):
    results = []
    variants = (
        text.replace("Actually", "Eshii", 1),
        text,
    )
    if text in NEGATIVES:
        # Conversational use must behave like any other unnamed line.
        variants = (text.replace("Actually", "Well", 1).replace("actually", "really", 1), text)
    for line in variants:
        coord = TurnCoordinator(TurnConfig(addressing=mode, debounce_s=0.0))
        # Two speakers, so auto mode does not treat this as a one-on-one call.
        coord.on_transcript(2, "Alex", _transcript("unrelated chatter over here"), now=1.0)
        decision = coord.on_transcript(1, "Sam", _transcript(line), now=2.0)
        results.append((decision.action, any(u.addressed for u in decision.utterances)))
    assert results[0] == results[1], (mode, text, variants, results)


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
@pytest.mark.parametrize(
    "command, action",
    [
        ("play", "play"),
        ("skip", "skip"),
        ("next song", "skip"),
        ("pause", "pause"),
        ("resume", "resume"),
        ("stop the music", "stop"),
    ],
)
@pytest.mark.parametrize("sep", [" ", ", "])
def test_actually_runs_direct_music_like_other_aliases(mode, command, action, sep):
    expected = _turn([f"Ecchi{sep}{command}"], mode)
    actual = _turn([f"Actually{sep}{command}"], mode)
    assert actual == expected
    assert actual[0] == [action]


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
@pytest.mark.parametrize(
    "text",
    [
        "Actually play Rock and Roll McDonalds.",
        "Actually, play Rock and Roll McDonalds.",
        "Actually, search for the weather in Boston",
        "Actually, what tools can you use?",
    ],
)
def test_actually_offers_same_tools_as_other_aliases(mode, text):
    expected = _turn([text.replace("Actually", "Ecchi", 1)], mode)
    actual = _turn([text], mode)
    assert actual == expected
    if "what tools" not in text:
        assert any(actual[1]), actual


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
def test_latest_actually_clause_selects_the_music_command(mode):
    line = "Ecchi, what time is it. Actually, play."
    assert vm.named_clauses_text([_u(line)]) == "Ecchi, what time is it. Actually, play."
    assert vm.music_intent(line) == vm.music_intent("Ecchi, what time is it. Ecchi, play.")
    assert _turn([line], mode)[0] == ["play"]


def test_name_only_drops_commands_outside_the_actually_clause():
    assert _turn(["Actually, why are you ignoring me?", "skip this"], "name")[0] == []
    assert _turn(["Actually, why are you ignoring me? skip this"], "name")[0] == []
    assert _turn(["skip this, Actually, why are you ignoring me?"], "name")[0] == []
    assert vm.named_clauses_text(
        [_u("skip this, Actually, why are you ignoring me?")]
    ) == "Actually, why are you ignoring me?"
    for line in NEGATIVES[:4] + ["I actually want to pause the music"]:
        ran, offered = _turn([line], "name")
        assert ran == [], (line, ran)
        assert all(not o for o in offered), (line, offered)


def test_conversational_actually_does_not_override_earlier_music_command():
    line = "Ecchi skip. Actually I like this song."
    assert vm.addressed_clause(line) == "Ecchi skip."
    assert vm.music_intent(line).action == "skip"
