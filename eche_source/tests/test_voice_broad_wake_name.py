"""Broader voice wake-name matching and commands following a bare name."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from tests import test_voice_name_only_tools as gated
from voice import voice_music as vm
from voice import voice_tools as vt
from voice.stt import Transcript
from voice.turns import TurnConfig, TurnCoordinator, is_addressed_to_bot


def _t(text, confidence=0.95):
    return Transcript(text=text, confidence=confidence, no_speech_prob=0.01, language="en", duration_s=1.5)


def _run(utterances, mode="name"):
    items = iter(utterances)
    with patch.object(gated, "_utt", lambda _text: next(items)):
        return gated._turn([u.text for u in utterances], mode)


@pytest.mark.parametrize(
    "text",
    [
        "Etch",
        "Ech, give us a name that's easy to pronounce. He is born.",
        "Ech",
        "Ech!",
        "give us a name Ech",
        "no idea hey Ech",
        "Etch.y",
        "Ettie!",
        "Echeheh!",
        "Ecchi!",
        "Eche!",
        "Eche",
        "Ecchi, play violent lullaby by young leads.",
    ],
)
def test_logged_names_are_addressed(text):
    assert is_addressed_to_bot(text)
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    decision = coord.on_transcript(1, "Sam", _t(text), now=1.0)
    assert decision.action == "buffer"
    assert decision.reason == "debouncing"
    assert decision.utterances[0].addressed


@pytest.mark.parametrize(
    "name",
    ["Ech", "Etch", "Etchy", "Etch.y", "Et-chy", "Ettie", "Etty", "Echeh", "Echeheh", "Eshay", "Esh"],
)
def test_extended_spellings_in_direct_address_positions(name):
    for text in (name, f"{name}, play some music", f"what do you think {name}?", f"Hey {name} play some music", f"No way. {name}!"):
        assert is_addressed_to_bot(text), text


@pytest.mark.parametrize(
    "text",
    [
        "Each of us...",
        "Each of us should pick a song",
        "Each",
        "No. Each one is different",
        "Hey each of you",
        "Echo that",
        "Echo",
        "Echo, what time is it?",
        "etc",
        "etc.",
        "Itch",
        "Itch, that's annoying",
        "Ash",
        "Ash, are you there?",
        "EH, OK.",
        "etch a sketch",
        "Did Ettie just call you Zatsu?",
        "I was talking about Etch yesterday",
        "Eddy Vedder is playing tonight",
        "Eddie Vedder is playing tonight",
        "I went with Eddie",
        "this sweater is itchy",
        "Ecchi's turn",
        "Eche's turn".replace("Eche", "Ettie"),
    ],
)
def test_real_words_and_third_person_are_not_addressed(text):
    assert not is_addressed_to_bot(text), text
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    decision = coord.on_transcript(1, "Sam", _t(text), now=1.0)
    assert decision.action == "ignore", decision


@pytest.mark.parametrize("name", ["Eche", "Eche!", "Ecchi!", "Etch", "Ech", "Etch.y", "Ettie!", "Echeheh!"])
@pytest.mark.parametrize("flush_first", [False, True])
def test_bare_name_addresses_same_speakers_next_segment(name, flush_first):
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    first = coord.on_transcript(1, "Sam", _t(name), now=1.0)
    assert (first.action, first.reason) == ("buffer", "debouncing")
    initial = coord.flush_ready(now=1.5) if flush_first else None
    if initial is not None:
        assert initial.action == "respond"
        # The bot may still be answering the bare name when the command arrives.
        coord.mark_generation_started(speaker_id=1, now=1.5)
        coord.mark_generation_finished(spoke=True, speaker_id=1, now=2.0)

    other = coord.on_transcript(2, "Alex", _t("skip this"), now=2.1)
    assert not other.utterances[0].addressed

    second = coord.on_transcript(1, "Sam", _t("Play in abundance by future."), now=3.0)
    utt = second.utterances[-1]
    assert utt.addressed
    assert utt.followup_to_name
    assert second.action != "ignore"

    gated_text = vm.named_clauses_text([utt])
    assert "Play in abundance by future." in gated_text
    music = vt.gate(gated_text).music
    assert music is not None and music.action == "play"
    assert music.query == "in abundance by future"

    third = coord.on_transcript(1, "Sam", _t("and another thing"), now=3.2)
    assert not third.utterances[-1].addressed


@pytest.mark.parametrize("delay, expected", [(8.0, True), (8.01, False), (12.0, False)])
def test_bare_name_window_lasts_eight_seconds(delay, expected):
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    coord.on_transcript(1, "Sam", _t("Etch.y"), now=0.0)
    coord.flush_ready(now=0.5)
    decision = coord.on_transcript(1, "Sam", _t("skip this"), now=delay)
    assert decision.utterances[0].addressed is expected


@pytest.mark.parametrize(
    "first",
    ["Ecchi, what do you want for name to be?", "Echo", "Each", "Itch", "EH, OK.", "Actually I think that's wrong"],
)
def test_other_segments_do_not_open_bare_name_window(first):
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    coord.on_transcript(1, "Sam", _t(first), now=1.0)
    coord.flush_ready(now=1.5)
    decision = coord.on_transcript(1, "Sam", _t("skip this"), now=2.0)
    assert not decision.utterances[0].addressed


def test_unintelligible_segment_does_not_consume_window_and_reset_clears_it():
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    coord.on_transcript(1, "Sam", _t("Ettie!"), now=1.0)
    assert coord.on_transcript(1, "Sam", _t("mumble", confidence=0.1), now=1.2).action == "ignore"
    assert coord.on_transcript(1, "Sam", _t("skip this"), now=2.0).utterances[0].addressed

    coord.reset()
    coord.on_transcript(1, "Sam", _t("Ettie!"), now=3.0)
    coord.reset()
    assert not coord.on_transcript(1, "Sam", _t("skip this"), now=4.0).utterances[0].addressed


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
@pytest.mark.parametrize("name", ["Eche", "Etch.y", "Ettie!", "Echeheh!", "Ech"])
@pytest.mark.parametrize(
    "command, action",
    [
        ("Play in abundance by future.", None),
        ("Play", "play"),
        ("skip this", "skip"),
        ("search for the weather in Boston", None),
    ],
)
def test_cross_segment_command_reaches_music_and_tools(mode, name, command, action):
    coord = TurnCoordinator(TurnConfig(addressing=mode))
    coord.on_transcript(1, "Sam", _t(name), now=1.0)
    first = coord.flush_ready(now=1.5).utterances[0]
    second = coord.on_transcript(1, "Sam", _t(command), now=3.0).utterances[0]

    for batch in ([second], [first, second]):
        ran, offered = _run(batch, mode)
        if action:
            assert ran == [action], (mode, name, command, ran)
        else:
            assert ran == []
            assert any(offered), (mode, name, command, offered)

    # Only the one following segment is addressed.
    third = coord.on_transcript(1, "Sam", _t("skip this"), now=3.5).utterances[0]
    assert not third.addressed
    if mode == "name":
        assert _run([third], mode)[0] == []


@pytest.mark.parametrize("mode", ["name", "auto", "always"])
@pytest.mark.parametrize("name", ["Ech", "Etch", "Etch.y", "Ettie", "Echeheh"])
def test_extended_alias_with_command_in_same_segment(mode, name):
    coord = TurnCoordinator(TurnConfig(addressing=mode))
    direct = coord.on_transcript(1, "Sam", _t(f"{name} play"), now=1.0).utterances[0]
    assert direct.addressed
    assert _run([direct], mode)[0] == ["play"]

    coord.reset()
    song = coord.on_transcript(1, "Sam", _t(f"{name}, play violent lullaby by young leads."), now=2.0).utterances[0]
    assert any(_run([song], mode)[1])


def test_name_only_does_not_run_another_speakers_command():
    coord = TurnCoordinator(TurnConfig(addressing="name"))
    first = coord.on_transcript(1, "Sam", _t("Etch.y"), now=1.0).utterances[0]
    other = coord.on_transcript(2, "Alex", _t("skip this"), now=1.1).utterances[0]
    assert _run([first, other], "name")[0] == []
