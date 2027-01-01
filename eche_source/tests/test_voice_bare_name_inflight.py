"""A command spoken after a bare name, while Eche answers the bare name."""
from __future__ import annotations

import pytest

from voice import voice_music as vm
from voice import voice_tools as vt
from voice.stt import Transcript
from voice.turns import TurnConfig, TurnCoordinator, is_bare_wake_name


def _t(text, confidence=0.8):
    return Transcript(text=text, confidence=confidence, no_speech_prob=0.01, language="en", duration_s=1.5)


def _start_bare_name_reply(coord, name="Echelon!", speaker=1):
    first = coord.on_transcript(speaker, "Sam", _t(name), now=0.0)
    assert (first.action, first.reason) == ("buffer", "debouncing")
    started = coord.flush_ready(now=0.5)
    assert started.action == "respond"
    coord.mark_generation_started(speaker_id=speaker, now=0.5, utterances=started.utterances)
    return started


@pytest.mark.parametrize("name", ["Echelon!", "ECHELON!", "Robot?", "Robot", "Etch-a-lon!", "Etch a lon!", "Etch-a-long!"])
def test_split_and_nickname_bare_names(name):
    assert is_bare_wake_name(name), name


@pytest.mark.parametrize("text", ["Etch a lon play song", "the bot", "etch a sketch", "a lot", "your robot"])
def test_not_bare_names(text):
    assert not is_bare_wake_name(text), text


@pytest.mark.parametrize("barge", ["never", "addressed_clear"])
def test_command_replaces_unspoken_bare_name_reply(barge):
    coord = TurnCoordinator(TurnConfig(addressing="name", barge_in=barge))
    _start_bare_name_reply(coord)
    decision = coord.on_transcript(1, "Sam", _t("Play Googoo Lagoon by Dr. Gabba."), now=4.0)
    assert decision.action == "barge_in", decision
    utt = decision.utterances[-1]
    assert utt.addressed and utt.followup_to_name
    said = vm.named_clauses_text(decision.utterances)
    music = vt.gate(said).music
    assert music is not None and music.action == "play"
    assert "Googoo Lagoon" in music.query


def test_other_speaker_does_not_replace_bare_name_reply():
    coord = TurnCoordinator(TurnConfig(addressing="name", barge_in="never"))
    _start_bare_name_reply(coord)
    decision = coord.on_transcript(2, "Alex", _t("Play Googoo Lagoon."), now=3.0)
    assert (decision.action, decision.reason) == ("buffer", "in_flight_queued")


def test_followup_after_window_does_not_replace():
    coord = TurnCoordinator(TurnConfig(addressing="name", barge_in="never"))
    _start_bare_name_reply(coord)
    decision = coord.on_transcript(1, "Sam", _t("Play Googoo Lagoon."), now=9.0)
    assert (decision.action, decision.reason) == ("buffer", "in_flight_queued")
    assert not decision.utterances[-1].followup_to_name


def test_command_after_reply_started_playing_is_answered_next_with_name():
    coord = TurnCoordinator(TurnConfig(addressing="name", barge_in="never"))
    _start_bare_name_reply(coord, "Robot?")
    coord.note_reply_audio_started()
    decision = coord.on_transcript(1, "Sam", _t("I need you to draw Oegrest Princess Fiona."), now=5.0)
    assert (decision.action, decision.reason) == ("buffer", "in_flight_queued")
    assert decision.utterances[-1].followup_to_name
    coord.mark_generation_finished(spoke=True, speaker_id=1, now=10.0)
    nxt = coord.flush_ready(now=11.0)
    assert nxt.action == "respond"
    said = vm.named_clauses_text(nxt.utterances)
    assert "asset" in vt.gate(said).tools


def test_question_turn_is_not_replaced_by_followup():
    coord = TurnCoordinator(TurnConfig(addressing="name", barge_in="never"))
    coord.on_transcript(1, "Sam", _t("Robot, what is the Grinch?"), now=0.0)
    started = coord.flush_ready(now=0.5)
    coord.mark_generation_started(speaker_id=1, now=0.5, utterances=started.utterances)
    decision = coord.on_transcript(1, "Sam", _t("and who is Cindy Lou?"), now=2.0)
    assert (decision.action, decision.reason) == ("buffer", "in_flight_queued")


def test_followup_prefix_only_on_first_clause():
    from dataclasses import replace
    from tests.test_voice_music_volume import _utt

    u = replace(_utt("Play Googoo Lagoon, my Dr. Dev."), followup_to_name=True)
    said = vm.named_clauses_text([u])
    assert said.count("Eche,") == 1, said
    music = vt.gate(said).music
    assert music is not None and music.action == "play"
