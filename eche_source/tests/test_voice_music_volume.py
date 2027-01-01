"""Voice music volume: "Eche, volume 5" sets only the music volume (1-10).

Direct music path, no model call. Speech gain and ducking are unchanged.
Mocks only; nothing is fetched or played on Discord.
"""
from __future__ import annotations

import array
import asyncio
import dataclasses
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import discord

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import music_volume as mv  # noqa: E402
from voice import voice_music as vm  # noqa: E402
from voice import voice_tools as vt  # noqa: E402
from voice import PCM_FRAME_BYTES  # noqa: E402
from voice.mixer import MixingAudioSource  # noqa: E402
from voice.speech_gain import DEFAULT_SPEECH_GAIN  # noqa: E402
from tests.test_voice_streaming import FakeMixer, _session, _tts  # noqa: E402
from tests.test_voice_tool_capabilities import _utt  # noqa: E402


def setup_function(_fn):
    mv.reset_all()


def teardown_function(_fn):
    mv.reset_all()


# --- phrases ---------------------------------------------------------------

SET_CASES = {
    "Eche volume 5": "5",
    "eche voluke 5": "5",
    "Ecchi, volume five.": "5",
    "Eche volume 1": "1",
    "Eche volume ten": "10",
    "Etch volume 7": "7",
    "bot volume 4": "4",
    "robot, volume six": "6",
    "Echelon, volume 2": "2",
    "volume 5, bot": "5",
    "volume three, robot": "3",
    "Eche, music volume 3": "3",
    "Eche set the volume to 7": "7",
    "Eche, volume to seven": "7",
    "Eche, set music volume to 8": "8",
    "Eche volume level 9": "9",
    "Actually, volume 6": "6",
    "Eche, volume 11": "11",
    "Eche, volume 0": "0",
}


def test_volume_phrases_are_direct_volume_commands():
    for line, want in SET_CASES.items():
        m = vm.music_intent(line)
        assert m.action == "volume" and m.direct and m.query == want, (line, m)
        assert vt.gate(line).fired, line


def test_volume_up_down_and_show():
    for line in ("Eche volume up", "Eche, turn the volume up", "bot, volume up", "Eche turn it up"):
        m = vm.music_intent(line)
        assert m.action == "volume" and m.query == "up", (line, m)
    for line in ("Eche volume down", "Eche, turn the volume down", "robot volume down", "Eche, lower the music volume"):
        m = vm.music_intent(line)
        assert m.action == "volume" and m.query == "down", (line, m)
    for line in ("Eche, what's the volume?", "Eche volume"):
        m = vm.music_intent(line)
        assert m.action == "volume" and m.query == "show", (line, m)


def test_other_lines_are_not_volume_commands():
    for line in (
        "Eche your voice volume is good",
        "Eche, your volume is too loud",
        "Eche skip",
        "Eche play despacito",
        "Eche, what time is it",
        "Eche volume for the song",
    ):
        assert vm.music_intent(line).action != "volume", line
    # Existing commands keep their meaning.
    assert vm.music_intent("Ecchi skip").action == "skip"
    assert vm.music_intent("Ecchi, play the next song").action == "skip"
    m = vm.music_intent("Ecchi, play despacito")
    assert m.action == "play" and not m.direct


# --- levels and gain -------------------------------------------------------

def test_gain_mapping_and_default():
    expected = {1: 0.01, 2: 0.04, 3: 0.09, 4: 0.16, 5: 0.25, 6: 0.36, 7: 0.49, 8: 0.64, 9: 0.81, 10: 1.0}
    for level, gain in expected.items():
        assert abs(mv.gain_for_level(level) - gain) < 1e-9, level
    assert mv.get_level(42) == 10
    assert mv.guild_gain(42) == 1.0
    assert DEFAULT_SPEECH_GAIN == 1.6
    assert MixingAudioSource.duck_level == 0.18


def test_levels_are_per_guild_and_clamped():
    mv.set_level(1, 3)
    mv.set_level(2, 8)
    assert mv.get_level(1) == 3 and mv.get_level(2) == 8 and mv.get_level(3) == 10
    assert mv.set_level(1, 99) == 10
    assert mv.set_level(1, -4) == 1


def _run(action_query, guild_id=42):
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        member = SimpleNamespace(id=424242, bot=False, voice=SimpleNamespace(channel=object()))
        mgr.bot.get_cog = lambda name: SimpleNamespace() if name == "Music" else None
        return await vm.run_music(sess, "volume", member, SimpleNamespace(id=guild_id), None, action_query)
    return asyncio.run(go())


def test_run_volume_sets_steps_and_reports():
    r = _run("5")
    assert r.ok and r.spoken == "Music volume set to 5."
    assert mv.get_level(42) == 5
    r = _run("up")
    assert r.spoken == "Music volume 6."
    r = _run("down")
    assert r.spoken == "Music volume 5."
    r = _run("show")
    assert r.spoken == "The music volume is 5 out of 10."
    r = _run("11")
    assert not r.ok and mv.get_level(42) == 5
    assert "1 to 10" in r.spoken
    _run("10")
    assert _run("up").spoken.startswith("The music is already at volume 10")
    _run("1")
    assert _run("down").spoken.startswith("The music is already at volume 1")
    # Another guild is unaffected.
    assert mv.get_level(7) == 10


# --- audio -----------------------------------------------------------------

class Tone(discord.AudioSource):
    def __init__(self, value=8000, frames=400):
        self.value = value
        self.left = frames

    def read(self):
        if self.left <= 0:
            return b""
        self.left -= 1
        return array.array("h", [self.value] * (PCM_FRAME_BYTES // 2)).tobytes()

    def is_opus(self):
        return False


def _peak(frame):
    return max(abs(v) for v in array.array("h", frame)) if frame else 0


def test_volume_wrapper_scales_music_and_follows_changes_mid_song():
    src = mv.MusicVolumeSource(Tone(), 42)
    assert _peak(src.read()) == 8000  # default level 10: unchanged
    mv.set_level(42, 5)
    assert abs(_peak(src.read()) - 2000) <= 1
    mv.set_level(42, 1)
    assert abs(_peak(src.read()) - 80) <= 1
    mv.set_level(7, 2)  # other guild
    assert abs(_peak(src.read()) - 80) <= 1


def test_volume_wrapper_passes_through_end_reporting():
    class After(Tone):
        reports_music_end = True

        def __init__(self):
            super().__init__()
            self.notified = []
            self._process = "proc"

        def notify_mixer_end(self, err=None):
            self.notified.append(err)

    inner = After()
    src = mv.MusicVolumeSource(inner, 42)
    assert src.reports_music_end and src._process == "proc"
    src.notify_mixer_end(None)
    assert inner.notified == [None]


def test_mixer_applies_volume_to_adopted_track_and_keeps_ducking_relative():
    mixer = MixingAudioSource()
    mixer._voice_client = SimpleNamespace(guild=SimpleNamespace(id=42))
    mixer.set_music(Tone(8000))  # adopted: no wrapper
    mv.set_level(42, 5)
    assert abs(_peak(mixer.read()) - 2000) <= 1
    # Speech: music ducks to 0.18 of the chosen music level.
    speech = array.array("h", [1000] * (PCM_FRAME_BYTES // 2 * 20)).tobytes()

    async def body():
        mixer.play_speech(speech)
        return [_peak(mixer.read()) for _ in range(12)]

    peaks = asyncio.run(body())
    ducked_music = min(peaks) - 1000 * DEFAULT_SPEECH_GAIN
    assert abs(ducked_music - 2000 * 0.18) <= 3, (peaks, ducked_music)


def test_mixer_does_not_scale_wrapped_track_twice():
    mixer = MixingAudioSource()
    mixer._voice_client = SimpleNamespace(guild=SimpleNamespace(id=42))
    mixer.set_music(mv.MusicVolumeSource(Tone(8000), 42))
    mv.set_level(42, 5)
    assert abs(_peak(mixer.read()) - 2000) <= 1


def test_speech_gain_is_not_changed_by_music_volume():
    from voice.speech_gain import speech_gain

    mv.set_level(42, 1)
    assert speech_gain() == DEFAULT_SPEECH_GAIN


# --- turns -----------------------------------------------------------------

def _turn(lines, addressing="name", guild_id=42, utts=None):
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        sess.guild_id = guild_id
        sess.coordinator.config = dataclasses.replace(sess.coordinator.config, addressing=addressing)
        tts = _tts()
        model_calls = []
        member = SimpleNamespace(id=424242, bot=False, voice=SimpleNamespace(channel=object()))

        def stream_reply(guild_id, utterances, **kw):
            model_calls.append(kw)
            raise AssertionError("model should not be called")

        with (
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(mgr, "stream_voice_reply", stream_reply),
            patch.object(mgr.bot, "get_cog", lambda name: SimpleNamespace() if name == "Music" else None),
            patch("voice.voice_tools.speaker_member", lambda session, sid: (SimpleNamespace(id=guild_id), member)),
        ):
            try:
                await sess._run_turn(utts if utts is not None else tuple(_utt(t) for t in lines), 1)
            except AssertionError:
                pass
        return list(tts.calls), model_calls
    return asyncio.run(go())


def test_volume_turn_is_direct_and_changes_only_music():
    spoken, model_calls = _turn(["Eche, voluke 5"])
    assert model_calls == []
    assert spoken == ["Music volume set to 5."], spoken
    assert mv.get_level(42) == 5


def test_name_only_volume_needs_the_name():
    _turn(["volume 3"])
    assert mv.get_level(42) == 10
    _turn(["the bot volume 3"])
    assert mv.get_level(42) == 10
    _turn(["Eche, what time is it.", "volume 3"])
    assert mv.get_level(42) == 10
    _turn(["volume 3, bot"])
    assert mv.get_level(42) == 3


def test_bare_name_followup_sets_volume():
    u1 = _utt("Eche")
    u2 = dataclasses.replace(_utt("volume 4"), followup_to_name=True)
    _turn([], utts=(u1, u2))
    assert mv.get_level(42) == 4
