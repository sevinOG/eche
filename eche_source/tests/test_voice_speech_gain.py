"""Speech gain, soft limiting and default music ducking."""

from __future__ import annotations

import asyncio
import math
import audioop
import struct
from types import SimpleNamespace

import pytest

from voice import PCM_FRAME_BYTES
from voice.mixer import ATTACK_FRAMES, RELEASE_FRAMES, MixingAudioSource
from voice.session import VoiceSession
from voice.speech_gain import SPEECH_CEILING, amplify_speech, speech_gain

SAMPLES = PCM_FRAME_BYTES // 2


@pytest.fixture(autouse=True)
def _default_gain(monkeypatch):
    monkeypatch.delenv("ECHE_VOICE_SPEECH_GAIN", raising=False)


def pcm(values):
    return struct.pack(f"<{len(values)}h", *values)


def values(data):
    return list(struct.unpack(f"<{len(data) // 2}h", data))


def tone(amplitude):
    return pcm([int(amplitude * math.sin(2 * math.pi * i / 48)) for i in range(SAMPLES)])


def constant(value, frames=1):
    return struct.pack("<h", value) * (SAMPLES * frames)


class Music:
    def __init__(self, value):
        self.value = value

    def is_opus(self):
        return False

    def read(self):
        return constant(self.value)

    def cleanup(self):
        pass


def mixed(speech):
    async def run():
        mixer = MixingAudioSource()
        mixer.play_speech(speech)
        out = []
        while True:
            frame = mixer.read()
            if not frame:
                break
            out.append(frame)
        return b"".join(out)
    return asyncio.run(run())


def direct(speech):
    captured = bytearray()

    class VC:
        def is_connected(self):
            return True

        def is_playing(self):
            return False

        def play(self, source, after=None):
            while True:
                frame = source.read()
                if not frame:
                    break
                captured.extend(frame)
            after(None)

    session = SimpleNamespace(mixer=None, voice_client=VC())

    async def run():
        return await VoiceSession._play_pcm(session, speech)

    result = asyncio.run(run())
    assert result.startswith("path=direct elapsed_s=")
    return bytes(captured)


@pytest.mark.parametrize("play", [mixed, direct])
def test_speech_gain_increases_rms_on_both_paths(play):
    quiet = tone(8000)
    out = play(quiet)
    assert audioop.rms(out, 2) == pytest.approx(audioop.rms(quiet, 2) * 1.6, rel=0.002)

    loud = tone(28000)
    limited = play(loud)
    assert audioop.rms(limited, 2) > audioop.rms(loud, 2) * 1.05
    assert audioop.max(limited, 2) <= SPEECH_CEILING
    assert mixed(loud) == direct(loud)


@pytest.mark.parametrize("gain", ["1.6", "3.0"])
@pytest.mark.parametrize("play", [mixed, direct])
def test_loud_speech_is_soft_limited_without_wrapping(monkeypatch, gain, play):
    monkeypatch.setenv("ECHE_VOICE_SPEECH_GAIN", gain)
    ramp = [-32768, -30000, -20000, -1000, 0, 1000, 20000, 30000, 32767]
    speech = pcm((ramp * SAMPLES)[:SAMPLES])
    original = values(speech)
    out = values(play(speech))
    assert len(out) == len(original)
    assert max(abs(v) for v in out) <= SPEECH_CEILING
    for before, after in zip(original, out):
        if before == 0:
            assert after == 0
        else:
            assert (after > 0) == (before > 0)
    pairs = dict(zip(ramp, out[:len(ramp)]))
    ordered = [pairs[v] for v in ramp]
    assert ordered == sorted(ordered)
    # The limiter preserves the waveform's sign and pushes moderate samples up.
    assert pairs[20000] > 20000
    assert pairs[-20000] < -20000


@pytest.mark.parametrize("setting,expected", [
    (None, 1.6),
    ("2.0", 2.0),
    ("0.5", 0.5),
    ("3", 3.0),
    ("0.1", 0.5),
    ("-4", 0.5),
    ("9", 3.0),
    ("", 1.6),
    ("loud", 1.6),
    ("nan", 1.6),
    ("inf", 1.6),
])
def test_env_override_and_clamp(monkeypatch, setting, expected):
    if setting is not None:
        monkeypatch.setenv("ECHE_VOICE_SPEECH_GAIN", setting)
    assert speech_gain() == expected
    speech = constant(2000)
    for play in (mixed, direct):
        assert values(play(speech))[0] == pytest.approx(2000 * expected, abs=1)


def test_unity_silence_and_odd_length(monkeypatch):
    assert amplify_speech(b"") == b""
    assert amplify_speech(constant(0)) == constant(0)
    assert len(amplify_speech(tone(28000) + b"\x01")) == PCM_FRAME_BYTES + 1
    speech = tone(28000)
    monkeypatch.setenv("ECHE_VOICE_SPEECH_GAIN", "1")
    assert amplify_speech(speech) == speech


@pytest.mark.parametrize("configured,expected", [(None, 0.18), (0.4, 0.4)])
def test_duck_level_applies_and_restores_music(configured, expected):
    async def run():
        kwargs = {} if configured is None else {"duck_level": configured}
        mixer = MixingAudioSource(Music(20000), **kwargs)
        assert values(mixer.read())[0] == 20000
        mixer.play_speech(constant(0, ATTACK_FRAMES + 1))
        speaking = [values(mixer.read())[0] for _ in range(ATTACK_FRAMES + 1)]
        assert speaking[-1] == pytest.approx(20000 * expected, abs=1)
        released = [values(mixer.read())[0] for _ in range(RELEASE_FRAMES)]
        assert released[-1] == 20000

    asyncio.run(run())
