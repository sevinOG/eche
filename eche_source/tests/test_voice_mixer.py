"""MixingAudioSource: ducking ramps, speech futures, clipping, music/speech-only."""

from __future__ import annotations

import array
import asyncio
import math
import struct

import discord

from voice import PCM_CHANNELS, PCM_FRAME_BYTES, PCM_SAMPLE_RATE
from voice.mixer import ATTACK_FRAMES, RELEASE_FRAMES, MixingAudioSource, attach_or_wrap
from voice.speech_gain import amplify_speech

SAMPLES_PER_FRAME = PCM_FRAME_BYTES // 2  # stereo int16


def _frames_of(pcm: bytes) -> int:
    return max(1, math.ceil(len(pcm) / PCM_FRAME_BYTES)) if pcm else 0


def sine_pcm(frames: int, *, freq: float = 440.0, amplitude: int = 12000, phase: float = 0.0) -> bytes:
    samples = array.array("h")
    total = frames * (PCM_SAMPLE_RATE // 50)
    for i in range(total):
        value = int(amplitude * math.sin(phase + 2.0 * math.pi * freq * (i / PCM_SAMPLE_RATE)))
        value = max(-32768, min(32767, value))
        samples.append(value)
        samples.append(value)
    return samples.tobytes()


def silence_pcm(frames: int) -> bytes:
    return b"\x00" * (frames * PCM_FRAME_BYTES)


def constant_pcm(frames: int, value: int) -> bytes:
    return struct.pack("<h", value) * (frames * SAMPLES_PER_FRAME)


def peak_abs(frame: bytes) -> int:
    samples = array.array("h")
    samples.frombytes(frame)
    return max(abs(s) for s in samples) if samples else 0


def mean_abs(frame: bytes) -> float:
    samples = array.array("h")
    samples.frombytes(frame)
    if not samples:
        return 0.0
    return sum(abs(s) for s in samples) / len(samples)


class BufferSource(discord.AudioSource):
    def __init__(self, pcm: bytes, *, opus: bool = False):
        self._pcm = pcm
        self._offset = 0
        self._opus = opus
        self.cleaned = False
        self.reads = 0

    def is_opus(self) -> bool:
        return self._opus

    def read(self) -> bytes:
        self.reads += 1
        if self._offset >= len(self._pcm):
            return b""
        chunk = self._pcm[self._offset : self._offset + PCM_FRAME_BYTES]
        self._offset += len(chunk)
        if len(chunk) < PCM_FRAME_BYTES:
            chunk = chunk + b"\x00" * (PCM_FRAME_BYTES - len(chunk))
        return chunk

    def cleanup(self) -> None:
        self.cleaned = True


class FakeVoiceClient:
    def __init__(self, source=None):
        self._source = source
        self.play_calls = 0
        self.stop_calls = 0
        self._playing = source is not None
        self._player = None if source is None else type("Player", (), {"source": source})()

    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, value):
        self._source = value
        if self._player is not None:
            self._player.source = value

    def is_connected(self):
        return True

    def is_playing(self):
        return self._playing

    def is_paused(self):
        return False

    def play(self, source, after=None):
        self.play_calls += 1
        self._source = source
        self._playing = True
        self._player = type("Player", (), {"source": source})()

    def stop(self):
        self.stop_calls += 1
        self._playing = False
        self._source = None


def test_music_only_passes_pcm_through():
    music_pcm = sine_pcm(5, amplitude=8000)
    music = BufferSource(music_pcm)
    mixer = MixingAudioSource(music)
    out = b"".join(mixer.read() for _ in range(5))
    assert out == music_pcm
    assert mixer.read() == b""
    assert mixer.is_opus() is False


def test_speech_only_plays_queued_pcm():
    speech = sine_pcm(3, freq=880.0, amplitude=9000)
    mixer = MixingAudioSource()

    async def body():
        fut = mixer.play_speech(speech)
        frames = [mixer.read() for _ in range(3)]
        await asyncio.wait_for(fut, 1)
        return frames

    frames = asyncio.run(body())
    assert b"".join(frames) == amplify_speech(speech)
    assert mixer.read() == b""


def test_speech_completion_resolves_future():
    mixer = MixingAudioSource(BufferSource(sine_pcm(8, amplitude=4000)))
    speech = silence_pcm(2)

    async def body():
        fut = mixer.play_speech(speech)
        assert not fut.done()
        mixer.read()
        assert not fut.done()
        mixer.read()
        await asyncio.wait_for(fut, 1)
        assert fut.done()
        assert fut.result() is None

    asyncio.run(body())


def test_queued_speech_futures_resolve_in_order():
    mixer = MixingAudioSource()
    first = silence_pcm(1)
    second = silence_pcm(2)

    async def body():
        fut1 = mixer.play_speech(first)
        fut2 = mixer.play_speech(second)
        mixer.read()
        await asyncio.wait_for(fut1, 1)
        assert not fut2.done()
        mixer.read()
        assert not fut2.done()
        mixer.read()
        await asyncio.wait_for(fut2, 1)

    asyncio.run(body())


def test_stop_speech_resolves_pending_futures():
    mixer = MixingAudioSource()

    async def body():
        fut = mixer.play_speech(silence_pcm(10))
        mixer.read()
        mixer.stop_speech()
        await asyncio.wait_for(fut, 1)
        # After stop, mixer with no music ends.
        assert mixer.read() == b""

    asyncio.run(body())


def test_ducking_ramps_attack_and_release():
    amplitude = 20000
    music = BufferSource(constant_pcm(ATTACK_FRAMES + RELEASE_FRAMES + 8, amplitude))
    mixer = MixingAudioSource(music, duck_level=0.25)

    before = mean_abs(mixer.read())
    assert before == amplitude

    async def body():
        fut = mixer.play_speech(silence_pcm(ATTACK_FRAMES + 2))
        attack_levels = [mean_abs(mixer.read()) for _ in range(ATTACK_FRAMES)]
        held = mean_abs(mixer.read())
        mixer.read()  # last speech frame
        await asyncio.wait_for(fut, 1)
        release_levels = [mean_abs(mixer.read()) for _ in range(RELEASE_FRAMES)]
        after = mean_abs(mixer.read())
        return attack_levels, held, release_levels, after

    attack_levels, held, release_levels, after = asyncio.run(body())

    assert attack_levels[0] < before
    assert attack_levels[-1] <= before * 0.25 + 1
    for earlier, later in zip(attack_levels, attack_levels[1:]):
        assert later <= earlier + 1e-6
    assert abs(held - amplitude * 0.25) <= 1

    assert release_levels[0] > held
    assert release_levels[-1] >= amplitude - 1
    for earlier, later in zip(release_levels, release_levels[1:]):
        assert later + 1e-6 >= earlier
    assert after == amplitude


def test_no_clipping_overflow():
    music = BufferSource(constant_pcm(4, 32767))
    mixer = MixingAudioSource(music, duck_level=1.0, attack_frames=1, release_frames=1)
    speech = constant_pcm(3, 32767)

    async def body():
        fut = mixer.play_speech(speech)
        frames = [mixer.read() for _ in range(3)]
        await asyncio.wait_for(fut, 1)
        return frames

    frames = asyncio.run(body())
    for frame in frames:
        samples = array.array("h")
        samples.frombytes(frame)
        assert all(-32768 <= s <= 32767 for s in samples)
        assert max(samples) == 32767
        # Without saturation this sum would wrap to a large negative int16.
        assert min(samples) >= 0

    music_neg = BufferSource(constant_pcm(3, -32768))
    mixer_neg = MixingAudioSource(music_neg, duck_level=1.0, attack_frames=1, release_frames=1)

    async def body_neg():
        fut = mixer_neg.play_speech(constant_pcm(2, -32768))
        frames = [mixer_neg.read() for _ in range(2)]
        await asyncio.wait_for(fut, 1)
        return frames

    for frame in asyncio.run(body_neg()):
        samples = array.array("h")
        samples.frombytes(frame)
        assert min(samples) == -32768
        assert max(samples) <= 0


def test_cleanup_passes_through_to_music():
    music = BufferSource(sine_pcm(2))
    mixer = MixingAudioSource(music)
    mixer.close()
    assert music.cleaned is True
    assert mixer.read() == b""


def test_attach_or_wrap_swaps_source_without_restart():
    music = BufferSource(sine_pcm(6, amplitude=5000))
    vc = FakeVoiceClient(music)
    mixer = attach_or_wrap(vc)
    assert isinstance(mixer, MixingAudioSource)
    assert vc.source is mixer
    assert vc.play_calls == 0
    assert vc.stop_calls == 0
    assert mixer.read() == music._pcm[:PCM_FRAME_BYTES]
    again = attach_or_wrap(vc)
    assert again is mixer


def test_attach_or_wrap_idle_starts_mixer_without_stop():
    vc = FakeVoiceClient()
    mixer = attach_or_wrap(vc)
    assert vc.source is mixer
    assert vc.play_calls == 1
    assert vc.stop_calls == 0
    # Idle mixer ends the player so is_playing can drop between tracks.
    assert mixer.read() == b""
    vc._playing = False
    music = BufferSource(sine_pcm(2, amplitude=3000))
    mixer.set_music(music)
    assert vc.play_calls == 2
    assert mixer.read() == music._pcm[:PCM_FRAME_BYTES]


def test_play_speech_restarts_idle_player():
    vc = FakeVoiceClient()
    mixer = attach_or_wrap(vc)
    vc._playing = False
    speech = sine_pcm(1, amplitude=2500)

    async def body():
        fut = mixer.play_speech(speech)
        frame = mixer.read()
        await asyncio.wait_for(fut, 1)
        return frame

    frame = asyncio.run(body())
    assert vc.play_calls == 2
    assert frame == amplify_speech(speech)


def test_attach_or_wrap_rejects_opus_passthrough():
    opus = BufferSource(b"\x00" * 16, opus=True)
    vc = FakeVoiceClient(opus)
    try:
        attach_or_wrap(vc)
    except TypeError as exc:
        assert "Opus" in str(exc)
    else:
        raise AssertionError("expected TypeError for Opus passthrough")
    assert vc.source is opus
    assert vc.play_calls == 0


def test_partial_speech_frame_is_padded():
    mixer = MixingAudioSource()
    pcm = sine_pcm(1)[:100]

    async def body():
        fut = mixer.play_speech(pcm)
        frame = mixer.read()
        await asyncio.wait_for(fut, 1)
        return frame

    frame = asyncio.run(body())
    assert len(frame) == PCM_FRAME_BYTES
    assert frame[:100] == amplify_speech(pcm)
    assert frame[100:] == b"\x00" * (PCM_FRAME_BYTES - 100)


def test_channels_constant_matches_discord_frames():
    assert PCM_FRAME_BYTES == 3840
    assert PCM_CHANNELS == 2
    assert _frames_of(silence_pcm(2)) == 2


class _PlayerClient:
    """Minimal stand-in for the client discord.py's AudioPlayer talks to."""

    def __init__(self):
        self.packets = 0
        self.loop = None
        self.client = self
        self.ws = self

    def speak(self, _state):
        return None  # the fake client has no event loop to schedule on

    def is_connected(self):
        return True

    def send_audio_packet(self, data, *, encode=True):
        self.packets += 1


class RealPlayerVoiceClient:
    """Voice client driven by discord.py's real AudioPlayer thread.

    Unlike FakeVoiceClient, the player calls ``source.cleanup()`` when the
    source returns EOF, exactly as it does on a live connection.
    """

    def __init__(self, source=None):
        from discord.player import AudioPlayer

        self._AudioPlayer = AudioPlayer
        self.inner = _PlayerClient()
        self._player = None
        self._source = source
        self.after_errors = []

    @property
    def source(self):
        return self._player.source if self._player is not None else self._source

    @source.setter
    def source(self, value):
        self._source = value
        if self._player is not None:
            self._player.set_source(value)

    def is_connected(self):
        return True

    def is_playing(self):
        return self._player is not None and self._player.is_playing()

    def is_paused(self):
        return self._player is not None and self._player.is_paused()

    def play(self, source, *, after=None):
        def _after(err):
            self.after_errors.append(err)
            if after is not None:
                after(err)

        self._source = source
        self._player = self._AudioPlayer(source, self.inner, after=_after)
        self._player.start()

    def stop(self):
        if self._player is not None:
            self._player.stop()


def _wait_until(pred, timeout=3.0):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_speech_plays_after_idle_mixer_player_exit():
    """Regression: the idle mixer EOFs right after attach, and discord.py then
    calls mixer.cleanup(). Speech queued later must still play in full."""
    import time

    vc = RealPlayerVoiceClient()
    mixer = attach_or_wrap(vc)
    assert _wait_until(lambda: not vc.is_playing())
    assert _wait_until(lambda: len(vc.after_errors) >= 1)
    assert mixer.playback_stats()["closed"] is False

    speech = sine_pcm(50, amplitude=3000)  # 1.0 s
    packets_before = vc.inner.packets

    async def body():
        t = time.monotonic()
        await asyncio.wait_for(mixer.play_speech(speech), 5)
        return time.monotonic() - t

    elapsed = asyncio.run(body())
    assert elapsed >= 0.9, elapsed
    assert vc.inner.packets - packets_before >= 50
    assert mixer.playback_stats()["speech_frames"] == 50
    assert vc.after_errors == [None] * len(vc.after_errors)


def test_music_after_idle_player_exit_still_plays():
    vc = RealPlayerVoiceClient()
    mixer = attach_or_wrap(vc)
    assert _wait_until(lambda: not vc.is_playing())
    music = BufferSource(sine_pcm(10, amplitude=3000))
    mixer.set_music(music)
    assert vc.is_playing()
    assert _wait_until(lambda: music.reads >= 10)


def test_player_cleanup_keeps_speech_queued_during_exit():
    mixer = MixingAudioSource()
    speech = sine_pcm(2, amplitude=2000)

    async def body():
        fut = mixer.play_speech(speech)
        mixer.cleanup()  # player thread exiting after an earlier idle EOF
        assert not fut.done()
        first = mixer.read()
        mixer.read()
        await asyncio.wait_for(fut, 1)
        return first

    assert asyncio.run(body()) == amplify_speech(speech)[:PCM_FRAME_BYTES]
