"""Music queue stalls while the voice mixer is attached (live 2027-01-01 00:14 ET).

With voice chat on (or off but staying in the channel for music) the mixer is
the voice client's source. Two stalls:
- a song already playing when voice was turned on was not wrapped, so its end
  was only seen when the mixer itself stopped, which Eche's speech holds off;
- play_next refused to start the next song while vc.is_playing(), which is
  also true while the mixer plays speech.
Mocks only; nothing is fetched or played on Discord.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import discord

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from cogs.music import music as M  # noqa: E402
from voice.mixer import MixingAudioSource, attach_or_wrap  # noqa: E402
from voice import PCM_FRAME_BYTES  # noqa: E402

FRAME = b"\x10\x00" * (PCM_FRAME_BYTES // 2)


class Frames(discord.AudioSource):
    def __init__(self, n):
        self.n = n
        self.reads = 0
        self.cleaned = False

    def read(self):
        self.reads += 1
        if self.reads > self.n:
            return b""
        return FRAME

    def cleanup(self):
        self.cleaned = True


class FakeVC:
    """Voice client whose is_playing() can be held True (mixer playing speech)."""

    def __init__(self, source=None, playing=False):
        self.source = source
        self.playing = playing
        self.guild = SimpleNamespace(id=42)
        self.played = []
        self._player = None

    def is_playing(self):
        return self.playing

    def is_paused(self):
        return False

    def is_connected(self):
        return True

    def play(self, source, after=None):
        self.played.append(source)
        self.source = source
        self.playing = True

    def stop(self):
        self.playing = False


def make_cog(vc):
    cog = M.Music(SimpleNamespace(loop=None))
    cog.vc = vc
    cog.update_queue_message = mock.AsyncMock()
    cog._start_current = mock.AsyncMock()
    return cog


def ctx():
    return SimpleNamespace(send=mock.AsyncMock(), guild=SimpleNamespace(id=42))


def mixer_with(music=None, ended=False):
    mixer = MixingAudioSource()
    if music is not None:
        mixer.set_music(music)
        if ended:
            while mixer._music is not None and not mixer._music_ended:
                # drain without letting the idle EOF clear anything
                mixer._take_music_frame_locked()
    return mixer


def test_play_next_advances_when_mixer_music_ended_but_speech_keeps_vc_playing():
    music = Frames(2)
    mixer = mixer_with(music, ended=True)
    assert mixer.music_state()["ended"]
    vc = FakeVC(mixer, playing=True)  # speech still playing on the mixer
    cog = make_cog(vc)
    first = {"title": "A"}
    cog.current = first
    cog.playing = True
    cog.queue = [{"title": "B"}]
    asyncio.run(cog.play_next(ctx()))
    assert cog.current == {"title": "B"}
    cog._start_current.assert_awaited_once()


def test_play_next_still_waits_while_mixer_music_is_playing():
    mixer = mixer_with(Frames(50))
    vc = FakeVC(mixer, playing=True)
    cog = make_cog(vc)
    cog.current = {"title": "A"}
    cog.queue = [{"title": "B"}]
    asyncio.run(cog.play_next(ctx()))
    assert cog.current == {"title": "A"}
    assert len(cog.queue) == 1


def test_play_next_voice_off_keeps_old_is_playing_guard():
    vc = FakeVC(Frames(5), playing=True)
    cog = make_cog(vc)
    cog.current = {"title": "A"}
    cog.queue = [{"title": "B"}]
    asyncio.run(cog.play_next(ctx()))
    assert cog.current == {"title": "A"}


def test_track_playing_before_voice_on_reports_end_while_speech_plays():
    """Voice turned on mid-song: the wrapped track must report its own end."""
    fired = []
    song = Frames(3)
    player = SimpleNamespace(source=song, after=lambda err: fired.append(err))
    vc = FakeVC(song, playing=True)
    vc._player = player
    # attach_or_wrap reads vc.source and swaps it in place.
    mixer = attach_or_wrap(vc)
    assert isinstance(vc.source, MixingAudioSource)
    assert player.after is None  # the player thread no longer owns the callback
    async def body():
        mixer.play_speech(FRAME * 400)  # Eche keeps talking after the song ends
        for _ in range(20):
            mixer.read()

    asyncio.run(body())
    assert fired == [None]
    # Mixer cleanup later must not fire it twice.
    mixer.cleanup()
    assert fired == [None]


def test_adopted_track_skip_reports_end_once():
    fired = []
    song = Frames(300)
    player = SimpleNamespace(source=song, after=lambda err: fired.append(err))
    vc = FakeVC(song, playing=True)
    vc._player = player
    mixer = attach_or_wrap(vc)
    mixer.read()
    mixer.set_music(None)  # ?skip
    assert fired == [None]


def test_after_callback_advances_once_and_logs(capsys):
    mixer = mixer_with(Frames(1), ended=True)
    vc = FakeVC(mixer, playing=True)
    cog = make_cog(vc)
    track = {"title": "A"}
    cog.current = track
    cog.queue = [{"title": "B"}, {"title": "C"}]

    async def body():
        await cog._advance(ctx(), track, 1, "eof")
        await cog._advance(ctx(), track, 1, "eof")  # duplicate end report

    asyncio.run(body())
    assert cog.current == {"title": "B"}
    assert [q["title"] for q in cog.queue] == ["C"]
    out = capsys.readouterr().out
    assert out.count("music advance guild=42 reason=eof next=B") == 1


def test_retry_of_same_entry_can_advance_again():
    vc = FakeVC(None, playing=False)
    cog = make_cog(vc)
    entry = {"title": "A"}
    cog.current = entry
    cog.queue = [{"title": "B"}]

    async def body():
        await cog._advance(ctx(), entry, 1, "error")
        # early failure re-queued the same entry and it played again (token 2)
        cog.current = entry
        cog.queue = [{"title": "B"}]
        vc.playing = False
        await cog._advance(ctx(), entry, 2, "eof")

    asyncio.run(body())
    assert cog.current == {"title": "B"}


def test_watchdog_advances_ended_track_with_queue():
    mixer = mixer_with(Frames(1), ended=True)
    vc = FakeVC(mixer, playing=True)
    cog = make_cog(vc)
    track = {"title": "A"}
    cog.current = track
    cog.playing = True
    cog.queue = [{"title": "B"}]
    cog._last_ctx = ctx()
    cog._playback_token = 7

    async def body():
        await cog._watchdog_check()  # first sighting: wait
        assert cog.current is track
        cog._stall_seen = (7, time.monotonic() - M.WATCHDOG_STALL_S - 1, "ended")
        await cog._watchdog_check()

    asyncio.run(body())
    assert cog.current == {"title": "B"}


def test_watchdog_leaves_playing_track_alone():
    mixer = mixer_with(Frames(1000))
    mixer.read()
    vc = FakeVC(mixer, playing=True)
    cog = make_cog(vc)
    track = {"title": "A"}
    cog.current = track
    cog.playing = True
    cog.queue = [{"title": "B"}]
    cog._last_ctx = ctx()
    cog._playback_token = 3
    cog._stall_seen = (3, time.monotonic() - 60, "ended")
    asyncio.run(cog._watchdog_check())
    assert cog.current is track


def test_watchdog_voice_off_stopped_player():
    vc = FakeVC(Frames(5), playing=False)
    cog = make_cog(vc)
    track = {"title": "A"}
    cog.current = track
    cog.playing = True
    cog.queue = [{"title": "B"}]
    cog._last_ctx = ctx()
    cog._playback_token = 5

    async def body():
        await cog._watchdog_check()
        cog._stall_seen = (5, time.monotonic() - M.WATCHDOG_STALL_S - 1, "stopped")
        await cog._watchdog_check()

    asyncio.run(body())
    assert cog.current == {"title": "B"}
