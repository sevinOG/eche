"""Voice "play" did not start music (live 2027-01-01 00:31 ET).

- bare "play" after the wake name was not a direct music command, so it went
  to the model (mode=stream, or tools_none), which said "already playing";
- ?play with no args asked vc.is_playing(), which is true while the mixer
  plays Eche's speech, so it answered "Already playing." with no music;
- ?play <song> only queued when the playing flag was stale.
Mocks only; nothing is fetched or played on Discord.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import discord

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from cogs.music import music as M  # noqa: E402
from voice import voice_music as vm  # noqa: E402
from voice import voice_tools as vt  # noqa: E402
from voice.mixer import MixingAudioSource  # noqa: E402
from voice import PCM_FRAME_BYTES  # noqa: E402

FRAME = b"\x10\x00" * (PCM_FRAME_BYTES // 2)


# --- matcher -------------------------------------------------------------

def test_bare_play_is_direct_despite_wake_name_and_punctuation():
    lines = [
        "play", "Play!", "play.", "play music", "start the music", "resume",
        "Ecchi Play!", "Ecchi. Play.", "Ecchi, play!", "Eche play", "Ecchi, play music.",
        "Eche, start the music!", "Ecchi, resume.", "Ecchi play the music",
        "startup lights or something. Ecchi Play!",
        "startup lights or something Ecchi Play!",
        "startup lights or something\nEcchi Play!",
        "what time is it. Ecchi, resume!",
    ]
    for line in lines:
        m = vm.music_intent(line)
        assert m.matched and m.direct and m.action in ("play", "resume"), (line, m)
        assert vt.gate(line).fired, line
    assert vm.music_intent("Ecchi, resume.").action == "resume"


def test_named_play_still_uses_tool_path_and_other_lines_do_not_match():
    m = vm.music_intent("Ecchi, play despacito")
    assert m.action == "play" and not m.direct and m.query == "despacito"
    for line in ("let's play a game", "can you play", "Ecchi play a game", "hey how are you"):
        assert not vm.music_intent(line).matched, line
    # An earlier clause that is not addressed must not turn into a command.
    assert not vm.music_intent("play. Ecchi what time is it").matched


# --- player with the mixer attached ---------------------------------------

class Frames(discord.AudioSource):
    def __init__(self, *a, **k):
        self.reads = 0

    def read(self):
        self.reads += 1
        return FRAME if self.reads <= 500 else b""


class FakeVC:
    def __init__(self, source, playing):
        self.source = source
        self.playing = playing
        self.paused = False
        self.guild = SimpleNamespace(id=42)

    def is_playing(self):
        return self.playing and not self.paused

    def is_paused(self):
        return self.paused

    def is_connected(self):
        return True

    def play(self, source, after=None):
        self.source = source
        self.playing = True

    def resume(self):
        self.paused = False


def _cog(vc):
    cog = M.Music(SimpleNamespace(loop=asyncio.get_event_loop()))
    cog.vc = vc
    cog.queue_loaded = True
    cog.update_queue_message = mock.AsyncMock()
    cog.send_now_playing = mock.AsyncMock()
    cog._resolve_ffmpeg = mock.AsyncMock(return_value="/usr/bin/ffmpeg")
    cog.extract_audio_url = lambda q, r=False: ({"title": "Song A", "uploader": "x"}, "http://x")
    return cog


def _ctx():
    return SimpleNamespace(
        send=mock.AsyncMock(), guild=SimpleNamespace(id=42), channel=None,
        author=SimpleNamespace(voice=SimpleNamespace(channel=object())),
    )


def _patches():
    return (
        mock.patch.object(M, "yt_dlp", object()),
        mock.patch("core.announce.announce_tool_use", mock.AsyncMock()),
        mock.patch.object(M, "open_track", lambda info: ("pipe", SimpleNamespace(), info)),
        mock.patch.object(discord, "FFmpegPCMAudio", Frames),
    )


def _music_audible(mixer):
    state = mixer.music_state()
    frames = [mixer.read() for _ in range(3)]
    return state["has_music"] and not state["ended"] and any(f.strip(b"\x00") for f in frames)


def _run_play(speech, query=None, stale=False, queued=True):
    async def go():
        mixer = MixingAudioSource()
        vc = FakeVC(mixer, speech != "none")
        mixer._voice_client = vc
        if speech == "playing":
            mixer.play_speech(FRAME * 30)
        cog = _cog(vc)
        if queued:
            cog.queue = [{"title": "Song A", "url": "a"}]
        if stale:
            cog.playing = True
            cog.current = {"title": "old", "url": "old"}
        ctx = _ctx()
        ps = _patches()
        for p in ps:
            p.start()
        try:
            if query:
                await M.Music.play.callback(cog, ctx, query=query)
            else:
                await M.Music.play.callback(cog, ctx)
        finally:
            for p in ps:
                p.stop()
        return [c.args[0] for c in ctx.send.await_args_list], _music_audible(mixer), vc.source is mixer
    return asyncio.run(go())


def test_play_no_args_starts_queue_while_speech_plays_on_mixer():
    sent, audible, attached = _run_play("playing")
    assert "Already playing." not in sent
    assert audible and attached


def test_play_no_args_starts_queue_after_speech_finished():
    sent, audible, attached = _run_play("finished")
    assert "Already playing." not in sent
    assert audible and attached


def test_play_query_starts_while_speech_plays_on_mixer():
    sent, audible, attached = _run_play("playing", query="despacito")
    assert audible and attached


def test_play_query_with_stale_playing_flag_starts_music():
    sent, audible, attached = _run_play("finished", query="despacito", stale=True)
    assert audible and attached
    assert not any(str(s).startswith("Added") for s in sent)


def test_play_no_args_empty_queue_says_empty():
    sent, audible, attached = _run_play("playing", queued=False)
    assert sent == ["Queue is empty."]
    assert not audible


def test_play_no_args_while_music_really_plays_says_already():
    async def go():
        mixer = MixingAudioSource()
        vc = FakeVC(mixer, True)
        mixer._voice_client = vc
        mixer.set_music(Frames())
        cog = _cog(vc)
        cog.current = {"title": "live"}
        cog.playing = True
        ctx = _ctx()
        ps = _patches()
        for p in ps:
            p.start()
        try:
            await M.Music.play.callback(cog, ctx)
        finally:
            for p in ps:
                p.stop()
        return [c.args[0] for c in ctx.send.await_args_list]
    assert asyncio.run(go()) == ["Already playing."]


def test_music_start_log(capsys):
    _run_play("playing")
    out = capsys.readouterr().out
    assert "music start guild=42 title=Song A path=mixer" in out


def test_voice_resume_when_not_paused_starts_queue():
    async def go():
        mixer = MixingAudioSource()
        vc = FakeVC(mixer, True)
        mixer._voice_client = vc
        cog = _cog(vc)
        cog.queue = [{"title": "Song A", "url": "a"}]
        member = SimpleNamespace(id=424242, bot=False, voice=SimpleNamespace(channel=object()))
        session = SimpleNamespace(
            manager=SimpleNamespace(bot=SimpleNamespace(get_cog=lambda n: cog if n == "Music" else None)),
            voice_client=vc, voice_channel=object(), guild_id=42,
        )
        ps = _patches()
        for p in ps:
            p.start()
        try:
            with mock.patch.object(vm, "_allowed", mock.AsyncMock(return_value=True)):
                result = await vm.run_music(session, "resume", member, SimpleNamespace(id=42), None)
        finally:
            for p in ps:
                p.stop()
        return result, _music_audible(mixer)
    result, audible = asyncio.run(go())
    assert audible, result
