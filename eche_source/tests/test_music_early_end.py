"""Songs ending early when the media stream resets mid-song (live 2027-01-01
00:42-00:50 ET: "music-after-playback outcome=error stderr='TransportError:
Connection broken: ConnectionResetError(10054 ..." then "music advance ...
reason=eof").

The audio is fetched in Python by yt-dlp (YtdlStream) and piped into ffmpeg's
stdin. These tests check that a mid-stream reset resumes at the current byte,
that a track cut off well before its duration is restarted at its position,
and that once the restarts run out the queue advances with reason=error.
Mocks only; nothing is fetched or played on Discord.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from cogs.music import music as M  # noqa: E402
from voice.mixer import MixingAudioSource  # noqa: E402

FRAME = b"\x10\x00" * 960  # 20 ms of 48 kHz stereo s16
RESET = "TransportError: Connection broken: ConnectionResetError(10054, An existing connection was forcibly closed by the remote host)"


# ---------------------------------------------------------------- stream level
class _Resp:
    def __init__(self, data, status=206, fail_after=None, exc=None, headers=None):
        self.data, self.pos, self.status, self.headers = data, 0, status, headers or {}
        self.fail_after, self.exc = fail_after, exc

    def read(self, n):
        if self.fail_after is not None and self.pos >= self.fail_after:
            raise self.exc
        end = self.pos + n
        if self.fail_after is not None:
            end = min(end, self.fail_after)
        out = self.data[self.pos:end]
        self.pos += len(out)
        return out

    def close(self):
        pass


class _HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP Error {status}")
        self.status, self.reason = status, "err"


PAYLOAD = bytes(range(256)) * 400  # 102,400 bytes


def _drain(stream):
    out = b""
    while True:
        data = stream.read(8192)
        if not data:
            return out
        out += data


def _range(headers):
    a, b = headers["Range"].split("=")[1].split("-")
    return int(a), int(b)


def test_reset_mid_stream_continues_with_206():
    calls = []

    def opener(url, headers):
        calls.append(headers["Range"])
        a, b = _range(headers)
        return _Resp(PAYLOAD[a:b + 1], fail_after=3000 if len(calls) == 1 else None, exc=ConnectionResetError(10054, "reset"))

    s = M.YtdlStream("u", {}, opener=opener, chunk=10 << 20, filesize=len(PAYLOAD)).prime()
    assert _drain(s) == PAYLOAD
    assert s.error == ""


def test_reset_when_server_ignores_range_still_resumes():
    calls = []

    def opener(url, headers):
        calls.append(headers["Range"])
        return _Resp(PAYLOAD, status=200, fail_after=3000 if len(calls) == 1 else None, exc=ConnectionResetError(10054, "reset"))

    s = M.YtdlStream("u", {}, opener=opener, chunk=10 << 20, filesize=len(PAYLOAD)).prime()
    assert _drain(s) == PAYLOAD
    assert calls[:2] == ["bytes=0-102399", "bytes=3000-102399"]
    assert s.error == ""


def test_reset_opening_the_next_range_resumes():
    calls = []

    def opener(url, headers):
        calls.append(headers["Range"])
        if len(calls) == 2:
            raise ConnectionResetError(10054, "reset")
        a, b = _range(headers)
        return _Resp(PAYLOAD[a:b + 1])

    s = M.YtdlStream("u", {}, opener=opener, chunk=10000, filesize=len(PAYLOAD)).prime()
    assert _drain(s) == PAYLOAD
    assert s.resumes == 1
    assert s.error == ""


def test_three_resets_with_progress_all_resume():
    calls = []

    def opener(url, headers):
        calls.append(headers["Range"])
        a, b = _range(headers)
        return _Resp(PAYLOAD[a:b + 1], fail_after=20000 if len(calls) <= 3 else None, exc=ConnectionResetError(10054, "reset"))

    s = M.YtdlStream("u", {}, opener=opener, chunk=10 << 20, filesize=len(PAYLOAD)).prime()
    assert _drain(s) == PAYLOAD
    assert s.resumes == 3


def test_clean_early_close_with_known_size_resumes():
    calls = []

    def opener(url, headers):
        calls.append(headers["Range"])
        a, b = _range(headers)
        data = PAYLOAD[a:b + 1]
        if len(calls) == 1:
            data = data[:3000]
        return _Resp(data)

    s = M.YtdlStream("u", {}, opener=opener, chunk=10 << 20, filesize=len(PAYLOAD)).prime()
    assert _drain(s) == PAYLOAD


def test_size_learned_from_content_range_when_filesize_missing():
    calls = []

    def opener(url, headers):
        calls.append(headers["Range"])
        a, b = _range(headers)
        data = PAYLOAD[a:b + 1]
        if len(calls) == 1:
            data = data[:3000]
        return _Resp(data, headers={"Content-Range": f"bytes {a}-{b}/{len(PAYLOAD)}"})

    s = M.YtdlStream("u", {}, opener=opener, chunk=10 << 20).prime()
    assert _drain(s) == PAYLOAD
    assert s.filesize == len(PAYLOAD)


def test_refused_resume_reresolves_the_url_once():
    calls = []
    refreshed = []

    def opener(url, headers):
        calls.append((url, headers["Range"]))
        a, b = _range(headers)
        if len(calls) == 1:
            return _Resp(PAYLOAD[a:b + 1], fail_after=3000, exc=ConnectionResetError(10054, "reset"))
        if url == "old":
            raise _HTTPError(403)
        return _Resp(PAYLOAD[a:b + 1])

    def refresh():
        refreshed.append(1)
        return "new", {"User-Agent": "UA2"}

    s = M.YtdlStream("old", {}, opener=opener, chunk=10 << 20, filesize=len(PAYLOAD), refresh=refresh).prime()
    assert _drain(s) == PAYLOAD
    assert refreshed == [1]
    assert calls[-1] == ("new", "bytes=3000-102399")
    assert s.error == ""


def test_stream_resume_logs_music_resume(capsys):
    calls = []

    def opener(url, headers):
        calls.append(1)
        a, b = _range(headers)
        return _Resp(PAYLOAD[a:b + 1], fail_after=51200 if len(calls) == 1 else None, exc=ConnectionResetError(10054, "reset"))

    s = M.YtdlStream("u", {}, opener=opener, chunk=10 << 20, filesize=len(PAYLOAD)).prime()
    s.guild_id, s.title, s.duration = 42, "Song", 200
    _drain(s)
    out = capsys.readouterr().out
    assert "music resume guild=42 title=Song at_s=100.0 attempt=1 reason=" in out


# ---------------------------------------------------------------- player level
class FakeFFmpeg:
    instances = []

    def __init__(self, source, **kw):
        self.input = source
        self.kw = kw
        self.left = 10 ** 6
        self._process = SimpleNamespace(poll=lambda: 0, wait=lambda timeout=1: 0)
        FakeFFmpeg.instances.append(self)

    def read(self):
        if self.left <= 0:
            return b""
        self.left -= 1
        return FRAME

    def is_opus(self):
        return False

    def cleanup(self):
        pass


class FakeStream:
    def __init__(self):
        self.error = ""
        self.closed = False

    def close(self):
        self.closed = True


class FakeVC:
    def __init__(self, mixer=None):
        self.source = mixer
        self.guild = SimpleNamespace(id=42)
        self.played = []

    def play(self, source, after=None):
        self.played.append((source, after))
        self.source = source

    def is_playing(self):
        return False  # the finished track's player has stopped

    def is_paused(self):
        return False

    def is_connected(self):
        return True


def _setup(mixer=False):
    FakeFFmpeg.instances = []
    vc = FakeVC(MixingAudioSource() if mixer else None)
    loop_holder = {}
    cog = M.Music(SimpleNamespace(loop=None))
    cog.vc = vc
    track = {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "title": "Song", "duration": 200}
    cog.current, cog.playing = track, True
    cog.queue = [{"title": "Next", "url": "u2"}]
    cog.update_queue_message = mock.AsyncMock()
    cog.send_now_playing = mock.AsyncMock()
    streams = []

    def open_track(info, **kw):
        st = FakeStream()
        streams.append(st)
        return "pipe", st, {"format_id": "251", "protocol": "https", "url": "https://x/a"}

    info = {"title": "Song", "uploader": "A", "duration": 200, "url": "https://x/a"}
    patches = [
        mock.patch.object(cog, "_resolve_ffmpeg", mock.AsyncMock(return_value="/usr/bin/ffmpeg")),
        mock.patch.object(cog, "extract_audio_url", return_value=(info, info["url"])),
        mock.patch.object(M, "open_track", open_track),
        mock.patch.object(M.discord, "FFmpegPCMAudio", FakeFFmpeg),
        mock.patch("core.audit.safe_activity"),
    ]
    ctx = SimpleNamespace(send=mock.AsyncMock(), author=None, guild=SimpleNamespace(id=42), channel=None)
    return cog, vc, track, streams, patches, ctx, loop_holder


def _current_source(vc):
    if vc.played:
        return vc.played[-1]
    raise AssertionError("nothing played")


async def _play_frames(src, seconds):
    for _ in range(int(round(seconds / 0.02))):
        assert src.read()


async def _settle():
    for _ in range(20):
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("mixer", [False, True])
def test_mid_song_reset_resumes_at_position_instead_of_advancing(mixer, capsys):
    cog, vc, track, streams, patches, ctx, _ = _setup(mixer)

    async def body():
        cog.bot.loop = asyncio.get_running_loop()
        await cog._start_current(ctx)
        if mixer:
            wrapper = vc.source._music
            src = wrapper
            after_owner = wrapper
        else:
            src, after = vc.played[-1]
        await _play_frames(src, 60)
        streams[0].error = RESET
        if mixer:
            # the mixer sees EOF and fires the wrapped after callback
            src._fire(None)
        else:
            after(None)
        await _settle()
        assert cog.current is track, "must not advance to the next song"
        assert [q["title"] for q in cog.queue] == ["Next"]
        assert len(FakeFFmpeg.instances) == 2
        before = FakeFFmpeg.instances[1].kw["before_options"]
        assert "-ss 60.00" in before
        assert track["_resume_attempts"] == 1
        cog.send_now_playing.assert_awaited_once()  # not announced again

        # The resumed playback finishes the song normally: then advance as eof.
        if mixer:
            src2 = vc.source._music
        else:
            src2, after2 = vc.played[-1]
        await _play_frames(src2, 140)
        if mixer:
            FakeFFmpeg.instances[1].left = 0
            mixer_obj = vc.source
            while not mixer_obj._music_ended:
                mixer_obj.read()
        else:
            after2(None)
        await _settle()
        assert cog.current["url"] == "u2"  # extract mock renames it to Song

    for p in patches:
        p.start()
    try:
        asyncio.run(body())
    finally:
        for p in patches:
            p.stop()
    out = capsys.readouterr().out
    assert "music resume guild=42 title=Song at_s=60.0 attempt=1 reason=" in out
    assert "music advance guild=42 reason=eof next=none" in out or "reason=eof" in out


def test_after_retries_run_out_advances_with_reason_error(capsys):
    cog, vc, track, streams, patches, ctx, _ = _setup(False)

    async def body():
        cog.bot.loop = asyncio.get_running_loop()
        await cog._start_current(ctx)
        # first playback: cut at 60 s -> resume 1
        for expect_attempt in (1, 2):
            src, after = vc.played[-1]
            await _play_frames(src, 30)
            streams[-1].error = RESET
            after(None)
            await _settle()
            assert cog.current is track
            assert track["_resume_attempts"] == expect_attempt
        assert len(FakeFFmpeg.instances) == 3
        assert "-ss 60.00" in FakeFFmpeg.instances[2].kw["before_options"]
        # third cut: out of resumes -> next song, reason=error
        src, after = vc.played[-1]
        await _play_frames(src, 30)
        streams[-1].error = RESET
        after(None)
        await _settle()
        assert cog.current["url"] == "u2"  # extract mock renames it to Song
        assert len(FakeFFmpeg.instances) == 4  # plus the next song starting

    for p in patches:
        p.start()
    try:
        asyncio.run(body())
    finally:
        for p in patches:
            p.stop()
    out = capsys.readouterr().out
    assert out.count("music resume guild=42 title=Song") == 2
    assert "music advance guild=42 reason=error next=Next" in out


def test_reset_near_the_end_advances_normally(capsys):
    cog, vc, track, streams, patches, ctx, _ = _setup(False)

    async def body():
        cog.bot.loop = asyncio.get_running_loop()
        await cog._start_current(ctx)
        src, after = vc.played[-1]
        await _play_frames(src, 195)
        streams[-1].error = RESET
        after(None)
        await _settle()
        assert cog.current["url"] == "u2"  # extract mock renames it to Song

    for p in patches:
        p.start()
    try:
        asyncio.run(body())
    finally:
        for p in patches:
            p.stop()
    out = capsys.readouterr().out
    assert "music resume" not in out
    assert "music advance guild=42 reason=eof next=Next" in out


def test_skip_during_cut_track_does_not_resume(capsys):
    cog, vc, track, streams, patches, ctx, _ = _setup(False)

    async def body():
        cog.bot.loop = asyncio.get_running_loop()
        await cog._start_current(ctx)
        src, after = vc.played[-1]
        await _play_frames(src, 60)
        streams[-1].error = RESET
        cog._user_stopped = True
        after(None)
        await _settle()
        assert cog.current["url"] == "u2"  # extract mock renames it to Song

    for p in patches:
        p.start()
    try:
        asyncio.run(body())
    finally:
        for p in patches:
            p.stop()
    assert "music resume" not in capsys.readouterr().out


def test_premature_end_rules():
    assert M.premature_end(60, 200, stream_error=RESET)
    assert not M.premature_end(195, 200, stream_error=RESET)
    assert not M.premature_end(60, 200)
    assert not M.premature_end(60, 0, stream_error=RESET)
    assert "-reconnect_on_network_error 1" in M.FFMPEG_OPTIONS["before_options"]
    assert "-ss 12.50" in M.seek_ffmpeg_options(M.PIPE_FFMPEG_OPTIONS, 12.5)["before_options"]
