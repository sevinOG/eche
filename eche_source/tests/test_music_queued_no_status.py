"""?play <song> while a song is playing must not post a queue status message.

Live 2027-01-02 03:32 ET: "?play blinkercore" posted "Eche used *play*!" and then
"Added to the queue. I'll show the title when it plays." The user wants no queue
or status messages; the queue thread already lists the song.
Mocks only; nothing is fetched or played on Discord.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from cogs.music import music as M  # noqa: E402


class FakeVC:
    def __init__(self):
        self.source = None
        self.guild = SimpleNamespace(id=42)

    def is_playing(self):
        return True

    def is_paused(self):
        return False

    def is_connected(self):
        return True


def _run(query, lookup=None):
    async def go():
        cog = M.Music(SimpleNamespace(loop=asyncio.get_event_loop()))
        cog.vc = FakeVC()
        cog.queue_loaded = True
        cog.playing = True
        cog.current = {"title": "Song A", "url": "a"}
        cog.queue = []
        cog.update_queue_message = mock.AsyncMock()
        cog.play_next = mock.AsyncMock()
        ctx = SimpleNamespace(
            send=mock.AsyncMock(), guild=SimpleNamespace(id=42), channel=None,
            author=SimpleNamespace(voice=SimpleNamespace(channel=object())),
        )
        with mock.patch.object(M, "yt_dlp", object()), \
                mock.patch("core.announce.announce_tool_use", mock.AsyncMock()) as announce, \
                mock.patch.object(M, "_lookup_video_info", lookup or mock.Mock(return_value=None)):
            await M.Music.play.callback(cog, ctx, query=query)
        sent = [c.args[0] for c in ctx.send.await_args_list]
        return sent, cog, announce
    return asyncio.run(go())


def test_queued_plain_query_behind_playing_song_sends_no_status():
    # "blinkercore" is 11 chars, so it is treated as a bare video id; the lookup
    # fails and the label ends up empty, which used to hit the untitled branch.
    sent, cog, announce = _run("blinkercore")
    assert sent == []
    assert len(cog.queue) == 1
    cog.update_queue_message.assert_awaited()
    cog.play_next.assert_not_awaited()
    announce.assert_awaited()


def test_queued_unresolved_url_sends_no_status():
    sent, cog, _ = _run("https://www.youtube.com/watch?v=abcdefghijk")
    assert sent == []
    assert len(cog.queue) == 1


def test_queued_search_with_label_still_says_added_title():
    sent, cog, _ = _run("blinker core")
    assert sent == ["Added: **blinker core**"]
    assert len(cog.queue) == 1
