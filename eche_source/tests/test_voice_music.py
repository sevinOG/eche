"""Voice music: direct intents, tool path for play requests, and cog wrappers."""
from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import voice_music as vm  # noqa: E402
from voice import voice_tools as vt  # noqa: E402
from tests.test_voice_streaming import FakeMixer, _session, _tts  # noqa: E402
from tests.test_voice_tool_capabilities import _utt  # noqa: E402


def test_direct_music_intents():
    cases = {
        "skip": "skip",
        "Ecchi, skip this track": "skip",
        "next song": "skip",
        "play the next one": "skip",
        "Ecchi, play the next song in queue": "skip",
        "stop the music": "stop",
        "pause": "pause",
        "pause the music": "pause",
        "resume": "resume",
        "what's in the queue": "queue",
        "what songs are in the queue": "queue",
    }
    for line, action in cases.items():
        m = vm.music_intent(line)
        assert m.action == action and m.direct, (line, m)


def test_play_requests_use_tool_path():
    m = vm.music_intent("Ecchi, use the play tool")
    assert m.action == "play" and not m.direct and m.query == ""
    m = vm.music_intent("play despacito")
    assert m.action == "play" and not m.direct and m.query == "despacito"
    m = vm.music_intent("play some jazz please")
    assert m.query == "jazz"


def test_non_music_lines_do_not_match():
    for line in ("hey how are you", "stop", "let's play a game", "can you play", "display it"):
        assert not vm.music_intent(line).matched, line


def test_compact_specs_are_small():
    import importlib, json
    from core.client import tool_schema_tokens
    from core.prompt_text import tool_catalog
    from core.ctx_budget import est_tokens

    for mod in ("admin", "asset", "context", "mem_search", "thread", "waerhouse", "watch", "web_search"):
        importlib.import_module("core.tools_" + mod)
    from core import tools

    full = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools._TOOLS.values() if t.name == "watch_video"]
    small = vt.compact_specs(full)
    assert tool_schema_tokens(small) < tool_schema_tokens(full) / 3
    assert "description" not in json.dumps(small[0]["function"]["parameters"])
    for spec in vm.music_specs(vm.MusicIntent("play")):
        assert tool_schema_tokens([spec]) < 80


class FakeCmd:
    def __init__(self, fn):
        self.callback = fn


class FakeMusic:
    def __init__(self):
        self.current = {"title": "Song A", "artist": ""}
        self.queue = [{"title": "Song B", "artist": ""}, {"title": "Song C", "artist": ""}]
        self.calls = []
        self.vc = None
        self.play = FakeCmd(self._play)
        self.skip = FakeCmd(self._skip)
        self.stop = FakeCmd(self._stop)
        self.queue_cmd = FakeCmd(self._queue)
        self.queue = self.queue

    async def _play(self, ctx, query=None):
        self.calls.append(("play", query))
        await ctx.send(f"Added: **{query}**" if query else "Resuming playback…")

    async def _skip(self, ctx):
        self.calls.append(("skip",))
        await ctx.send("Skipped.")

    async def _stop(self, ctx):
        self.calls.append(("stop",))
        await ctx.send("Stopped and cleared queue.")

    async def _queue(self, ctx):
        self.calls.append(("queue",))


# the queue command is named queue; attribute set below
FakeMusic.queue_attr = None


def _cog():
    cog = FakeMusic()
    cog.queue_list = cog.queue
    cog.queue = FakeCmd(cog._queue)
    # queue_summary reads cog.queue as a list; keep list separately
    return cog


def test_run_music_wraps_cog_and_captures_replies():
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        cog = FakeMusic()
        songs = list(cog.queue)
        cog.queue = FakeCmd(cog._queue)
        mgr.bot.get_cog = lambda name: cog if name == "Music" else None
        member = SimpleNamespace(id=424242, bot=False, voice=SimpleNamespace(channel=object()))
        channel = SimpleNamespace(id=5, send=None)
        skip = await vm.run_music(sess, "skip", member, None, channel)
        play = await vm.run_music(sess, "play", member, None, channel, "despacito")
        cog.queue = songs
        q = vm.queue_summary(cog)
        return skip, play, q, cog.calls
    skip, play, q, calls = asyncio.run(go())
    assert skip.spoken == "Skipped Song A."
    assert play.spoken == "Added despacito to the queue."
    assert ("skip",) in calls and ("play", "despacito") in calls
    assert q == "Now playing Song A. Next up: Song B, then Song C."


def test_direct_music_turn_skips_model():
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        tts = _tts()
        model_calls = []
        ran = []

        def stream_reply(*a, **k):
            model_calls.append(k)
            raise AssertionError("model should not be called")

        async def fake_music(session, action, member, guild, channel, query=""):
            ran.append(action)
            return vm.MusicResult(True, "Skipped Song A.")

        with (
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(mgr, "stream_voice_reply", stream_reply),
            patch.object(vm, "run_music", fake_music),
        ):
            await sess._run_turn((_utt("Ecchi, play the next song in queue"),), 1)
        return tts.calls, model_calls, ran
    spoken, model_calls, ran = asyncio.run(go())
    assert ran == ["skip"]
    assert spoken == ["Skipped Song A."]
    assert model_calls == []


def test_tools_question_uses_plain_stream_without_schemas():
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        tts = _tts()
        seen = []

        def stream_reply(guild_id, utterances, **kw):
            from voice.llm_stream import VoiceStream
            seen.append(kw)
            state = VoiceStream()

            async def gen():
                state.emitted = True
                yield "Yes, I can search and play music."
            return state, gen()

        with (
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(mgr, "stream_voice_reply", stream_reply),
        ):
            await sess._run_turn((_utt("Eche, what tools do you have?"),), 1)
        return seen
    seen = asyncio.run(go())
    assert len(seen) == 1 and "tools" not in seen[0]
