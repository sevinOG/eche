"""Name-only addressing (?voice addressing name): music direct commands and
voice tools only act on a clause that says Eche's name.
"""
from __future__ import annotations

import asyncio
import os
import sys
import dataclasses

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from unittest.mock import patch  # noqa: E402

from voice import voice_music as vm  # noqa: E402
from voice import voice_tools as vt  # noqa: E402
from voice.llm_stream import VoiceStream  # noqa: E402
from tests.test_voice_streaming import FakeMixer, _session, _tts  # noqa: E402
from tests.test_voice_tool_capabilities import _utt  # noqa: E402


def _turn(lines, addressing):
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        sess.coordinator.config = dataclasses.replace(sess.coordinator.config, addressing=addressing)
        tts = _tts()
        ran = []
        streams = []

        def stream_reply(guild_id, utterances, **kw):
            streams.append(kw)
            state = VoiceStream()

            async def gen():
                state.emitted = True
                yield "Okay."
            return state, gen()

        async def fake_music(session, action, member, guild, channel, query=""):
            ran.append(action)
            return vm.MusicResult(True, "Done.")

        utts = tuple(_utt(t) for t in lines)
        async def fake_specs(session, g, member):
            return [{"type": "function", "function": {"name": n, "description": "", "parameters": {}}}
                    for n in sorted(g.tools)]

        with (
            patch.object(vt, "offered_specs", fake_specs),
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(mgr, "stream_voice_reply", stream_reply),
            patch.object(vm, "run_music", fake_music),
        ):
            await sess._run_turn(utts, 1)
        offered = [kw.get("tools") for kw in streams]
        return ran, offered
    return asyncio.run(go())


def test_name_only_ignores_bare_music_commands():
    for line in ("skip this", "play that song", "play", "next song", "pause the music", "what's in the queue"):
        ran, offered = _turn([line], "name")
        assert ran == [], (line, ran)
        assert all(not o for o in offered), (line, offered)


def test_name_only_acts_when_the_clause_names_eche():
    ran, _ = _turn(["Ecchi skip"], "name")
    assert ran == ["skip"]
    ran, _ = _turn(["startup lights. Ecchi play!"], "name")
    assert ran == ["play"]
    ran, _ = _turn(["startup lights or something.", "Ecchi Play!"], "name")
    assert ran == ["play"]
    ran, _ = _turn(["Ecchi. Play."], "name")
    assert ran == ["play"]


def test_name_only_ignores_command_in_another_buffered_clause():
    ran, _ = _turn(["Ecchi, what time is it.", "skip this"], "name")
    assert ran == []
    ran, _ = _turn(["Ecchi, what time is it. play that song"], "name")
    assert ran == []


def test_name_only_tools_need_the_name_in_their_clause():
    _, offered = _turn(["search for the weather in Boston"], "name")
    assert all(not o for o in offered), offered
    _, offered = _turn(["Ecchi, search for the weather in Boston"], "name")
    assert any(offered), offered
    _, offered = _turn(["Ecchi, tell me a joke. search for the weather"], "name")
    assert all(not o for o in offered), offered


def test_auto_and_always_keep_acting_without_the_name():
    for mode in ("auto", "always"):
        ran, _ = _turn(["skip this"], mode)
        assert ran == ["skip"], (mode, ran)
        ran, _ = _turn(["play"], mode)
        assert ran == ["play"], (mode, ran)
        _, offered = _turn(["search for the weather in Boston"], mode)
        assert any(offered), (mode, offered)
