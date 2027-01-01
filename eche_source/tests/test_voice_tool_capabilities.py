"""Voice capabilities line (every turn) and the widened tool keyword gate."""
from __future__ import annotations

import asyncio
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import voice_tools as vt  # noqa: E402
from voice.turns import Utterance  # noqa: E402
from tests.test_voice_streaming import FakeMixer, _session, _tts  # noqa: E402


def _utt(text):
    return Utterance(speaker_id=1, speaker_name="Sam", text=text, confidence=0.8,
                     no_speech_prob=0.01, duration_s=1.5, ts=time.monotonic(), addressed=True)


ALL = set(vt.VOICE_TOOLS)


def test_capabilities_line_lists_available_tools_and_is_short():
    from core.ctx_budget import est_tokens

    line = vt.capabilities_line(ALL)
    for word in ("web search", "memory search", "recent images/videos", "making pictures", "owner moderation"):
        assert word in line
    assert "never say you lack tools" in line.lower()
    assert est_tokens(line) <= 40
    public = vt.capabilities_line({"web_search", "mem_search", "watch_video", "thread"})
    assert "owner moderation" not in public and "making pictures" not in public
    assert est_tokens(public) <= 40
    assert "recent images/videos" not in vt.capabilities_line({"web_search"})


def test_capabilities_cached_per_speaker():
    vt.clear_capabilities_cache()
    calls = {"n": 0}

    async def specs(session, g, member):
        calls["n"] += 1
        return [{"type": "function", "function": {"name": "web_search"}}]

    mgr = SimpleNamespace(bot=None, get_session=lambda gid: None)

    async def go():
        with patch.object(vt, "offered_specs", specs):
            a = await vt.capabilities_for(mgr, 5, 1)
            b = await vt.capabilities_for(mgr, 5, 1)
            c = await vt.capabilities_for(mgr, 5, 2)
        return a, b, c

    a, b, c = asyncio.run(go())
    assert a == b == c and "web search" in a
    assert calls["n"] == 2  # one per speaker, not one per turn
    vt.clear_capabilities_cache()


def test_widened_gate_triggers_tool_questions_and_requests():
    for line in ("can you use tools", "what tools do you have", "do you have any tools"):
        g = vt.gate(line)
        assert g.fired and {"web_search", "watch_video", "mem_search"} <= g.tools, line
    for line in ("search for cats", "google the weather", "look up Boston", "check the score", "can you check"):
        assert "web_search" in vt.gate(line).tools, line
    for line in ("ban bob", "kick bob", "mute bob", "timeout sam", "timeout Sam for five minutes"):
        assert {"ban", "kick", "mute", "timeout"} <= vt.gate(line).tools, line
    for line in ("hey eche how are you", "mute the music", "tell me a joke", "can you sing"):
        assert not vt.gate(line).fired, line


def _capture_turn(text):
    """Run one voice turn and capture the extra_system each generator received."""
    seen = {"stream": [], "gen": []}

    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        tts = _tts()

        def stream_reply(guild_id, utterances, **kw):
            from voice.llm_stream import VoiceStream
            state = VoiceStream()
            seen["stream"].append(mgr._caps_lines.get(guild_id, ""))

            async def gen():
                state.emitted = True
                yield "Hello there."
            return state, gen()

        async def gen_reply(guild_id, utterances, **kw):
            seen["gen"].append(await mgr._capabilities_line(guild_id, 1))
            return "Hello there."

        async def caps(guild_id, speaker_id):
            return vt.capabilities_line({"web_search", "watch_video"})

        with (
            patch.object(mgr, "ensure_tts", lambda caps_: tts),
            patch.object(mgr, "stream_voice_reply", stream_reply),
            patch.object(mgr, "generate_voice_reply", gen_reply),
            patch.object(mgr, "_capabilities_line", caps),
        ):
            await sess._run_turn((_utt(text),), 1)
        return tts.calls

    spoken = asyncio.run(go())
    return spoken, seen


def test_plain_turn_carries_capabilities_line():
    spoken, seen = _capture_turn("Hey Eche, how are you?")
    assert spoken == ["Hello there."]
    assert seen["stream"] and "never say you lack tools" in seen["stream"][0].lower()


def test_generate_and_stream_append_line_to_voice_hint():
    import inspect
    from voice import session as sess_mod

    src = inspect.getsource(sess_mod.VoiceManager.generate_voice_reply)
    assert "_VOICE_SYSTEM_HINT + caps_line" in src
    src2 = inspect.getsource(sess_mod.VoiceManager.stream_voice_reply)
    assert "_VOICE_SYSTEM_HINT + caps_line" in src2
