"""Voice tool use: keyword gate, gated tool-call path, and no-tool replies unchanged."""
from __future__ import annotations

import asyncio
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import voice_tools as vt  # noqa: E402
from voice.llm_stream import VoiceStream  # noqa: E402
from voice.turns import Utterance  # noqa: E402
from tests.test_voice_streaming import FakeMixer, _session, _tts  # noqa: E402


def _utt(text):
    return Utterance(speaker_id=1, speaker_name="Sam", text=text, confidence=0.8,
                     no_speech_prob=0.01, duration_s=1.5, ts=time.monotonic(), addressed=True)


# --- gate -------------------------------------------------------------------

def test_gate_ignores_plain_chat():
    for line in [
        "Hey Eche, how are you?",
        "What's your favorite color?",
        "Tell me a joke",
        "Mute the music for a bit",
        "I draw from experience",
        "That was a good game last night",
    ]:
        assert not vt.gate(line).fired, line


def test_gate_matches_tool_requests():
    assert "watch_video" in vt.gate("Eche, watch the video I posted").tools
    assert "watch_video" in vt.gate("can you check that gif?").tools
    img = vt.gate("what's this image?")
    assert img.image and "watch_video" not in img.tools
    vague = vt.gate("hey eche look at this")
    assert vague.image and "watch_video" in vague.tools
    draw = vt.gate("draw me a picture of a dragon")
    assert "asset" in draw.tools and not draw.image
    assert "web_search" in vt.gate("search for the weather in Boston").tools
    assert "mem_search" in vt.gate("do you remember what I said about cats?").tools
    ctx = vt.gate("show me my memory")
    assert "context_raw" in ctx.tools and "mem_search" not in ctx.tools
    assert "thread" in vt.gate("open a thread about lore").tools
    assert {"kick", "ban"} <= vt.gate("kick bob").tools
    assert "waerhouse_send" in vt.gate("ask waerhouse for the rooms").tools


def test_call_state_holds_only_possible_tool_calls():
    assert vt.call_state("") == "maybe"
    assert vt.call_state("<") == "maybe"
    assert vt.call_state("<tool_call>") == "call"
    assert vt.call_state("Sure, ") == "speech"
    assert vt.call_state('{"name": "web_search"}') == "call"
    assert vt.call_state("", final=True) == "speech"


def test_speakable_strips_links_markdown_and_limits_sentences():
    out = vt.speakable("See **this** [site](https://x.com/a) and https://y.z/q \U0001F600.\n- one\n- two. Done! More. Extra.")
    assert "http" not in out and "*" not in out and "\U0001F600" not in out
    assert "Extra" not in out
    assert out.startswith("See this site and")


# --- stream tool call capture ----------------------------------------------

def test_stream_collects_tool_call_deltas_only_when_offered():
    s = VoiceStream()
    s.add_tool_deltas({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "web_search"}}]}}]})
    assert s._tool_acc == {}
    s.tools_offered = True
    s.add_tool_deltas({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"name": "web_search", "arguments": "{\"query\":"}}]}}]})
    s.add_tool_deltas({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": " \"weather\"}"}}]}}]})
    s.finish_tool_calls()
    assert s.tool_calls == [{"name": "web_search", "arguments": {"query": "weather"}}]


def test_prepare_without_tools_is_unchanged():
    from voice import llm_stream

    seen = []

    def fake_chat_messages(prompt, **kwargs):
        seen.append(kwargs)
        return []

    with patch("core.client.chat_messages", side_effect=fake_chat_messages):
        try:
            llm_stream._prepare("Sam: hi", 1, 160, "hint")
        except Exception:
            pass
    assert seen and seen[0]["tools"] is None and seen[0]["images"] is None


# --- turn behaviour ----------------------------------------------------------

class FakeChannel:
    def __init__(self):
        self.id = 77
        self.sent = []

    async def send(self, content=None, **kwargs):
        self.sent.append(content)
        return SimpleNamespace(id=1)

    def history(self, limit=None, **kwargs):
        async def gen():
            if False:
                yield None
        return gen()


def _stream(deltas, state, tool_calls=None, record=None):
    async def gen():
        for d in deltas:
            await asyncio.sleep(0)
            state.emitted = True
            yield d
        if tool_calls:
            state.tool_calls = list(tool_calls)
    return gen()


def _run(text, *, deltas=(), tool_calls=None, specs=None, outcome=None, follow="It shows a cat.", images=None):
    async def go():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        sess.text_channel = FakeChannel()
        tts = _tts()
        calls = {"stream": [], "gen": [], "run": []}

        def stream_reply(guild_id, utterances, **kw):
            calls["stream"].append(kw)
            state = VoiceStream()
            tc = tool_calls if kw.get("tools") else None
            return state, _stream(list(deltas), state, tc)

        async def gen_reply(guild_id, utterances, **kw):
            calls["gen"].append(kw)
            out = kw.get("turn_out")
            if out is not None and tool_calls and kw.get("tools"):
                out.append(SimpleNamespace(tool_calls=list(tool_calls), reply=""))
                return ""
            if kw.get("prompt_override") and "notes" in kw.get("prompt_override", "").lower():
                return follow
            return "Plain answer."

        async def fake_specs(session, g, member):
            return list(specs or [])

        async def fake_run(session, call, message, offered):
            calls["run"].append((call, message, offered))
            return outcome

        async def fake_images(channel, limit=2):
            return list(images or [])

        with (
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(mgr, "stream_voice_reply", stream_reply),
            patch.object(mgr, "generate_voice_reply", gen_reply),
            patch.object(vt, "offered_specs", fake_specs),
            patch.object(vt, "run_tool", fake_run),
            patch.object(vt, "recent_images", fake_images),
        ):
            await sess._run_turn((_utt(text),), 1)
        return tts.calls, calls, sess
    return asyncio.run(go())


SPEC_SEARCH = {"type": "function", "function": {"name": "web_search", "description": "", "parameters": {}}}
SPEC_WATCH = {"type": "function", "function": {"name": "watch_video", "description": "", "parameters": {}}}


def test_no_tool_reply_streams_without_tools():
    spoken, calls, _ = _run("Hey Eche, how are you?", deltas=["I'm good. ", "You?"])
    assert spoken == ["I'm good.", "You?"]
    assert len(calls["stream"]) == 1
    assert "tools" not in calls["stream"][0]
    assert calls["run"] == []


def test_gated_turn_without_call_speaks_streamed_reply():
    spoken, calls, _ = _run("Eche, search your feelings", deltas=["Ha, ", "I feel great."], specs=[SPEC_SEARCH])
    assert calls["stream"][0].get("tools") == vt.compact_specs([SPEC_SEARCH])
    assert calls["stream"][0].get("include_tool_note") is False
    assert spoken == ["Ha, I feel great."]
    assert calls["run"] == []


def test_gate_with_no_available_tool_uses_normal_path():
    spoken, calls, _ = _run("Eche, search the web for cats", deltas=["Okay."], specs=[])
    assert "tools" not in calls["stream"][0]
    assert spoken == ["Okay."]


def test_tool_call_speaks_filler_runs_tool_and_speaks_result():
    outcome = vt.ToolOutcome(ran=True, name="web_search", notes="Boston: sunny, 40F. https://example.com")
    spoken, calls, _ = _run(
        "Eche, search for the weather in Boston",
        deltas=[],
        tool_calls=[{"name": "web_search", "arguments": {"query": "weather Boston"}}],
        specs=[SPEC_SEARCH],
        outcome=outcome,
        follow="It's sunny in Boston, around **40 degrees**. See https://example.com",
    )
    assert spoken[0] == vt.filler_for("web_search")
    assert len(calls["run"]) == 1
    msg = calls["run"][0][1]
    assert isinstance(msg, vt.VoiceTurnMessage)
    assert "weather" in msg.content
    joined = " ".join(spoken[1:])
    assert "sunny" in joined
    assert "http" not in joined and "*" not in joined


def test_typed_tool_call_in_text_is_not_spoken():
    outcome = vt.ToolOutcome(ran=True, name="watch_video", notes="[0:01] a dog runs")
    spoken, calls, _ = _run(
        "Eche, watch the clip I posted",
        deltas=["<tool_", "call>{\"name\": \"watch_video\", \"arguments\": {}}</tool_call>"],
        specs=[SPEC_WATCH],
        outcome=outcome,
        follow="A dog runs across the yard.",
    )
    assert not any("tool_call" in s for s in spoken)
    assert spoken[0] == vt.filler_for("watch_video")
    assert "dog" in " ".join(spoken[1:])


def test_declined_tool_falls_back_to_plain_reply():
    outcome = vt.ToolOutcome(ran=False, name="watch_video", declined=True)
    spoken, calls, _ = _run(
        "Eche, watch this",
        deltas=[],
        tool_calls=[{"name": "watch_video", "arguments": {}}],
        specs=[SPEC_WATCH],
        outcome=outcome,
    )
    assert spoken[0] == vt.filler_for("watch_video")
    assert "Plain answer." in spoken


def test_image_question_attaches_recent_picture():
    part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    spoken, calls, _ = _run("Eche, what's this image?", images=[part], specs=[])
    assert calls["stream"] == []
    assert calls["gen"] and calls["gen"][0].get("media_parts") == [part]
    assert spoken == ["Plain answer."]


def test_channel_view_history_includes_newest_message():
    seen = {}

    class C:
        def history(self, limit=None, **kwargs):
            seen.update(kwargs, limit=limit)
            return "iter"

    view = vt._ChannelView(C())
    assert view.history(limit=5, before=object()) == "iter"
    assert "before" not in seen and seen["limit"] == 5
