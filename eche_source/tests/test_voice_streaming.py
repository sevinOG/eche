"""Streamed voice replies: sentence-by-sentence synthesis and queued playback, fallback, timing log."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import PCM_FRAME_BYTES  # noqa: E402
from voice import stage_log  # noqa: E402
from voice.capabilities import VoiceCaps  # noqa: E402
from voice.context_store import VoiceSettings  # noqa: E402
from voice.llm_stream import VoiceStream  # noqa: E402
from voice.sentences import SentenceSplitter, VisibleText, split_sentences  # noqa: E402
from voice.session import VoiceManager, VoiceSession, _VOICE_SYSTEM_HINT  # noqa: E402
from voice.turns import TurnConfig, Utterance  # noqa: E402

FRAME_S = 0.02


def _utt(text="Hey Eche, how are you?"):
    return Utterance(speaker_id=1, speaker_name="Sam", text=text, confidence=0.8,
                     no_speech_prob=0.01, duration_s=1.5, ts=time.monotonic(), addressed=True)


class FakeMixer:
    """Records when speech is queued; futures resolve after the clip duration."""

    def __init__(self):
        self.queued: list[tuple[float, int]] = []
        self.stopped = 0
        self.t0 = time.monotonic()
        self._frames = 0

    def play_speech(self, pcm):
        self.queued.append((time.monotonic() - self.t0, len(pcm)))
        fut = asyncio.get_running_loop().create_future()
        dur = len(pcm) / float(PCM_FRAME_BYTES * 50)

        async def finish():
            await asyncio.sleep(dur)
            if not fut.done():
                fut.set_result(None)

        asyncio.ensure_future(finish())
        return fut

    def stop_speech(self):
        self.stopped += 1

    def playback_stats(self):
        return {"frames": self._frames, "speech_frames": self._frames, "player_runs": 1,
                "closed": False, "playing": True, "after_error": None}


def _session(mixer):
    bot = MagicMock()
    bot.user = SimpleNamespace(id=999)
    bot.loop = asyncio.get_event_loop()
    store = MagicMock()
    store.prompt_context = MagicMock(return_value="")
    store.add_reply = MagicMock()
    mgr = VoiceManager(bot, context_store=store)
    sess = VoiceSession(
        manager=mgr, guild_id=5, voice_channel=SimpleNamespace(name="VC"),
        voice_client=MagicMock(), caps=VoiceCaps(False, False, ""),
        settings=VoiceSettings(voice_id="af_heart"), mixer=mixer,
    )
    return mgr, sess


def _tts(seconds_per_char=0.004, synth_per_char=0.002):
    calls = []

    async def synth(text, voice):
        calls.append(text)
        await asyncio.sleep(len(text) * synth_per_char)
        n = int(len(text) * seconds_per_char / FRAME_S)
        return b"\x01\x00" * (PCM_FRAME_BYTES // 2) * max(1, n)

    return SimpleNamespace(synthesize=synth, calls=calls)


def _stream_gen(deltas, delay, state, fail_before=False):
    async def gen():
        if fail_before:
            state.fallback = True
            state.reason = "http_500"
            return
        for d in deltas:
            await asyncio.sleep(delay)
            state.emitted = True
            yield d
    return gen()


def test_split_sentences_basic_and_abbreviations():
    assert split_sentences("Hey there! I am doing well. How about you?") == [
        "Hey there!", "I am doing well.", "How about you?"]
    assert split_sentences("It is 3.5 seconds, Mr. Smith said. Ok") == [
        "It is 3.5 seconds, Mr. Smith said.", "Ok"]
    assert split_sentences("No ending punctuation") == ["No ending punctuation"]


def test_splitter_waits_for_boundary_across_deltas():
    s = SentenceSplitter()
    assert s.feed("Hello the") == []
    assert s.feed("re.") == []  # punctuation at the end: wait for more
    assert s.feed(" How") == ["Hello there."]
    assert s.finish() == ["How"]


def test_visible_text_holds_think_blocks_and_partial_tags():
    v = VisibleText()
    assert v.feed("<thi") == ""
    assert v.feed("nk>secret plan") == ""
    assert v.feed("</think>Hello") == "Hello"
    assert v.feed(" there.") == " there."
    assert v.finish() == ""
    v2 = VisibleText()
    v2.feed("<|channel|>analysis")
    assert v2.native is True


def test_voice_prompt_asks_for_short_replies():
    assert "1 or 2 short" in _VOICE_SYSTEM_HINT
    assert "unless the speaker asks for detail" in _VOICE_SYSTEM_HINT


def test_default_timers_tightened():
    from voice.receiver import VADConfig
    from voice import session as sess_mod

    assert TurnConfig().debounce_s == 0.45
    assert VADConfig().silence_timeout_s == 0.60
    assert sess_mod._POLL_INTERVAL_S <= 0.05


def test_streamed_turn_plays_first_sentence_before_generation_ends():
    async def run():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        tts = _tts()
        text = "Hey, I'm doing great! Thanks for asking. What about you?"
        deltas = [text[i:i + 4] for i in range(0, len(text), 4)]
        state = VoiceStream()
        events = []
        with (
            patch.object(mgr, "stream_voice_reply", lambda *a, **k: (state, _stream_gen(deltas, 0.03, state))),
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(stage_log, "event", lambda m: events.append(m)),
        ):
            t0 = time.monotonic()
            await sess._run_turn((_utt(),), 1)
            total = time.monotonic() - t0
        return mixer, tts, events, total

    mixer, tts, events, total = asyncio.run(run())
    assert tts.calls[0] == "Hey, I'm doing great!"
    assert len(tts.calls) == 3
    assert len(mixer.queued) == 3
    first_queued = mixer.queued[0][0]
    # Generation alone takes ~14 deltas * 0.03 s = 0.42 s; first audio must beat that.
    assert first_queued < 0.40, first_queued
    timing = [e for e in events if "voice timing" in e]
    assert len(timing) == 1
    for key in ("stt_ms=", "debounce_ms=", "first_token_ms=", "first_audio_ms=", "total_ms="):
        assert key in timing[0]
    assert "mode=stream" in timing[0]
    assert any("stream=yes" in e for e in events)


def test_fallback_still_synthesizes_sentence_by_sentence():
    async def run():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        tts = _tts()
        state = VoiceStream()
        events = []
        with (
            patch.object(mgr, "stream_voice_reply", lambda *a, **k: (state, _stream_gen([], 0, state, fail_before=True))),
            patch.object(mgr, "generate_voice_reply", AsyncMock(return_value="Sure thing. Here is more detail. And a third.")),
            patch.object(mgr, "ensure_tts", lambda caps: tts),
            patch.object(stage_log, "event", lambda m: events.append(m)),
        ):
            await sess._run_turn((_utt(),), 1)
        return mixer, tts, events

    mixer, tts, events = asyncio.run(run())
    assert tts.calls == ["Sure thing.", "Here is more detail.", "And a third."]
    assert len(mixer.queued) == 3
    assert any("mode=fallback" in e for e in events if "voice timing" in e)


def test_barge_in_cancel_stops_queued_sentences():
    async def run():
        mixer = FakeMixer()
        mgr, sess = _session(mixer)
        tts = _tts(seconds_per_char=0.05)
        text = "First sentence here. Second sentence here. Third one here."
        deltas = [text[i:i + 4] for i in range(0, len(text), 4)]
        state = VoiceStream()
        with (
            patch.object(mgr, "stream_voice_reply", lambda *a, **k: (state, _stream_gen(deltas, 0.01, state))),
            patch.object(mgr, "ensure_tts", lambda caps: tts),
        ):
            sess.coordinator.mark_generation_started(speaker_id=1)
            task = asyncio.ensure_future(sess._run_turn((_utt(),), 1))
            sess._in_flight_task = task
            await asyncio.sleep(0.35)
            assert mixer.queued, "expected speech to have started"
            sess._cancel_in_flight()
            try:
                await task
            except asyncio.CancelledError:
                pass
            await asyncio.sleep(0.05)
        return mixer, sess

    mixer, sess = asyncio.run(run())
    assert mixer.stopped >= 1
    assert sess.coordinator.in_flight is False


def test_llama_host_stream_parses_sse():
    async def run():
        from aiohttp import web
        from voice.llm_stream import stream_voice_reply

        async def handler(req):
            body = await req.json()
            assert body.get("stream") is True
            resp = web.StreamResponse()
            await resp.prepare(req)
            for piece in ("Hi", " there", "."):
                await resp.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        state = VoiceStream()
        out = []
        try:
            with patch.dict(os.environ, {"ECHE_PROVIDER": "llamacpp", "ECHE_RUNTIME_URL": f"http://127.0.0.1:{port}"}):
                import core.client as c
                with patch.object(c, "_model", lambda: "m"):
                    async for d in stream_voice_reply("Sam: hi", user_id=1, max_completion_tokens=160, state=state):
                        out.append(d)
        finally:
            await runner.cleanup()
        return out, state

    out, state = asyncio.run(run())
    assert "".join(out) == "Hi there."
    assert state.fallback is False


def test_stream_error_status_requests_fallback():
    async def run():
        from aiohttp import web
        from voice.llm_stream import stream_voice_reply

        async def handler(req):
            return web.Response(status=500, text="nope")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        state = VoiceStream()
        try:
            with patch.dict(os.environ, {"ECHE_PROVIDER": "llamacpp", "ECHE_RUNTIME_URL": f"http://127.0.0.1:{port}"}):
                import core.client as c
                with patch.object(c, "_model", lambda: "m"):
                    async for _ in stream_voice_reply("Sam: hi", user_id=1, max_completion_tokens=160, state=state):
                        pass
        finally:
            await runner.cleanup()
        return state

    state = asyncio.run(run())
    assert state.fallback is True
