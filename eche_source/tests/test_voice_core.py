"""Unit tests for the core Eche voice-chat slice: commands, VAD/receiver, turns/barge-in, session."""

from __future__ import annotations

import asyncio
import math
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from discord.ext import commands

from voice import PCM_CHANNELS, PCM_FRAME_BYTES, PCM_SAMPLE_RATE
from voice.capabilities import VoiceCaps
from voice.commands import VoiceChat, match_voice
from voice.context_store import VoiceSettings
from voice.receiver import SpeakerVADTracker, VADConfig, pcm_rms
from voice.session import VoiceManager
from voice.stt import Transcript
from voice.turns import (
    TurnConfig,
    TurnCoordinator,
    is_addressed_to_bot,
    is_intelligible_transcript,
)
from voice.voices import Voice


def _sine_pcm(amplitude: int, duration_ms: int = 20, freq: float = 440.0) -> bytes:
    """Generate s16le 48 kHz stereo PCM bytes of a pure sine wave."""
    n_frames = int(PCM_SAMPLE_RATE * duration_ms / 1000)
    out = bytearray()
    for i in range(n_frames):
        val = int(amplitude * math.sin(2.0 * math.pi * freq * i / PCM_SAMPLE_RATE))
        val = max(-32767, min(32767, val))
        out.extend(struct.pack("<hh", val, val))
    return bytes(out)


def _silence_pcm(duration_ms: int = 20) -> bytes:
    n_frames = int(PCM_SAMPLE_RATE * duration_ms / 1000)
    return b"\x00" * (n_frames * PCM_CHANNELS * 2)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


# ---------------------------------------------------------------------------
# 1. Per-speaker VAD & endpointing
# ---------------------------------------------------------------------------

def test_vad_drops_clicks_and_quiet_hum():
    clk = FakeClock()
    tracker = SpeakerVADTracker(VADConfig(), clock=clk)
    loud = _sine_pcm(4000, 20)
    hum = _sine_pcm(100, 20)
    silence = _silence_pcm(20)

    # Single 20ms click -> does not trigger speech onset (needs 3 consecutive loud frames)
    assert tracker.feed_pcm(1, "Alice", loud) == []
    clk.advance(0.02)
    assert tracker.feed_pcm(1, "Alice", silence) == []

    # Quiet background hum for 1 second -> never triggers
    for _ in range(50):
        clk.advance(0.02)
        assert tracker.feed_pcm(1, "Alice", hum) == []

    clk.advance(2.0)
    assert tracker.poll_timeouts() == []


def test_vad_endpoints_on_silence_and_dtx_packet_timeout():
    clk = FakeClock()
    tracker = SpeakerVADTracker(VADConfig(silence_timeout_s=0.5, min_utterance_s=0.3), clock=clk)
    loud = _sine_pcm(5000, 20)
    silence = _silence_pcm(20)

    # 25 loud frames = 0.50s of speech
    for _ in range(25):
        assert tracker.feed_pcm(10, "Alice", loud) == []
        clk.advance(0.02)

    # Feed silence frames until endpointing triggers
    emitted = []
    for _ in range(30):
        emitted.extend(tracker.feed_pcm(10, "Alice", silence))
        clk.advance(0.02)
    assert len(emitted) == 1
    seg = emitted[0]
    assert seg.speaker_id == 10
    assert seg.speaker_name == "Alice"
    assert seg.duration_s >= 0.45
    assert seg.mean_rms > 2000

    # Now test Discord DTX packet-stop timeout via poll_timeouts()
    for _ in range(25):
        assert tracker.feed_pcm(10, "Alice", loud) == []
        clk.advance(0.02)
    assert tracker.poll_timeouts() == []
    clk.advance(0.6)
    timed_out = tracker.poll_timeouts()
    assert len(timed_out) == 1
    assert timed_out[0].speaker_id == 10


def test_vad_isolates_multiple_speakers_and_ignores_bots():
    clk = FakeClock()
    tracker = SpeakerVADTracker(VADConfig(silence_timeout_s=0.4, min_utterance_s=0.3), clock=clk, bot_user_id=999)
    loud = _sine_pcm(4500, 20)

    # Bot and self audio are ignored
    for _ in range(30):
        assert tracker.feed_pcm(999, "Eche", loud) == []
        assert tracker.feed_pcm(888, "OtherBot", loud, is_bot=True) == []
        assert tracker.feed_pcm(1, "Alice", loud) == []
        assert tracker.feed_pcm(2, "Bob", loud) == []
        clk.advance(0.02)

    clk.advance(0.5)
    segs = tracker.poll_timeouts()
    assert {s.speaker_id for s in segs} == {1, 2}


def test_pcm_rms_sanity():
    assert pcm_rms(_silence_pcm(20)) == 0.0
    assert 2000 < pcm_rms(_sine_pcm(4000, 20)) < 3200


# ---------------------------------------------------------------------------
# 2. Turn-taking, debounce, barge-in, addressing & rate limiting
# ---------------------------------------------------------------------------

def test_transcript_intelligibility_filters_noise_and_hallucinations():
    cfg = TurnConfig()
    assert is_intelligible_transcript(Transcript("Thank you.", 0.9, 0.1, "en", 1.0), cfg)[0] is False
    assert is_intelligible_transcript(Transcript("[BLANK_AUDIO]", 0.9, 0.1, "en", 1.0), cfg)[0] is False
    assert is_intelligible_transcript(Transcript("uh um uh", 0.9, 0.1, "en", 1.0), cfg)[0] is False
    assert is_intelligible_transcript(Transcript("hey eche what's up", 0.1, 0.1, "en", 1.0), cfg)[0] is False
    assert is_intelligible_transcript(Transcript("hey eche what's up", 0.8, 0.9, "en", 1.0), cfg)[0] is False
    assert is_intelligible_transcript(Transcript("hey eche what's up", 0.8, 0.1, "en", 0.1), cfg)[0] is False
    assert is_intelligible_transcript(Transcript("hey eche what's up", 0.85, 0.05, "en", 1.2), cfg)[0] is True


def test_debounce_merges_utterances_into_single_turn():
    clk = FakeClock()
    coord = TurnCoordinator(TurnConfig(addressing="name", debounce_s=0.6), clock=clk)

    d1 = coord.on_transcript(1, "Alice", Transcript("hey eche", 0.9, 0.05, "en", 0.8))
    assert d1.action == "buffer"
    clk.advance(0.3)
    d2 = coord.on_transcript(1, "Alice", Transcript("what time is it", 0.9, 0.05, "en", 0.9))
    assert d2.action == "buffer"

    # Not ready yet after 0.3s
    clk.advance(0.3)
    assert coord.flush_ready().action == "buffer"

    # Ready after full debounce window
    clk.advance(0.35)
    ready = coord.flush_ready()
    assert ready.action == "respond"
    assert len(ready.utterances) == 2
    assert ready.utterances[0].text == "hey eche"
    assert ready.utterances[1].text == "what time is it"


def test_single_inflight_and_barge_in_policies():
    clk = FakeClock()
    coord = TurnCoordinator(
        TurnConfig(addressing="name", barge_in="addressed_clear", debounce_s=0.5),
        clock=clk,
    )
    coord.mark_generation_started(speaker_id=1)

    # Random unaddressed chatter does NOT cancel in-flight generation
    d_chat = coord.on_transcript(2, "Bob", Transcript("bro pass the ammo", 0.9, 0.05, "en", 1.0))
    assert d_chat.action == "buffer"
    assert d_chat.reason == "in_flight_queued"

    # Low-confidence addressed mumble does NOT cancel in-flight generation
    d_mumble = coord.on_transcript(1, "Alice", Transcript("eche uh", 0.40, 0.1, "en", 0.6))
    assert d_mumble.action == "buffer"

    # Clear, high-confidence utterance addressed to Eche triggers barge-in and merges queued context
    d_barge = coord.on_transcript(1, "Alice", Transcript("hey eche actually tell me a joke", 0.92, 0.02, "en", 1.5))
    assert d_barge.action == "barge_in"
    assert len(d_barge.utterances) == 3

    # Explicit stop returns stop_only
    d_stop = coord.on_transcript(1, "Alice", Transcript("eche stop", 0.9, 0.05, "en", 0.7))
    assert d_stop.action == "stop_only"

    # barge_in="never" never cancels
    coord.update_config(barge_in="never")
    d_never = coord.on_transcript(1, "Alice", Transcript("hey eche interrupt now", 0.95, 0.01, "en", 1.2))
    assert d_never.action == "buffer"


def test_addressing_auto_and_rate_limiting():
    clk = FakeClock()
    coord = TurnCoordinator(
        TurnConfig(addressing="auto", debounce_s=0.0, min_reply_interval_s=3.0),
        clock=clk,
    )

    # Solo speaker in VC -> auto responds without name
    d1 = coord.on_transcript(1, "Alice", Transcript("how is the weather", 0.9, 0.05, "en", 1.1))
    assert d1.action == "respond"
    coord.mark_generation_started(speaker_id=1)
    coord.mark_generation_finished(spoke=True, speaker_id=1)

    # Immediate second utterance -> rate limited (buffered)
    clk.advance(0.5)
    d2 = coord.on_transcript(1, "Alice", Transcript("and tomorrow", 0.9, 0.05, "en", 0.8))
    assert d2.action == "buffer"
    assert d2.reason == "rate_limited"

    # After cooldown -> allowed
    clk.advance(3.0)
    assert coord.flush_ready().action == "respond"

    # Second speaker joins -> crowded VC; unaddressed chatter from Bob is ignored
    clk.advance(1.0)
    d3 = coord.on_transcript(2, "Bob", Transcript("wait did you see that", 0.9, 0.05, "en", 1.0))
    assert d3.action == "ignore"
    assert d3.reason == "not_addressed"

    # Addressed utterance from Bob in crowded VC -> responds
    clk.advance(3.0)
    d4 = coord.on_transcript(2, "Bob", Transcript("hey eche what do you think", 0.9, 0.05, "en", 1.2))
    assert d4.action == "respond"


def test_is_addressed_to_bot_variants():
    assert is_addressed_to_bot("Hey Eche, play jazz") is True
    assert is_addressed_to_bot("echey can you hear me") is True
    assert is_addressed_to_bot("checking the schedule") is False


# ---------------------------------------------------------------------------
# 3. Commands & permissions
# ---------------------------------------------------------------------------

def test_voice_commands_allow_owner_or_guild_admin_and_deny_others_and_dms():
    bot = MagicMock()
    cog = VoiceChat(bot)

    all_cmds = (
        cog.voice_group,
        cog.voice_on,
        cog.voice_off,
        cog.voice_list,
        cog.voice_set,
        cog.voice_addressing,
        cog.voice_bargein,
    )
    for cmd in all_cmds:
        assert cmd.checks, f"{cmd.name} must have owner/admin check"

    def _ctx(*, is_owner: bool, is_admin: bool, in_guild: bool):
        return SimpleNamespace(
            bot=SimpleNamespace(
                is_owner=AsyncMock(return_value=is_owner),
                can_run=AsyncMock(return_value=True),
            ),
            guild=SimpleNamespace(id=42) if in_guild else None,
            author=SimpleNamespace(
                id=123,
                guild_permissions=SimpleNamespace(administrator=is_admin),
            ),
            command=None,
        )

    async def _run():
        for cmd in all_cmds:
            # Bot owner in guild -> allowed
            assert await cmd.can_run(_ctx(is_owner=True, is_admin=False, in_guild=True)) is True
            # Server Administrator (non-owner) in guild -> allowed
            assert await cmd.can_run(_ctx(is_owner=False, is_admin=True, in_guild=True)) is True
            # Regular guild member -> denied
            assert await cmd.can_run(_ctx(is_owner=False, is_admin=False, in_guild=True)) is False
            # DMs -> denied (even for bot owner)
            assert await cmd.can_run(_ctx(is_owner=True, is_admin=True, in_guild=False)) is False

    asyncio.run(_run())


def test_match_voice_lookup():
    catalog = [
        Voice("af_heart", "Heart (female, American)", "kokoro", "Warm"),
        Voice("am_adam", "Adam (male, American)", "kokoro", "Deep"),
    ]
    assert match_voice("af_heart", catalog).id == "af_heart"
    assert match_voice("heart", catalog).id == "af_heart"
    assert match_voice("Adam (male, American)", catalog).id == "am_adam"
    assert match_voice("nonexistent", catalog) is None


# ---------------------------------------------------------------------------
# 4. Session lifecycle, lazy unload, music coexistence, voice messages
# ---------------------------------------------------------------------------

def test_session_lifecycle_unload_and_music_coexistence():
    async def _run():
        bot = MagicMock()
        bot.user = SimpleNamespace(id=999)
        bot.loop = asyncio.get_running_loop()
        bot.get_cog = MagicMock(return_value=None)

        fake_store = MagicMock()
        fake_store.load = AsyncMock()
        fake_store.get_settings = MagicMock(return_value=VoiceSettings(voice_id="af_heart"))
        fake_store.flush = AsyncMock()
        fake_store.add_utterance = MagicMock()
        fake_store.add_reply = MagicMock()

        fake_vc = MagicMock()
        fake_vc.is_connected = MagicMock(return_value=True)
        fake_vc.is_playing = MagicMock(return_value=False)
        fake_vc.disconnect = AsyncMock()
        fake_vc.listen = MagicMock()
        fake_vc.stop_listening = MagicMock()

        fake_stt = MagicMock()
        fake_stt.unload = AsyncMock()
        fake_tts = MagicMock()
        fake_tts.unload = AsyncMock()

        fake_mixer = MagicMock()
        fake_mixer.stop_speech = MagicMock()

        mgr = VoiceManager(bot, context_store=fake_store)
        ctx = SimpleNamespace(guild=SimpleNamespace(id=42), author=SimpleNamespace(voice=SimpleNamespace(channel=SimpleNamespace(name="General", guild=SimpleNamespace(id=42)))))

        with (
            patch.object(mgr, "_connect_vc", AsyncMock(return_value=fake_vc)),
            patch("voice.session.probe_voice_caps", AsyncMock(return_value=VoiceCaps(False, False, "test"))),
            patch("voice.session.attach_or_wrap", MagicMock(return_value=fake_mixer)),
            patch("voice.session.get_stt", MagicMock(return_value=fake_stt)),
            patch("voice.session.get_tts", MagicMock(return_value=fake_tts)),
        ):
            res = await mgr.start_session(ctx, ctx.author.voice.channel)
            assert res.channel_name == "General"
            assert res.voice_id == "af_heart"
            assert res.mixer_attached is True
            assert mgr.is_voice_enabled(42) is True

            # Lazily load both backends
            mgr.ensure_stt(res.caps)
            mgr.ensure_tts(res.caps)

            # Stop with no music playing -> disconnects & unloads models
            stop = await mgr.stop_session(42)
            assert stop.was_active is True
            assert stop.disconnected is True
            assert stop.stayed_for_music is False
            assert stop.unloaded_models is True
            fake_vc.disconnect.assert_awaited_once()
            fake_stt.unload.assert_awaited_once()
            fake_tts.unload.assert_awaited_once()
            fake_store.flush.assert_awaited_once_with(42)

            # Restart with Music cog actively playing -> stop stays connected for music
            music_cog = SimpleNamespace(playing=True, vc=fake_vc)
            bot.get_cog = MagicMock(return_value=music_cog)
            fake_vc.disconnect.reset_mock()
            await mgr.start_session(ctx, ctx.author.voice.channel)
            stop2 = await mgr.stop_session(42)
            assert stop2.stayed_for_music is True
            assert stop2.disconnected is False
            fake_vc.disconnect.assert_not_awaited()

    asyncio.run(_run())


def test_voice_message_routing_respects_toggle_and_capability_probe():
    async def _run():
        bot = MagicMock()
        bot.user = SimpleNamespace(id=999)
        bot.loop = asyncio.get_running_loop()
        bot.get_cog = MagicMock(return_value=None)

        fake_store = MagicMock()
        fake_store.load = AsyncMock()
        fake_store.get_settings = MagicMock(return_value=VoiceSettings(voice_id="am_adam"))
        fake_store.flush = AsyncMock()
        fake_store.add_utterance = MagicMock()
        fake_store.add_reply = MagicMock()
        fake_store.prompt_context = MagicMock(return_value="")

        mgr = VoiceManager(bot, context_store=fake_store)
        msg = SimpleNamespace(
            guild=SimpleNamespace(id=77),
            author=SimpleNamespace(id=55, display_name="Alice", name="alice"),
            reply=AsyncMock(),
        )

        # Voice is OFF -> returns False immediately so normal text/watch flow runs
        assert await mgr.handle_voice_message(msg) is False

        # Enable voice for guild 77 with native_audio_in=True -> STT must NOT be called!
        fake_vc = MagicMock(is_connected=MagicMock(return_value=True), disconnect=AsyncMock())
        fake_stt = MagicMock(transcribe=AsyncMock(), unload=AsyncMock())
        fake_tts = MagicMock(synthesize=AsyncMock(return_value=b"\x01\x02" * 100), unload=AsyncMock())
        send_reply = AsyncMock()

        ctx = SimpleNamespace(guild=msg.guild, author=SimpleNamespace(voice=SimpleNamespace(channel=SimpleNamespace(name="VC", guild=msg.guild))))
        with (
            patch.object(mgr, "_connect_vc", AsyncMock(return_value=fake_vc)),
            patch("voice.session.probe_voice_caps", AsyncMock(return_value=VoiceCaps(True, False, "native-in"))),
            patch("voice.session.attach_or_wrap", MagicMock(return_value=None)),
            patch("voice.session.is_voice_message", MagicMock(return_value=True)),
            patch("voice.session.fetch_voice_audio", AsyncMock(return_value=(_sine_pcm(1000, 40), 48000, 2))),
            patch("voice.session.get_stt", MagicMock(return_value=fake_stt)),
            patch("voice.session.get_tts", MagicMock(return_value=fake_tts)),
            patch("voice.session.send_voice_reply", send_reply),
            patch.object(mgr, "generate_voice_reply", AsyncMock(return_value="Hey Alice, loud and clear!")),
        ):
            await mgr.start_session(ctx, ctx.author.voice.channel)
            handled = await mgr.handle_voice_message(msg)
            assert handled is True
            fake_stt.transcribe.assert_not_awaited()
            fake_tts.synthesize.assert_awaited_once_with("Hey Alice, loud and clear!", "am_adam")
            send_reply.assert_awaited_once()
            await mgr.stop_session(77)

    asyncio.run(_run())
