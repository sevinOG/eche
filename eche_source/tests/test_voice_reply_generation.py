"""Voice replies must call call_groq_turn with arguments it accepts (live TypeError: media_parts)."""
from __future__ import annotations

import asyncio
import inspect
import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from core.client import call_groq_turn  # noqa: E402
from voice.session import VoiceManager  # noqa: E402
from voice.turns import Utterance  # noqa: E402


def _utt(text="Hello, can you hear me?"):
    return Utterance(
        speaker_id=1,
        speaker_name="Sam",
        text=text,
        confidence=0.7,
        no_speech_prob=0.01,
        duration_s=1.5,
        ts=0.0,
        addressed=True,
    )


def _strict_call():
    sig = inspect.signature(call_groq_turn)

    async def fake(*args, **kwargs):
        sig.bind(*args, **kwargs)
        fake.kwargs = kwargs
        return SimpleNamespace(reply="Yes, I can hear you.")

    fake.kwargs = {}
    return fake


def test_generate_voice_reply_uses_supported_arguments():
    fake = _strict_call()
    mgr = VoiceManager(None)

    async def run():
        with patch("core.client.call_groq_turn", fake):
            return await mgr.generate_voice_reply(1, (_utt(),))

    assert asyncio.run(run()) == "Yes, I can hear you."
    assert "media_parts" not in fake.kwargs


def test_native_audio_parts_go_through_images():
    fake = _strict_call()
    mgr = VoiceManager(None)
    part = {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}

    async def run():
        with patch("core.client.call_groq_turn", fake):
            return await mgr.generate_voice_reply(1, (_utt(),), media_parts=[part])

    asyncio.run(run())
    assert fake.kwargs.get("images") == [part]
