"""Music + speech PCM mixer with ducking (owner: Grok Build)."""

from __future__ import annotations

import asyncio

import discord


class MixingAudioSource(discord.AudioSource):
    duck_level: float = 0.25

    def set_music(self, source: discord.AudioSource | None) -> None:
        raise NotImplementedError("Implemented by Grok Build")

    def play_speech(self, pcm: bytes) -> asyncio.Future:
        raise NotImplementedError("Implemented by Grok Build")

    def stop_speech(self) -> None:
        raise NotImplementedError("Implemented by Grok Build")

    def read(self) -> bytes:
        raise NotImplementedError("Implemented by Grok Build")


def attach_or_wrap(voice_client) -> MixingAudioSource:
    """Attach a MixingAudioSource to voice_client, wrapping any active music source."""
    raise NotImplementedError("Implemented by Grok Build")
