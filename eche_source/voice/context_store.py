"""Per-guild light voice context store backed by bot memory channel (owner: Relay A)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VoiceSettings:
    voice_id: str | None = None
    addressing: str = "name"
    barge_in: str = "addressed_clear"


class VoiceContextStore:
    def __init__(self, bot=None) -> None:
        self.bot = bot

    async def load(self, guild_id) -> None:
        raise NotImplementedError("Implemented by Relay A")

    def add_utterance(
        self, guild_id, speaker_id, speaker_name, text: str, ts: float
    ) -> None:
        raise NotImplementedError("Implemented by Relay A")

    def add_reply(self, guild_id, text: str, ts: float) -> None:
        raise NotImplementedError("Implemented by Relay A")

    def prompt_context(self, guild_id, max_chars: int = 1500) -> str:
        raise NotImplementedError("Implemented by Relay A")

    def get_settings(self, guild_id) -> VoiceSettings:
        raise NotImplementedError("Implemented by Relay A")

    async def set_settings(self, guild_id, settings: VoiceSettings) -> None:
        raise NotImplementedError("Implemented by Relay A")

    async def flush(self, guild_id) -> None:
        raise NotImplementedError("Implemented by Relay A")
