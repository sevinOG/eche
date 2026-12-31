"""Voice capability probe (owner: Rivet)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VoiceCaps:
    native_audio_in: bool
    native_audio_out: bool
    notes: str = ""


async def probe_voice_caps(bot, guild_id) -> VoiceCaps:
    raise NotImplementedError("Implemented by Rivet")
