"""Discord voice-message input/output helpers (owner: Relay 1)."""

from __future__ import annotations


def is_voice_message(message) -> bool:
    raise NotImplementedError("Implemented by Relay 1")


async def fetch_voice_audio(message) -> tuple[bytes, int, int]:
    """Return (pcm_bytes, sample_rate, channels) for a Discord voice message."""
    raise NotImplementedError("Implemented by Relay 1")


async def send_voice_reply(message, pcm: bytes, text_fallback: str) -> None:
    """Encode s16le 48 kHz stereo PCM as OGG/Opus voice message and reply."""
    raise NotImplementedError("Implemented by Relay 1")
