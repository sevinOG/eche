"""Text-to-speech backend interface (owner: Rivet)."""

from __future__ import annotations

from voice.capabilities import VoiceCaps


class TTSBackend:
    async def synthesize(self, text: str, voice_id: str) -> bytes:
        """Synthesize text to s16le 48 kHz stereo PCM bytes."""
        raise NotImplementedError("Implemented by Rivet")

    async def unload(self) -> None:
        raise NotImplementedError("Implemented by Rivet")


def get_tts(caps: VoiceCaps) -> TTSBackend:
    raise NotImplementedError("Implemented by Rivet")
