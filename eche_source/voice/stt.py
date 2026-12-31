"""Speech-to-text backend interface (owner: Rivet)."""

from __future__ import annotations

from dataclasses import dataclass

from voice.capabilities import VoiceCaps


@dataclass
class Transcript:
    text: str
    confidence: float
    no_speech_prob: float
    language: str | None
    duration_s: float


class STTBackend:
    async def transcribe(
        self, pcm: bytes, sample_rate: int = 48000, channels: int = 2
    ) -> Transcript:
        raise NotImplementedError("Implemented by Rivet")

    async def unload(self) -> None:
        raise NotImplementedError("Implemented by Rivet")


def get_stt(caps: VoiceCaps) -> STTBackend:
    raise NotImplementedError("Implemented by Rivet")
