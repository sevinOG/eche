"""Per-speaker Discord VC audio receive, VAD, and endpointing.

Uses discord-ext-voice-recv (voice_recv.AudioSink) when installed, and exposes
the pure SpeakerVADTracker so unit tests can feed synthetic PCM frames with a
fake clock and verify onset filtering, silence endpointing, packet-timeout
flushing, and chaotic multi-speaker isolation.
"""

from __future__ import annotations

import array
import logging
import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Callable

from voice import PCM_CHANNELS, PCM_FRAME_BYTES, PCM_SAMPLE_RATE, PCM_SAMPLE_WIDTH

try:
    from discord.ext import voice_recv as _voice_recv
except Exception:
    _voice_recv = None

log = logging.getLogger("voice.receiver")

from voice import stage_log  # noqa: E402


def voice_recv_available() -> bool:
    """True when discord-ext-voice-recv is importable."""
    return _voice_recv is not None


def pcm_rms(pcm: bytes) -> float:
    """Root-mean-square amplitude of s16le PCM bytes (0..32768)."""
    if not pcm or len(pcm) < 2:
        return 0.0
    usable = len(pcm) - (len(pcm) % 2)
    samples = array.array("h")
    samples.frombytes(pcm[:usable])
    if not samples:
        return 0.0
    acc = 0.0
    for s in samples:
        acc += float(s) * float(s)
    return math.sqrt(acc / len(samples))


def pcm_duration_s(
    pcm: bytes,
    sample_rate: int = PCM_SAMPLE_RATE,
    channels: int = PCM_CHANNELS,
    sample_width: int = PCM_SAMPLE_WIDTH,
) -> float:
    denom = max(1, int(sample_rate) * int(channels) * int(sample_width))
    return len(pcm) / float(denom)


@dataclass(frozen=True)
class VADConfig:
    sample_rate: int = PCM_SAMPLE_RATE
    channels: int = PCM_CHANNELS
    energy_threshold: float = 450.0     # s16le RMS threshold for speech frame
    min_mean_rms: float = 350.0         # reject very quiet hum / background bleed
    min_speech_frames: int = 3          # consecutive loud frames (~60ms) to trigger onset
    silence_timeout_s: float = 0.60     # silence / packet gap to end utterance (was 0.75)
    min_utterance_s: float = 0.35       # drop clicks, pops, single coughs
    max_utterance_s: float = 12.0       # hard cap per utterance so long monologues flush
    pre_roll_frames: int = 3            # keep ~60ms before speech onset


@dataclass(frozen=True)
class SpeechSegment:
    speaker_id: int
    speaker_name: str
    pcm: bytes
    sample_rate: int
    channels: int
    started_ts: float
    ended_ts: float
    duration_s: float
    mean_rms: float


@dataclass
class _SpeakerState:
    speaker_id: int
    speaker_name: str
    in_speech: bool = False
    consecutive_loud: int = 0
    pre_roll: list[bytes] = field(default_factory=list)
    frames: list[bytes] = field(default_factory=list)
    rms_values: list[float] = field(default_factory=list)
    started_ts: float = 0.0
    last_voice_ts: float = 0.0
    last_packet_ts: float = 0.0


class SpeakerVADTracker:
    """Per-speaker VAD + endpointing state machine (thread-safe via caller or lock)."""

    def __init__(
        self,
        config: VADConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        bot_user_id: int | None = None,
    ) -> None:
        self.config = config or VADConfig()
        self._clock = clock
        self._bot_user_id = int(bot_user_id) if bot_user_id is not None else None
        self._speakers: dict[int, _SpeakerState] = {}

    def _finalize(self, state: _SpeakerState, end_ts: float) -> SpeechSegment | None:
        if not state.in_speech or not state.frames:
            self._reset_state(state)
            return None
        pcm = b"".join(state.frames)
        dur = pcm_duration_s(pcm, self.config.sample_rate, self.config.channels)
        mean_rms = (
            sum(state.rms_values) / len(state.rms_values) if state.rms_values else 0.0
        )
        seg = SpeechSegment(
            speaker_id=state.speaker_id,
            speaker_name=state.speaker_name,
            pcm=pcm,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            started_ts=state.started_ts,
            ended_ts=end_ts,
            duration_s=dur,
            mean_rms=mean_rms,
        )
        self._reset_state(state)
        if dur < self.config.min_utterance_s:
            return None
        if mean_rms < self.config.min_mean_rms:
            return None
        return seg

    def _reset_state(self, state: _SpeakerState) -> None:
        state.in_speech = False
        state.consecutive_loud = 0
        state.pre_roll.clear()
        state.frames.clear()
        state.rms_values.clear()
        state.started_ts = 0.0
        state.last_voice_ts = 0.0

    def feed_pcm(
        self,
        speaker_id: int,
        speaker_name: str,
        pcm: bytes,
        *,
        is_bot: bool = False,
        now: float | None = None,
    ) -> list[SpeechSegment]:
        """Feed one PCM frame for a speaker. Returns any completed SpeechSegments."""
        if is_bot:
            return []
        uid = int(speaker_id)
        if self._bot_user_id is not None and uid == self._bot_user_id:
            return []
        if not pcm:
            return []

        ts = self._clock() if now is None else float(now)
        state = self._speakers.get(uid)
        if state is None:
            state = _SpeakerState(
                speaker_id=uid,
                speaker_name=str(speaker_name or uid),
            )
            self._speakers[uid] = state
        elif speaker_name:
            state.speaker_name = str(speaker_name)

        state.last_packet_ts = ts
        rms = pcm_rms(pcm)
        loud = rms >= self.config.energy_threshold
        emitted: list[SpeechSegment] = []

        if not state.in_speech:
            if loud:
                state.consecutive_loud += 1
                state.pre_roll.append(pcm)
                if state.consecutive_loud >= self.config.min_speech_frames:
                    state.in_speech = True
                    state.frames.extend(state.pre_roll)
                    state.pre_roll.clear()
                    state.rms_values.append(rms)
                    state.started_ts = ts
                    state.last_voice_ts = ts
            else:
                state.consecutive_loud = 0
                state.pre_roll.append(pcm)
                if len(state.pre_roll) > self.config.pre_roll_frames:
                    del state.pre_roll[: len(state.pre_roll) - self.config.pre_roll_frames]
            return emitted

        # Currently inside an active utterance.
        state.frames.append(pcm)
        if loud:
            state.rms_values.append(rms)
            state.last_voice_ts = ts

        elapsed = ts - state.started_ts
        silence_for = ts - state.last_voice_ts

        if elapsed >= self.config.max_utterance_s:
            seg = self._finalize(state, ts)
            if seg is not None:
                emitted.append(seg)
        elif not loud and silence_for >= self.config.silence_timeout_s:
            seg = self._finalize(state, ts)
            if seg is not None:
                emitted.append(seg)

        return emitted

    def poll_timeouts(self, *, now: float | None = None) -> list[SpeechSegment]:
        """Flush speakers whose audio stream went silent (Discord DTX stops sending packets)."""
        ts = self._clock() if now is None else float(now)
        emitted: list[SpeechSegment] = []
        for state in list(self._speakers.values()):
            if not state.in_speech:
                continue
            gap = ts - max(state.last_voice_ts, state.last_packet_ts)
            elapsed = ts - state.started_ts
            if gap >= self.config.silence_timeout_s or elapsed >= self.config.max_utterance_s:
                seg = self._finalize(state, ts)
                if seg is not None:
                    emitted.append(seg)
        return emitted

    def clear(self) -> None:
        self._speakers.clear()


class VoiceReceiver:
    """Bridges discord-ext-voice-recv AudioSink callbacks onto an asyncio loop."""

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        on_segment: Callable[[SpeechSegment], None],
        vad_config: VADConfig | None = None,
        bot_user_id: int | None = None,
    ) -> None:
        self.loop = loop
        self.on_segment = on_segment
        self.tracker = SpeakerVADTracker(vad_config, bot_user_id=bot_user_id)
        self._sink = None
        self._vc = None
        self._listening = False

    @property
    def listening(self) -> bool:
        return self._listening

    def _dispatch(self, segments: list[SpeechSegment]) -> None:
        for seg in segments:
            try:
                self.loop.call_soon_threadsafe(self.on_segment, seg)
            except RuntimeError:
                pass

    def poll_timeouts(self) -> None:
        segments = self.tracker.poll_timeouts()
        for seg in segments:
            try:
                self.on_segment(seg)
            except Exception:
                pass

    def start(self, voice_client) -> bool:
        """Attach an AudioSink to voice_client. Returns False if receive isn't available."""
        if _voice_recv is None:
            return False
        listen_fn = getattr(voice_client, "listen", None)
        if not callable(listen_fn):
            return False

        receiver = self

        class _EcheAudioSink(_voice_recv.AudioSink):
            def wants_opus(self) -> bool:
                return False

            def write(self, user, data) -> None:
                if user is None:
                    stage_log.bump("sink_user_unknown")
                    return
                pcm = getattr(data, "pcm", None)
                if not pcm:
                    stage_log.bump("sink_empty_pcm")
                    return
                stage_log.bump("sink_frames")
                if pcm_rms(pcm) >= receiver.tracker.config.energy_threshold:
                    stage_log.bump("sink_loud_frames")
                name = (
                    getattr(user, "display_name", None)
                    or getattr(user, "name", None)
                    or str(getattr(user, "id", 0))
                )
                segments = receiver.tracker.feed_pcm(
                    getattr(user, "id", 0),
                    name,
                    bytes(pcm),
                    is_bot=bool(getattr(user, "bot", False)),
                )
                if segments:
                    stage_log.bump("vad_segments", len(segments))
                    receiver._dispatch(segments)

            def cleanup(self) -> None:
                receiver.tracker.clear()

        self._sink = _EcheAudioSink()
        self._vc = voice_client
        try:
            from voice import dave_receive

            if not dave_receive.install():
                log.warning("voice: DAVE receive patch not installed; encrypted audio may not decode")
        except Exception as exc:
            log.warning("voice: DAVE receive patch failed: %s", type(exc).__name__)
        listen_fn(self._sink)
        self._listening = True
        return True

    def stop(self) -> None:
        if self._vc is not None:
            stop_fn = getattr(self._vc, "stop_listening", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception:
                    pass
        self._listening = False
        self._sink = None
        self._vc = None
        self.tracker.clear()
