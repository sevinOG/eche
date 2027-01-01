"""Per-guild Discord voice-chat session lifecycle and VoiceManager."""

from __future__ import annotations

import asyncio
import io
import re
import time
import wave
from dataclasses import dataclass
from typing import Any

from core.debuglog import dprint
from voice import stage_log
from voice import PCM_CHANNELS, PCM_FRAME_BYTES, PCM_SAMPLE_RATE, PCM_SAMPLE_WIDTH
from voice.capabilities import VoiceCaps, probe_voice_caps
from voice.context_store import VoiceContextStore, VoiceSettings
from voice.mixer import MixingAudioSource, attach_or_wrap
from voice.speech_gain import amplify_speech
from voice.receiver import SpeechSegment, VADConfig, VoiceReceiver, voice_recv_available
from voice import stt_backlog
from voice.stt_backlog import QueuedSegment
from voice.stt import STTBackend, Transcript, get_stt
from voice.tts import TTSBackend, get_tts
from voice.turns import TurnConfig, TurnCoordinator, Utterance
from voice.voice_message import fetch_voice_audio, is_voice_message, send_voice_reply
from voice.voices import default_voice_id

_VOICE_SYSTEM_PREFIX = "You are speaking live in a Discord voice channel. "
_VOICE_SYSTEM_SUFFIX = (
    "Reply in 1 or 2 short, natural spoken sentences, unless the speaker asks for detail. "
    "Start with a short sentence. "
    "Do not use markdown, bullet points, code blocks, links, or emojis. "
    "Keep it conversational and concise. "
    "Respond only to the latest addressed utterance, the speech under MOST RECENT MESSAGE. "
    "Do not recap, summarize, or bring up background context, memory, or earlier topics "
    "unless the speaker asks about them. "
    "Earlier lines are labeled by speaker; use them only to understand what the latest speech refers to."
)
_VOICE_SYSTEM_HINT = (
    _VOICE_SYSTEM_PREFIX
    + "Your name is Eche. People may also address you as bot, robot, or Echelon; "
    + "those refer to you, but your name remains Eche. "
    + _VOICE_SYSTEM_SUFFIX
)


def voice_system_hint() -> str:
    from core.bot_identity import voice_identity_prompt

    return _VOICE_SYSTEM_PREFIX + voice_identity_prompt() + _VOICE_SYSTEM_SUFFIX

# Voice context caps. The live exchange right before the latest speech comes
# first; the compacted "Earlier:" summary only rides along when it shares a
# topic word with the latest speech.
_VOICE_CONTEXT_CHARS = 1500
_VOICE_RECENT_LINES = 6
_VOICE_RECENT_CHARS = 700
_VOICE_EARLIER_CHARS = 300

_LATEST_HEADER = "=== MOST RECENT MESSAGE ==="
_VOICE_BACKGROUND_HEADER = (
    "=== BACKGROUND MEMORY (earlier voice chat; often not relevant, "
    "use only if the latest speech needs it, never recite it) ==="
)
_VOICE_RECENT_HEADER = "=== RECENT CONVERSATION (live, in order, before the latest speech) ==="

_TOPIC_STOPWORDS = frozenset(
    """about after again also because been before being could does doing done eche each
    even ever from have having here into just know like make more most much only other
    really said says should some such than that their them then there these they thing
    things think this those very want well were what when where which while will with
    would your yours yeah okay right going gonna gotta kinda sorta stuff actually
    something anything nothing everyone someone""".split()
)
_WORD = re.compile(r"[0-9a-zÀ-ɏ]+")


def _topic_words(text: str) -> set[str]:
    from core.bot_identity import get_bot_name

    bot_low = get_bot_name().strip().lower()
    return {
        w for w in _WORD.findall((text or "").lower())
        if len(w) >= 4 and w not in _TOPIC_STOPWORDS and w != bot_low
    }


def _split_voice_context(ctx: str) -> tuple[str, list[str]]:
    """Split ``prompt_context`` output into (earlier summary, recent lines)."""
    earlier = ""
    recent: list[str] = []
    in_recent = False
    for raw in (ctx or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Earlier:"):
            earlier = line[len("Earlier:"):].strip()
            in_recent = False
            continue
        if line == "Recent:":
            in_recent = True
            continue
        if in_recent:
            recent.append(line)
        elif not earlier:
            recent.append(line)
    return earlier, recent


def _norm_line(line: str) -> str:
    return " ".join((line or "").split()).casefold()


def _drop_latest_from_recent(recent: list[str], latest_lines: list[str]) -> list[str]:
    """The latest speech is recorded before the prompt is built; show it once."""
    kept = list(recent)
    for line in reversed(latest_lines):
        target = _norm_line(line)
        for idx in range(len(kept) - 1, -1, -1):
            if _norm_line(kept[idx]) == target:
                del kept[idx]
                break
    return kept


def _cap_recent(lines: list[str], max_lines: int, max_chars: int) -> list[str]:
    kept = list(lines)[-max_lines:] if max_lines > 0 else []
    while kept and sum(len(x) + 1 for x in kept) > max_chars:
        kept.pop(0)
    return kept


_POLL_INTERVAL_S = 0.05
_FLUSH_INTERVAL_S = 15.0
_VOICE_MAX_TOKENS = 160
_SETTINGS_SAVE_TIMEOUT_S = 20.0
_SETTINGS_SAVES: set = set()


def pcm_to_wav_bytes(
    pcm: bytes,
    sample_rate: int = PCM_SAMPLE_RATE,
    channels: int = PCM_CHANNELS,
    sample_width: int = PCM_SAMPLE_WIDTH,
) -> bytes:
    """Wrap raw s16le PCM bytes in a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(channels))
        wf.setsampwidth(int(sample_width))
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return buf.getvalue()


@dataclass
class StartResult:
    channel_name: str
    voice_id: str
    caps: VoiceCaps
    receiving: bool
    mixer_attached: bool
    notes: str = ""


@dataclass
class StopResult:
    was_active: bool
    disconnected: bool
    stayed_for_music: bool
    unloaded_models: bool


class VoiceSession:
    """Active voice-chat session for one guild."""

    def __init__(
        self,
        *,
        manager: "VoiceManager",
        guild_id: int,
        voice_channel: Any,
        voice_client: Any,
        caps: VoiceCaps,
        settings: VoiceSettings,
        mixer: MixingAudioSource | None = None,
        vad_config: VADConfig | None = None,
        turn_config: TurnConfig | None = None,
    ) -> None:
        self.manager = manager
        self.guild_id = int(guild_id)
        self.voice_channel = voice_channel
        self.voice_client = voice_client
        self.caps = caps
        self.settings = settings
        self.mixer = mixer
        self.active = True

        cfg = turn_config or TurnConfig(
            addressing=_clean_addressing(settings.addressing),
            barge_in=_clean_barge_in(settings.barge_in),
        )
        self.coordinator = TurnCoordinator(cfg)
        bot_uid = getattr(getattr(manager.bot, "user", None), "id", None)
        loop = getattr(manager.bot, "loop", None) or asyncio.get_running_loop()
        self.receiver = VoiceReceiver(
            loop=loop,
            on_segment=self._on_segment,
            vad_config=vad_config,
            bot_user_id=bot_uid,
        )
        self._segment_tasks: set[asyncio.Task] = set()
        self._in_flight_task: asyncio.Task | None = None
        # (speaker_id, utterance ts) -> dict of timing for that segment.
        self._seg_timing: dict[tuple[int, float], dict[str, float]] = {}
        self._stt_pending = 0
        # Segments waiting for speech-to-text, in arrival order. One worker
        # drains it, joining and dropping as the backlog needs.
        self._stt_queue: list[QueuedSegment] = []
        self._stt_running: list[QueuedSegment] = []
        self._stt_seq = 0
        self._stt_wake: asyncio.Event | None = None
        self._stt_worker_task: asyncio.Task | None = None
        # speaker_id -> monotonic time they last addressed Eche.
        self._addressed_at: dict[int, float] = {}
        # speaker_id -> monotonic time of their last finished transcript.
        self._speaker_done_at: dict[int, float] = {}
        # Fast path: speaker of the latest transcript that wants a reply, and
        # when that transcript finished.
        self._fast_speaker: int | None = None
        self._fast_since: float | None = None
        self._poller_task: asyncio.Task | None = None
        self._last_flush_ts: float = time.monotonic()
        self.text_channel: Any = None

    def start_listening(self) -> bool:
        ok = self.receiver.start(self.voice_client)
        self._poller_task = asyncio.create_task(
            self._poll_loop(), name=f"eche-voice-poll-{self.guild_id}"
        )
        return ok

    def apply_settings(self, settings: VoiceSettings) -> None:
        self.settings = settings
        self.coordinator.update_config(
            addressing=_clean_addressing(settings.addressing),
            barge_in=_clean_barge_in(settings.barge_in),
        )

    def _on_segment(self, segment: SpeechSegment) -> None:
        stage_log.bump("segments_dispatched")
        if not self.active:
            stage_log.bump("segments_dropped_inactive")
            return
        why = stt_backlog.skip_reason(
            segment, energy_threshold=float(getattr(self.receiver.tracker.config, "energy_threshold", 450.0))
        )
        if why:
            stage_log.bump("dropped")
            stage_log.event(
                f"stt skip guild={self.guild_id} speaker={segment.speaker_id} reason={why} "
                f"audio_s={float(getattr(segment, 'duration_s', 0.0) or 0.0):.2f}"
            )
            return
        # Counted from dispatch (not from worker start) so a turn does not start
        # while an earlier segment is still waiting for speech-to-text.
        self._stt_pending += 1
        self._stt_seq += 1
        self._stt_queue.append(QueuedSegment(segment=segment, queued_ts=time.monotonic(), seq=self._stt_seq))
        self._ensure_stt_worker()
        if self._stt_wake is not None:
            self._stt_wake.set()

    def _ensure_stt_worker(self) -> None:
        if self._stt_wake is None:
            self._stt_wake = asyncio.Event()
        if self._stt_worker_task is None or self._stt_worker_task.done():
            self._stt_worker_task = asyncio.create_task(
                self._stt_worker(), name=f"eche-voice-stt-worker-{self.guild_id}"
            )
            self._segment_tasks.add(self._stt_worker_task)
            self._stt_worker_task.add_done_callback(self._segment_tasks.discard)

    def _same_speaker_stt_pending(self, speaker_id: int) -> int:
        return (
            stt_backlog.count_speaker(self._stt_queue, speaker_id)
            + stt_backlog.count_speaker(self._stt_running, speaker_id)
        )

    def _drop_stale(self) -> None:
        now = time.monotonic()
        dropped = stt_backlog.stale_drops(self._stt_queue, now, self._addressed_at)
        for q in dropped:
            self._stt_pending = max(0, self._stt_pending - 1)
            stage_log.bump("dropped")
            stage_log.event(
                f"stt drop stale guild={self.guild_id} speaker={q.segment.speaker_id} "
                f"age_s={now - q.queued_ts:.1f} audio_s={float(getattr(q.segment, 'duration_s', 0.0) or 0.0):.2f} "
                f"queued={len(self._stt_queue)}"
            )

    async def _stt_worker(self) -> None:
        try:
            while self.active:
                if not self._stt_queue:
                    assert self._stt_wake is not None
                    self._stt_wake.clear()
                    try:
                        await asyncio.wait_for(self._stt_wake.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    continue
                self._drop_stale()
                if not self._stt_queue:
                    continue
                batch = stt_backlog.plan_batch(self._stt_queue, self._addressed_at, time.monotonic())
                if batch is None:
                    continue
                self._stt_running = list(batch.items)
                if batch.merged:
                    stage_log.bump("merged", batch.merged)
                    stage_log.event(
                        f"stt merge guild={self.guild_id} speaker={batch.speaker_id} "
                        f"parts={len(batch.items)} audio_s={batch.audio_s:.2f}"
                    )
                try:
                    await self._process_segment_inner(batch)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    dprint(f"[voice] stt worker error guild={self.guild_id}: {type(exc).__name__}: {exc}")
                finally:
                    self._stt_running = []
                    self._stt_pending = max(0, self._stt_pending - len(batch.items))
        except asyncio.CancelledError:
            return

    async def _poll_loop(self) -> None:
        try:
            while self.active:
                await asyncio.sleep(_POLL_INTERVAL_S)
                if not self.active:
                    break
                self.receiver.poll_timeouts()
                # Don't start a turn while dispatched speech is still being
                # transcribed: that speech belongs to this turn, and starting
                # early answers a stale partial batch and queues the rest.
                if self._stt_pending <= 0:
                    decision = self.coordinator.flush_ready()
                    if decision.action == "respond" and decision.utterances:
                        self._launch_turn(decision.utterances)
                        self._fast_speaker = None
                elif self._fast_speaker is not None and self._fast_since is not None:
                    # Fast path: an addressed transcript does not wait for other
                    # speakers' pending segments. Wait only for the same speaker's
                    # pending segments, and no longer than the cap.
                    self._drop_stale()
                    now_fp = time.monotonic()
                    since = now_fp - self._fast_since
                    same = self._same_speaker_stt_pending(self._fast_speaker)
                    last_same = self._speaker_done_at.get(self._fast_speaker, self._fast_since)
                    if since >= stt_backlog.SAME_SPEAKER_WAIT_CAP_S or (
                        same <= 0 and (now_fp - last_same) >= self.coordinator.config.debounce_s
                    ):
                        decision = self.coordinator.flush_ready(ignore_debounce=True)
                        if decision.action == "respond" and decision.utterances:
                            stage_log.event(
                                f"stt fast path guild={self.guild_id} speaker={self._fast_speaker} "
                                f"waited_ms={int(round(since * 1000.0))} pending={self._stt_pending}"
                            )
                            self._launch_turn(decision.utterances)
                            self._fast_speaker = None
                        elif decision.reason not in ("rate_limited", "already_in_flight"):
                            self._fast_speaker = None
                now = time.monotonic()
                if (now - self._last_flush_ts) >= _FLUSH_INTERVAL_S:
                    self._last_flush_ts = now
                    await self.manager._safe_flush(self.guild_id)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            dprint(f"[voice] poll loop error guild={self.guild_id}: {type(exc).__name__}: {exc}")

    async def _process_segment_inner(self, batch) -> None:
        # Transcribe one batch (one segment, or joined same-speaker segments).
        if not self.active:
            return
        stt_started = time.monotonic()
        try:
            stt = self.manager.ensure_stt(self.caps)
            transcript = await stt.transcribe(
                batch.pcm,
                sample_rate=batch.sample_rate,
                channels=batch.channels,
            )
        except NotImplementedError:
            stage_log.event(f"STT backend not implemented guild={self.guild_id}")
            return
        except Exception as exc:
            stage_log.event(f"STT error guild={self.guild_id}: {type(exc).__name__}: {exc}")
            return

        if not self.active:
            return

        decision = self.coordinator.on_transcript(
            batch.speaker_id,
            batch.speaker_name,
            transcript,
        )
        done_at = time.monotonic()
        self._speaker_done_at[int(batch.speaker_id)] = done_at
        self._note_addressed(batch, decision, done_at)
        stt_ms = (time.monotonic() - stt_started) * 1000.0
        seg_ms = float(getattr(transcript, "stt_segment_ms", 0.0) or 0.0)
        queue_ms = float(getattr(transcript, "stt_queue_ms", 0.0) or 0.0)
        # Include time the batch waited in the session queue before transcription began.
        if batch.items:
            queue_ms += max(0.0, (stt_started - min(q.queued_ts for q in batch.items)) * 1000.0)
        audio_s = float(getattr(transcript, "audio_s", 0.0) or batch.audio_s or 0.0)
        ended = float(batch.ended_ts or 0.0)
        lag_ms = max(0.0, (time.monotonic() - ended) * 1000.0) if ended else stt_ms
        stt_backend = str(getattr(transcript, "backend", "") or "faster_whisper")
        stage_log.event(
            f"stt segment guild={self.guild_id} speaker={batch.speaker_id} "
            f"backend={stt_backend} "
            f"stt_segment_ms={int(round(seg_ms))} stt_queue_ms={int(round(queue_ms))} "
            f"stt_wall_ms={int(round(stt_ms))} lag_ms={int(round(lag_ms))} "
            f"audio_s={audio_s:.2f} pending={self._stt_pending} parts={len(batch.items)}"
        )
        info = {
            "ended": ended,
            "stt_ms": stt_ms,
            "stt_segment_ms": seg_ms,
            "stt_queue_ms": queue_ms,
            "audio_s": audio_s,
            "lag_ms": lag_ms,
            "stt_backend": stt_backend,
        }
        for utt in decision.utterances:
            if utt.speaker_id == int(batch.speaker_id):
                self._seg_timing[(utt.speaker_id, utt.ts)] = info
        if len(self._seg_timing) > 64:
            for key in list(self._seg_timing)[:-32]:
                self._seg_timing.pop(key, None)
        stage_log.bump("stt_segments")
        stage_log.decision(
            self.guild_id,
            batch.speaker_id,
            getattr(transcript, "text", ""),
            getattr(transcript, "confidence", 0.0),
            getattr(transcript, "no_speech_prob", 0.0),
            decision.action,
            getattr(decision, "reason", ""),
        )
        if decision.action == "ignore":
            return

        # Always record intelligible utterances into the light guild context.
        for utt in decision.utterances:
            self.manager._safe_add_utterance(
                self.guild_id, utt.speaker_id, utt.speaker_name, utt.text, utt.ts
            )

        if decision.action == "stop_only":
            self._cancel_in_flight()
            return

        if decision.action == "barge_in":
            self._cancel_in_flight()
            self._launch_turn(decision.utterances)
            return

        if decision.action == "respond":
            self._launch_turn(decision.utterances)

    def _note_addressed(self, batch, decision, done_at: float) -> None:
        utts = tuple(getattr(decision, "utterances", ()) or ())
        speaker = int(batch.speaker_id)
        named = any(getattr(u, "addressed", False) for u in utts)
        if named:
            self._addressed_at[speaker] = done_at
        action = getattr(decision, "action", "")
        reason = getattr(decision, "reason", "")
        wants_reply = action == "respond" or (action == "buffer" and reason in ("debouncing", "rate_limited"))
        mode = self.coordinator.config.addressing
        # This speaker's own line asks for a reply: by name, or because the
        # addressing mode (auto/always) answers without the name.
        mine = named or (wants_reply and mode in ("auto", "always"))
        if mine and wants_reply and self.coordinator.pending_count > 0:
            self._addressed_at.setdefault(speaker, done_at)
            self._fast_speaker = speaker
            self._fast_since = done_at
        elif self._fast_speaker is not None and speaker == self._fast_speaker:
            # Same speaker kept talking; restart the short same-speaker wait.
            self._fast_since = done_at

    def _cancel_in_flight(self) -> None:
        if self.mixer is not None:
            try:
                self.mixer.stop_speech()
            except Exception:
                pass
        task = self._in_flight_task
        if task is not None and not task.done():
            task.cancel()
        self._in_flight_task = None
        self.coordinator.mark_generation_finished(spoke=False)

    def _launch_turn(self, utterances: tuple[Utterance, ...]) -> None:
        if not self.active or not utterances:
            return
        if self._in_flight_task is not None and not self._in_flight_task.done():
            return
        lead_speaker = utterances[-1].speaker_id
        self.coordinator.mark_generation_started(speaker_id=lead_speaker, utterances=tuple(utterances))
        self._in_flight_task = asyncio.create_task(
            self._run_turn(utterances, lead_speaker),
            name=f"eche-voice-turn-{self.guild_id}",
        )

    def _turn_timing_base(self, utterances: tuple[Utterance, ...]) -> dict[str, float] | None:
        """Timing of the last utterance of the turn, if recorded."""
        for utt in reversed(utterances):
            hit = self._seg_timing.get((utt.speaker_id, utt.ts))
            if hit is not None:
                return hit
        return None

    async def _run_turn(self, utterances: tuple[Utterance, ...], lead_speaker: int) -> None:
        spoke = False
        t_start = time.monotonic()
        timing: dict[str, float | None] = {
            "stt_ms": None,
            "debounce_ms": None,
            "first_token_ms": None,
            "first_audio_ms": None,
            "stt_segment_ms": None,
            "stt_queue_ms": None,
            "audio_s": None,
            "stt_lag_ms": None,
        }
        stt_backend = "faster_whisper"
        base = self._turn_timing_base(utterances)
        if base is not None:
            timing["stt_ms"] = base["stt_ms"]
            timing["stt_segment_ms"] = base["stt_segment_ms"]
            timing["stt_queue_ms"] = base["stt_queue_ms"]
            timing["audio_s"] = base["audio_s"]
            timing["stt_lag_ms"] = base["lag_ms"]
            if base.get("stt_backend"):
                stt_backend = str(base["stt_backend"])
        if utterances:
            timing["debounce_ms"] = max(0.0, (t_start - utterances[-1].ts) * 1000.0)
        mode = "stream"
        model_used = "main"
        sentences_spoken = 0
        spoken_parts: list[str] = []
        play_futs: list = []
        pcm_total = 0
        before_stats = self.mixer.playback_stats() if self.mixer is not None else None
        try:
            voice_id = self.settings.voice_id or self.manager.resolve_default_voice_id()
            tts = None

            async def speak(sentence: str) -> None:
                nonlocal tts, pcm_total, sentences_spoken, spoke
                sentence = " ".join((sentence or "").split())
                if not sentence or not self.active:
                    return
                if tts is None:
                    tts = self.manager.ensure_tts(self.caps)
                pcm = await tts.synthesize(sentence, voice_id)
                if not pcm or not self.active:
                    return
                if self.mixer is None:
                    # No mixer: play sentences one after another on the voice client.
                    if timing["first_audio_ms"] is None:
                        timing["first_audio_ms"] = (time.monotonic() - t_start) * 1000.0
                        note = getattr(self.coordinator, "note_reply_audio_started", None)
                        if note is not None:
                            note()
                    await self._play_pcm(pcm)
                    pcm_total += len(pcm)
                    sentences_spoken += 1
                    spoken_parts.append(sentence)
                    spoke = True
                    return
                fut = self._queue_pcm(pcm)
                if timing["first_audio_ms"] is None:
                    timing["first_audio_ms"] = (time.monotonic() - t_start) * 1000.0
                    note = getattr(self.coordinator, "note_reply_audio_started", None)
                    if note is not None:
                        note()
                    stage_log.event(
                        f"tts first sentence queued guild={self.guild_id} chars={len(sentence)} pcm_bytes={len(pcm)}"
                    )
                pcm_total += len(pcm)
                sentences_spoken += 1
                spoken_parts.append(sentence)
                spoke = True
                if fut is not None:
                    play_futs.append(fut)

            from voice.sentences import SentenceSplitter, VisibleText

            self.manager._caps_lines[int(self.guild_id)] = await self.manager._capabilities_line(
                self.guild_id, utterances[-1].speaker_id if utterances else None
            )
            tool_done = await self._maybe_tool_turn(utterances, speak, timing, t_start)
            if tool_done is not None:
                mode = tool_done
                reply_text = " ".join(" ".join(spoken_parts).split())
                if not spoke:
                    if not spoken_parts:
                        stage_log.event(
                            f"turn produced no reply guild={self.guild_id} active={self.active}"
                        )
                    return
                stage_log.event(
                    f"tts synthesized guild={self.guild_id} pcm_bytes={pcm_total} sentences={sentences_spoken}"
                )
                stats = await self._finish_playback(play_futs, pcm_total, before_stats)
                stage_log.event(f"playback finished guild={self.guild_id} {stats}")
                self.manager._safe_add_reply(self.guild_id, " ".join(spoken_parts), time.time())
                return

            splitter = SentenceSplitter()
            visible = VisibleText()
            streamed_any = False
            gen = self.manager.stream_voice_reply(self.guild_id, utterances, caps=self.caps)
            state = gen[0]
            try:
                async for delta in gen[1]:
                    if not streamed_any:
                        streamed_any = True
                        timing["first_token_ms"] = (time.monotonic() - t_start) * 1000.0
                    new_text = visible.feed(delta)
                    if visible.native:
                        continue
                    for sentence in splitter.feed(new_text):
                        await speak(sentence)
            finally:
                aclose = getattr(gen[1], "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:
                        pass

            if streamed_any:
                model_used = getattr(state, "model_mode", "main") or "main"
            if state.fallback and not streamed_any:
                mode = "fallback"
                model_used = "main"
                reply_text = await self.manager.generate_voice_reply(
                    self.guild_id, utterances, caps=self.caps
                )
                timing["first_token_ms"] = (time.monotonic() - t_start) * 1000.0
                reply_text = " ".join((reply_text or "").strip().split())
                stage_log.event(
                    f"turn reply generated guild={self.guild_id} chars={len(reply_text)} "
                    f"stream=fallback reason={state.reason or 'none'}"
                )
                from voice.sentences import split_sentences

                for sentence in split_sentences(reply_text):
                    await speak(sentence)
            elif visible.native:
                mode = "stream_native"
                from core.client import _finalize_sections
                from voice.sentences import split_sentences

                reply_text = _finalize_sections(visible.raw)[0]
                reply_text = " ".join((reply_text or "").strip().split())
                if reply_text == "...":
                    reply_text = ""
                stage_log.event(f"turn reply generated guild={self.guild_id} chars={len(reply_text)} stream=native")
                for sentence in split_sentences(reply_text):
                    await speak(sentence)
            else:
                tail = visible.finish()
                for sentence in splitter.feed(tail) + splitter.finish():
                    await speak(sentence)
                reply_text = " ".join(" ".join(spoken_parts).split())
                stage_log.event(
                    f"turn reply generated guild={self.guild_id} chars={len(reply_text)} stream=yes"
                    + (f" cut_reason={state.reason}" if state.reason else "")
                )

            if not spoke:
                if not spoken_parts:
                    stage_log.event(f"turn produced no reply guild={self.guild_id} active={self.active}")
                return
            stage_log.event(
                f"tts synthesized guild={self.guild_id} pcm_bytes={pcm_total} sentences={sentences_spoken}"
            )
            stats = await self._finish_playback(play_futs, pcm_total, before_stats)
            stage_log.event(f"playback finished guild={self.guild_id} {stats}")
            self.manager._safe_add_reply(self.guild_id, " ".join(spoken_parts), time.time())
        except asyncio.CancelledError:
            if self.mixer is not None:
                try:
                    self.mixer.stop_speech()
                except Exception:
                    pass
            raise
        except NotImplementedError as exc:
            stage_log.event(f"turn hit unimplemented component guild={self.guild_id}: {exc}")
        except Exception as exc:
            stage_log.event(f"turn error guild={self.guild_id}: {type(exc).__name__}: {exc}")
        finally:
            def _fmt(v):
                return "na" if v is None else str(int(round(v)))

            stage_log.event(
                f"voice timing guild={self.guild_id} stt_ms={_fmt(timing['stt_ms'])} "
                f"debounce_ms={_fmt(timing['debounce_ms'])} first_token_ms={_fmt(timing['first_token_ms'])} "
                f"first_audio_ms={_fmt(timing['first_audio_ms'])} "
                f"total_ms={int(round((time.monotonic() - t_start) * 1000.0))} "
                f"mode={mode} model={model_used} stt_backend={stt_backend} sentences={sentences_spoken} "
                f"stt_segment_ms={_fmt(timing['stt_segment_ms'])} "
                f"stt_queue_ms={_fmt(timing['stt_queue_ms'])} "
                f"stt_lag_ms={_fmt(timing['stt_lag_ms'])} "
                f"audio_s={('na' if timing['audio_s'] is None else format(timing['audio_s'], '.2f'))}"
            )
            self._in_flight_task = None
            self.coordinator.mark_generation_finished(
                spoke=spoke, speaker_id=lead_speaker
            )

    async def _maybe_tool_turn(self, utterances, speak, timing, t_start) -> str | None:
        """Handle a gated voice turn that may use a tool.

        Returns None when the gate does not fire (or nothing it matched is
        available), so the caller runs the normal no-tool stream unchanged.
        Otherwise returns the mode label after speaking the reply.
        """
        from voice import voice_tools as vt

        from voice import voice_music as vm

        said = vt.latest_text(utterances)
        addressing = getattr(getattr(self.coordinator, "config", None), "addressing", "name")
        if addressing == "name":
            # Name-only addressing: music commands and tools only act on a
            # clause that says Eche's name. Other buffered lines are ignored.
            said = vm.named_clauses_text(utterances)
            if not said:
                return None
        g = vt.gate(said)
        if not g.fired:
            return None
        try:
            guild, member = vt.speaker_member(self, utterances[-1].speaker_id)
        except Exception as exc:
            stage_log.event(f"voice tools gate failed guild={self.guild_id}: {type(exc).__name__}")
            return None
        channel = vt.text_channel_for(self)

        music = getattr(g, "music", None)
        if music is not None and music.matched and music.direct:
            t_music = time.monotonic()
            result = await vm.run_music(self, music.action, member, guild, channel, music.query)
            await speak(result.spoken)
            stage_log.event(
                f"voice music direct guild={self.guild_id} action={music.action} "
                f"result={result.spoken!r} ok={result.ok} "
                f"music_ms={int(round((time.monotonic() - t_music) * 1000.0))}"
            )
            return "music_" + music.action

        if g.tools_question and not g.ranked and not (music is not None and music.matched):
            # "What tools do you have?" is answered from the capabilities line, no schemas.
            return None

        music_tool = music is not None and music.matched and not music.direct
        try:
            if music_tool:
                specs = vm.music_specs(music)
            else:
                best = vt.best_tools(g)
                picked = vt.Gate(tools=set(best), image=g.image)
                specs = await vt.offered_specs(self, picked, member) if best else []
                specs = vt.compact_specs(specs)
        except Exception as exc:
            stage_log.event(f"voice tools gate failed guild={self.guild_id}: {type(exc).__name__}")
            return None
        images: list = []
        if g.image and channel is not None and not music_tool:
            try:
                images = await vt.recent_images(channel)
            except Exception as exc:
                stage_log.event(f"voice tools image scan failed guild={self.guild_id}: {type(exc).__name__}")
                images = []
        if not specs and not images:
            return None
        offered = {str((s.get("function") or {}).get("name") or "") for s in specs}
        stage_log.event(
            f"voice tools gate guild={self.guild_id} tools={','.join(sorted(offered)) or 'none'} "
            f"images={len(images)}"
        )

        from voice.sentences import SentenceSplitter, VisibleText, split_sentences

        prompt, _lead = self.manager._voice_prompt(self.guild_id, utterances)
        if images:
            prompt = prompt + "\n\n(The newest picture posted in the text chat is attached.)"

        held = ""
        decided = "maybe"
        streamed_any = False
        splitter = SentenceSplitter()
        visible = VisibleText()
        state = None
        calls: list = []
        if images:
            # Pictures ride on the non-streaming call, which carries media.
            turns: list = []
            reply = await self.manager.generate_voice_reply(
                self.guild_id, utterances, caps=self.caps, media_parts=images,
                tools=specs or None, prompt_override=prompt, turn_out=turns,
                include_tool_note=False,
            )
            timing["first_token_ms"] = (time.monotonic() - t_start) * 1000.0
            turn = turns[0] if turns else None
            calls = list(getattr(turn, "tool_calls", None) or [])
            held = reply or ""
            decided = "done"
        else:
            gen = self.manager.stream_voice_reply(
                self.guild_id, utterances, caps=self.caps, tools=specs, include_tool_note=False,
            )
            state = gen[0]
            try:
                async for delta in gen[1]:
                    if not streamed_any:
                        streamed_any = True
                        timing["first_token_ms"] = (time.monotonic() - t_start) * 1000.0
                    if decided == "speech":
                        for sentence in splitter.feed(visible.feed(delta)):
                            await speak(sentence)
                        continue
                    held += delta
                    decided = vt.call_state(held)
                    if decided == "speech":
                        for sentence in splitter.feed(visible.feed(held)):
                            await speak(sentence)
            finally:
                aclose = getattr(gen[1], "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:
                        pass
            calls = list(getattr(state, "tool_calls", None) or [])
            if state.fallback and not streamed_any:
                turns = []
                held = await self.manager.generate_voice_reply(
                    self.guild_id, utterances, caps=self.caps, tools=specs, turn_out=turns,
                    include_tool_note=False,
                )
                timing["first_token_ms"] = (time.monotonic() - t_start) * 1000.0
                if turns:
                    calls = list(getattr(turns[0], "tool_calls", None) or [])
                decided = "done"

        if not calls and offered:
            from core.tools import calls_from_model_text

            calls = calls_from_model_text(held if decided != "speech" else "", offered)
            if not calls and decided == "speech":
                calls = []
        chosen = None
        for call in calls:
            if isinstance(call, dict) and str(call.get("name") or "").casefold() in {n.casefold() for n in offered}:
                chosen = call
                break

        if chosen is None:
            # No tool: speak whatever was held back, as a normal reply.
            if decided == "speech":
                tail = visible.finish()
                for sentence in splitter.feed(tail) + splitter.finish():
                    await speak(sentence)
            else:
                from core.tools import without_tool_calls

                text = without_tool_calls(held, offered) if offered else held
                if vt.call_state(text, final=True) == "call":
                    text = ""
                text = vt.speakable(text, max_sentences=4)
                for sentence in split_sentences(text):
                    await speak(sentence)
            stage_log.event(f"voice tools no call guild={self.guild_id}")
            return "tools_none"

        name = str(chosen.get("name") or "")
        if name.casefold() in vm.MUSIC_TOOL_NAMES:
            action = name.casefold().split("_", 1)[1]
            args = chosen.get("arguments") if isinstance(chosen.get("arguments"), dict) else {}
            query = str((args or {}).get("query") or "").strip()
            if action == "play" and not query and music is not None:
                query = music.query
            result = await vm.run_music(self, action, member, guild, channel, query)
            await speak(result.spoken or "Done.")
            stage_log.event(f"voice music tool guild={self.guild_id} action={action} ok={result.ok}")
            return "music_" + action
        await speak(vt.filler_for(name))
        message = vt.VoiceTurnMessage(
            channel=channel, author=member, guild=guild, content=said,
        )
        t_tool = time.monotonic()
        try:
            outcome = await vt.run_tool(self, chosen, message, offered)
        except Exception as exc:
            stage_log.event(f"voice tool error guild={self.guild_id} tool={name}: {type(exc).__name__}")
            await speak("Sorry, that didn't work.")
            return "tools_error"
        tool_ms = (time.monotonic() - t_tool) * 1000.0
        stage_log.event(
            f"voice tool guild={self.guild_id} tool={name} ran={outcome.ran} "
            f"declined={outcome.declined} tool_ms={int(round(tool_ms))}"
        )
        if not outcome.ran:
            # Declined or refused before running: answer normally, no tools.
            reply = await self.manager.generate_voice_reply(self.guild_id, utterances, caps=self.caps)
            for sentence in split_sentences(vt.speakable(reply, max_sentences=4)):
                await speak(sentence)
            return "tools_declined"
        if outcome.notes or outcome.media_parts:
            follow = vt.notes_prompt(prompt, outcome.notes, outcome.name)
            reply = await self.manager.generate_voice_reply(
                self.guild_id, utterances, caps=self.caps,
                media_parts=outcome.media_parts or None,
                prompt_override=follow,
                extra_system_suffix=vt.NOTES_HINT,
            )
            text = vt.speakable(reply)
            if not text:
                text = vt.speakable(outcome.notes) or "I couldn't find anything for that."
        else:
            text = vt.speakable(outcome.spoken) or "Done."
        for sentence in split_sentences(text):
            await speak(sentence)
        return "tools_" + (outcome.name or name)

    def _queue_pcm(self, pcm: bytes):
        """Queue speech on the mixer without waiting. Returns a future, or None for the direct path."""
        if self.mixer is not None:
            return self.mixer.play_speech(pcm)
        return None

    async def _finish_playback(self, play_futs: list, pcm_total: int, before_stats) -> str:
        if self.mixer is not None:
            expected_s = pcm_total / float(PCM_FRAME_BYTES * 50)
            started = time.monotonic()
            for fut in play_futs:
                if fut is not None and not fut.done():
                    await fut
                elif fut is not None:
                    await fut
            after = self.mixer.playback_stats()
            before = before_stats or after
            frames = after["frames"] - before["frames"]
            speech_frames = after["speech_frames"] - before["speech_frames"]
            return (
                f"path=mixer elapsed_s={time.monotonic() - started:.2f} "
                f"expected_s={expected_s:.2f} played_s={frames * 0.02:.2f} "
                f"frames={frames} speech_frames={speech_frames} "
                f"player_runs={before['player_runs']}->{after['player_runs']} "
                f"closed={after['closed']} playing={after['playing']} "
                f"after_error={after['after_error']}"
            )
        return "path=direct queued=0"

    async def _play_pcm(self, pcm: bytes) -> str:
        """Play ``pcm`` and return a short stats string for the log.

        ``played_s`` is the audio actually handed to the player (20 ms frames),
        so a clip that ends early shows played_s far below expected_s.
        """
        expected_s = len(pcm) / float(PCM_FRAME_BYTES * 50)
        started = time.monotonic()
        if self.mixer is not None:
            before = self.mixer.playback_stats()
            fut = self.mixer.play_speech(pcm)
            if fut is not None:
                await fut
            after = self.mixer.playback_stats()
            frames = after["frames"] - before["frames"]
            speech_frames = after["speech_frames"] - before["speech_frames"]
            return (
                f"path=mixer elapsed_s={time.monotonic() - started:.2f} "
                f"expected_s={expected_s:.2f} played_s={frames * 0.02:.2f} "
                f"frames={frames} speech_frames={speech_frames} "
                f"player_runs={before['player_runs']}->{after['player_runs']} "
                f"closed={after['closed']} playing={after['playing']} "
                f"after_error={after['after_error']}"
            )
        # Fallback if mixer is not attached: play directly if voice_client is idle.
        vc = self.voice_client
        if vc is None or not getattr(vc, "is_connected", lambda: False)():
            return f"path=direct skipped=not_connected expected_s={expected_s:.2f}"
        if getattr(vc, "is_playing", lambda: False)():
            return f"path=direct skipped=busy expected_s={expected_s:.2f}"
        import discord

        done = asyncio.get_running_loop().create_future()
        src = discord.PCMAudio(io.BytesIO(amplify_speech(pcm)))
        errors: list[str] = []

        def _after(_err):
            if _err is not None:
                errors.append(f"{type(_err).__name__}: {_err}")
            if not done.done():
                done.get_loop().call_soon_threadsafe(done.set_result, None)

        vc.play(src, after=_after)
        await done
        return (
            f"path=direct elapsed_s={time.monotonic() - started:.2f} "
            f"expected_s={expected_s:.2f} after_error={errors[0] if errors else None}"
        )

    async def close(self) -> None:
        self.active = False
        self.receiver.stop()
        if self._poller_task is not None and not self._poller_task.done():
            self._poller_task.cancel()
            try:
                await self._poller_task
            except asyncio.CancelledError:
                pass
        self._poller_task = None
        for task in list(self._segment_tasks):
            if not task.done():
                task.cancel()
        self._segment_tasks.clear()
        self._stt_queue.clear()
        self._stt_running = []
        self._cancel_in_flight()


class VoiceManager:
    """Bot-wide coordinator for per-guild voice sessions, lazy models, and voice messages."""

    def __init__(
        self,
        bot: Any,
        *,
        context_store: VoiceContextStore | None = None,
    ) -> None:
        self.bot = bot
        self.context_store = context_store or VoiceContextStore(bot)
        self._sessions: dict[int, VoiceSession] = {}
        self._stt: STTBackend | None = None
        self._tts: TTSBackend | None = None
        self._guild_locks: dict[int, asyncio.Lock] = {}
        # guild_id -> capabilities line for the turn being generated (set by _run_turn).
        self._caps_lines: dict[int, str] = {}

    def _lock_for(self, guild_id: int) -> asyncio.Lock:
        gid = int(guild_id)
        lock = self._guild_locks.get(gid)
        if lock is None:
            lock = asyncio.Lock()
            self._guild_locks[gid] = lock
        return lock

    def is_voice_enabled(self, guild_id: int | None) -> bool:
        if guild_id is None:
            return False
        sess = self._sessions.get(int(guild_id))
        return bool(sess is not None and sess.active)

    def get_session(self, guild_id: int | None) -> VoiceSession | None:
        if guild_id is None:
            return None
        return self._sessions.get(int(guild_id))

    def ensure_stt(self, caps: VoiceCaps) -> STTBackend:
        if self._stt is None:
            self._stt = get_stt(caps)
        return self._stt

    def ensure_tts(self, caps: VoiceCaps) -> TTSBackend:
        if self._tts is None:
            self._tts = get_tts(caps)
        return self._tts

    def resolve_default_voice_id(self) -> str:
        try:
            return default_voice_id()
        except NotImplementedError:
            return "af_heart"

    async def _safe_load_context(self, guild_id: int) -> VoiceSettings:
        try:
            await self.context_store.load(guild_id)
            return self.context_store.get_settings(guild_id)
        except NotImplementedError:
            return VoiceSettings(voice_id=self.resolve_default_voice_id())
        except Exception as exc:
            dprint(f"[voice] context load failed guild={guild_id}: {type(exc).__name__}")
            return VoiceSettings(voice_id=self.resolve_default_voice_id())

    def _safe_add_utterance(
        self, guild_id: int, speaker_id: int, speaker_name: str, text: str, ts: float
    ) -> None:
        try:
            self.context_store.add_utterance(guild_id, speaker_id, speaker_name, text, ts)
        except (NotImplementedError, Exception):
            pass

    def _safe_add_reply(self, guild_id: int, text: str, ts: float) -> None:
        try:
            self.context_store.add_reply(guild_id, text, ts)
        except (NotImplementedError, Exception):
            pass

    def _safe_prompt_context(self, guild_id: int, max_chars: int = 1500) -> str:
        try:
            return self.context_store.prompt_context(guild_id, max_chars=max_chars) or ""
        except (NotImplementedError, Exception):
            return ""

    async def _safe_flush(self, guild_id: int) -> None:
        try:
            await self.context_store.flush(guild_id)
        except (NotImplementedError, Exception):
            pass

    async def get_guild_settings(self, guild_id: int) -> VoiceSettings:
        # Load from the memory channel once. Reloading on every read could overwrite a
        # settings change whose pin write is still pending, and waits on Discord each time.
        try:
            if self.context_store.is_loaded(guild_id):
                return self.context_store.get_settings(guild_id)
        except (AttributeError, NotImplementedError):
            pass
        return await self._safe_load_context(guild_id)

    async def update_guild_settings(self, guild_id: int, settings: VoiceSettings) -> None:
        """Apply settings to the live session now; persist to the memory channel in the background.

        The pin write shares discord_store's layout lock with the periodic voice flush and
        other memory writes, so awaiting it here could hold the Waerhouse settings reply
        past its timeout. The in-memory settings change right away either way.
        """
        gid = int(guild_id)
        try:
            state_set = getattr(self.context_store, "set_settings_memory", None)
            if callable(state_set):
                state_set(gid, settings)
            else:
                await asyncio.wait_for(self.context_store.set_settings(gid, settings), _SETTINGS_SAVE_TIMEOUT_S)
        except NotImplementedError:
            pass
        except Exception as exc:
            dprint(f"[voice] settings save failed guild={gid}: {type(exc).__name__}")
        sess = self._sessions.get(gid)
        if sess is not None:
            sess.apply_settings(settings)
            if settings.voice_model == "fast":
                self.ensure_fast_model_background(force_retry=True)
            else:
                await self._unload_fast_model_if_unused()
        if callable(getattr(self.context_store, "set_settings_memory", None)):
            task = asyncio.create_task(self._persist_settings(gid), name=f"eche-voice-settings-save-{gid}")
            _SETTINGS_SAVES.add(task)
            task.add_done_callback(_SETTINGS_SAVES.discard)

    async def _persist_settings(self, gid: int) -> None:
        try:
            await asyncio.wait_for(self.context_store.flush(gid), _SETTINGS_SAVE_TIMEOUT_S)
        except Exception as exc:
            dprint(f"[voice] settings pin write failed guild={gid}: {type(exc).__name__}")

    async def start_session(self, ctx, voice_channel) -> StartResult:
        guild = getattr(ctx, "guild", None) or getattr(voice_channel, "guild", None)
        if guild is None:
            raise ValueError("Voice chat requires a server (guild).")
        gid = int(guild.id)

        async with self._lock_for(gid):
            # Stop any stale session in this guild first.
            old = self._sessions.pop(gid, None)
            if old is not None:
                await old.close()

            vc = await self._connect_vc(ctx, guild, voice_channel)
            if vc is None:
                raise RuntimeError("Could not connect to the voice channel.")

            try:
                caps = await probe_voice_caps(self.bot, gid)
            except NotImplementedError:
                caps = VoiceCaps(
                    native_audio_in=False,
                    native_audio_out=False,
                    notes="capability probe stub",
                )

            settings = await self._safe_load_context(gid)
            if not settings.voice_id:
                settings = VoiceSettings(
                    voice_id=self.resolve_default_voice_id(),
                    addressing=settings.addressing,
                    barge_in=settings.barge_in,
                    voice_model=settings.voice_model,
                )

            mixer: MixingAudioSource | None = None
            try:
                mixer = attach_or_wrap(vc)
            except NotImplementedError:
                mixer = None
            except Exception as exc:
                dprint(f"[voice] mixer attach skipped guild={gid}: {type(exc).__name__}: {exc}")
                mixer = None

            session = VoiceSession(
                manager=self,
                guild_id=gid,
                voice_channel=voice_channel,
                voice_client=vc,
                caps=caps,
                settings=settings,
                mixer=mixer,
            )
            # Tool lines and files from voice turns go to the channel ?voice on ran in.
            session.text_channel = getattr(ctx, "channel", None)
            receiving = session.start_listening()
            self._sessions[gid] = session
            try:
                self.ensure_stt(caps).warm_up()
            except Exception as exc:
                dprint(f"[voice] STT warm-up skipped: {type(exc).__name__}")
            if settings.voice_model == "fast":
                self.ensure_fast_model_background()

            notes = ""
            if not receiving and not voice_recv_available():
                notes = "discord-ext-voice-recv is not installed (voice receive unavailable)"

            return StartResult(
                channel_name=str(getattr(voice_channel, "name", "voice")),
                voice_id=settings.voice_id or self.resolve_default_voice_id(),
                caps=caps,
                receiving=receiving,
                mixer_attached=mixer is not None,
                notes=notes,
            )

    async def _connect_vc(self, ctx, guild, voice_channel):
        from core.voice_connect import connect_voice

        existing = getattr(guild, "voice_client", None)
        if (
            existing is not None
            and getattr(existing, "is_connected", lambda: False)()
            and voice_recv_available()
            and not callable(getattr(existing, "listen", None))
        ):
            # Upgrade a plain VoiceClient (e.g. opened before voice_recv) only if
            # music is not actively playing on it.
            if not getattr(existing, "is_playing", lambda: False)():
                try:
                    await existing.disconnect(force=True)
                except Exception:
                    pass

        return await connect_voice(ctx)

    def _music_is_playing(self, guild_id: int, vc) -> bool:
        music_cog = self.bot.get_cog("Music") if hasattr(self.bot, "get_cog") else None
        if music_cog is None:
            return False
        if not getattr(music_cog, "playing", False):
            return False
        music_vc = getattr(music_cog, "vc", None)
        if music_vc is None:
            return False
        return music_vc is vc or getattr(getattr(music_vc, "guild", None), "id", None) == guild_id

    async def stop_session(self, guild_id: int, *, force_disconnect: bool = False) -> StopResult:
        gid = int(guild_id)
        async with self._lock_for(gid):
            sess = self._sessions.pop(gid, None)
            if sess is None:
                return StopResult(
                    was_active=False,
                    disconnected=False,
                    stayed_for_music=False,
                    unloaded_models=False,
                )

            vc = sess.voice_client
            await sess.close()
            await self._safe_flush(gid)

            stayed_for_music = False
            disconnected = False
            if vc is not None and getattr(vc, "is_connected", lambda: False)():
                if not force_disconnect and self._music_is_playing(gid, vc):
                    stayed_for_music = True
                else:
                    try:
                        await vc.disconnect(force=False)
                    except Exception:
                        try:
                            await vc.disconnect(force=True)
                        except Exception:
                            pass
                    disconnected = True

            unloaded = False
            if not self._sessions:
                unloaded = await self.unload_models()

            return StopResult(
                was_active=True,
                disconnected=disconnected,
                stayed_for_music=stayed_for_music,
                unloaded_models=unloaded,
            )

    async def unload_models(self) -> bool:
        """Unload lazily loaded STT and TTS backends when no voice sessions remain."""
        unloaded = False
        if self._stt is not None:
            stt = self._stt
            self._stt = None
            try:
                await stt.unload()
                unloaded = True
            except Exception as exc:
                dprint(f"[voice] STT unload failed: {type(exc).__name__}")
        if self._tts is not None:
            tts = self._tts
            self._tts = None
            try:
                await tts.unload()
                unloaded = True
            except Exception as exc:
                dprint(f"[voice] TTS unload failed: {type(exc).__name__}")
        try:
            from voice.fast_model import get_fast_voice_server

            if await get_fast_voice_server().astop():
                unloaded = True
        except Exception as exc:
            dprint(f"[voice] fast voice model unload failed: {type(exc).__name__}")
        return unloaded

    def ensure_fast_model_background(self, *, force_retry: bool = False) -> None:
        try:
            from voice.fast_model import get_fast_voice_server

            get_fast_voice_server().ensure_ready_background(force_retry=force_retry)
        except Exception as exc:
            dprint(f"[voice] fast voice model warm-up failed: {type(exc).__name__}")

    async def _unload_fast_model_if_unused(self) -> None:
        if any(
            getattr(s, "active", False)
            and getattr(getattr(s, "settings", None), "voice_model", "main") == "fast"
            for s in self._sessions.values()
        ):
            return
        try:
            from voice.fast_model import get_fast_voice_server

            await get_fast_voice_server().astop()
        except Exception as exc:
            dprint(f"[voice] fast voice model unload failed: {type(exc).__name__}")

    async def generate_voice_reply(
        self,
        guild_id: int,
        utterances: tuple[Utterance, ...],
        *,
        caps: VoiceCaps | None = None,
        media_parts: list[dict] | None = None,
        tools: list | None = None,
        prompt_override: str | None = None,
        extra_system_suffix: str = "",
        turn_out: list | None = None,
        include_tool_note: bool = True,
    ) -> str:
        from core.client import call_groq_turn

        prompt, lead_uid = self._voice_prompt(guild_id, utterances)
        if prompt_override is not None:
            prompt = prompt_override
        caps_line = await self._capabilities_line(guild_id, lead_uid)
        _VOICE_SYSTEM_HINT = voice_system_hint()
        turn = await call_groq_turn(
            prompt,
            user_id=lead_uid,
            max_completion_tokens=_VOICE_MAX_TOKENS,
            tools=tools or None,
            extra_system=_VOICE_SYSTEM_HINT + caps_line + (extra_system_suffix or ""),
            # call_groq_turn takes native media (including input_audio) through images.
            images=media_parts or None,
            include_tool_note=include_tool_note,
        )
        if turn_out is not None:
            turn_out.append(turn)
        return (getattr(turn, "reply", "") or "").strip()

    def _voice_prompt(self, guild_id: int, utterances: tuple[Utterance, ...]) -> tuple[str, int | None]:
        """User turn laid out like the text path: background, recent, then the latest.

        The latest speech sits under ``=== MOST RECENT MESSAGE ===`` so the
        shared system rule "Answer the message under MOST RECENT MESSAGE"
        points at it, and so the context budget keeps it when trimming.
        """
        lines = [f"{u.speaker_name}: {u.text}" for u in utterances if u.text]
        transcript_block = "\n".join(lines) if lines else "(spoken audio)"
        ctx_block = self._safe_prompt_context(guild_id, max_chars=_VOICE_CONTEXT_CHARS)
        earlier, recent = _split_voice_context(ctx_block)
        recent = _drop_latest_from_recent(recent, lines)
        recent = _cap_recent(recent, _VOICE_RECENT_LINES, _VOICE_RECENT_CHARS)

        parts: list[str] = []
        if earlier and (_topic_words(earlier) & _topic_words(transcript_block)):
            if len(earlier) > _VOICE_EARLIER_CHARS:
                earlier = earlier[-_VOICE_EARLIER_CHARS:].strip()
            parts.append(f"{_VOICE_BACKGROUND_HEADER}\n{earlier}")
        if recent:
            parts.append(_VOICE_RECENT_HEADER + "\n" + "\n".join(recent))
        parts.append(f"{_LATEST_HEADER}\n{transcript_block}")
        prompt = "\n\n".join(parts)
        lead_uid = utterances[-1].speaker_id if utterances else None
        return prompt, lead_uid

    async def _capabilities_line(self, guild_id: int, speaker_id) -> str:
        """Short line listing the tools this speaker can use (cached). Empty on any error."""
        try:
            from voice.voice_tools import capabilities_for

            return await capabilities_for(self, guild_id, speaker_id)
        except Exception as exc:
            dprint(f"[voice] capabilities line skipped: {type(exc).__name__}")
            return ""

    def _guild_voice_model(self, guild_id: int) -> str:
        sess = self._sessions.get(int(guild_id))
        if sess is not None and getattr(sess, "settings", None) is not None:
            return str(getattr(sess.settings, "voice_model", "main") or "main")
        try:
            return str(self.context_store.get_settings(guild_id).voice_model or "main")
        except Exception:
            return "main"

    def stream_voice_reply(
        self,
        guild_id: int,
        utterances: tuple[Utterance, ...],
        *,
        caps: VoiceCaps | None = None,
        tools: list | None = None,
        prompt_override: str | None = None,
        extra_system_suffix: str = "",
        include_tool_note: bool = True,
    ):
        """Return (VoiceStream state, async iterator of text deltas) for a live VC turn."""
        from voice.llm_stream import VoiceStream, stream_voice_reply

        prompt, lead_uid = self._voice_prompt(guild_id, utterances)
        if prompt_override is not None:
            prompt = prompt_override
        caps_line = self._caps_lines.get(int(guild_id), "")
        voice_model = self._guild_voice_model(guild_id)
        state = VoiceStream()
        extra = {}
        if tools:
            extra["tools"] = tools
            extra["include_tool_note"] = include_tool_note
        _VOICE_SYSTEM_HINT = voice_system_hint()
        gen = stream_voice_reply(
            prompt,
            user_id=lead_uid,
            max_completion_tokens=_VOICE_MAX_TOKENS,
            extra_system=_VOICE_SYSTEM_HINT + caps_line + (extra_system_suffix or ""),
            state=state,
            voice_model=voice_model,
            **extra,
        )
        return state, gen

    async def handle_voice_message(self, message) -> bool:
        """Handle a Discord voice message with a voice-message reply when voice is ON.

        Returns True when handled (caller should skip watch_video and text reply),
        or False when voice is off for this guild or message is not a voice message.
        """
        guild = getattr(message, "guild", None)
        gid = getattr(guild, "id", None)
        if not self.is_voice_enabled(gid):
            return False

        try:
            if not is_voice_message(message):
                return False
        except NotImplementedError:
            return False

        gid = int(gid)
        sess = self._sessions.get(gid)
        caps = sess.caps if sess is not None else await self._safe_probe(gid)
        settings = sess.settings if sess is not None else await self._safe_load_context(gid)

        try:
            pcm, sample_rate, channels = await fetch_voice_audio(message)
        except NotImplementedError:
            return False
        except Exception as exc:
            dprint(f"[voice] fetch_voice_audio failed: {type(exc).__name__}: {exc}")
            return False

        author = getattr(message, "author", None)
        author_id = int(getattr(author, "id", 0) or 0)
        author_name = str(
            getattr(author, "display_name", None)
            or getattr(author, "name", None)
            or author_id
        )

        media_parts = None
        transcript_text = ""

        if caps.native_audio_in:
            try:
                from core.tools_watch import audio_part

                wav_bytes = pcm_to_wav_bytes(pcm, sample_rate=sample_rate, channels=channels)
                media_parts = [audio_part(wav_bytes, "wav")]
                transcript_text = "(voice message)"
            except Exception as exc:
                dprint(f"[voice] native audio prep failed, falling back to STT: {type(exc).__name__}")
                media_parts = None

        if media_parts is None:
            try:
                stt = self.ensure_stt(caps)
                tr = await stt.transcribe(pcm, sample_rate=sample_rate, channels=channels)
                transcript_text = (tr.text or "").strip()
            except NotImplementedError:
                return False
            except Exception as exc:
                dprint(f"[voice] voice-message STT failed: {type(exc).__name__}: {exc}")
                return False

        if not transcript_text:
            return True

        now = time.time()
        utt = Utterance(
            speaker_id=author_id,
            speaker_name=author_name,
            text=transcript_text,
            confidence=1.0,
            no_speech_prob=0.0,
            duration_s=0.0,
            ts=now,
            addressed=True,
        )
        self._safe_add_utterance(gid, author_id, author_name, transcript_text, now)

        try:
            reply_text = await self.generate_voice_reply(
                gid, (utt,), caps=caps, media_parts=media_parts
            )
        except Exception as exc:
            dprint(f"[voice] voice-message generation failed: {type(exc).__name__}: {exc}")
            return True

        reply_text = " ".join((reply_text or "").strip().split())
        if not reply_text:
            return True

        voice_id = settings.voice_id or self.resolve_default_voice_id()
        pcm_out = b""
        try:
            tts = self.ensure_tts(caps)
            pcm_out = await tts.synthesize(reply_text, voice_id)
        except (NotImplementedError, Exception) as exc:
            dprint(f"[voice] voice-message TTS failed, using text fallback: {type(exc).__name__}")

        try:
            await send_voice_reply(message, pcm_out, reply_text)
        except NotImplementedError:
            await message.reply(reply_text)
        except Exception as exc:
            dprint(f"[voice] send_voice_reply failed, falling back to text: {type(exc).__name__}")
            try:
                await message.reply(reply_text)
            except Exception:
                pass

        self._safe_add_reply(gid, reply_text, time.time())
        await self._safe_flush(gid)
        return True

    async def _safe_probe(self, guild_id: int) -> VoiceCaps:
        try:
            return await probe_voice_caps(self.bot, guild_id)
        except NotImplementedError:
            return VoiceCaps(native_audio_in=False, native_audio_out=False, notes="stub")


def _clean_addressing(value: str | None):
    v = (value or "").strip().lower()
    return v if v in ("name", "auto", "always") else "name"


def _clean_barge_in(value: str | None):
    v = (value or "").strip().lower()
    return v if v in ("addressed_clear", "never", "always") else "addressed_clear"
