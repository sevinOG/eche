"""Music + speech PCM mixer with ducking (owner: Grok Build)."""

from __future__ import annotations

import asyncio
import audioop
import threading
from collections import deque

import discord

from voice import PCM_FRAME_BYTES
from voice import stage_log
from voice.speech_gain import amplify_speech

# 20 ms Discord frames. Attack is short so speech is intelligible quickly;
# release is a little longer so music does not jump back.
ATTACK_FRAMES = 4  # 80 ms
RELEASE_FRAMES = 10  # 200 ms
_SILENCE = b"\x00" * PCM_FRAME_BYTES


def _pad_frame(data: bytes) -> bytes:
    if len(data) == PCM_FRAME_BYTES:
        return data
    if len(data) > PCM_FRAME_BYTES:
        return data[:PCM_FRAME_BYTES]
    return data + b"\x00" * (PCM_FRAME_BYTES - len(data))


def _scale_pcm(frame: bytes, gain: float) -> bytes:
    if gain >= 0.999:
        return frame
    if gain <= 0.001:
        return _SILENCE
    return audioop.mul(frame, 2, gain)


def _has_volume_wrapper(source) -> bool:
    seen = 0
    while source is not None and seen < 8:
        if getattr(source, "music_volume_wrapper", False):
            return True
        source = getattr(source, "_inner", None)
        seen += 1
    return False


def _scale_music_volume(frame: bytes, voice_client) -> bytes:
    try:
        from voice.music_volume import scale_music

        guild_id = getattr(getattr(voice_client, "guild", None), "id", None)
        return scale_music(frame, guild_id)
    except Exception:
        return frame


def _mix_pcm(music: bytes, speech: bytes) -> bytes:
    """Add two s16le frames. audioop.add saturates at the int16 limits."""
    return audioop.add(music, speech, 2)


def _source_is_opus(source) -> bool:
    checker = getattr(source, "is_opus", None)
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception:
        return False


class _Utterance:
    __slots__ = ("pcm", "offset", "future", "loop")

    def __init__(self, pcm: bytes, future: asyncio.Future, loop: asyncio.AbstractEventLoop | None):
        self.pcm = pcm
        self.offset = 0
        self.future = future
        self.loop = loop


class MixingAudioSource(discord.AudioSource):
    """Mix optional music PCM with queued speech, ducking music under speech."""

    duck_level: float = 0.18

    def __init__(
        self,
        music: discord.AudioSource | None = None,
        *,
        duck_level: float | None = None,
        attack_frames: int = ATTACK_FRAMES,
        release_frames: int = RELEASE_FRAMES,
    ) -> None:
        if duck_level is not None:
            self.duck_level = float(duck_level)
        self._attack_frames = max(1, int(attack_frames))
        self._release_frames = max(1, int(release_frames))
        self._lock = threading.Lock()
        self._music: discord.AudioSource | None = None
        self._music_ended = False
        self._speech: deque[_Utterance] = deque()
        self._gain = 1.0
        self._cleaned = False
        self._voice_client = None
        # Playback accounting, read by the session for the per-turn log line.
        self._frames_out = 0
        self._speech_frames_out = 0
        self._player_runs = 0
        self._last_after_error: str | None = None
        self._last_player_end: float | None = None
        # Music sources whose natural end the mixer has already reported.
        self._music_end_reported: set[int] = set()
        self._last_music_frame: float | None = None
        self._music_started: float | None = None
        if music is not None:
            self.set_music(music)

    def is_opus(self) -> bool:
        return False

    def set_music(self, source: discord.AudioSource | None) -> None:
        if source is not None and _source_is_opus(source):
            raise TypeError(
                "MixingAudioSource needs a PCM music source; Opus passthrough cannot be mixed with speech"
            )
        import time

        with self._lock:
            previous = self._music
            self._music = source
            self._music_ended = False
            self._music_started = time.monotonic() if source is not None else None
            self._last_music_frame = None
        if previous is not None and previous is not source:
            try:
                previous.cleanup()
            except Exception:
                pass
        if source is not None:
            self._ensure_playing()

    def music_state(self) -> dict:
        """Snapshot for the music player: is a track loaded, has it ended, and
        how long since the mixer last got a music frame (seconds, or None)."""
        import time

        with self._lock:
            music = self._music
            ended = self._music_ended
            last = self._last_music_frame if self._last_music_frame is not None else self._music_started
        since = None if last is None else max(0.0, time.monotonic() - last)
        return {
            "has_music": music is not None,
            "ended": bool(music is not None and ended),
            "since_frame_s": since,
            "source": music,
        }

    def _notify_music_end(self, music) -> None:
        """Tell a wrapped music source that it ended, once per source.

        Sources the music player starts through ``set_music`` report their own
        end. A track that was already playing when voice chat wrapped it does
        not, and the player's own ``after`` only runs when the mixer stops,
        which speech can hold off. So the mixer reports that end itself.
        """
        notify = getattr(music, "notify_mixer_end", None)
        if not callable(notify):
            return
        key = id(music)
        with self._lock:
            if key in self._music_end_reported:
                return
            self._music_end_reported.add(key)
            if len(self._music_end_reported) > 64:
                self._music_end_reported.clear()
                self._music_end_reported.add(key)
        try:
            notify(None)
        except Exception:
            pass

    def play_speech(self, pcm: bytes) -> asyncio.Future:
        try:
            loop = asyncio.get_running_loop()
            future: asyncio.Future = loop.create_future()
        except RuntimeError:
            loop = None
            future = asyncio.Future()
        payload = amplify_speech(bytes(pcm or b""))
        utterance = _Utterance(payload, future, loop)
        with self._lock:
            if self._cleaned or not payload:
                self._resolve_future(utterance)
                return future
            self._speech.append(utterance)
        self._ensure_playing()
        return future

    def stop_speech(self) -> None:
        with self._lock:
            pending = list(self._speech)
            self._speech.clear()
        for utterance in pending:
            self._resolve_future(utterance)

    def read(self) -> bytes:
        finished: list[_Utterance] = []
        newly_ended = None
        with self._lock:
            if self._cleaned:
                return b""

            speech_frame, finished = self._take_speech_frame_locked()
            speaking = speech_frame is not None
            self._step_gain_locked(speaking)

            music_before = self._music
            was_ended = self._music_ended
            music_frame, music_eof = self._take_music_frame_locked()
            newly_ended = (
                music_before
                if (music_eof and not was_ended and music_before is not None and self._music is music_before)
                else None
            )
            music_idle = self._music is None or music_eof
            if music_idle and not speaking and not self._speech:
                result = b""
            else:
                if music_frame is None:
                    music_frame = _SILENCE
                ducked = _scale_pcm(music_frame, self._gain)
                if music_before is not None and not _has_volume_wrapper(music_before):
                    # A track that was already playing when voice chat wrapped
                    # it has no volume wrapper; scale it here instead.
                    ducked = _scale_music_volume(ducked, self._voice_client)
                result = ducked if speech_frame is None else _mix_pcm(ducked, speech_frame)

        for utterance in finished:
            self._resolve_future(utterance)
        if newly_ended is not None:
            self._notify_music_end(newly_ended)
        if result:
            self._frames_out += 1
            if speaking:
                self._speech_frames_out += 1
        return result

    def cleanup(self) -> None:
        """discord.py calls this every time its player thread exits.

        An idle mixer returns EOF on purpose so ``is_playing()`` drops between
        tracks, and the player then calls ``cleanup()``. The voice session still
        owns this mixer and restarts the player on the next ``play_speech`` /
        ``set_music``, so a player exit must not retire the mixer. Only
        :meth:`close` does that. Speech queued in the small window
        between the EOF read and this call is kept for the next player run.
        """
        with self._lock:
            music = self._music if self._music_ended else None
            if music is not None:
                self._music = None
        if music is not None:
            try:
                music.cleanup()
            except Exception:
                pass

    def close(self) -> None:
        """Retire the mixer for good (voice session ended)."""
        with self._lock:
            if self._cleaned:
                return
            self._cleaned = True
            music = self._music
            self._music = None
            pending = list(self._speech)
            self._speech.clear()
        for utterance in pending:
            self._resolve_future(utterance)
        if music is not None:
            music.cleanup()

    def _ensure_playing(self) -> None:
        """Start this mixer on the bound voice client if the player is idle.

        discord.py leaves ``VoiceClient.source`` pointing at the last source
        after a natural end, but the player thread is gone. ``set_music`` and
        ``play_speech`` therefore call ``play()`` again when nothing is running.
        """
        vc = self._voice_client
        if vc is None or self._cleaned:
            return
        connected = getattr(vc, "is_connected", lambda: True)
        try:
            if callable(connected) and not connected():
                return
        except Exception:
            return
        playing = False
        paused = False
        try:
            playing = bool(getattr(vc, "is_playing", lambda: False)())
            paused = bool(getattr(vc, "is_paused", lambda: False)())
        except Exception:
            playing = False
        if playing or paused:
            if getattr(vc, "source", None) is not self:
                try:
                    vc.source = self
                except Exception:
                    player = getattr(vc, "_player", None)
                    if player is not None:
                        player.source = self
            return
        play = getattr(vc, "play", None)
        if not callable(play):
            return
        try:
            try:
                play(self, after=self._player_after)
            except TypeError:
                play(self)
            self._player_runs += 1
        except Exception as exc:
            stage_log.event(f"mixer play() failed: {type(exc).__name__}: {exc}")
            try:
                vc.source = self
            except Exception:
                pass

    def _player_after(self, error) -> None:
        import time

        self._last_after_error = None if error is None else f"{type(error).__name__}: {error}"
        self._last_player_end = time.monotonic()
        if error is not None:
            stage_log.event(f"mixer player ended with error: {self._last_after_error}")

    def playback_stats(self) -> dict:
        """Counters for logging: frames handed to the player, player runs, last after() error."""
        vc = self._voice_client
        playing = None
        if vc is not None:
            try:
                playing = bool(getattr(vc, "is_playing", lambda: False)())
            except Exception:
                playing = None
        return {
            "frames": self._frames_out,
            "speech_frames": self._speech_frames_out,
            "player_runs": self._player_runs,
            "closed": self._cleaned,
            "playing": playing,
            "after_error": self._last_after_error,
        }

    def _step_gain_locked(self, speaking: bool) -> None:
        duck = min(1.0, max(0.0, float(self.duck_level)))
        target = duck if speaking else 1.0
        frames = self._attack_frames if speaking else self._release_frames
        step = abs(1.0 - duck) / frames
        if step <= 0:
            self._gain = target
            return
        if self._gain > target:
            self._gain = max(target, self._gain - step)
        elif self._gain < target:
            self._gain = min(target, self._gain + step)

    def _take_music_frame_locked(self) -> tuple[bytes | None, bool]:
        if self._music is None:
            return None, False
        if self._music_ended:
            return None, True
        try:
            data = self._music.read()
        except Exception:
            self._music_ended = True
            return None, True
        if not data:
            self._music_ended = True
            return None, True
        import time

        self._last_music_frame = time.monotonic()
        return _pad_frame(data), False

    def _take_speech_frame_locked(self) -> tuple[bytes | None, list[_Utterance]]:
        finished: list[_Utterance] = []
        while self._speech:
            current = self._speech[0]
            remaining = len(current.pcm) - current.offset
            if remaining <= 0:
                finished.append(self._speech.popleft())
                continue
            chunk = current.pcm[current.offset : current.offset + PCM_FRAME_BYTES]
            current.offset += len(chunk)
            frame = _pad_frame(chunk)
            if current.offset >= len(current.pcm):
                finished.append(self._speech.popleft())
            return frame, finished
        return None, finished

    @staticmethod
    def _resolve_future(utterance: _Utterance) -> None:
        future = utterance.future
        if future.done():
            return
        loop = utterance.loop

        def _set() -> None:
            if not future.done():
                future.set_result(None)

        if loop is None:
            _set()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _set()
        else:
            loop.call_soon_threadsafe(_set)


def attach_or_wrap(voice_client) -> MixingAudioSource:
    """Wrap music currently playing on ``voice_client`` without restarting it.

    discord.py's ``VoiceClient.source`` setter replaces the live player source
    in place, so the ffmpeg process keeps decoding the current track.
    """
    current = getattr(voice_client, "source", None)
    if isinstance(current, MixingAudioSource):
        return current

    if current is not None and _source_is_opus(current):
        raise TypeError(
            "Cannot wrap Opus passthrough music; switch the track to FFmpegPCMAudio before enabling voice mixing"
        )

    mixer = MixingAudioSource()
    mixer._voice_client = voice_client
    if current is not None:
        current = _adopt_player_after(voice_client, current)
        mixer.set_music(current)
        _swap_player_source(voice_client, mixer)
    else:
        # Keep the mixer as the live source so later ?play can call set_music
        # and speech can start without a separate attach step.
        mixer._ensure_playing()
    return mixer


def _swap_player_source(voice_client, mixer: MixingAudioSource) -> None:
    """Replace the live AudioSource without calling VoiceClient.play/stop."""
    try:
        voice_client.source = mixer
        if getattr(voice_client, "source", None) is mixer:
            return
    except Exception:
        pass
    player = getattr(voice_client, "_player", None)
    if player is not None:
        player.source = mixer


class _AdoptedMusicSource(discord.AudioSource):
    """A track that was playing before voice chat wrapped it in the mixer.

    Reports its end (or its cleanup, e.g. ?skip via ``set_music(None)``) to the
    ``after`` callback the track was started with, once.
    """

    reports_music_end = True

    def __init__(self, inner: discord.AudioSource, after) -> None:
        self._inner = inner
        self._after = after
        self._fired = False
        self._lock = threading.Lock()
        self._process = getattr(inner, "_process", None)

    def _fire(self, err=None) -> None:
        with self._lock:
            if self._fired:
                return
            self._fired = True
        if callable(self._after):
            try:
                self._after(err)
            except Exception:
                pass

    def notify_mixer_end(self, err=None) -> None:
        self._fire(err)

    def read(self) -> bytes:
        try:
            data = self._inner.read()
        except Exception as exc:
            self._fire(exc)
            return b""
        if not data:
            self._fire(None)
        return data

    def is_opus(self) -> bool:
        return bool(getattr(self._inner, "is_opus", lambda: False)())

    def cleanup(self) -> None:
        try:
            self._inner.cleanup()
        finally:
            self._fire(None)


def _adopt_player_after(voice_client, music):
    """Wrap a track started with ``vc.play(source, after=...)`` so its end is
    reported by the source itself, and stop the player thread from calling the
    same ``after`` again when the mixer goes idle."""
    if getattr(music, "reports_music_end", False):
        return music
    player = getattr(voice_client, "_player", None)
    after = getattr(player, "after", None) if player is not None else None
    if after is None or not callable(after):
        return music
    wrapped = _AdoptedMusicSource(music, after)
    try:
        player.after = None
    except Exception:
        pass
    return wrapped
