# Eche Voice Subsystem Contract (`eche_source/voice/`)

Integration branch: `feat/eche-voice` (base for all component PRs; never merge directly to `main`).

## Audio Format Convention
Unless explicitly noted otherwise, raw PCM audio across this package is **Discord native**:
- Signed 16-bit little-endian (`s16le`)
- `48000` Hz sample rate
- `2` channels (stereo)
- `3840` bytes per 20 ms frame (`PCM_FRAME_BYTES`)

## Ownership & File Boundaries
Each owner opens a PR into `feat/eche-voice` touching **only its own files plus tests**:

| Owner | Files |
|---|---|
| **Anvil (Integrator / Core)** | `voice/__init__.py`, `voice/CONTRACT.md`, `voice/commands.py`, `voice/session.py`, `voice/receiver.py`, `voice/turns.py`, bot/on_message wiring, requirements & freeze lists |
| **Rivet** | `voice/capabilities.py`, `voice/stt.py`, `voice/tts.py`, `voice/voices.py` |
| **Relay A** | `voice/context_store.py` |
| **Relay 1** | `voice/voice_message.py` |
| **Grok Build** | `voice/mixer.py` |

## Module Interfaces (Async Python)

### `voice/capabilities.py` (Rivet)
- `@dataclass class VoiceCaps(native_audio_in: bool, native_audio_out: bool, notes: str = "")`
- `async def probe_voice_caps(bot, guild_id) -> VoiceCaps`

### `voice/stt.py` (Rivet)
- `@dataclass class Transcript(text: str, confidence: float, no_speech_prob: float, language: str | None, duration_s: float)`
- `class STTBackend`:
  - `async def transcribe(self, pcm: bytes, sample_rate: int = 48000, channels: int = 2) -> Transcript`
  - `async def unload(self) -> None`
- `def get_stt(caps: VoiceCaps) -> STTBackend` (lazy)

### `voice/tts.py` (Rivet)
- `class TTSBackend`:
  - `async def synthesize(self, text: str, voice_id: str) -> bytes` (returns s16le 48 kHz stereo PCM)
  - `async def unload(self) -> None`
- `def get_tts(caps: VoiceCaps) -> TTSBackend` (lazy)

### `voice/voices.py` (Rivet)
- `@dataclass class Voice(id: str, name: str, engine: str, description: str)`
- `def list_voices() -> list[Voice]`
- `def default_voice_id() -> str`

### `voice/context_store.py` (Relay A)
- `@dataclass class VoiceSettings(voice_id: str | None = None, addressing: str = "name", barge_in: str = "addressed_clear")`
- `class VoiceContextStore`:
  - `def __init__(self, bot=None)`
  - `async def load(self, guild_id) -> None`
  - `def add_utterance(self, guild_id, speaker_id, speaker_name, text, ts) -> None`
  - `def add_reply(self, guild_id, text, ts) -> None`
  - `def prompt_context(self, guild_id, max_chars: int = 1500) -> str`
  - `def get_settings(self, guild_id) -> VoiceSettings`
  - `async def set_settings(self, guild_id, settings: VoiceSettings) -> None`
  - `async def flush(self, guild_id) -> None` (persists per-guild record to Eche's `bot memory` channel)

### `voice/voice_message.py` (Relay 1)
- `def is_voice_message(message) -> bool`
- `async def fetch_voice_audio(message) -> tuple[bytes, int, int]` (returns `(pcm, sample_rate, channels)`)
- `async def send_voice_reply(message, pcm: bytes, text_fallback: str) -> None` (OGG/Opus with Discord voice-message flag `1 << 13` and waveform; falls back cleanly to `text_fallback` on failure)

### `voice/mixer.py` (Grok Build)
- `class MixingAudioSource(discord.AudioSource)`:
  - `duck_level: float = 0.18`
  - `def set_music(self, source: discord.AudioSource | None) -> None`
  - `def play_speech(self, pcm: bytes) -> asyncio.Future` (resolves when that utterance finishes playing)
  - `def stop_speech(self) -> None`
  - `read()` emits one 20 ms s16le 48 kHz stereo PCM frame (`PCM_FRAME_BYTES`)
  - `is_opus()` is `False`; `cleanup()` is called by discord.py whenever its player thread exits (including the idle EOF) and only releases music that already ended; it does not retire the mixer. `close()` retires the mixer and calls `cleanup()` on the wrapped music source
- `def attach_or_wrap(voice_client) -> MixingAudioSource` (wraps any currently playing music source on `voice_client`)

Mixer behaviour:
- Optional music is mixed with a queue of speech utterances. Speech is consumed in order; each `play_speech` future resolves after the last frame of that utterance is read.
- While speech is playing, music gain ramps from `1.0` down to `duck_level` over `ATTACK_FRAMES` (4 frames, 80 ms) and back to `1.0` over `RELEASE_FRAMES` (10 frames, 200 ms) after speech ends. Music keeps playing under speech.
- Both the mixer and the direct voice-only path apply speech gain (default 1.6, `ECHE_VOICE_SPEECH_GAIN`, clamped to 0.5–3.0) once per utterance. Boosted peaks are softly limited to -1 dBFS.
- Mixing uses stdlib `audioop` (`mul` for ducking, `add` for saturating mix). The bot process does not import numpy.
- `attach_or_wrap` replaces `voice_client.source` in place (discord.py `VoiceClient.source` setter) and does not call `play()` / `stop()` while music is already playing, so the current ffmpeg decode continues. If the client is connected but idle, it starts the mixer so later `set_music` / `play_speech` have a live player. After a natural end, `set_music` and `play_speech` call `play()` again because discord.py does not restart a finished player on its own.
- Music `?skip` / `?stop` call `set_music(None)` while the mixer is attached. The mixer then returns EOF once speech is also idle, so `is_playing()` drops and the queue can advance.

Supported music playback paths:
- Eche `?play` currently starts `discord.FFmpegPCMAudio` for piped progressive streams, HLS URLs, and direct URLs. Those sources already emit Discord PCM, so the mixer wraps them directly.
- `discord.PCMVolumeTransformer` around a PCM original is also mixable (`is_opus()` follows the original).

Limitations:
- The mixer cannot mix speech into Opus packets. `FFmpegOpusAudio` / any `is_opus()` source is rejected by `set_music` and `attach_or_wrap`.
- `?play` does not use Opus passthrough today. If a later path did, voice mixing would require switching that track to `FFmpegPCMAudio` first; this slice does not restart or transcode a live Opus stream.
- After the music source returns EOF, remaining speech still plays; once both music and speech are idle, `read()` returns `b""` and the discord.py player stops.
- The track already playing when voice starts keeps the original `VoiceClient.play(..., after=)` callback. That callback runs when the mixer stops, so a speech utterance that outlasts that first track delays the music queue until speech ends. Later tracks use `_AfterMusicSource`, which fires at music EOF even if speech continues.

## Standing Eche Rules
- No queue, loading, or status text messages.
- Keep ⏳ reaction behavior for text intact.
- Keep `"Eche used ____!"` announcements intact for text tools.
- Leave model setup as is; `VERSION` stays `2.2.0`.
- Do not add safety screening to media.
