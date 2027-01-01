"""Per-guild music volume for voice commands ("Eche, volume 5").

Only music is scaled. Speech has its own gain (voice.speech_gain) and is
never touched here. The level is 1-10 per guild and lives in memory, so it
stays the same from song to song in the queue until the bot restarts.

Level 10 is the unchanged default loudness (gain 1.0), so music never gets
louder than before and cannot clip because of this setting. Lower levels
follow a squared curve, which sounds like roughly even steps.
"""

from __future__ import annotations

import audioop
import threading

import discord

MIN_LEVEL = 1
MAX_LEVEL = 10
DEFAULT_LEVEL = 10

_lock = threading.Lock()
_levels: dict[int, int] = {}


def clamp_level(level: int) -> int:
    return max(MIN_LEVEL, min(MAX_LEVEL, int(level)))


def gain_for_level(level: int) -> float:
    """1 -> 0.01, 2 -> 0.04, 3 -> 0.09, ... 5 -> 0.25, ... 9 -> 0.81, 10 -> 1.0."""
    level = clamp_level(level)
    return (level / MAX_LEVEL) ** 2


def _key(guild_id) -> int:
    try:
        return int(guild_id or 0)
    except (TypeError, ValueError):
        return 0


def get_level(guild_id) -> int:
    with _lock:
        return _levels.get(_key(guild_id), DEFAULT_LEVEL)


def set_level(guild_id, level: int) -> int:
    level = clamp_level(level)
    with _lock:
        _levels[_key(guild_id)] = level
    return level


def guild_gain(guild_id) -> float:
    return gain_for_level(get_level(guild_id))


def reset_all() -> None:
    """Forget every guild's level (tests)."""
    with _lock:
        _levels.clear()


def scale_music(frame: bytes, guild_id) -> bytes:
    gain = guild_gain(guild_id)
    if not frame or gain >= 0.999:
        return frame
    if gain <= 0.001:
        return b"\x00" * len(frame)
    return audioop.mul(frame, 2, gain)


class MusicVolumeSource(discord.AudioSource):
    """Scales a music source by its guild's current music volume, read every frame.

    Wraps the track wherever it plays: handed to the mixer with set_music, or
    played straight on the voice client when voice chat is off. The mixer
    ducks after this, so ducking stays relative to the chosen music level.
    End reporting and ffmpeg handles are passed through to the inner source.
    """

    music_volume_wrapper = True

    def __init__(self, inner: discord.AudioSource, guild_id) -> None:
        self._inner = inner
        self.guild_id = guild_id
        self._process = getattr(inner, "_process", None)

    @property
    def reports_music_end(self) -> bool:
        return bool(getattr(self._inner, "reports_music_end", False))

    def notify_mixer_end(self, err=None) -> None:
        notify = getattr(self._inner, "notify_mixer_end", None)
        if callable(notify):
            notify(err)

    def read(self) -> bytes:
        data = self._inner.read()
        if not data:
            return data
        return scale_music(data, self.guild_id)

    def __getattr__(self, name):
        # Anything else (e.g. ffmpeg handles) belongs to the wrapped source.
        if name.startswith("__") or name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def is_opus(self) -> bool:
        return bool(getattr(self._inner, "is_opus", lambda: False)())

    def cleanup(self) -> None:
        cleanup = getattr(self._inner, "cleanup", None)
        if callable(cleanup):
            cleanup()
