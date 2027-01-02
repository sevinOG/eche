# core/vc_gate.py
# ?play and the music controls, and ?voice on/off, only work for someone who
# is in a voice channel in that server. If Eche is already in a voice channel
# there, they must be in that same channel (owner request 2027-01-01).
# Applies to everyone, owner and admins included. The read-only ?queue and
# the ?voice config/info subcommands are not gated.

from __future__ import annotations

JOIN_FIRST = "Join the voice channel first."


def _channel_id(channel):
    return getattr(channel, "id", None)


def author_voice_channel(author, guild):
    """The voice channel the author is in, in this guild, or None."""
    voice = getattr(author, "voice", None)
    channel = getattr(voice, "channel", None) if voice is not None else None
    if channel is None:
        return None
    ch_guild = getattr(channel, "guild", None)
    if guild is not None and ch_guild is not None and _channel_id(ch_guild) != getattr(guild, "id", None):
        return None
    return channel


def bot_voice_channel(bot, guild):
    """The voice channel Eche is connected to in this guild, or None."""
    if guild is None:
        return None
    candidates = []
    vc = getattr(guild, "voice_client", None)
    if vc is not None:
        candidates.append(vc)
    getter = getattr(bot, "get_cog", None)
    music = getter("Music") if callable(getter) else None
    if music is not None and getattr(music, "vc", None) is not None:
        candidates.append(music.vc)
    for client in candidates:
        try:
            connected = client.is_connected()
        except Exception:
            connected = True
        channel = getattr(client, "channel", None)
        if connected and channel is not None:
            ch_guild = getattr(channel, "guild", None)
            if ch_guild is None or _channel_id(ch_guild) == getattr(guild, "id", None):
                return channel
    manager = getattr(bot, "voice_manager", None)
    if manager is not None:
        try:
            session = manager.get_session(getattr(guild, "id", None))
        except Exception:
            session = None
        channel = getattr(session, "voice_channel", None) if session is not None else None
        if channel is not None and (session is None or getattr(session, "active", True)):
            return channel
    return None


def vc_refusal(ctx) -> str:
    """'' when the author may control playback/voice here, else the refusal line."""
    guild = getattr(ctx, "guild", None)
    if guild is None:
        return ""
    bot = getattr(ctx, "bot", None)
    here = author_voice_channel(getattr(ctx, "author", None), guild)
    if here is None:
        return JOIN_FIRST
    bot_channel = bot_voice_channel(bot, guild)
    if bot_channel is not None and _channel_id(bot_channel) != _channel_id(here):
        name = getattr(bot_channel, "name", "") or "the voice channel"
        return f"You need to be in {name} to control music."
    return ""
