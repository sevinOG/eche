"""Voice settings control for the Waerhouse Eche tab (desktop and phone).

Waerhouse writes one line to Eche's stdin; Eche answers with one ``voice_control``
stdout event carrying the same request id:

    VOICE_GET <req>
    VOICE_SET <req> <guild_id> <voice_id|-> <addressing|-> <barge_in|-> [<voice_model|->]
    VOICE_LEAVE <req> <guild_id>

``-`` leaves that field unchanged. Changes go through ``VoiceManager`` and the same
per-guild ``VoiceSettings`` store that ``?voice set`` / ``?voice addressing`` /
``?voice bargein`` use, and a live session picks them up right away.
"""

from __future__ import annotations

import re
from typing import Any

from voice.context_store import VoiceSettings
from voice.voices import default_voice_id, list_voices

HEADS = ("VOICE_GET", "VOICE_SET", "VOICE_LEAVE")
ADDRESSING = ("name", "auto", "always")
BARGE_IN = ("addressed_clear", "never", "always")
VOICE_MODELS = ("fast", "main")
KEEP = "-"

_REQ = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_GID = re.compile(r"^[0-9]{1,25}$")
_VOICE = re.compile(r"^[a-z]{2}_[a-z0-9]{1,40}$")


def is_voice_control(line: str) -> bool:
    head = (line or "").strip().split(" ", 1)[0].upper()
    return head in HEADS


def parse(line: str) -> tuple[str, str, list[str]] | None:
    """(action, req, args) or None when the line is malformed."""
    parts = (line or "").strip().split()
    if not parts:
        return None
    head = parts[0].upper()
    if head not in HEADS or len(parts) < 2 or not _REQ.match(parts[1]):
        return None
    action = head[len("VOICE_"):].lower()
    args = parts[2:]
    if action == "get" and args:
        return None
    if action == "leave" and (len(args) != 1 or not _GID.match(args[0])):
        return None
    if action == "set":
        if len(args) not in (4, 5) or not _GID.match(args[0]):
            return None
        voice_id, addressing, barge_in = args[1:4]
        voice_model = args[4] if len(args) == 5 else KEEP
        if voice_id != KEEP and not _VOICE.match(voice_id):
            return None
        if addressing != KEEP and addressing not in ADDRESSING:
            return None
        if barge_in != KEEP and barge_in not in BARGE_IN:
            return None
        if voice_model != KEEP and voice_model not in VOICE_MODELS:
            return None
    return action, parts[1], args


def _manager(bot):
    manager = getattr(bot, "voice_manager", None)
    if manager is None:
        cog = bot.get_cog("VoiceChat") if hasattr(bot, "get_cog") else None
        manager = getattr(cog, "manager", None)
    return manager


def _catalog() -> list[dict[str, str]]:
    try:
        return [
            {"id": v.id, "name": v.name, "description": v.description}
            for v in list_voices()
        ]
    except Exception:
        return []


def _fast_model_status() -> str:
    try:
        from voice.fast_model import get_fast_voice_server

        return get_fast_voice_server().status_summary()
    except Exception:
        return "idle"


def _default_voice() -> str:
    try:
        return default_voice_id()
    except Exception:
        return "af_heart"


async def _guild_row(manager, guild) -> dict[str, Any]:
    gid = int(guild.id)
    settings = await manager.get_guild_settings(gid)
    sess = manager.get_session(gid)
    on = bool(sess is not None and getattr(sess, "active", False))
    channel = ""
    if on:
        channel = str(getattr(getattr(sess, "voice_channel", None), "name", "") or "")
    return {
        "id": str(gid),
        "name": str(getattr(guild, "name", "") or gid),
        "on": on,
        "channel": channel,
        "voice_id": settings.voice_id or _default_voice(),
        "addressing": settings.addressing or "name",
        "barge_in": settings.barge_in or "addressed_clear",
        "voice_model": settings.voice_model or "main",
    }


async def snapshot(bot) -> dict[str, Any]:
    manager = _manager(bot)
    guilds = []
    if manager is not None:
        for guild in list(getattr(bot, "guilds", None) or []):
            try:
                guilds.append(await _guild_row(manager, guild))
            except Exception:
                continue
    guilds.sort(key=lambda row: row["name"].lower())
    return {
        "available": manager is not None,
        "guilds": guilds,
        "voices": _catalog(),
        "default_voice": _default_voice(),
        "addressing_modes": list(ADDRESSING),
        "barge_in_modes": list(BARGE_IN),
        "voice_model_modes": list(VOICE_MODELS),
        "fast_model_status": _fast_model_status(),
    }


async def handle(bot, line: str) -> dict[str, Any]:
    """Run one control line and return the ``voice_control`` event data."""
    parsed = parse(line)
    req = ""
    parts = (line or "").strip().split()
    if len(parts) > 1 and _REQ.match(parts[1]):
        req = parts[1]
    if parsed is None:
        return {"req": req, "ok": False, "action": "", "error": "Bad voice control command."}
    action, req, args = parsed
    manager = _manager(bot)
    if manager is None:
        data = await snapshot(bot)
        data.update({"req": req, "ok": False, "action": action, "error": "Voice chat is not loaded in this Eche."})
        return data

    error = ""
    note = ""
    if action in ("set", "leave"):
        gid = int(args[0])
        guild = bot.get_guild(gid) if hasattr(bot, "get_guild") else None
        from core.bot_identity import get_bot_name
        bot_name = get_bot_name()
        if guild is None:
            error = f"{bot_name} is not in that server."
        elif action == "leave":
            res = await manager.stop_session(gid)
            if not getattr(res, "was_active", False):
                note = "Voice chat was already off."
            elif getattr(res, "stayed_for_music", False):
                note = f"Voice chat off. {bot_name} stays in the channel while music plays."
            else:
                note = f"Voice chat off. {bot_name} left the voice channel."
        else:
            voice_id, addressing, barge_in = args[1:4]
            voice_model = args[4] if len(args) == 5 else KEEP
            if voice_id != KEEP and voice_id not in {v["id"] for v in _catalog()}:
                error = f"Unknown voice {voice_id}."
            else:
                current = await manager.get_guild_settings(gid)
                updated = VoiceSettings(
                    voice_id=current.voice_id if voice_id == KEEP else voice_id,
                    addressing=current.addressing if addressing == KEEP else addressing,
                    barge_in=current.barge_in if barge_in == KEEP else barge_in,
                    voice_model=current.voice_model if voice_model == KEEP else voice_model,
                )
                await manager.update_guild_settings(gid, updated)
                note = "Voice settings saved."

    data = await snapshot(bot)
    data.update({"req": req, "ok": not error, "action": action, "error": error, "note": note})
    return data
