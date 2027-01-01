"""User-facing progress lines: "Eche used *tool*!", "Making that!", retrying.

Owner-approved 2026-11-18 21:20 ET: each tool use is its own message so
users can see Eche is working. The lines are fixed strings built from the
tool's registered name only. Never prompt text, arguments, filtered content
or secrets. Rate-safe: a repeat of the same line in the same channel within
COOLDOWN_SECONDS is skipped, and a channel gets at most CHANNEL_MAX lines per
CHANNEL_WINDOW seconds. A failed send never stops the tool.
"""

from __future__ import annotations

import time

COOLDOWN_SECONDS = 10.0
CHANNEL_WINDOW = 60.0
CHANNEL_MAX = 6

# Friendlier names for the registry tools. Anything else shows its
# registered name, which is a fixed identifier, never user text.
_DISPLAY = {
    "web_search": "search",
    "duckduckgo": "search",
    "context_raw": "context",
    "mem_search": "mem search",
    "waerhouse_channels": "waerhouse",
    "waerhouse_send": "waerhouse",
    "waerhouse_read": "waerhouse",
}

# "Making that!" was removed (owner 2026-11-18 22:06 ET): the separate
# "Eche used *asset*!" line already says it.
RETRYING = "That one didn't pass, trying again..."

_sent: dict[tuple[str, str], float] = {}
_window: dict[str, list[float]] = {}


def display_name(name: str) -> str:
    key = (name or "").strip()
    shown = _DISPLAY.get(key, key) or "a tool"
    # Registered names are short identifiers; keep it that way.
    # A mapped display name may hold one space ("mem search").
    keep_space = key in _DISPLAY
    return "".join(
        ch for ch in shown if ch.isalnum() or ch in "_-" or (keep_space and ch == " ")
    ).strip()[:32] or "a tool"


def tool_line(name: str) -> str:
    from core.bot_identity import get_bot_name

    return f"{get_bot_name()} used *{display_name(name)}*!"


def _allowed(channel_id: str, line: str, now: float) -> bool:
    last = _sent.get((channel_id, line))
    if last is not None and now - last < COOLDOWN_SECONDS:
        return False
    recent = [t for t in _window.get(channel_id, []) if now - t < CHANNEL_WINDOW]
    if len(recent) >= CHANNEL_MAX:
        _window[channel_id] = recent
        return False
    recent.append(now)
    _window[channel_id] = recent
    _sent[(channel_id, line)] = now
    return True


async def post_line(channel, line: str, *, kind: str = "tool", tool: str = "", sent_out: list | None = None) -> bool:
    """Send one fixed progress line to the channel. Returns True if sent.

    sent_out, when given, receives the posted message so a caller can take
    the line back (a tool call that then declined).
    """
    if channel is None or not line:
        return False
    channel_id = str(getattr(channel, "id", "") or "")
    if not _allowed(channel_id, line, time.monotonic()):
        _log(channel, "skipped", kind, tool)
        return False
    try:
        try:
            import discord

            mentions = discord.AllowedMentions.none()
        except Exception:
            mentions = None
        if mentions is not None:
            posted = await channel.send(line, allowed_mentions=mentions)
        else:
            posted = await channel.send(line)
        if sent_out is not None and posted is not None:
            sent_out.append((channel_id, line, posted))
    except Exception as exc:
        _log(channel, "error", kind, tool, error_type=type(exc).__name__)
        return False
    _log(channel, "success", kind, tool)
    return True


async def announce_tool(channel, name: str, *, sent_out: list | None = None) -> bool:
    return await post_line(
        channel, tool_line(name), kind="tool", tool=display_name(name), sent_out=sent_out
    )


def reset_for_tests() -> None:
    """Clear rate windows. Tests only."""
    _sent.clear()
    _window.clear()


def _announced_names(ctx) -> set[str] | None:
    if ctx is None:
        return None
    seen = getattr(ctx, "_tool_use_announced_names", None)
    if isinstance(seen, set):
        return seen
    seen = set()
    try:
        ctx._tool_use_announced_names = seen
    except Exception:
        return None
    return seen


def _channel_from(channel, ctx):
    # A thread job binds ctx.channel to the thread. That destination wins
    # over the parent message channel and over a caller that still passes
    # the parent (asset announce_start). Normal calls leave ctx.channel unset.
    dest = getattr(ctx, "channel", None) if ctx is not None else None
    if dest is not None:
        return dest
    if channel is not None:
        return channel
    if ctx is None:
        return None
    message = getattr(ctx, "message", None)
    found = getattr(message, "channel", None) if message is not None else None
    if found is not None:
        return found
    return None


async def announce_tool_use(channel=None, name: str = "", *, ctx=None, sent_out: list | None = None) -> bool:
    """Send "Eche used *tool*!" as the first step of a tool call.

    Exactly once per invocation (same ctx + tool name). A Discord send
    failure is logged without secrets and never raises, so the tool still
    runs. The line is the registered tool name only.
    """
    try:
        label = (name or "").strip() or "a tool"
        # The thread does not exist yet when execute() announces. The thread
        # handler posts this line once, inside the thread, after it opens.
        if label == "thread" and channel is None and getattr(ctx, "channel", None) is None:
            return False
        seen = _announced_names(ctx)
        if seen is not None:
            if label in seen:
                return True
            seen.add(label)
        if ctx is not None:
            try:
                ctx._tool_use_announced = True
            except Exception:
                pass
        target = _channel_from(channel, ctx)
        return await announce_tool(target, name, sent_out=sent_out)
    except Exception as exc:
        try:
            from core.debuglog import dprint

            dprint(f"[announce] tool use send failed: {type(exc).__name__}")
        except Exception:
            pass
        return False


def _log(channel, outcome: str, kind: str, tool: str, **extra) -> None:
    try:
        from core.audit import safe_activity

        guild = getattr(channel, "guild", None)
        safe_activity(
            "announce",
            outcome=outcome,
            kind=kind,
            tool=tool,
            guild_id=getattr(guild, "id", None),
            channel_id=getattr(channel, "id", None),
            **extra,
        )
    except Exception:
        pass


def forget_line(channel_id: str, line: str) -> None:
    """Undo the rate-limit record of a line that was taken back."""
    _sent.pop((channel_id, line), None)
    recent = _window.get(channel_id)
    if recent:
        recent.pop()


async def retract_tool_use(ctx, name: str, sent: list) -> bool:
    """Delete "Eche used *tool*!" for a call that declined or refused before doing anything.

    The line goes out before the handler so a tool that runs is announced
    first. When the handler then declines, the line is taken back so chat
    never shows a tool use that did not happen. Also clears the once-per-call
    mark, so a later real use of the same tool on this turn is announced.
    Never raises.
    """
    removed = False
    try:
        label = (name or "").strip() or "a tool"
        for channel_id, line, posted in list(sent or []):
            delete = getattr(posted, "delete", None)
            if delete is None:
                continue
            try:
                await delete()
            except Exception as exc:
                _log(None, "error", "retract", display_name(name), error_type=type(exc).__name__)
                continue
            removed = True
            forget_line(channel_id, line)
            _log(None, "retracted", "tool", display_name(name))
        if removed and ctx is not None:
            seen = getattr(ctx, "_tool_use_announced_names", None)
            if isinstance(seen, set):
                seen.discard(label)
    except Exception as exc:
        try:
            from core.debuglog import dprint

            dprint(f"[announce] tool use retract failed: {type(exc).__name__}")
        except Exception:
            pass
    return removed
