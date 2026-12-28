"""Bidirectional Waerhouse <-> Eche Discord relay (Items 2 & 3).

1. Async run-reply watcher (Item 2):
   When the hosted owner uses waerhouse_send, Eche confirms immediately that the
   message landed and spawns a bounded background watcher (up to 10 min) that
   polls GET /api/v1/eche-bridge/runs/{run_id} and relays other Waerhouse
   agents' replies back to the originating Discord channel as they arrive.
   - Owner-requested runs only (fail closed).
   - Deduplicates relayed message IDs.
   - Rate-limited per channel and globally.
   - Runs Eche's strict safety & content filters and posts with AllowedMentions.none().
   - Keeps the owner-only waerhouse mirror updated.
   - Never crashes if the Discord channel is deleted or inaccessible.

2. Reverse direction: Waerhouse agent -> Discord (Item 3):
   Hosted Eche periodically syncs its owner-eligible Discord guild/channel
   catalog to Waerhouse (PUT /api/v1/eche-bridge/discord/catalog) and polls
   pending outbound agent posts (GET /api/v1/eche-bridge/discord/outbox),
   enforcing fail-closed allowlists, no DMs, text-only (no attachments),
   AllowedMentions.none(), rate limits, agent-name labeling, Eche's safety &
   content filters, and audit logging before acking each item.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from collections import OrderedDict

import discord

import core.waerhouse_bridge as waerhouse_bridge
from core.audit import safe_activity
from core.debuglog import dprint
from core import permissions as _permissions


def _resolve_owner_uid(bot=None) -> int:
    """Resolve the single hosted Owner Discord UID (fail closed -> 0)."""
    uid = _permissions.owner_uid(bot)
    if uid:
        return int(uid)
    try:
        from core.admin_tools import configured_owner_raw
        raw = str(configured_owner_raw() or "").strip()
        if raw.isdigit():
            return int(raw)
    except Exception:
        pass
    return 0

# --- Tuning / limits ---
RELAY_MAX_WAIT_SECONDS = 600.0
RELAY_POLL_INTERVAL = 1.5
RELAY_INITIAL_DELAY = 0.5
MAX_ACTIVE_WATCHERS = 16
RELAY_SEEN_MAX = 1024
MAX_DISCORD_CHUNK = 1950

RELAY_PER_CHANNEL_LIMIT = 10
RELAY_GLOBAL_LIMIT = 25
RELAY_RATE_WINDOW_S = 60.0

OUTBOX_PER_AGENT_LIMIT = 4
OUTBOX_PER_CHANNEL_LIMIT = 6
OUTBOX_GLOBAL_LIMIT = 12
OUTBOX_RATE_WINDOW_S = 60.0
OUTBOX_POLL_INTERVAL = 2.0
CATALOG_SYNC_INTERVAL = 30.0
OUTBOX_SEEN_MAX = 512

MIRROR_CATEGORY_NAME = "waerhouse"


class _SlidingLimiter:
    """Thread-safe sliding-window rate limiter with per-key and global caps."""

    def __init__(self, *, per_key: int, global_limit: int, window_s: float = 60.0, clock=time.monotonic) -> None:
        self._per_key = int(per_key)
        self._global = int(global_limit)
        self._window = float(window_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._keys: dict[str, list[float]] = {}
        self._all: list[float] = []

    def check(self, key: str) -> tuple[bool, int]:
        now = float(self._clock())
        cutoff = now - self._window
        with self._lock:
            self._all = [t for t in self._all if t > cutoff]
            hits = [t for t in self._keys.get(key, []) if t > cutoff]
            if hits:
                self._keys[key] = hits
            else:
                self._keys.pop(key, None)

            if len(self._all) >= self._global:
                wait = max(1, int(math.ceil(self._window - (now - self._all[0]))))
                return False, wait
            if len(hits) >= self._per_key:
                wait = max(1, int(math.ceil(self._window - (now - hits[0]))))
                return False, wait

            self._all.append(now)
            self._keys.setdefault(key, []).append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._keys.clear()
            self._all.clear()


_ACTIVE_WATCHERS: dict[str, asyncio.Task] = {}
_RELAYED_IDS: OrderedDict[str, float] = OrderedDict()
_RELAY_LIMITER = _SlidingLimiter(
    per_key=RELAY_PER_CHANNEL_LIMIT,
    global_limit=RELAY_GLOBAL_LIMIT,
    window_s=RELAY_RATE_WINDOW_S,
)

_OUTBOX_AGENT_LIMITER = _SlidingLimiter(
    per_key=OUTBOX_PER_AGENT_LIMIT,
    global_limit=OUTBOX_GLOBAL_LIMIT,
    window_s=OUTBOX_RATE_WINDOW_S,
)
_OUTBOX_CHANNEL_LIMITER = _SlidingLimiter(
    per_key=OUTBOX_PER_CHANNEL_LIMIT,
    global_limit=OUTBOX_GLOBAL_LIMIT,
    window_s=OUTBOX_RATE_WINDOW_S,
)
_OUTBOX_SEEN: OrderedDict[str, float] = OrderedDict()

# Optional owner-configured allowlist override (for tests or config)
_ALLOWLIST_OVERRIDE: dict[str, set[str] | None] = {
    "guilds": None,
    "channels": None,
}


def set_allowlist_for_tests(
    *,
    guilds: set[str] | list[str] | None = None,
    channels: set[str] | list[str] | None = None,
) -> None:
    """Override the owner Discord allowlist in tests (None resets to env/default)."""
    _ALLOWLIST_OVERRIDE["guilds"] = {str(x).strip() for x in guilds if str(x).strip()} if guilds is not None else None
    _ALLOWLIST_OVERRIDE["channels"] = {str(x).strip() for x in channels if str(x).strip()} if channels is not None else None


def _parse_id_set(raw: object) -> set[str]:
    if not raw:
        return set()
    if isinstance(raw, (list, tuple, set, frozenset)):
        return {str(x).strip() for x in raw if str(x).strip().isdigit()}
    parts = str(raw).replace(";", ",").split(",")
    return {p.strip() for p in parts if p.strip().isdigit()}


def _configured_allowlists() -> tuple[set[str], set[str]]:
    """Return (allowed_guild_ids, allowed_channel_ids). Empty set means no extra narrowing."""
    g_over = _ALLOWLIST_OVERRIDE["guilds"]
    c_over = _ALLOWLIST_OVERRIDE["channels"]
    guilds = set(g_over) if g_over is not None else _parse_id_set(os.environ.get("WAERHOUSE_DISCORD_ALLOW_GUILDS", ""))
    channels = set(c_over) if c_over is not None else _parse_id_set(os.environ.get("WAERHOUSE_DISCORD_ALLOW_CHANNELS", ""))
    try:
        from core import secrets as _sec

        if g_over is None and not guilds:
            guilds = _parse_id_set(_sec.get("waerhouse_discord_allow_guilds", ""))
        if c_over is None and not channels:
            channels = _parse_id_set(_sec.get("waerhouse_discord_allow_channels", ""))
    except Exception:
        pass
    return guilds, channels


def reset_for_tests() -> None:
    """Clear watcher state, dedupe caches, rate limiters, and allowlist overrides."""
    cancel_all_watchers()
    _RELAYED_IDS.clear()
    _OUTBOX_SEEN.clear()
    _RELAY_LIMITER.reset()
    _OUTBOX_AGENT_LIMITER.reset()
    _OUTBOX_CHANNEL_LIMITER.reset()
    _ALLOWLIST_OVERRIDE["guilds"] = None
    _ALLOWLIST_OVERRIDE["channels"] = None


def cancel_all_watchers() -> None:
    """Cancel all active background run-reply watcher tasks."""
    for task in list(_ACTIVE_WATCHERS.values()):
        try:
            if not task.done():
                task.cancel()
        except Exception:
            pass
    _ACTIVE_WATCHERS.clear()


def active_watcher_count() -> int:
    return sum(1 for t in _ACTIVE_WATCHERS.values() if not t.done())


def _mark_seen(cache: OrderedDict[str, float], key: str, max_size: int) -> bool:
    """Return True if key is newly recorded, False if already seen."""
    if not key:
        return True
    if key in cache:
        return False
    cache[key] = time.monotonic()
    while len(cache) > max_size:
        cache.popitem(last=False)
    return True


def _chunk_text(text: str, limit: int = MAX_DISCORD_CHUNK) -> list[str]:
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= limit:
        return [cleaned]
    chunks: list[str] = []
    rest = cleaned
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, limit)
        if cut < limit // 3:
            cut = rest.rfind(" ", 0, limit)
        if cut < limit // 3:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Shared safety & content filter for Waerhouse agent text -> Discord
# ---------------------------------------------------------------------------

async def filter_waerhouse_text(text: str, *, agent_name: str = "") -> tuple[bool, str, str]:
    """Run Eche's strict safety & content filters on text from a Waerhouse agent.

    Returns (allowed, cleaned_text, block_reason).
    Fail closed: if the safety check itself errors, the text is blocked.
    """
    raw = str(text or "").strip()
    if not raw:
        return False, "", "empty"

    try:
        from core import client as C
        from core.content_filter import mask_slurs, masking_enabled, strip_mentions
        from core.guardrails import drop_filter_evasion
    except Exception as exc:
        dprint(f"[waerhouse_relay] safety import failed: {type(exc).__name__}")
        return False, "", "safety_unavailable"

    # Run Eche's strict output check (quotes_safety_rules + minors blocklist + context check)
    # on both the agent name and the message body.
    token = C._request_images.set(True)
    try:
        blocked = bool(await C._output_blocked(raw))
        if not blocked and agent_name:
            blocked = bool(await C._output_blocked(str(agent_name)))
    except Exception as exc:
        dprint(f"[waerhouse_relay] safety check error: {type(exc).__name__}")
        return False, "", "safety_error"
    finally:
        C._request_images.reset(token)

    if blocked:
        return False, "", "safety_blocked"

    cleaned = drop_filter_evasion(raw)
    if masking_enabled():
        cleaned = mask_slurs(cleaned)
    cleaned = strip_mentions(cleaned).strip()
    if not cleaned:
        return False, "", "filtered_empty"
    return True, cleaned, ""


def _safe_agent_label(name: object) -> str:
    raw = " ".join(str(name or "Agent").split()).replace("@", "")[:64]
    return raw or "Agent"


# ---------------------------------------------------------------------------
# Item 2: Background watcher for owner-requested Waerhouse runs
# ---------------------------------------------------------------------------

def _resolve_reply_channel(bot, channel, channel_id: int | None):
    if channel is not None and hasattr(channel, "send"):
        return channel
    if bot is not None and channel_id:
        try:
            ch = bot.get_channel(int(channel_id))
            if ch is not None and hasattr(ch, "send"):
                return ch
        except Exception:
            pass
    return None


async def _relay_one_reply(
    *,
    bot,
    channel,
    channel_id: int | None,
    room_name: str,
    msg: dict,
    run_id: str,
) -> bool:
    speaker = _safe_agent_label(msg.get("speaker_name") or msg.get("speaker_id") or "Agent")
    body = str(msg.get("text") or "").strip()
    if not body:
        return False

    allowed, cleaned, reason = await filter_waerhouse_text(body, agent_name=speaker)
    if not allowed:
        safe_activity(
            "waerhouse_relay_blocked",
            outcome="blocked",
            run_id=run_id,
            channel_id=str(channel_id or ""),
            reason=reason,
        )
        return False

    ch_key = str(channel_id or getattr(channel, "id", "") or "unknown")
    ok_rate, _wait = _RELAY_LIMITER.check(ch_key)
    if not ok_rate:
        safe_activity(
            "waerhouse_relay_rate_limited",
            outcome="rate_limited",
            run_id=run_id,
            channel_id=ch_key,
        )
        return False

    target = _resolve_reply_channel(bot, channel, channel_id)
    if target is None:
        return False

    prefix = f"**[Waerhouse · {room_name}] {speaker}:** "
    chunks = _chunk_text(cleaned, limit=max(200, MAX_DISCORD_CHUNK - len(prefix)))
    for i, chunk in enumerate(chunks):
        content = f"{prefix}{chunk}" if i == 0 else chunk
        try:
            await target.send(content, allowed_mentions=discord.AllowedMentions.none())
        except Exception as exc:
            dprint(f"[waerhouse_relay] channel send failed: {type(exc).__name__}")
            return False
    safe_activity(
        "waerhouse_relay_sent",
        outcome="success",
        run_id=run_id,
        channel_id=ch_key,
    )
    return True


async def _watch_run_replies(
    *,
    run_id: str,
    room: dict,
    eche_agent_id: str,
    after_id: str,
    bot,
    channel,
    channel_id: int | None,
    max_wait_s: float = RELAY_MAX_WAIT_SECONDS,
    poll_interval_s: float = RELAY_POLL_INTERVAL,
    initial_delay_s: float = RELAY_INITIAL_DELAY,
    mirror_cb=None,
) -> None:
    room_name = str(room.get("name") or room.get("id") or "Waerhouse")
    deadline = time.monotonic() + max(0.1, float(max_wait_s))
    cursor = str(after_id or "")
    local_seen: set[str] = set()

    try:
        if initial_delay_s > 0:
            await asyncio.sleep(min(float(initial_delay_s), max(0.0, deadline - time.monotonic())))

        while time.monotonic() < deadline:
            try:
                run_data = await waerhouse_bridge.get_run(run_id, after=cursor)
            except waerhouse_bridge.BridgeError as exc:
                if exc.code == "not_found" or exc.status_code == 404:
                    break
                # Transient error: back off briefly and retry until deadline
                await asyncio.sleep(min(max(0.05, float(poll_interval_s) * 2), max(0.0, deadline - time.monotonic())))
                continue
            except Exception as exc:
                dprint(f"[waerhouse_relay] poll error: {type(exc).__name__}")
                await asyncio.sleep(min(max(0.05, float(poll_interval_s) * 2), max(0.0, deadline - time.monotonic())))
                continue

            raw_msgs = list(run_data.get("messages") or [])
            new_replies: list[dict] = []
            for m in raw_msgs:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id") or "").strip()
                if mid:
                    cursor = mid
                if mid and (mid in local_seen or not _mark_seen(_RELAYED_IDS, mid, RELAY_SEEN_MAX)):
                    continue
                if mid:
                    local_seen.add(mid)
                if eche_agent_id and str(m.get("speaker_id") or "") == eche_agent_id:
                    continue
                if str(m.get("role") or "") != "agent":
                    continue
                if not str(m.get("text") or "").strip():
                    continue
                new_replies.append(m)

            if new_replies:
                if mirror_cb is not None:
                    try:
                        await mirror_cb(room, new_replies)
                    except Exception as exc:
                        dprint(f"[waerhouse_relay] mirror hook failed: {type(exc).__name__}")
                for msg in new_replies:
                    sent_ok = await _relay_one_reply(
                        bot=bot,
                        channel=channel,
                        channel_id=channel_id,
                        room_name=room_name,
                        msg=msg,
                        run_id=run_id,
                    )
                    if not sent_ok and _resolve_reply_channel(bot, channel, channel_id) is None:
                        # Channel is gone — stop watching cleanly
                        return

            status = str(run_data.get("status") or "")
            if bool(run_data.get("finished")) or status in ("completed", "cancelled", "superseded"):
                break

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(max(0.02, float(poll_interval_s)), remaining))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        dprint(f"[waerhouse_relay] watcher exited on error: {type(exc).__name__}")
    finally:
        safe_activity(
            "waerhouse_relay_watch",
            outcome="success",
            run_id=run_id,
            channel_id=str(channel_id or ""),
        )
        _ACTIVE_WATCHERS.pop(run_id, None)


def start_run_watcher(
    *,
    run_id: str,
    room: dict,
    eche_agent_id: str,
    after_id: str,
    ctx,
    max_wait_s: float = RELAY_MAX_WAIT_SECONDS,
    poll_interval_s: float = RELAY_POLL_INTERVAL,
    initial_delay_s: float = RELAY_INITIAL_DELAY,
    mirror_cb=None,
) -> asyncio.Task | None:
    """Start a bounded background watcher for an owner-requested Waerhouse run.

    Fail closed: returns None if not hosted, not owner, missing run_id, or already watching.
    """
    rid = str(run_id or "").strip()
    bot_chk = getattr(ctx, "bot", None)
    if not rid or not _permissions.hosted(bot_chk):
        return None
    # Strictly owner-requested runs only (fail closed)
    msg_obj = getattr(ctx, "message", None)
    author = getattr(msg_obj, "author", None) if msg_obj is not None else None
    bot_obj = getattr(ctx, "bot", None)
    author_id = getattr(author, "id", None)
    oid = _resolve_owner_uid(bot_obj)
    if not oid or author_id is None:
        return None
    try:
        if int(author_id) != int(oid):
            return None
    except (TypeError, ValueError):
        return None
    if rid in _ACTIVE_WATCHERS and not _ACTIVE_WATCHERS[rid].done():
        return _ACTIVE_WATCHERS[rid]

    # Prune finished tasks and enforce concurrency cap
    for k in [k for k, t in _ACTIVE_WATCHERS.items() if t.done()]:
        _ACTIVE_WATCHERS.pop(k, None)
    if len(_ACTIVE_WATCHERS) >= MAX_ACTIVE_WATCHERS:
        dprint("[waerhouse_relay] active watcher cap reached; skipping new watcher")
        return None

    msg_obj = getattr(ctx, "message", None)
    channel = getattr(msg_obj, "channel", None) if msg_obj is not None else getattr(ctx, "channel", None)
    channel_id = getattr(channel, "id", None) if channel is not None else getattr(ctx, "channel_id", None)
    bot = getattr(ctx, "bot", None)

    if channel is None and (bot is None or not channel_id):
        return None

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = loop.create_task(
        _watch_run_replies(
            run_id=rid,
            room=dict(room or {}),
            eche_agent_id=str(eche_agent_id or ""),
            after_id=str(after_id or ""),
            bot=bot,
            channel=channel,
            channel_id=int(channel_id) if channel_id else None,
            max_wait_s=max_wait_s,
            poll_interval_s=poll_interval_s,
            initial_delay_s=initial_delay_s,
            mirror_cb=mirror_cb,
        ),
        name=f"wh-relay-{rid[:12]}",
    )
    _ACTIVE_WATCHERS[rid] = task
    return task


# ---------------------------------------------------------------------------
# Item 3: Reverse direction (Waerhouse agent -> Discord via bridge outbox)
# ---------------------------------------------------------------------------

def is_channel_allowed(bot, channel, uid: int | None = None) -> tuple[bool, str]:
    """Fail-closed check for whether a Waerhouse agent may post to this Discord channel.

    Rules:
    - Hosted by Waerhouse only, with valid owner UID.
    - Guild text channels only (strictly denies DMs / GroupChannels).
    - Owner must be a member of the guild.
    - Optional owner allowlist (guilds / channels) further restricts targets.
    - Private 'waerhouse' mirror category is always denied.
    - Bot must have send_messages permission if permissions_for is available.
    """
    if not _permissions.hosted(bot):
        return False, "not_hosted"
    oid = int(uid) if uid is not None else _resolve_owner_uid(bot)
    if not oid or oid <= 0:
        return False, "no_owner"
    if channel is None or not hasattr(channel, "send"):
        return False, "no_channel"

    guild = getattr(channel, "guild", None)
    if guild is None:
        return False, "dm_denied"

    # Must be a text-like channel (exclude voice/category/stage)
    ch_type = getattr(channel, "type", None)
    if ch_type is not None:
        tname = str(getattr(ch_type, "name", ch_type)).lower()
        if tname in {"voice", "category", "stage_voice", "forum", "private", "group"}:
            return False, "unsupported_channel_type"

    # Owner must be a member of this guild
    get_member = getattr(guild, "get_member", None)
    owner_member = get_member(oid) if callable(get_member) else None
    if owner_member is None:
        return False, "owner_not_in_guild"

    # Never allow posting into the private read-only waerhouse mirror category
    cat = getattr(channel, "category", None)
    if cat is not None and str(getattr(cat, "name", "") or "").strip().lower() == MIRROR_CATEGORY_NAME:
        return False, "mirror_category_denied"

    allow_guilds, allow_channels = _configured_allowlists()
    gid_str = str(getattr(guild, "id", "") or "")
    cid_str = str(getattr(channel, "id", "") or "")
    if allow_guilds and gid_str not in allow_guilds:
        return False, "guild_not_in_allowlist"
    if allow_channels and cid_str not in allow_channels:
        return False, "channel_not_in_allowlist"

    # Check bot send_messages permission when available
    me = getattr(guild, "me", None)
    perms_for = getattr(channel, "permissions_for", None)
    if me is not None and callable(perms_for):
        try:
            perms = perms_for(me)
            if perms is not None and not bool(getattr(perms, "send_messages", True)):
                return False, "missing_send_permission"
        except Exception:
            return False, "permission_check_failed"

    return True, ""


def build_discord_catalog(bot) -> list[dict]:
    """Build the fail-closed catalog of Discord guilds & text channels eligible for Waerhouse agents."""
    if not _permissions.hosted(bot) or bot is None:
        return []
    oid = _resolve_owner_uid(bot)
    if not oid:
        return []
    out: list[dict] = []
    for guild in list(getattr(bot, "guilds", []) or []):
        text_chans = list(getattr(guild, "text_channels", []) or [])
        chans_out: list[dict] = []
        for ch in text_chans:

            ok, _why = is_channel_allowed(bot, ch, uid=oid)
            if not ok:
                continue
            cat = getattr(ch, "category", None)
            chans_out.append({
                "id": str(getattr(ch, "id", "") or ""),
                "name": str(getattr(ch, "name", "") or ""),
                "category": str(getattr(cat, "name", "") or "") if cat is not None else "",
            })
        if chans_out:
            out.append({
                "id": str(getattr(guild, "id", "") or ""),
                "name": str(getattr(guild, "name", "") or ""),
                "channels": chans_out,
            })
    return out


async def process_outbox_item(bot, item: dict) -> dict:
    """Validate, safety-filter, rate-limit, deliver, audit, and ack one Waerhouse -> Discord outbox item."""
    item_id = str(item.get("id") or "").strip()
    agent_id = str(item.get("agent_id") or "").strip()
    agent_name = _safe_agent_label(item.get("agent_name") or "Agent")
    channel_id_str = str(item.get("channel_id") or "").strip()
    text = str(item.get("text") or "").strip()

    async def _finish(status: str, detail: str = "", discord_message_id: str = "") -> dict:
        safe_activity(
            "waerhouse_discord_outbox",
            outcome=status,
            item_id=item_id,
            agent_id=agent_id,
            channel_id=channel_id_str,
            detail=detail,
        )
        if item_id:
            try:
                await waerhouse_bridge.ack_discord_outbox(
                    item_id,
                    status=status,
                    detail=detail,
                    discord_message_id=discord_message_id,
                )
            except Exception as exc:
                dprint(f"[waerhouse_relay] ack failed for {item_id}: {type(exc).__name__}")
        return {"id": item_id, "status": status, "detail": detail, "discord_message_id": discord_message_id}

    if not item_id or not _permissions.hosted(bot):
        return await _finish("denied", "not hosted")

    # Reject any attachment/image fields (text-only in this version)
    for forbidden in ("attachment", "attachments", "image", "images", "file", "files", "media_id"):
        if item.get(forbidden):
            return await _finish("denied", "attachments not supported")

    if not channel_id_str.isdigit():
        return await _finish("denied", "invalid channel_id")

    channel = bot.get_channel(int(channel_id_str)) if bot is not None and hasattr(bot, "get_channel") else None
    allowed_ch, why_ch = is_channel_allowed(bot, channel)
    if not allowed_ch:
        return await _finish("denied", why_ch or "channel not allowed")

    ok_agent, wait_a = _OUTBOX_AGENT_LIMITER.check(agent_id or "unknown")
    if not ok_agent:
        return await _finish("rate_limited", f"agent rate limit ({wait_a}s)")
    ok_chan, wait_c = _OUTBOX_CHANNEL_LIMITER.check(channel_id_str)
    if not ok_chan:
        return await _finish("rate_limited", f"channel rate limit ({wait_c}s)")

    ok_text, cleaned, why_text = await filter_waerhouse_text(text, agent_name=agent_name)
    if not ok_text:
        return await _finish("blocked", why_text or "blocked by safety filter")

    prefix = f"**[Waerhouse · {agent_name}]** "
    max_body = max(100, MAX_DISCORD_CHUNK - len(prefix))
    body = cleaned if len(cleaned) <= max_body else (cleaned[: max_body - 3].rstrip() + "...")
    content = f"{prefix}{body}"

    try:
        sent_msg = await channel.send(content, allowed_mentions=discord.AllowedMentions.none())
    except Exception as exc:
        dprint(f"[waerhouse_relay] outbox send failed: {type(exc).__name__}")
        return await _finish("failed", type(exc).__name__)

    sent_id = str(getattr(sent_msg, "id", "") or "")
    return await _finish("sent", "", sent_id)


async def sync_catalog_once(bot) -> dict | None:
    """Push the current eligible Discord guild/channel catalog to Waerhouse."""
    if not _permissions.hosted(bot) or not waerhouse_bridge.is_configured():
        return None
    guilds = build_discord_catalog(bot)
    try:
        return await waerhouse_bridge.sync_discord_catalog(guilds)
    except Exception as exc:
        dprint(f"[waerhouse_relay] catalog sync failed: {type(exc).__name__}")
        return None


async def process_outbox_once(bot) -> list[dict]:
    """Poll Waerhouse once for pending agent->Discord posts and process them."""
    if not _permissions.hosted(bot) or not waerhouse_bridge.is_configured():
        return []
    try:
        data = await waerhouse_bridge.poll_discord_outbox()
    except Exception as exc:
        dprint(f"[waerhouse_relay] outbox poll failed: {type(exc).__name__}")
        return []
    items = list(data.get("items") or [])
    results: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        iid = str(item.get("id") or "").strip()
        if iid and not _mark_seen(_OUTBOX_SEEN, iid, OUTBOX_SEEN_MAX):
            continue
        results.append(await process_outbox_item(bot, item))
    return results


async def waerhouse_discord_bridge_loop(bot) -> None:
    """Background loop for hosted Eche: syncs Discord catalog and delivers Waerhouse agent posts."""
    if not _permissions.hosted(bot):
        safe_activity("waerhouse_discord_bridge_loop", outcome="skipped", detail="not_hosted")
        return
    try:
        if hasattr(bot, "wait_until_ready"):
            await bot.wait_until_ready()
    except Exception:
        return
    safe_activity("waerhouse_discord_bridge_loop", outcome="success", detail="started")

    last_sync = 0.0
    while not (callable(getattr(bot, "is_closed", None)) and bot.is_closed()):
        try:
            if not waerhouse_bridge.is_configured():
                await asyncio.sleep(5.0)
                continue
            now = time.monotonic()
            if now - last_sync >= CATALOG_SYNC_INTERVAL:
                await sync_catalog_once(bot)
                last_sync = now
            await process_outbox_once(bot)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            dprint(f"[waerhouse_relay] bridge loop error: {type(exc).__name__}")
        await asyncio.sleep(OUTBOX_POLL_INTERVAL)
