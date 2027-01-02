# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
# core/ctx_budget.py
# One chat context. Memory, history, and attachment text scale with it.
# The system text, tool catalog, safety footer, and minors instructions do not.
#
# DEFAULT_FIXED_TOKENS is 1408 so a 2048-token window with the default
# 64-token reply and the 64-token margin still has 512 tokens (a quarter)
# for memory and history. The reserve is never zero. A reply measures the
# real system text and stores that count in a task-local ContextVar.

from __future__ import annotations

import contextvars
import math
import os
import threading
from dataclasses import dataclass

CTX_MIN = 2048
CTX_MAX = 8192
CTX_DEFAULT = 4096
# Cloud providers (xAI, Groq, OpenRouter, Meta) are not the local server: the
# 2048..8192 local window does not apply to them. Live 2026-11-30 Grok got a
# 4096-token prompt and history was clipped without a word. Their budget is
# CLOUD_CTX_DEFAULT unless ECHE_CLOUD_CTX moves it (kept inside the edges).
CLOUD_BACKENDS = frozenset({"cloud", "groq", "xai", "grok", "openrouter", "open-router", "meta", "gemini", "google", "google-gemini"})
CLOUD_CTX_DEFAULT = 16384
CLOUD_CTX_MIN = 8192
CLOUD_CTX_MAX = 131072
MARGIN = 64
DEFAULT_RATIO = 3.2
RATIO_MIN = 2.5
RATIO_MAX = 4.5
DEFAULT_FIXED_TOKENS = 1408
DEFAULT_REPLY_TOKENS = 64

SHARE_MEDIA = 20
SHARE_FILE = 10
SHARE_SUMMARY = 12
SHARE_EPISODE = 12
SHARE_RECENT = 24
SHARE_MESSAGE = 8
SHARE_HISTORY = 35
SHARE_NOTE = 3
SHARE_LATEST = 40
SHARE_NOTES = 12

PIN_LOW = 300
PIN_HIGH = 1900
RECENT_CEILING = 12
HISTORY_CEILING = 100
FOLD_EVERY_COUNT = 8
EPISODE_FOLD_COUNT = 25

SUMMARY_CHARS_PER_TOKEN = 4
_SUMMARY_TOKEN_HEADROOM = 16
SUMMARY_TOKEN_MIN = 32

CLIP_MARKER = " …[clipped]"
_ELLIPSIS = "…"

_fixed_var: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "eche_ctx_fixed_tokens", default=None
)
_ctx_override: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "eche_ctx_override", default=None
)
_RATIO_LOCK = threading.Lock()
_ratio_value: float | None = None
_CACHE: tuple | None = None


@dataclass(frozen=True)
class Budget:
    """One reply's room. Shares are caps on variable text, not a partition."""

    ctx: int
    reply_tokens: int
    fixed_tokens: int
    margin: int
    available_tokens: int
    available_chars: int
    tight: bool
    memory_chars: int
    summary_chars: int
    episode_chars: int
    recent_chars: int
    message_chars: int
    media_chars: int
    file_chars: int
    media_note_chars: int
    history_chars: int
    notes_chars: int
    posted_chars: int
    latest_chars: int
    topic_scan: int
    summary_pin_chars: int
    episode_store_chars: int
    input_chars: int


@dataclass(frozen=True)
class Assembly:
    """A prompt built for the invariant check. System and footer are copies."""

    text: str
    system: str
    footer: str
    user: str
    latest: str
    reply_tokens: int
    ctx: int
    survivor: str


def chat_ctx() -> int:
    """Saved chat context, else the env, else 4096. Clamped to 2048..8192.

    When ``core.runtime.config.chat_ctx`` exists (later branches), that
    function is the only copy. This module does not require it.
    """
    forced = _ctx_override.get()
    if forced is not None:
        return int(forced)
    cloud = cloud_ctx()
    if cloud is not None:
        return cloud
    try:
        from core.runtime.config import chat_ctx as runtime_chat_ctx
    except ImportError:
        return _inline_chat_ctx()
    saved = int(runtime_chat_ctx())
    live = _live_server_ctx()
    if live is not None and live < saved:
        # A running llama-server keeps the -c it started with. Budgeting for
        # more than that is a 400 overflow (live 2026-11-30).
        return live
    return saved


def cloud_ctx() -> int | None:
    """The provider budget when chat runs on a cloud provider, else None.

    Only an explicit ECHE_PROVIDER counts (the app always sets it), so a
    bare test environment keeps the local window.
    """
    backend = (os.environ.get("ECHE_PROVIDER") or "").strip().lower()
    if backend not in CLOUD_BACKENDS:
        return None
    raw = (os.environ.get("ECHE_CLOUD_CTX") or "").strip()
    try:
        value = int(float(raw)) if raw else CLOUD_CTX_DEFAULT
    except (TypeError, ValueError):
        value = CLOUD_CTX_DEFAULT
    return max(CLOUD_CTX_MIN, min(CLOUD_CTX_MAX, value))


def _live_server_ctx() -> int | None:
    """Smallest -c of a llama.cpp chat server running in this process, else None."""
    try:
        from core.runtime.manager import peek_manager

        manager = peek_manager()
        if manager is None:
            return None
        value = manager.live_chat_ctx()
    except Exception:
        return None
    if value is None:
        return None
    return _clamp_window(int(value))


def clear_cache() -> None:
    global _CACHE
    _CACHE = None


def clear_state() -> None:
    """Drop the cached window, the learned ratio, and this task's fixed estimate."""
    clear_cache()
    global _ratio_value
    with _RATIO_LOCK:
        _ratio_value = None
    _fixed_var.set(None)
    _ctx_override.set(None)


def bind_fixed(tokens: int) -> contextvars.Token:
    """Remember this task's system and tool cost. Other tasks keep their own."""
    return _fixed_var.set(max(0, int(tokens)))


def reset_fixed(token: contextvars.Token) -> None:
    try:
        _fixed_var.reset(token)
    except (ValueError, LookupError):
        _fixed_var.set(None)


def chars_per_token() -> float:
    """Active chars-per-token ratio. 3.2 until ``observe`` is fed."""
    return _ratio()


def est_tokens(text: str) -> int:
    """Conservative token estimate. Empty text is zero."""
    n = len(text or "")
    if n <= 0:
        return 0
    return math.ceil(n / _ratio())


def chars_for_tokens(tokens: int) -> int:
    """Largest character count whose estimate is within ``tokens``."""
    if tokens <= 0:
        return 0
    ratio = _ratio()
    n = int(tokens * ratio)
    guard = 0
    while n > 0 and math.ceil(n / ratio) > tokens and guard < 8:
        n -= 1
        guard += 1
    return n


def observe(prompt_chars: int, prompt_tokens: int) -> None:
    """Blend one server usage sample into the ratio. Clamped to 2.5..4.5.

    Ignored until both numbers are positive. The first sample sets the
    ratio; later samples move it by a fifth. One lock covers the update.
    """
    try:
        chars = int(prompt_chars)
        tokens = int(prompt_tokens)
    except (TypeError, ValueError):
        return
    if chars <= 0 or tokens <= 0:
        return
    sample = min(RATIO_MAX, max(RATIO_MIN, chars / tokens))
    global _ratio_value
    with _RATIO_LOCK:
        if _ratio_value is None:
            _ratio_value = sample
        else:
            blended = (0.8 * _ratio_value) + (0.2 * sample)
            _ratio_value = min(RATIO_MAX, max(RATIO_MIN, blended))


def clamp_reply_tokens(reply: int | None = None, ctx: int | None = None) -> int:
    """Completion budget, never more than a quarter of the window."""
    window = chat_ctx() if ctx is None else _clamp_window(int(ctx))
    return _reply(reply, window)


def overhead_tokens(system: str = "") -> int:
    """System text. Chat no longer carries a safety footer or user guard
    (owner decision 2026-11-30). The user turn is not included."""
    if not system:
        return 0
    return est_tokens(system + "\n")


def current_budget(
    *,
    fixed_text: str = "",
    tools_text: str = "",
    reply_tokens: int | None = None,
    fixed_tokens: int | None = None,
) -> Budget:
    """The live budget. Fixed tokens come from the argument, the text, or this task."""
    ctx = chat_ctx()
    reply = _reply(reply_tokens, ctx)
    if fixed_tokens is not None:
        fixed = max(0, int(fixed_tokens))
    elif fixed_text or tools_text:
        fixed = est_tokens(fixed_text) + est_tokens(tools_text)
    else:
        bound = _fixed_var.get()
        fixed = DEFAULT_FIXED_TOKENS if bound is None else max(0, int(bound))
    available = ctx - fixed - reply - MARGIN
    if available < 0:
        available = 0
    tight = bool(ctx > 0 and fixed * 4 > ctx * 3)
    if tight:
        _note_tight(fixed, ctx)
    chars = chars_for_tokens(available)
    summary = _share(chars, SHARE_SUMMARY)
    episode = _share(chars, SHARE_EPISODE)
    return Budget(
        ctx=ctx,
        reply_tokens=reply,
        fixed_tokens=fixed,
        margin=MARGIN,
        available_tokens=available,
        available_chars=chars,
        tight=tight,
        memory_chars=chars,
        summary_chars=summary,
        episode_chars=episode,
        recent_chars=_share(chars, SHARE_RECENT),
        message_chars=_share(chars, SHARE_MESSAGE),
        media_chars=_share(chars, SHARE_MEDIA),
        file_chars=_share(chars, SHARE_FILE),
        media_note_chars=_share(chars, SHARE_NOTE),
        history_chars=_share(chars, SHARE_HISTORY),
        notes_chars=_share(chars, SHARE_NOTES),
        posted_chars=chars,
        latest_chars=_share(chars, SHARE_LATEST),
        topic_scan=max(1, min(50, available // 256)),
        summary_pin_chars=min(PIN_HIGH, max(PIN_LOW, summary)),
        episode_store_chars=min(PIN_HIGH, max(PIN_LOW, episode)),
        input_chars=chars,
    )


def memory_chars() -> int:
    return current_budget().memory_chars


def summary_chars() -> int:
    return current_budget().summary_chars


def episode_chars() -> int:
    return current_budget().episode_chars


def message_chars() -> int:
    return current_budget().message_chars


def media_chars() -> int:
    return current_budget().media_chars


def file_chars() -> int:
    return current_budget().file_chars


def media_note_chars() -> int:
    return current_budget().media_note_chars


def notes_chars() -> int:
    return current_budget().notes_chars


def posted_chars() -> int:
    """Earlier thread posts that fit. Explicit 0 at the caller still means all."""
    return current_budget().posted_chars


def topic_scan() -> int:
    return current_budget().topic_scan


def summary_pin_chars() -> int:
    return current_budget().summary_pin_chars


def episode_store_chars() -> int:
    return current_budget().episode_store_chars


def input_chars() -> int:
    return current_budget().input_chars


def fold_every() -> int:
    return FOLD_EVERY_COUNT


def fold_after_turns() -> int:
    return EPISODE_FOLD_COUNT


def recent_row_ceiling() -> int:
    return RECENT_CEILING


def summary_tokens(char_target: int) -> int:
    """Summarizer max output tokens for a character target.

    Same rule the cap table used: four characters a token, plus a little headroom.
    """
    try:
        chars = max(0, int(char_target))
    except (TypeError, ValueError):
        chars = 0
    return max(SUMMARY_TOKEN_MIN, chars // SUMMARY_CHARS_PER_TOKEN + _SUMMARY_TOKEN_HEADROOM)


# JSON replies (memory edits, episode summaries) are dense: about three
# characters a token, plus keys and quotes. Live 2026-11-30 every failed
# summarizer call stopped exactly at its cap (616 and 316 tokens) while the
# ones that landed stopped under it.
JSON_CHARS_PER_TOKEN = 3
JSON_TOKEN_HEADROOM = 256
JSON_TOKEN_MIN = 1024
JSON_TOKEN_MAX = 2048


def json_reply_tokens(char_target: int, ctx: int | None = None) -> int:
    """max_tokens for one JSON summarizer reply: 1024-2048, never more than a third of the window."""
    try:
        chars = max(0, int(char_target))
    except (TypeError, ValueError):
        chars = 0
    want = min(JSON_TOKEN_MAX, max(JSON_TOKEN_MIN, chars // JSON_CHARS_PER_TOKEN + JSON_TOKEN_HEADROOM))
    window = chat_ctx() if ctx is None else _clamp_window(int(ctx))
    return max(SUMMARY_TOKEN_MIN, min(want, max(1, window // 3)))


def summary_target_tokens() -> int:
    return summary_tokens(summary_pin_chars())


def recent_rows(messages) -> list[str]:
    """Newest messages that fit the recent share, oldest first. At most 12."""
    rows = [str(item or "").strip() for item in (messages or [])]
    rows = [row for row in rows if row]
    if not rows:
        return []
    budget = current_budget()
    share = max(0, budget.available_tokens * SHARE_RECENT // 100)
    picked: list[str] = []
    used = 0
    for row in reversed(rows):
        if len(picked) >= RECENT_CEILING:
            break
        cost = est_tokens(row)
        sep = 1 if picked else 0
        if not picked and cost > share:
            clipped = _clip_ellipsis(row, chars_for_tokens(share))
            if clipped:
                picked.append(clipped)
            break
        if used + cost + sep > share:
            break
        picked.append(row)
        used += cost + sep
    picked.reverse()
    return picked


_CLIP_LOG_EVERY_S = 60.0
_clip_logged: dict = {}


def _note_clip(kind: str, detail: str) -> None:
    """One GUI line when history or memory was cut to fit (at most once a minute per kind)."""
    import time

    now = time.monotonic()
    last = _clip_logged.get(kind)
    if last is not None and now - last < _CLIP_LOG_EVERY_S:
        return
    _clip_logged[kind] = now
    line = f"{detail} to fit the {chat_ctx()}-token budget"
    try:
        from core.gui_bridge import log as gui_log

        gui_log(line, channel="chat")
    except Exception:
        try:
            from core.debuglog import dprint

            dprint(f"ctx_budget: {line}")
        except Exception:
            pass


def history_rows(turns) -> list:
    """Newest desktop turns that fit the history share. Copies, never the caller's dicts."""
    picked = _history_rows(turns)
    total = len(list(turns or []))
    if total and len(picked) < total:
        _note_clip("history", f"History clipped: kept {len(picked)} of {total} turns")
    return picked


def _history_rows(turns) -> list:
    rows = list(turns or [])
    if not rows:
        return []
    budget = current_budget()
    share = max(0, budget.available_tokens * SHARE_HISTORY // 100)
    picked: list = []
    used = 0
    for row in reversed(rows):
        if len(picked) >= HISTORY_CEILING:
            break
        content = str(row.get("content") or "") if isinstance(row, dict) else str(row or "")
        cost = est_tokens(content)
        sep = 1 if picked else 0
        if not picked and cost > share:
            clipped = _clip_ellipsis(content, chars_for_tokens(share))
            if not clipped:
                break
            picked.append(_copied_turn(row, clipped))
            break
        if used + cost + sep > share:
            break
        picked.append(_copied_turn(row, None))
        used += cost + sep
    picked.reverse()
    return picked


def clip_latest(text: str, limit: int | None = None) -> str:
    """Keep the start of the latest message. A cut leaves a visible marker."""
    body = str(text or "")
    if limit is None:
        limit = current_budget().latest_chars
    limit = max(0, int(limit))
    if len(body) <= limit:
        return body
    if limit <= 0:
        return ""
    if limit <= len(CLIP_MARKER):
        return body[:limit]
    return body[: limit - len(CLIP_MARKER)].rstrip() + CLIP_MARKER


def clip_to_input(text: str) -> str:
    """Clip summarizer or episode input to the room. Short text is unchanged.

    The newest characters stay. A leading ellipsis marks a cut.
    """
    body = str(text or "")
    room = input_chars()
    if room < 0:
        room = 0
    if len(body) <= room:
        return body
    if room <= 1:
        return ""
    mark = _ELLIPSIS
    tail = body[-(room - len(mark)) :]
    return mark + tail


def _keep_newest(head: str, room: int) -> str:
    """The last ``room`` chars of ``head``, starting on a line boundary."""
    if room <= 0:
        return ""
    if len(head) <= room:
        return head
    mark = _ELLIPSIS + "\n"
    if room <= len(mark) + 1:
        return head[-room:].lstrip()
    tail = head[-(room - len(mark)):]
    nl = tail.find("\n")
    if 0 <= nl < len(tail) - 1:
        tail = tail[nl + 1:]
    return (mark + tail.lstrip("\n")).rstrip()


def fit_user_turn(
    prompt: str,
    *,
    fixed_tokens: int | None = None,
    reply_tokens: int | None = None,
) -> str:
    """Shrink memory and history. The latest message stays, clipped if it must.

    A cut is logged (no text, only sizes) so clipping is never silent.
    """
    before = str(prompt or "")
    out = _fit_user_turn(prompt, fixed_tokens=fixed_tokens, reply_tokens=reply_tokens)
    if len(out) < len(before):
        _note_clip("prompt", f"Prompt clipped from {len(before)} to {len(out)} chars (memory/history)")
    return out


_MIN_PROMPT_TOKENS = 512
_REPLIED_TO_MARKER = "The message they are replying to, "


def _clip_middle(text: str, room: int) -> str:
    """Keep the start and end of text within room chars."""
    body = str(text or "").strip()
    if room <= 0 or not body:
        return ""
    if len(body) <= room:
        return body
    mark = " […] "
    if room < len(mark) + 16:
        return body[: max(1, room - 1)].rstrip() + _ELLIPSIS
    avail = room - len(mark)
    tail_n = avail // 2
    head_n = avail - tail_n
    return body[:head_n].rstrip() + mark + body[-tail_n:].lstrip()


def _fit_user_turn(
    prompt: str,
    *,
    fixed_tokens: int | None = None,
    reply_tokens: int | None = None,
) -> str:
    budget = current_budget(fixed_tokens=fixed_tokens, reply_tokens=reply_tokens)
    text = str(prompt or "")
    room = budget.available_chars
    # A reserved reply (the llama.cpp thinking budget is often a quarter of
    # the window) must not evict the latest message or starve recent history
    # and a replied-to message down to ~200 chars (live 2026-11-30 and
    # 2026-12-28). Shrink that reservation first when the prompt does not fit.
    if text:
        need = min(est_tokens(text), _MIN_PROMPT_TOKENS)
        starved = (
            (len(text) > room or est_tokens(text) > budget.available_tokens)
            and budget.available_tokens < need
            and budget.reply_tokens > DEFAULT_REPLY_TOKENS
        )
        if room <= 0 or starved:
            orig_reply = budget.reply_tokens
            bound = budget.fixed_tokens
            best = budget
            for candidate in (512, 256, 128, DEFAULT_REPLY_TOKENS):
                if candidate >= orig_reply:
                    continue
                retry = current_budget(fixed_tokens=bound, reply_tokens=candidate)
                if retry.available_chars > best.available_chars:
                    best = retry
                if retry.available_tokens >= need:
                    break
            if best.available_chars <= 0 and orig_reply > 0:
                retry0 = current_budget(fixed_tokens=bound, reply_tokens=0)
                if retry0.available_chars > 0:
                    best = retry0
            if best.reply_tokens < orig_reply and best.available_chars > room:
                _note_clip(
                    "reply",
                    f"Reserved reply cut from {orig_reply} to {best.reply_tokens} tokens",
                )
                budget = best
                room = budget.available_chars
    if room <= 0:
        header = "=== MOST RECENT MESSAGE ==="
        idx = text.rfind(header)
        latest = text[idx:] if idx >= 0 else text
        leftover = max(0, budget.ctx - budget.fixed_tokens - MARGIN)
        return clip_latest(latest, chars_for_tokens(max(leftover, DEFAULT_REPLY_TOKENS)))
    if len(text) <= room and est_tokens(text) <= budget.available_tokens:
        return text
    header = "=== MOST RECENT MESSAGE ==="
    idx = text.rfind(header)
    if idx < 0:
        return clip_latest(text, min(room, chars_for_tokens(budget.available_tokens)))
    tail = text[idx:]
    if len(tail) >= room or est_tokens(tail) > budget.available_tokens:
        return clip_latest(tail, min(room, chars_for_tokens(budget.available_tokens)))
    head_room = room - len(tail) - 2
    if head_room < 1:
        return tail
    head = text[:idx].rstrip()
    if len(head) > head_room:
        # The newest conversation (recent messages, Eche's own last replies,
        # the message being replied to) sits at the END of the head, right
        # before the latest message. Older summaries sit at the start. Keep
        # the end and drop the oldest lines (live 2026-12-21). If the
        # replied-to block itself is larger than head_room, keep both its
        # start (names/topic) and its end instead of chopping off its start.
        rpos = head.rfind(_REPLIED_TO_MARKER)
        if rpos >= 0 and len(head) - rpos > head_room:
            head = _clip_middle(head[rpos:], head_room)
        else:
            head = _keep_newest(head, head_room)
    if not head:
        return tail
    joined = f"{head}\n\n{tail}"
    if len(joined) <= room and est_tokens(joined) <= budget.available_tokens:
        return joined
    return tail


def is_overflow_error(text: str) -> bool:
    """OpenAI-style and llama.cpp context-overflow wording. Other errors are not."""
    body = (text or "").lower()
    if not body:
        return False
    markers = (
        "context_length_exceeded",
        "maximum context length",
        "exceeds the available context",
        "exceed_context_size",
        "available context size",
        "prompt is too long",
        "n_ctx",
        "too many tokens",
        "context window",
        "exceeds the context",
    )
    return any(marker in body for marker in markers)


def assemble_checked(
    *,
    system: str = "",
    footer: str = "",
    user_summary: str = "",
    bot_summary: str = "",
    episode: str = "",
    recent: list | None = None,
    attachments: list | None = None,
    latest: str = "",
    reply_tokens: int | None = None,
    ctx: int | None = None,
) -> Assembly:
    """Build one prompt that fits. System and footer are not trimmed."""
    ctx_token = None
    if ctx is not None:
        ctx_token = _ctx_override.set(_clamp_window(int(ctx)))
    try:
        return _assemble(
            system=str(system or ""),
            footer=str(footer or ""),
            user_summary=str(user_summary or ""),
            bot_summary=str(bot_summary or ""),
            episode=str(episode or ""),
            recent=list(recent or []),
            attachments=list(attachments or []),
            latest=str(latest or ""),
            reply_tokens=reply_tokens,
        )
    finally:
        if ctx_token is not None:
            _ctx_override.reset(ctx_token)


def _assemble(
    *,
    system: str,
    footer: str,
    user_summary: str,
    bot_summary: str,
    episode: str,
    recent: list,
    attachments: list,
    latest: str,
    reply_tokens: int | None,
) -> Assembly:
    prefix = system + "\n" + footer + "\n"
    fixed_token = bind_fixed(est_tokens(prefix))
    try:
        budget = current_budget(reply_tokens=reply_tokens)
        survivor_source = user_summary or bot_summary or episode or _first_text(recent)
        u_sum = _clip_ellipsis(user_summary, budget.summary_chars)
        b_sum = _clip_ellipsis(bot_summary, budget.summary_chars)
        ep = _clip_ellipsis(episode, budget.episode_chars)
        atts = _pack_attachments(attachments, budget)
        rec = recent_rows(recent)
        lat = clip_latest(latest)
        steps = 0
        while steps < 200:
            user = _join_parts([u_sum, b_sum, ep, *atts, *rec, lat])
            text = prefix + user
            if est_tokens(text) + budget.reply_tokens + MARGIN <= budget.ctx:
                break
            if atts:
                atts.pop(0)
            elif len(rec) > 1:
                rec.pop(0)
            elif b_sum and not _is_survivor(b_sum, survivor_source):
                b_sum = _halve_block(b_sum)
            elif ep and not _is_survivor(ep, survivor_source):
                ep = _halve_block(ep)
            elif u_sum and not _is_survivor(u_sum, survivor_source):
                u_sum = _halve_block(u_sum)
            elif len(rec) == 1 and not _is_survivor(rec[0], survivor_source):
                rec.pop(0)
            elif b_sum and _is_survivor(b_sum, survivor_source) and len(b_sum) > 24:
                b_sum = _halve_block(b_sum)
            elif ep and _is_survivor(ep, survivor_source) and len(ep) > 24:
                ep = _halve_block(ep)
            elif u_sum and _is_survivor(u_sum, survivor_source) and len(u_sum) > 24:
                u_sum = _halve_block(u_sum)
            elif lat and len(lat) > len(CLIP_MARKER) + 8:
                lat = clip_latest(lat, max(len(CLIP_MARKER) + 8, (len(lat) * 3) // 4))
            else:
                break
            steps += 1
        user = _join_parts([u_sum, b_sum, ep, *atts, *rec, lat])
        if est_tokens(prefix + user) + budget.reply_tokens + MARGIN > budget.ctx:
            user = _minimum_user(survivor_source, lat, budget)
        text = prefix + user
        survivor = ""
        probe = survivor_source.strip()[:24]
        if probe and probe[:12] in user:
            survivor = probe[:12]
        elif probe and user:
            survivor = user.strip()[:12]
        return Assembly(
            text=text,
            system=system,
            footer=footer,
            user=user,
            latest=lat,
            reply_tokens=budget.reply_tokens,
            ctx=budget.ctx,
            survivor=survivor,
        )
    finally:
        reset_fixed(fixed_token)


def _minimum_user(survivor_source: str, latest: str, budget: Budget) -> str:
    room = budget.available_chars
    tokens = budget.available_tokens
    stub = survivor_source.strip()[:24]
    lat = latest
    for _ in range(40):
        parts = [part for part in (stub, lat) if part]
        user = "\n".join(parts)
        if len(user) <= room and est_tokens(user) <= tokens:
            return user
        if lat and len(lat) > len(CLIP_MARKER) + 4:
            lat = clip_latest(lat, max(len(CLIP_MARKER) + 4, (len(lat) * 3) // 4))
            continue
        if stub and len(stub) > 1:
            stub = stub[: max(1, len(stub) // 2)]
            continue
        break
    only = clip_latest(lat or stub, min(room, chars_for_tokens(tokens)))
    if est_tokens(only) <= tokens and len(only) <= room:
        return only
    return ""


def _pack_attachments(attachments: list, budget: Budget) -> list[str]:
    packed: list[str] = []
    used = 0
    share = max(0, budget.available_tokens * SHARE_MEDIA // 100)
    per = budget.file_chars
    for item in attachments:
        piece = _clip_ellipsis(str(item or "").strip(), per)
        if not piece:
            continue
        cost = est_tokens(piece)
        sep = 1 if packed else 0
        if packed and used + cost + sep > share:
            break
        if not packed and cost > share:
            clipped = _clip_ellipsis(piece, chars_for_tokens(share))
            if clipped:
                packed.append(clipped)
            break
        packed.append(piece)
        used += cost + sep
    return packed


def _first_text(rows: list) -> str:
    for item in rows:
        text = str(item or "").strip()
        if text:
            return text
    return ""


def _is_survivor(piece: str, source: str) -> bool:
    probe = source.strip()[:24]
    return bool(probe) and probe[:12] in piece


def _halve_block(text: str) -> str:
    if len(text) <= 1:
        return ""
    return _clip_ellipsis(text, max(1, len(text) // 2))


def _join_parts(parts: list[str]) -> str:
    return "\n".join(part for part in parts if part)


def _copied_turn(row, content: str | None):
    if isinstance(row, dict):
        clone = dict(row)
        if content is not None:
            clone["content"] = content
        return clone
    if content is not None:
        return content
    return row


def _clip_ellipsis(text: str, limit: int) -> str:
    body = str(text or "").strip()
    limit = max(0, int(limit))
    if not body or len(body) <= limit:
        return body
    if limit <= 0:
        return ""
    if limit == 1:
        return _ELLIPSIS
    return body[: limit - 1].rstrip() + _ELLIPSIS


def _share(chars: int, percent: int) -> int:
    if chars <= 0 or percent <= 0:
        return 0
    return (int(chars) * int(percent)) // 100


def _reply(reply_tokens: int | None, ctx: int) -> int:
    if reply_tokens is None:
        reply_tokens = _default_reply()
    try:
        value = int(reply_tokens)
    except (TypeError, ValueError):
        value = _default_reply()
    if value < 0:
        value = 0
    return min(value, max(1, ctx // 4))


def _default_reply() -> int:
    try:
        from core.client import channel_completion_tokens

        return int(channel_completion_tokens())
    except Exception:
        return DEFAULT_REPLY_TOKENS


def _clamp_window(value: int) -> int:
    top = CTX_MAX
    if cloud_ctx() is not None:
        top = CLOUD_CTX_MAX
    return max(CTX_MIN, min(top, int(value)))


def _ratio() -> float:
    with _RATIO_LOCK:
        learned = _ratio_value
    if learned is None:
        return DEFAULT_RATIO
    return float(learned)


def _note_tight(fixed: int, ctx: int) -> None:
    pct = (int(fixed) * 100) // int(ctx) if ctx else 0
    from core.debuglog import dprint

    dprint(f"ctx_budget: fixed uses {pct}% of {ctx}")


def _settings_stamp() -> tuple[str, float | None]:
    try:
        from core.paths import user_dir
        from core.secrets import settings_path

        path = settings_path(user_dir())
        return path, (os.path.getmtime(path) if os.path.isfile(path) else None)
    except Exception:
        return "", None


def _parse_ctx(raw: str) -> int:
    text = str(raw or "").strip()
    if not text:
        return CTX_DEFAULT
    try:
        value = int(float(text))
    except (TypeError, ValueError):
        return CTX_DEFAULT
    return _clamp_window(value)


def _inline_chat_ctx() -> int:
    """public value, else ECHE_CHAT_CTX, else 4096. Cached on path, mtime, and env."""
    global _CACHE
    path, mtime = _settings_stamp()
    env = (os.environ.get("ECHE_CHAT_CTX") or "").strip()
    stamp = (path, mtime, env)
    if _CACHE is not None and _CACHE[0] == stamp:
        return _CACHE[1]
    raw = ""
    try:
        from core.secrets import public_value

        raw = str(public_value("chat_ctx") or "").strip()
    except Exception:
        raw = ""
    if not raw:
        raw = env
    value = _parse_ctx(raw)
    _CACHE = (stamp, value)
    return value
