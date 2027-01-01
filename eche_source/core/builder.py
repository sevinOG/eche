# builder.py 1

from core.admin_tools import configured_owner_ids
from core.context_manager import ensure_context_channel, get_home_guild
from core.bot_memory import ensure_bot_memory_channel
from core.today import today_stamp

async def load_user_context(bot, user_id, username):
    """
    ALWAYS load user context from the HOME SERVER.
    Username MUST be the global username (member.name), never nickname.
    Truncated to avoid Groq "prompt too long".
    Structured memory (memory_store) is used once it exists; until then the
    older prose on the pin.
    """
    structured = _structured(user_id, "user")
    if structured is not None:
        return structured, []
    guild = get_home_guild(bot)
    from core.discord_store import fetch_live

    channel, pinned = await ensure_context_channel(bot, guild, user_id, username)
    if not pinned:
        return "none", []
    try:
        pinned = await fetch_live(pinned)
    except Exception as exc:
        from core.debuglog import dprint

        dprint(f"[builder] user context fetch failed: {exc}")
        return "none", []
    if pinned is None:
        return "none", []
    from core.context_manager import parse_pin_sections

    _label, summary, recent = parse_pin_sections(pinned.content or "", "")
    prose = (summary or "").strip()
    if not prose or prose == "(none yet)":
        prose = "none"
    return prose, [str(line).strip() for line in recent if str(line).strip()]


async def load_bot_context(bot, user_id, username=None):
    """
    Load this user's copy of the bot's self-context from the home server.
    Truncated to avoid Groq "prompt too long".
    """
    structured = _structured(user_id, "bot")
    if structured is not None:
        return structured, []
    from core.discord_store import fetch_live

    channel, pinned = await ensure_bot_memory_channel(bot, user_id, username)
    if not pinned:
        return "none", []
    try:
        pinned = await fetch_live(pinned)
    except Exception as exc:
        from core.debuglog import dprint

        dprint(f"[builder] bot context fetch failed: {exc}")
        return "none", []
    if pinned is None:
        return "none", []
    from core.context_manager import parse_pin_sections

    _label, summary, recent = parse_pin_sections(pinned.content or "", "")
    prose = (summary or "").strip()
    if not prose or prose == "(none yet)":
        prose = "none"
    return prose, [str(line).strip() for line in recent if str(line).strip()]


def _structured(user_id, side: str) -> str | None:
    """Rendered JSON memory for the prompt, or None when there is none yet."""
    try:
        from core import memory_store

        profile = memory_store.load(int(user_id), side)
    except Exception:
        return None
    if profile is None:
        return None
    from core.ctx_budget import summary_chars

    skip = ()
    if side == "bot":
        try:
            from core.standing import skip_texts
            skip = skip_texts(profile)
        except Exception:
            skip = ()
    return memory_store.prompt_text(
        profile, side, summary_chars(), skip_texts=skip
    ) or "none"


_BACKGROUND = (
    "=== BACKGROUND MEMORY (retrieved automatically; often not relevant — "
    "use only if the latest message needs it, never recite it) ==="
)
_ABOUT_USER = "About this person:\n"
# The bot pin is your own record of what you said and did with this person.
_ABOUT_BOT = "Your own past outputs with this person (what you said and did; stay consistent):\n"
_PAST_EPISODES = "Past episodes on this server:\n"
_RECENT_HEADER = "=== RECENT CONVERSATION (live, in order) ==="
# Saved messages older than LIVE_WINDOW_SECONDS are not the live exchange.
_EARLIER_HEADER = (
    "=== EARLIER SAVED MESSAGES (older, not live; each shows when it was sent) ==="
)
_EARLIER_NOTE = (
    "These are older saved messages, not the messages just before the latest one. "
    "Do not treat them as what the latest message is replying to or asking about."
)
_UNTIMED_HEADER = "=== SAVED RECENT MESSAGES (times not available; may be old, not necessarily live) ==="
# A saved message this close to now still belongs to the live conversation.
LIVE_WINDOW_SECONDS = 30 * 60.0
_RECENT_SPLIT_NOTE = (
    "Timestamps were not available, so the two sides are listed separately. "
    "Read them as one live exchange."
)
_BOT_SPEAKER = "Eche"


def _episodic_in_prompt() -> bool:
    """The Memory & Prompts checkbox. Blank stays on. Storage is unchanged."""
    try:
        from core.secrets import public_value
        from core.tools import prompt_choice
        return prompt_choice(public_value("prompt_episodic"), default=True)
    except Exception:
        return True


async def build_prompt(
    bot,
    guild,
    user_id,
    username,
    user_message,
    media_note: str = "",
    image_count: int = 0,
    server_id=None,
    channel_id=None,
):
    """
    User turn for Eche: today, the two memory pins, this server's episode, and this message.
    Personal memory is always loaded from the home server.
    `server_id` is the guild the person is speaking in.

    username MUST be the user's global username (member.name),
    not nickname, not display_name.
    """
    standing = ""
    try:
        from core.standing import instructions_for_prompt
        standing = instructions_for_prompt(user_id, user_message)
    except Exception:
        standing = ""
    user_context, user_pin = await load_user_context(bot, user_id, username)
    bot_context, bot_pin = await load_bot_context(bot, user_id, username)
    from core.personal_recent import prompt_lines

    user_file = prompt_lines(user_id, "user") if user_id else []
    bot_file = prompt_lines(user_id, "bot") if user_id else []
    user_recent = _merge_rows(user_pin, user_file)
    bot_recent = _merge_rows(bot_pin, bot_file)
    recent_chrono = None
    chrono_times = None
    if user_id and not user_pin and not bot_pin:
        timed = _chrono_recent(user_id, username)
        if timed is not None:
            recent_chrono = [text for _at, text in timed]
            chrono_times = [at for at, _text in timed]
    episode = ""
    if server_id and _episodic_in_prompt():
        from core.episodic import recall_for_prompt

        try:
            episode = await recall_for_prompt(bot, server_id, user_id, channel_id, user_message)
        except Exception as exc:
            from core.debuglog import dprint

            dprint(f"[builder] episode recall failed: {exc}")
            episode = ""
    speaker = _speaker(username, user_id)
    latest = _latest_message(speaker, user_message, media_note, image_count)
    try:
        from core.safety import strip_old_rule_text

        def _clean(value):
            if isinstance(value, list):
                return [row for row in (strip_old_rule_text(item) for item in value) if str(row).strip()]
            return strip_old_rule_text(value)

        user_context = _clean(user_context)
        bot_context = _clean(bot_context)
        episode = _clean(episode)
        user_recent = _clean(user_recent)
        bot_recent = _clean(bot_recent)
        if recent_chrono is not None:
            if chrono_times is not None and len(chrono_times) == len(recent_chrono):
                kept_pairs = []
                for at, row in zip(chrono_times, recent_chrono):
                    cleaned = strip_old_rule_text(row)
                    if str(cleaned).strip():
                        kept_pairs.append((at, cleaned))
                chrono_times = [at for at, _row in kept_pairs]
                recent_chrono = [row for _at, row in kept_pairs]
            else:
                recent_chrono = _clean(recent_chrono)
                chrono_times = None
    except Exception:
        chrono_times = None
    return fit_memory_prompt(
        today_stamp(),
        user_context,
        user_recent,
        bot_context,
        bot_recent,
        episode,
        latest,
        standing=standing,
        recent_chrono=recent_chrono,
        recent_chrono_at=chrono_times,
    )


def _latest_message(speaker: str, user_message: str, media_note: str, image_count: int) -> str:
    """One block for the turn to answer. Pictures are named as part of it."""
    words = (user_message or "").strip() or "(no text)"
    lines = [
        "=== MOST RECENT MESSAGE ===",
        f"{speaker}:",
        words,
    ]
    note = (media_note or "").strip()
    if note:
        lines.extend(["", "Attached to this message:", note])
    count = int(image_count or 0)
    if count > 0:
        word = "picture" if count == 1 else "pictures"
        lines.extend([
            "",
            f"{count} {word} follow this message. They belong to this turn, not the memory above. "
            "You can see them directly; no tool is needed to look at a picture.",
        ])
    return "\n".join(lines)


def _speaker(username: str, user_id) -> str:
    """Owner tag only when this id is saved in Settings → Security."""
    name = (username or "").strip() or "user"
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return name
    if uid and uid in configured_owner_ids():
        return f"{name} [owner]"
    return name


_RECENT_THEM = "Recent messages from them:"
_RECENT_YOU = "Your own recent replies to them, as you posted them:"
_RECORD_NOTE = (
    "(A bracketed [I used ...] line is the app's record of a tool that really ran. "
    "Never write one yourself.)"
)
_RECENT_LABELS = (_RECENT_HEADER, _EARLIER_HEADER, _UNTIMED_HEADER, _RECENT_THEM, _RECENT_YOU)


def _recent_at(prompt: str) -> int:
    spots = [prompt.find(label) for label in _RECENT_LABELS]
    try:
        from core.standing import PROMPT_LABEL
        spots.append(prompt.find(PROMPT_LABEL))
    except Exception:
        pass
    spots = [spot for spot in spots if spot >= 0]
    if not spots:
        return -1
    return min(spots)


def _named_row(name: str, text: str) -> str:
    body = str(text or "").strip()
    label = (name or "").strip() or "user"
    prefix = f"{label}:"
    if body.lower().startswith(prefix.lower()):
        return body
    return f"{label}: {body}"


def _chrono_recent(user_id, username: str) -> list[tuple[float, str]] | None:
    """One time-ordered list when the local buffers have real timestamps.

    None means the caller should keep the two separate lists. Stash lines
    with time 0 stay, and sort before stamped messages.
    """
    from core.personal_recent import prompt_timed_lines

    try:
        user_rows = prompt_timed_lines(int(user_id), "user")
        bot_rows = prompt_timed_lines(int(user_id), "bot")
    except Exception:
        return None
    if not user_rows and not bot_rows:
        return None
    if not any(at > 0 for at, _text in (*user_rows, *bot_rows)):
        return None
    speaker = (username or "").strip() or "user"
    merged: list[tuple[float, int, str]] = []
    for at, text in user_rows:
        merged.append((float(at or 0.0), 0, _named_row(speaker, text)))
    for at, text in bot_rows:
        from core.bot_identity import get_bot_name
        merged.append((float(at or 0.0), 1, _named_row(get_bot_name(), text)))
    merged.sort(key=lambda row: (row[0], row[1]))
    return [(at, text) for at, _side, text in merged]


def _clip_end(text: str, limit: int) -> str:
    """Shorten from the end on a sentence boundary. No ellipsis."""
    text = (text or "").rstrip()
    if len(text) <= limit:
        return text
    if limit < 1:
        return ""
    window = text[:limit].rstrip()
    cut = max(window.rfind("."), window.rfind("!"), window.rfind("?"))
    if cut >= 40:
        return window[: cut + 1].rstrip()
    return window


def _filled(rows) -> list[str]:
    return [str(row).strip() for row in (rows or []) if str(row).strip()]


def _merge_rows(*groups) -> list[str]:
    """Older pin lines first, then the local file. A repeated line is kept once."""
    merged: list[str] = []
    for group in groups:
        for row in _filled(group):
            if row not in merged:
                merged.append(row)
    return merged


def summary_prompt_chars() -> int:
    """How much of one long-term summary the reply sees."""
    from core.ctx_budget import summary_chars

    return summary_chars()


def _summary_block(label: str, summary: str, limit: int | None = None) -> str:
    """Long-term summary only, clipped the same way as the server episode."""
    from core.episodic import _clip_prose

    prose = " ".join((summary or "").split())
    if not prose or prose == "none":
        prose = "none"
    else:
        room = summary_prompt_chars() if limit is None else int(limit)
        prose = _clip_prose(summary, room) or "none"
    return f"{label}{prose}"


def _recent_block(title: str, rows: list[str]) -> str:
    if not rows:
        return ""
    return f"{title}\n" + "\n\n".join(rows)


def render_memory_prompt(
    today: str,
    user_summary: str,
    user_rows: list[str],
    bot_summary: str,
    bot_rows: list[str],
    episode: str,
    latest: str,
    standing: str = "",
    recent_chrono: list[str] | None = None,
    recent_chrono_at: list[float] | None = None,
    now: float | None = None,
) -> str:
    """Background memory first, then the live conversation, then this message.

    Memory text is filtered here: no mentions, ids, or slurs. The latest
    message is the person's own words and is left as written.
    """
    from core.content_filter import clean_lines, clean_memory_text

    user_summary = clean_memory_text(user_summary or "") or "none"
    bot_summary = clean_memory_text(bot_summary or "") or "none"
    user_rows = clean_lines(user_rows)
    bot_rows = clean_lines(bot_rows)
    chrono = clean_lines(recent_chrono) if recent_chrono is not None else None
    chrono_at = None
    if (
        recent_chrono is not None
        and recent_chrono_at is not None
        and len(recent_chrono_at) == len(recent_chrono)
    ):
        chrono_at = []
        for at, row in zip(recent_chrono_at, recent_chrono):
            if clean_lines([row]):
                chrono_at.append(at)
    # Eche's own old "I don't have eyes" / "watching it now" lines and typed
    # "[Watched ...]" records are not repeated back to it (live 2026-11-25).
    from core.watch_auto import scrub_rows, scrub_text

    bot_rows = scrub_rows(bot_rows)
    if chrono is not None:
        kept: list[str] = []
        kept_at: list[float] = []
        from core.bot_identity import get_bot_name
        prefix = f"{get_bot_name()}:"
        for index, row in enumerate(chrono):
            at = chrono_at[index] if chrono_at is not None and index < len(chrono_at) else None
            if row.lower().startswith(prefix.lower()):
                cleaned = scrub_rows([row])
                if cleaned:
                    kept.append(cleaned[0])
                    kept_at.append(at)
            else:
                kept.append(row)
                kept_at.append(at)
        chrono = kept
        if chrono_at is not None:
            chrono_at = kept_at
    record_rows = list(bot_rows)
    if chrono:
        record_rows.extend(chrono)
    if any("[I used " in row for row in record_rows):
        if chrono is not None:
            chrono = [*chrono, _RECORD_NOTE]
            if chrono_at is not None:
                chrono_at = [*chrono_at, None]
        else:
            bot_rows = [*bot_rows, _RECORD_NOTE]
    bot_summary = scrub_text(bot_summary) or "none"
    episode = clean_memory_text(episode or "")
    background = [
        f"Today: {today}",
        _BACKGROUND,
        _summary_block(_ABOUT_USER, user_summary),
        _summary_block(_ABOUT_BOT, bot_summary),
    ]
    episode = (episode or "").strip()
    if episode:
        background.append(_PAST_EPISODES + episode)
    head = "\n\n".join(background)
    tail_parts = []
    times = chrono_at if chrono is not None else None
    if times is not None and len(times) != len(chrono or []):
        times = None
    recent = _recent_section(user_rows, bot_rows, chrono, times, now)
    if recent:
        tail_parts.append(recent)
    block = (standing or "").strip()
    if block:
        tail_parts.append(block)
    tail_parts.append((latest or "").strip())
    tail = "\n\n".join(part for part in tail_parts if part)
    if not tail:
        return head.strip()
    return f"{head}\n\n{tail}".strip()


def _ago(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return "just now"
    minutes = seconds / 60.0
    if minutes < 90:
        n = int(round(minutes))
        return f"{n} minute{'s' if n != 1 else ''} ago"
    hours = seconds / 3600.0
    if hours < 36:
        n = int(round(hours))
        return f"{n} hour{'s' if n != 1 else ''} ago"
    n = int(round(seconds / 86400.0))
    return f"{n} day{'s' if n != 1 else ''} ago"


def _stamp(at, now: float) -> str:
    """' [Sat Dec 26, 3:12 PM, 7 hours ago]' in local time."""
    try:
        at = float(at or 0.0)
    except (TypeError, ValueError):
        at = 0.0
    if at <= 0:
        return " [time unknown]"
    from datetime import datetime

    when = datetime.fromtimestamp(at)
    clock = when.strftime("%I:%M %p").lstrip("0")
    day = f"{when.strftime('%a %b')} {when.day}"
    if when.year != datetime.fromtimestamp(now).year:
        day += f", {when.year}"
    return f" [{day}, {clock}, {_ago(now - at)}]"


def _is_live(at, now: float) -> bool:
    try:
        at = float(at or 0.0)
    except (TypeError, ValueError):
        return False
    return at > 0 and (now - at) <= LIVE_WINDOW_SECONDS


def _recent_section(
    user_rows: list[str],
    bot_rows: list[str],
    chrono: list[str] | None,
    times: list | None = None,
    now: float | None = None,
) -> str:
    """The rolling buffer. With stored times, each row shows when it was sent,
    and only rows from the last LIVE_WINDOW_SECONDS sit under the live header.
    Older rows go under an 'earlier' header so they are not read as the turn
    just before the latest message."""
    if chrono is not None:
        rows = [row for row in chrono if str(row).strip()]
        if not rows:
            return ""
        if times is None:
            return _RECENT_HEADER + "\n" + "\n".join(rows)
        import time as _time

        now = float(now) if now is not None else _time.time()
        earlier: list[str] = []
        live: list[str] = []
        for row, at in zip(chrono, times):
            if not str(row).strip():
                continue
            if at is None and row == _RECORD_NOTE:
                (live if live else earlier).append(row)
                continue
            stamped = f"{row}{_stamp(at, now)}"
            (live if _is_live(at, now) else earlier).append(stamped)
        parts = []
        if earlier:
            parts.append(_EARLIER_HEADER + "\n" + _EARLIER_NOTE + "\n" + "\n".join(earlier))
        if live:
            parts.append(_RECENT_HEADER + "\n" + "\n".join(live))
        return "\n\n".join(parts)
    bits = [
        bit
        for bit in (
            _recent_block(_RECENT_THEM, user_rows),
            _recent_block(_RECENT_YOU, bot_rows),
        )
        if bit
    ]
    if not bits:
        return ""
    # No stored times on this path, so these rows cannot be shown to be live.
    note = _RECENT_SPLIT_NOTE.replace("one live exchange", "one exchange")
    return _UNTIMED_HEADER + "\n" + note + "\n\n" + "\n\n".join(bits)


def fit_memory_prompt(
    today: str,
    user_summary: str,
    user_rows: list[str],
    bot_summary: str,
    bot_rows: list[str],
    episode: str,
    latest: str,
    limit: int | None = None,
    standing: str = "",
    recent_chrono: list[str] | None = None,
    recent_chrono_at: list[float] | None = None,
    now: float | None = None,
) -> str:
    """Keep the latest turn and the rolling messages. Shorten the clouds first.

    limit defaults to the chat-context room for the whole memory prompt.
    """
    chrono_kept = None if recent_chrono is None else _filled(recent_chrono)
    times_kept = None
    if chrono_kept is not None and recent_chrono_at is not None:
        pairs = [(a, str(r).strip()) for a, r in zip(recent_chrono_at, recent_chrono) if str(r).strip()]
        if len(recent_chrono_at) == len(recent_chrono):
            chrono_kept = [r for _a, r in pairs]
            times_kept = [a for a, _r in pairs]
    if limit is None:
        from core.ctx_budget import clip_latest, episode_chars, memory_chars, recent_rows
        from core.episodic import _clip_prose

        limit = memory_chars()
        latest = clip_latest(latest)
        user_kept = recent_rows(_filled(user_rows))
        bot_kept = recent_rows(_filled(bot_rows))
        if chrono_kept is not None:
            before = len(chrono_kept)
            chrono_kept = recent_rows(chrono_kept)
            if times_kept is not None:
                # recent_rows keeps the newest rows (a suffix of the list).
                times_kept = times_kept[before - len(chrono_kept):] if chrono_kept else []
        if episode:
            episode = _clip_prose(episode, episode_chars()) or ""
    else:
        user_kept = _filled(user_rows)
        bot_kept = _filled(bot_rows)
    while True:
        text = render_memory_prompt(
            today,
            user_summary,
            user_kept,
            bot_summary,
            bot_kept,
            episode,
            latest,
            standing=standing,
            recent_chrono=chrono_kept,
            recent_chrono_at=times_kept,
            now=now,
        )
        if len(text) <= limit:
            return text
        at = _recent_at(text)
        tail = text[at:] if at >= 0 else ""
        if len(tail) > limit and chrono_kept:
            chrono_kept.pop(0)
            if times_kept:
                times_kept.pop(0)
            continue
        if len(tail) > limit and user_kept:
            user_kept.pop(0)
            continue
        if len(tail) > limit and bot_kept:
            bot_kept.pop(0)
            continue
        return _fit_prompt(text, limit)


def _fit_prompt(prompt: str, limit: int = 3500) -> str:
    """Stay under the cap. The latest message and the live conversation stay first.

    Background memory, including past episodes, is shortened before the
    rolling buffer. When the rolling buffer is marked, that buffer stays
    and the long-term clouds are shortened.
    """
    if len(prompt) <= limit:
        return prompt
    recent_at = _recent_at(prompt)
    if recent_at >= 0:
        head = prompt[:recent_at].rstrip()
        tail = prompt[recent_at:]
        if len(tail) >= limit:
            return tail[-limit:]
        budget = limit - len(tail) - 2
        if budget < 1:
            return tail
        if len(head) > budget:
            head = _clip_end(head, budget)
        if not head:
            return tail
        return f"{head}\n\n{tail}"
    marker = "=== MOST RECENT MESSAGE ==="
    idx = prompt.find(marker)
    if idx < 0:
        return prompt[:limit]
    tail = prompt[idx:]
    head = prompt[:idx].rstrip()
    if len(tail) >= limit:
        return tail[-limit:]
    budget = limit - len(tail) - 2
    if budget < 1:
        return tail
    if len(head) > budget:
        head = _clip_end(head, budget)
    if not head:
        return tail
    return f"{head}\n\n{tail}"
