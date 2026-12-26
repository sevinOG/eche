# core/tools_mem_search.py
# Chat tool: mem_search. Read what Eche remembers about up to 3 other people
# the speaker names or tags, and answer the speaker from it.
#
# Owner request 2026-12-25: "what do you think about @____" -> Eche posts
# "Eche used *mem search*!" (core.tools.execute announces before this handler
# runs), reads the tagged users' stored memory, and answers the prompter.
#
# One string argument, `users`: up to 3 people separated by commas. Each may
# be a Discord mention (<@id> / <@!id>), a user id, or a name (username,
# display name, server nickname, or global name) of a member of the same
# server as the speaker. More than 3 are ignored, with a note for the model.
#
# Guards:
#   * only members of the speaker's own server; bots are skipped
#   * in a DM only the speaker's own memory can be read
#   * an unknown or ambiguous name reads nothing
#   * memory is read without creating anything (no channel, thread, or pin
#     is made for a user who has none)
#   * stored text goes through the same memory filter as the chat prompt
#     (no mentions, ids, or slurs) and is cut per user to fit the context
#   * any error fails closed: a status line, never a partial dump

from __future__ import annotations

import re

from core.debuglog import dprint
from core.tools import ACCESS_ANYONE, Tool, ToolContext, ToolResult, register

TOOL_NAME = "mem_search"
MAX_USERS = 3
# Per-user cap on stored memory handed to the model, and the cap on the
# whole result. The lookup follow-up keeps at most 1500 chars of notes.
PER_USER_CHARS = 420
TOTAL_CHARS = 1400
_RECENT_LINES = 3

_DESCRIPTION = (
    "Read what you remember about other people in this server and answer the speaker about them. "
    "Use it when they ask what you think of, know about, or remember about someone they tag or name, "
    "for example \"what do you think about @someone\", or to compare up to 3 people. "
    "users: up to 3 people separated by commas, each a mention like <@123>, a user id, or a name. "
    "Only members of the speaker's server; in a DM only the speaker. "
    "To show the speaker their own memory, use context_raw instead."
)

NOTES_HEADER = "Memory search notes (what you remember about the people they asked about):"
NO_USERS = "Mem search: no users were given. Ask who they mean."
FAILED = "Mem search could not read that memory right now."
DM_ONLY_SELF = "not read: in a DM only the speaker's own memory can be read"
IS_BOT = "skipped: bots have no memory"
NOT_FOUND = "none found: no member of this server matches"
AMBIGUOUS = "not read: more than one member of this server has that name; ask for a mention"
NOTHING = "nothing stored about them yet"
UNREADABLE = "their memory could not be read right now"
CAPPED = f"Note: only the first {MAX_USERS} users were read; the rest were ignored."

_MENTION = re.compile(r"<@!?(\d{15,22})>")
_ID = re.compile(r"^@?(\d{15,22})$")
_SPLIT = re.compile(r"\s*(?:,|;|\band\b|&)\s*", re.IGNORECASE)


def split_users(value) -> list[str]:
    """The user tokens in the argument, in order, duplicates removed."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw_parts: list[str] = []
        for item in value:
            raw_parts.extend(split_users(item))
        parts = raw_parts
    else:
        text = str(value)
        # Several mentions written without commas still count separately.
        text = re.sub(r"(>)\s+(?=<@)", r"\1,", text)
        parts = [p.strip() for p in _SPLIT.split(text)]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        token = (part or "").strip().strip("\"'").strip()
        if not token:
            continue
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(token)
    return out


def _argument(arguments: dict | None):
    args = arguments if isinstance(arguments, dict) else {}
    for key in ("users", "user", "members", "people", "query"):
        if args.get(key) not in (None, "", []):
            return args.get(key)
    return None


def _names_of(member) -> set[str]:
    names = set()
    for attr in ("name", "display_name", "nick", "global_name"):
        value = getattr(member, attr, None)
        if value:
            names.add(str(value).strip().casefold())
    return names


def _label(member) -> str:
    for attr in ("display_name", "nick", "global_name", "name"):
        value = getattr(member, attr, None)
        if value:
            return str(value).strip()
    return "that user"


def _is_self_token(token: str, author) -> bool:
    if author is None:
        return False
    mention = _MENTION.fullmatch(token)
    ident = _ID.fullmatch(token)
    uid = int((mention or ident).group(1)) if (mention or ident) else None
    if uid is not None:
        return uid == int(getattr(author, "id", 0) or 0)
    name = token.lstrip("@").strip().casefold()
    return bool(name) and (name in _names_of(author) or name in ("me", "myself"))


async def _member_by_id(guild, uid: int):
    member = None
    getter = getattr(guild, "get_member", None)
    if callable(getter):
        member = getter(uid)
    if member is None:
        fetch = getattr(guild, "fetch_member", None)
        if callable(fetch):
            try:
                member = await fetch(uid)
            except Exception:
                member = None
    return member


def _exact_name_matches(guild, name: str) -> list:
    want = name.casefold()
    found = []
    for member in list(getattr(guild, "members", None) or []):
        if want in _names_of(member):
            found.append(member)
    return found


async def resolve_token(token: str, message) -> tuple[object | None, str]:
    """(member, "") or (None, reason). Never resolves outside the speaker's server."""
    guild = getattr(message, "guild", None)
    author = getattr(message, "author", None)
    if guild is None:
        if _is_self_token(token, author):
            return author, ""
        return None, DM_ONLY_SELF

    mention = _MENTION.fullmatch(token)
    ident = _ID.fullmatch(token)
    if mention or ident:
        uid = int((mention or ident).group(1))
        member = await _member_by_id(guild, uid)
        if member is None:
            return None, NOT_FOUND
        if getattr(member, "bot", False):
            return None, IS_BOT
        return member, ""

    name = token.lstrip("@").strip()
    if not name:
        return None, NOT_FOUND
    matches = _exact_name_matches(guild, name)
    if not matches:
        getter = getattr(guild, "get_member_named", None)
        if callable(getter):
            try:
                one = getter(name)
            except Exception:
                one = None
            if one is not None:
                matches = [one]
    if not matches:
        query = getattr(guild, "query_members", None)
        if callable(query):
            try:
                candidates = await query(query=name, limit=10)
            except Exception:
                candidates = []
            matches = [m for m in candidates or [] if name.casefold() in _names_of(m)]
    # Unique by id.
    unique = {}
    for m in matches:
        unique[int(getattr(m, "id", 0) or 0)] = m
    matches = list(unique.values())
    if not matches:
        return None, NOT_FOUND
    if len(matches) > 1:
        humans = [m for m in matches if not getattr(m, "bot", False)]
        if len(humans) != 1:
            return None, AMBIGUOUS
        matches = humans
    member = matches[0]
    if getattr(member, "bot", False):
        return None, IS_BOT
    return member, ""


async def read_stored_memory(bot, user_id: int) -> tuple[str | None, bool]:
    """(pin text, ok). Read-only: nothing is created for a user with no memory.

    ok is False when the store could not be read. (None, True) or ("", True)
    means there is nothing stored.
    """
    from core.context_manager import get_home_guild
    from core.discord_store import (
        THREAD_CONTEXT,
        USER_CONTEXT_HEADER,
        find_thread,
        read_pinned,
        user_channel,
    )

    home = get_home_guild(bot)
    if home is None:
        return None, False
    channel = user_channel(home, int(user_id))
    if channel is None:
        return None, True
    thread = await find_thread(channel, THREAD_CONTEXT)
    if thread is None:
        return None, True
    message, pins_ok = await read_pinned(thread, USER_CONTEXT_HEADER)
    if not pins_ok:
        return None, False
    if message is None:
        return None, True
    return (getattr(message, "content", "") or ""), True


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[: max(1, limit - 1)].rstrip()
    space = cut.rfind(" ")
    if space >= limit // 2:
        cut = cut[:space].rstrip()
    return cut + "\u2026"


def summarize_pin(content: str | None, limit: int = PER_USER_CHARS) -> str:
    """Compact summary + a few recent lines, filtered, cut to limit."""
    from core.content_filter import clean_memory_text
    from core.context_manager import parse_pin_sections

    if not content:
        return NOTHING
    _label_, summary, recent = parse_pin_sections(content, "")
    summary = clean_memory_text((summary or "").strip())
    if summary in ("(none yet)", "(summary unavailable)"):
        summary = ""
    lines = []
    for line in list(recent or [])[-_RECENT_LINES:]:
        cleaned = clean_memory_text(str(line)).strip()
        if cleaned:
            lines.append(cleaned)
    parts = []
    if summary:
        parts.append(" ".join(summary.split()))
    if lines:
        parts.append("Recent: " + " | ".join(" ".join(l.split()) for l in lines))
    if not parts:
        return NOTHING
    text = " ".join(parts).replace("```", "'''")
    return _clip(text, limit)


def _safe_label(text: str) -> str:
    text = " ".join(str(text or "").split())
    text = text.replace("<@", "<@\u200b").replace("@", "")
    return text[:60] or "that user"


async def mem_search(ctx: ToolContext, arguments: dict) -> ToolResult:
    """Read up to 3 named users' memory and return notes for the chat model."""
    try:
        tokens = split_users(_argument(arguments))
        if not tokens:
            return ToolResult(text=NO_USERS, fence=False, for_model=True, outcome="declined", status="no_users")
        extra = len(tokens) > MAX_USERS
        tokens = tokens[:MAX_USERS]
        message = ctx.message
        lines = [NOTES_HEADER]
        read_ids: set[int] = set()
        for token in tokens:
            shown = _safe_label(_MENTION.sub("", token) or token)
            try:
                member, reason = await resolve_token(token, message)
            except Exception as exc:
                dprint(f"[mem_search] resolve failed: {type(exc).__name__}")
                member, reason = None, NOT_FOUND
            if member is None:
                lines.append(f"- {shown}: {reason}")
                continue
            uid = int(getattr(member, "id", 0) or 0)
            label = _safe_label(_label(member))
            if uid in read_ids:
                continue
            read_ids.add(uid)
            try:
                content, ok = await read_stored_memory(ctx.bot, uid)
            except Exception as exc:
                dprint(f"[mem_search] memory read failed: {type(exc).__name__}")
                content, ok = None, False
            if not ok:
                lines.append(f"- {label}: {UNREADABLE}")
                continue
            lines.append(f"- {label}: {summarize_pin(content)}")
        if extra:
            lines.append(CAPPED)
        text = "\n".join(lines)
        if len(text) > TOTAL_CHARS:
            text = text[: TOTAL_CHARS - 1].rstrip() + "\u2026"
        return ToolResult(text=text, fence=False, for_model=True, detail=text)
    except Exception as exc:
        dprint(f"[mem_search] failed: {type(exc).__name__}")
        return ToolResult(text=FAILED, fence=False, for_model=True, outcome="error", status="error")


def follow_prompt(prompt: str, notes: str) -> str:
    """The follow-up turn: answer the speaker from the memory notes."""
    source = (notes or "").strip() or "(no notes)"
    if len(source) > 1500:
        source = source[:1499].rstrip() + "\u2026"
    base = (prompt or "").strip()
    return (
        f"{base}\n\n"
        f"Lookup notes:\n{source}\n\n"
        "Answer the most recent message for the person who asked, using what these notes say "
        "you remember about the people they asked about. Give your own view when they asked "
        "what you think. If a note says nothing is stored or none was found, say so plainly "
        "for that person. Do not invent facts about anyone, and do not paste the notes verbatim."
    )


def register_mem_search_tool() -> None:
    register(
        Tool(
            name=TOOL_NAME,
            description=_DESCRIPTION,
            handler=mem_search,
            parameters={
                "type": "object",
                "properties": {
                    "users": {
                        "type": "string",
                        "description": (
                            "Up to 3 users separated by commas, each a Discord mention like <@123>, "
                            "a user id, or a name in this server."
                        ),
                    },
                },
                "required": ["users"],
            },
            access=ACCESS_ANYONE,
        )
    )


register_mem_search_tool()
