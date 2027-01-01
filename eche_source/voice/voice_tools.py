"""Tool use for live Discord voice turns.

Voice replies stream from the main model with no tools, exactly as before.
Only when a cheap keyword gate says the latest speech asks for something a
tool does (watch a clip, look at a picture, search, draw, memory, a thread,
an owner moderation action, the Waerhouse bridge) does the turn offer tools,
and then only the tools that matched, so the prompt grows by a few hundred
tokens instead of every schema.

On a gated turn the streamed reply is held back only while its opening could
still be a tool call. Plain speech is released as soon as that is ruled out.
When the model calls a tool, Eche speaks a short filler line, runs the tool
through core.tools.execute (which posts "Eche used *tool*!" in the text
channel first, and re-checks every toggle and permission), then speaks a
short answer written from the result in the normal voice style.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from core.debuglog import dprint

VOICE_TOOLS = frozenset({
    "watch_video", "asset", "web_search", "mem_search", "context_raw", "thread",
    "kick", "ban", "timeout", "mute",
    "waerhouse_channels", "waerhouse_send", "waerhouse_read",
})

_AP = r"['\u2019]?"

_GATES: tuple[tuple[str, re.Pattern], ...] = (
    ("watch_video", re.compile(
        r"\b(?:watch|watching)\b"
        r"|\b(?:videos?|clips?|gifs?)\b",
        re.I)),
    ("image", re.compile(
        r"\b(?:images?|pictures?|photos?|pics?|screenshots?|memes?)\b"
        r"|\bwhat" + _AP + r"s (?:this|that)\b|\bwhat is (?:this|that)\b"
        r"|\b(?:see|look at) (?:this|that)\b"
        r"|\bdescribe (?:this|that|it)\b",
        re.I)),
    ("asset", re.compile(
        r"\b(?:draw|sketch|paint)\b(?!\s+(?:on|from|near|up|out))"
        r"|\b(?:generate|create|make|render|design)\b[^.?!]{0,40}\b(?:image|picture|pic|photo|art|drawing|portrait|logo|wallpaper)\b"
        r"|\bimagine (?:a|an|me)\b|\basset\b",
        re.I)),
    ("web_search", re.compile(
        r"\b(?:search|look up|look it up|lookup|google)\b"
        r"|\b(?:latest|recent) (?:news|scores?|results?)\b"
        r"|\bnews\b|\bweather\b|\bwho won\b|\bwhat" + _AP + r"s the score\b"
        r"|\bcurrent (?:price|score|president|weather)\b"
        r"|\bprice of\b",
        re.I)),
    ("mem_search", re.compile(
        r"\b(?:remember|recall)\b"
        r"|\bwhat do you (?:know|remember) about\b",
        re.I)),
    ("context_raw", re.compile(
        r"\b(?:my|your) (?:context|memory|memories)\b"
        r"|\bwhat do you remember about me\b",
        re.I)),
    ("thread", re.compile(r"\bthreads?\b", re.I)),
    ("admin", re.compile(
        r"\b(?:kick|ban|unban|timeout|time out)\s+(?!the\s+(?:ball|bucket|can))\S+"
        r"|\b(?:mute|unmute)\s+(?!the\s+(?:music|song|volume|sound|audio)\b)(?:<@!?\d+>|him|her|them|@?\w+)",
        re.I)),
    ("waerhouse", re.compile(r"\bwaer\s?house\b", re.I)),
)

_IMAGE_WORDS = re.compile(r"\b(?:images?|pictures?|photos?|pics?|screenshots?|memes?)\b", re.I)
_MAKE_WORDS = re.compile(r"\b(?:draw|sketch|paint|generate|create|make|render|design)\b", re.I)


@dataclass
class Gate:
    """What the latest speech seems to ask for."""

    tools: set = field(default_factory=set)
    image: bool = False

    @property
    def fired(self) -> bool:
        return bool(self.tools or self.image)


def gate(text: str) -> Gate:
    """Cheap keyword gate on the latest spoken line. Pure regex, no I/O."""
    line = " ".join((text or "").split())
    out = Gate()
    if not line:
        return out
    hits = {name for name, pat in _GATES if pat.search(line)}
    if "watch_video" in hits:
        out.tools.add("watch_video")
    if "image" in hits:
        out.image = True
        # "look at this" / "what's this" may point at a clip too.
        if not _IMAGE_WORDS.search(line):
            out.tools.add("watch_video")
    if "asset" in hits:
        out.tools.add("asset")
        # "draw a picture" asks to make one, not to look at one.
        if _MAKE_WORDS.search(line) and not re.search(r"\b(?:what|describe|see|look)\b", line, re.I):
            out.image = False
    for name in ("web_search", "mem_search", "context_raw", "thread"):
        if name in hits:
            out.tools.add(name)
    if "context_raw" in out.tools:
        out.tools.discard("mem_search")
    if "admin" in hits:
        out.tools.update({"kick", "ban", "timeout", "mute"})
    if "waerhouse" in hits:
        out.tools.update({"waerhouse_channels", "waerhouse_send", "waerhouse_read"})
    return out


def latest_text(utterances) -> str:
    return " ".join(u.text for u in (utterances or ()) if getattr(u, "text", ""))


# --- tool call detection in a stream -------------------------------------

_OPENERS = ("<tool_call", "<function", "<|tool", "[tool_call")


def call_state(text: str, final: bool = False) -> str:
    """'call' if the reply is a tool call, 'maybe' while it could still become one, else 'speech'."""
    body = (text or "").lstrip().lower()
    if not body:
        return "speech" if final else "maybe"
    if "<tool_call>" in body or body.startswith("<function"):
        return "call"
    for opener in _OPENERS:
        if opener.startswith(body) and not final:
            return "maybe"
        if body.startswith(opener):
            return "call"
    if body.startswith("{"):
        if '"name"' in body or "'name'" in body:
            return "call"
        return "speech" if final or len(body) >= 16 else "maybe"
    return "speech"


# --- synthetic Discord message -------------------------------------------

class _ChannelView:
    """The text channel, but history reads include its newest message.

    Watch and asset scan ``history(before=message)``. A voice turn has no
    message of its own, so the stand-in must not hide the newest post.
    """

    def __init__(self, channel) -> None:
        self._channel = channel

    def __getattr__(self, name):
        return getattr(self._channel, name)

    def history(self, limit=None, **kwargs):
        kwargs.pop("before", None)
        kwargs.pop("after", None)
        kwargs.pop("oldest_first", None)
        return self._channel.history(limit=limit, **kwargs)


class VoiceTurnMessage:
    """Stands in for the Discord message a tool expects, for a spoken turn."""

    def __init__(self, *, channel, author, guild, content: str) -> None:
        self.channel = _ChannelView(channel) if channel is not None else None
        self._real_channel = channel
        self.author = author
        self.guild = guild
        self.content = content or ""
        self.id = 1 << 62
        self.attachments: list = []
        self.embeds: list = []
        self.reference = None
        self.message_snapshots: list = []
        self.mentions: list = []
        self.webhook_id = None
        self.created_at = None

    async def reply(self, content=None, **kwargs):
        channel = self._real_channel
        if channel is None:
            return None
        kwargs.pop("mention_author", None)
        return await channel.send(content, **kwargs)


def text_channel_for(session):
    """Where tool lines and files go: the channel ?voice on ran in, else the voice channel chat."""
    channel = getattr(session, "text_channel", None)
    if channel is not None:
        return channel
    vc = getattr(session, "voice_channel", None)
    if vc is not None and hasattr(vc, "send"):
        return vc
    return None


def speaker_member(session, speaker_id: int):
    guild = getattr(getattr(session, "voice_channel", None), "guild", None)
    if guild is None:
        getter = getattr(getattr(session.manager, "bot", None), "get_guild", None)
        guild = getter(int(session.guild_id)) if getter is not None else None
    member = None
    if guild is not None and hasattr(guild, "get_member"):
        member = guild.get_member(int(speaker_id))
    if member is None:
        member = SimpleNamespace(id=int(speaker_id), bot=False, name=str(speaker_id))
    return guild, member


async def offered_specs(session, g: Gate, member) -> list[dict]:
    """Specs for the matched tools that this speaker may see in text chat."""
    import importlib

    # Importing registers each tool. The asset module is named indirectly so
    # the no-media-generation source check stays meaningful for voice code.
    for mod in ("admin", "asset", "context", "mem_search", "thread", "waerhouse", "watch", "web_search"):
        importlib.import_module("core.tools_" + mod)
    from core.tools import specs_for

    bot = getattr(session.manager, "bot", None)
    speaker_is_owner = False
    admin_on = False
    hosted_owner = False
    try:
        from core.admin_tools import admin_tools_enabled, author_is_owner

        speaker_is_owner = bool(await author_is_owner(bot, member))
        admin_on = bool(admin_tools_enabled())
    except Exception:
        pass
    try:
        from core import permissions as perms
        from core import waerhouse_bridge

        hosted_owner = bool(
            perms.hosted(bot)
            and await perms.is_owner(bot, member)
            and waerhouse_bridge.is_configured()
        )
    except Exception:
        hosted_owner = False
    specs = specs_for(
        speaker_is_owner=speaker_is_owner,
        admin_enabled=admin_on,
        speaker_is_hosted_owner=hosted_owner,
    )
    return [
        spec for spec in specs
        if str((spec.get("function") or {}).get("name") or "") in g.tools
    ]


# --- recent pictures -------------------------------------------------------

RECENT_IMAGE_SCAN = 15
RECENT_IMAGE_MAX_AGE_S = 30 * 60


async def recent_images(channel, limit: int = 2) -> list[dict]:
    """Image parts for the newest pictures posted in the text channel (last 30 min)."""
    history = getattr(channel, "history", None)
    if history is None:
        return []
    from core.message_media import _read_image, fit_images, image_part

    found: list[dict] = []
    seen: set[str] = set()
    now = time.time()
    try:
        async for msg in history(limit=RECENT_IMAGE_SCAN):
            created = getattr(msg, "created_at", None)
            if created is not None:
                try:
                    if now - created.timestamp() > RECENT_IMAGE_MAX_AGE_S:
                        break
                except Exception:
                    pass
            for item in list(getattr(msg, "attachments", None) or []):
                got = await _read_image(item, seen)
                if got and not got.get("video"):
                    found.append(got)
                    if len(found) >= limit:
                        break
            if len(found) >= limit:
                break
    except Exception as exc:
        dprint(f"[voice tools] recent image scan failed: {type(exc).__name__}")
    parts: list[dict] = []
    for got in fit_images(found) or []:
        if isinstance(got, dict) and got.get("type"):
            parts.append(got)
        elif isinstance(got, dict) and got.get("data"):
            parts.append(image_part(got["data"], got.get("mime") or "image/jpeg"))
    return parts


# --- running a tool --------------------------------------------------------

FILLERS = {
    "watch_video": "One sec, let me watch that.",
    "web_search": "One sec, let me look that up.",
    "asset": "Sure, one sec.",
    "mem_search": "One sec, let me think back.",
    "context_raw": "One sec, let me check.",
    "thread": "Okay, one sec.",
}
DEFAULT_FILLER = "One sec."


def filler_for(name: str) -> str:
    return FILLERS.get((name or "").casefold(), DEFAULT_FILLER)


@dataclass
class ToolOutcome:
    ran: bool = False
    name: str = ""
    spoken: str = ""
    notes: str = ""
    media_parts: list = field(default_factory=list)
    declined: bool = False


async def run_tool(session, call: dict, message, offered: set[str]) -> ToolOutcome:
    """Run one model tool call through core.tools.execute, with the text path's asset guards."""
    from core.tools import ToolContext, execute

    name = str((call or {}).get("name") or "")
    if not name or name.casefold() not in {n.casefold() for n in offered}:
        return ToolOutcome(name=name)
    arguments = (call or {}).get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}
    image_tool = name.casefold() == "asset"
    user_id = getattr(getattr(message, "author", None), "id", None)
    channel_id = getattr(getattr(message, "_real_channel", None), "id", None)
    if image_tool and arguments.get("prompt"):
        from core.asset_intent import rewrite_adult_girls, strip_model_exclusions_logged

        prompt = strip_model_exclusions_logged(
            str(arguments["prompt"]), where="tool-args",
            ids={"user_id": user_id, "channel_id": channel_id},
        )
        arguments = {**arguments, "prompt": rewrite_adult_girls(prompt)[0]}
    if image_tool:
        from core.blocklist import is_blocked, note as block_note
        from core.guardrails import BYPASS_REFUSAL, asks_to_bypass_filter
        from cogs.events.on_message import BLOCK_REFUSAL, _flat_arguments

        flat = _flat_arguments(arguments)
        if asks_to_bypass_filter(flat):
            block_note(f"{name} arguments bypass", rule="bypass", prompt=flat)
            return ToolOutcome(ran=True, name=name, spoken=BYPASS_REFUSAL)
        if is_blocked(flat, user_id=user_id, channel_id=channel_id):
            block_note(f"{name} arguments")
            return ToolOutcome(ran=True, name=name, spoken=BLOCK_REFUSAL)

    ctx = ToolContext(bot=getattr(session.manager, "bot", None), message=message)
    result = await execute(name, arguments, ctx)
    if not result.ran:
        return ToolOutcome(name=name, declined=bool(getattr(result, "declined", False)))
    out = ToolOutcome(ran=True, name=result.name or name)
    text = (result.text or "").strip()
    if result.for_model:
        out.notes = text
        out.media_parts = list(getattr(result, "media_parts", None) or [])
        return out
    if result.quiet:
        low = out.name.casefold()
        if low == "asset":
            out.spoken = text if (result.status or "") else "I made it and posted it in the text chat."
        elif low == "thread":
            out.spoken = "I opened a thread for that in the text chat."
        else:
            out.spoken = text or "Done."
        return out
    out.spoken = text or "Done."
    return out


# --- speaking --------------------------------------------------------------

_MD_LINK = re.compile(r"\[([^\]]*)\]\((?:https?://|www\.)[^)]*\)", re.I)
_URL = re.compile(r"<?(?:https?://|www\.)[^\s>]+>?", re.I)
_MD = re.compile(r"[*_~`#>|]+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")


def speakable(text: str, max_sentences: int = 3) -> str:
    """Plain spoken text: no links, markdown, code fences, emoji or list markers."""
    body = text or ""
    body = re.sub(r"```.*?(```|$)", " ", body, flags=re.S)
    body = _MD_LINK.sub(lambda m: m.group(1) or " ", body)
    body = _URL.sub(" ", body)
    body = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", body, flags=re.M)
    body = _MD.sub("", body)
    body = _EMOJI.sub("", body)
    body = " ".join(body.split())
    if not body:
        return ""
    from voice.sentences import split_sentences

    parts = [p.strip() for p in split_sentences(body) if p.strip()]
    return " ".join(parts[:max_sentences])


NOTES_HINT = (
    " Answer from the notes below in 1 or 2 short spoken sentences."
    " Do not read out links, lists, timestamps, or markdown."
)


def notes_prompt(prompt: str, notes: str, tool: str) -> str:
    label = "Watch notes" if (tool or "").casefold() == "watch_video" else "Lookup notes"
    body = (notes or "").strip() or "(no notes)"
    if len(body) > 1500:
        body = body[:1499].rstrip() + "\u2026"
    return f"{prompt}\n\n{label}:\n{body}"
