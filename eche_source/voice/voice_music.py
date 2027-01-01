"""Music actions for live voice turns, wrapping the music cog's ?commands.

Nothing here touches the player's track-advance or mixer logic: each action
calls the same cog methods the ?commands call, through a stand-in context
whose replies are captured instead of posted.

Unambiguous commands ("skip", "next song", "stop the music", "pause",
"resume", "what's in the queue") run directly, with no model call. Requests
that need a song name or the model's judgement ("play <song>", "use the play
tool") go through the model with compact music tool specs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.debuglog import dprint

_AP = r"['\u2019]?"
_TAIL = r"[\s,.!?]*(?:please[\s,.!?]*)?$"
_LEAD = r"^(?:(?:hey|ok|okay|yo|so|and|now|please|eche|ecchi|can you|could you|would you|will you)\s+)*"

# "next song", "play the next one", "skip this track" -> skip the current track.
_NEXT = re.compile(
    r"\b(?:skip|next)\b[^.?!]{0,20}\b(?:song|track|one|tune)\b"
    r"|\bskip(?:\s+(?:this|that|it))?\b" + _TAIL +
    r"|\bplay (?:the )?next\b",
    re.I,
)
_STOP = re.compile(
    r"\bstop (?:the |this |that )?(?:music|song|track|playing|playback)\b"
    r"|\bstop playing\b",
    re.I,
)
_PAUSE = re.compile(r"\bpause\b(?:\s+(?:the\s+)?(?:music|song|playback))?" + _TAIL, re.I)
_RESUME = re.compile(
    r"\b(?:resume|unpause|continue)\b(?:\s+(?:the\s+)?(?:music|song|playback|playing))?" + _TAIL,
    re.I,
)
_QUEUE = re.compile(
    r"\b(?:what" + _AP + r"s|what is|show|read|list|check)\s+(?:me\s+)?(?:in\s+)?(?:the\s+)?(?:music\s+)?queue\b"
    r"|\bqueue\b[^.?!]{0,15}\b(?:look like|have|contain)\b"
    r"|\bwhat" + _AP + r"s (?:playing|next)\b|\bwhat is (?:playing|next)\b"
    r"|\bwhat songs? (?:are|is) (?:in the queue|queued|next)\b",
    re.I,
)
_PLAY = re.compile(r"\bplay\b|\bput on\b|\bmusic tool\b|\bplay tool\b", re.I)
_MUSIC_WORD = re.compile(r"\b(?:music|song|songs|track|queue|playlist|tune)\b", re.I)

_PLAY_QUERY = re.compile(
    r"\b(?:play|put on)\b\s+(?:me\s+)?(?:the\s+song\s+|some\s+)?(.+?)" + _TAIL,
    re.I,
)
_NOT_A_QUERY = re.compile(
    r"^(?:the\s+)?(?:music|song|it|that|this|something|a song|music tool|play tool|tool)?$",
    re.I,
)


@dataclass
class MusicIntent:
    action: str = ""        # skip, stop, pause, resume, queue, play
    direct: bool = False    # run without a model call
    query: str = ""

    @property
    def matched(self) -> bool:
        return bool(self.action)


def music_intent(text: str) -> MusicIntent:
    """Classify a spoken line as a music request. Pure regex."""
    line = " ".join((text or "").split())
    if not line:
        return MusicIntent()
    body = re.sub(_LEAD, "", line, flags=re.I)
    if _NEXT.search(body):
        return MusicIntent("skip", direct=True)
    if _STOP.search(body):
        return MusicIntent("stop", direct=True)
    if _PAUSE.search(body):
        return MusicIntent("pause", direct=True)
    if _RESUME.search(body):
        return MusicIntent("resume", direct=True)
    if _QUEUE.search(body):
        return MusicIntent("queue", direct=True)
    if _PLAY.search(body):
        m = _PLAY_QUERY.search(body)
        query = (m.group(1).strip() if m else "")
        query = re.sub(r"^(?:the\s+)?(?:play\s+)?tool\b.*$", "", query, flags=re.I).strip()
        if _NOT_A_QUERY.match(query) or re.search(r"\btool\b", query, re.I):
            query = ""
        # "play" alone is too vague (games, playing around) unless music is named.
        if not query and not _MUSIC_WORD.search(body) and "tool" not in body.lower():
            return MusicIntent()
        if re.search(r"\b(?:game|games|chess|cards|trivia|along|dead|dumb|pretend)\b", query, re.I):
            return MusicIntent()
        return MusicIntent("play", direct=False, query=query)
    return MusicIntent()


MUSIC_TOOL_NAMES = frozenset({
    "music_play", "music_skip", "music_stop", "music_queue", "music_pause", "music_resume",
})


def music_specs(intent: MusicIntent) -> list[dict]:
    """Compact specs for the music actions a non-direct request may need."""
    def spec(name, desc, props=None, required=None):
        params = {"type": "object", "properties": props or {}}
        if required:
            params["required"] = required
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}

    specs = [
        spec("music_play", "Play a song, or resume music if no song is named.",
             {"query": {"type": "string", "description": "Song name or link."}}),
        spec("music_skip", "Skip the current song."),
        spec("music_resume", "Resume paused music."),
    ]
    return specs


# --- running actions -------------------------------------------------------

@dataclass
class MusicResult:
    ok: bool = False
    spoken: str = ""
    replies: list = field(default_factory=list)


class _CaptureChannel:
    def __init__(self, real) -> None:
        self._real = real
        self.sent: list[str] = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    async def send(self, content=None, **kwargs):
        self.sent.append(str(content or ""))
        return None


class _Ctx:
    """Stand-in for commands.Context: the speaker, the text channel, captured replies."""

    def __init__(self, *, author, guild, channel, voice_client) -> None:
        self.author = author
        self.guild = guild
        self.channel = _CaptureChannel(channel) if channel is not None else _CaptureChannel(_NullChannel())
        self.voice_client = voice_client
        self.message = None
        self.sent = self.channel.sent

    async def send(self, content=None, **kwargs):
        self.sent.append(str(content or ""))
        return None


class _NullChannel:
    id = 0

    async def send(self, content=None, **kwargs):
        return None


def _music_cog(session):
    bot = getattr(session.manager, "bot", None)
    getter = getattr(bot, "get_cog", None)
    return getter("Music") if getter is not None else None


async def _allowed(session, member) -> bool:
    """Same checks as the ?commands: the global bot check (humans allowed, blacklisted bots not)."""
    if member is None:
        return False
    try:
        from core.bot import BOT_BLACKLIST
    except Exception:
        BOT_BLACKLIST = set()
    if getattr(member, "id", None) in BOT_BLACKLIST:
        return False
    if getattr(member, "bot", False):
        try:
            from core.bot_whitelist import is_allowed_bot

            return bool(is_allowed_bot(member.id))
        except Exception:
            return False
    return True


def _title(entry) -> str:
    if not isinstance(entry, dict):
        return ""
    artist = str(entry.get("artist") or "").strip()
    title = str(entry.get("title") or "").strip()
    if artist and artist.lower() != "unknown" and title:
        return f"{title} by {artist}"
    return title or artist


def _clean(text: str) -> str:
    from voice.voice_tools import speakable

    text = re.sub(r"<a?:\w+:\d+>|⚠️", "", text or "")
    return speakable(text, max_sentences=2)


async def _invoke(command, cog, ctx, **kwargs):
    """Call a cog command's callback, bound or unbound."""
    cb = command.callback
    if getattr(cb, "__self__", None) is not None:
        return await cb(ctx, **kwargs)
    return await cb(cog, ctx, **kwargs)


async def run_music(session, action: str, member, guild, channel, query: str = "") -> MusicResult:
    """Run one music action through the music cog. Returns a short spoken confirmation."""
    cog = _music_cog(session)
    if cog is None:
        return MusicResult(False, "Music isn't loaded right now.")
    if not await _allowed(session, member):
        return MusicResult(False, "You're not allowed to control the music.")
    vc_session = getattr(session, "voice_client", None)
    ctx = _Ctx(author=member, guild=guild, channel=channel, voice_client=vc_session)
    action = (action or "").lower()
    try:
        if action == "play":
            voice = getattr(member, "voice", None)
            if voice is None or getattr(voice, "channel", None) is None:
                # The speaker is in this voice channel, talking to Eche.
                member_voice = getattr(session, "voice_channel", None)
                try:
                    member.voice = type("V", (), {"channel": member_voice})()
                except Exception:
                    pass
            query = " ".join((query or "").split())
            if query:
                await _invoke(cog.play, cog, ctx, query=query)
            else:
                await _invoke(cog.play, cog, ctx)
            said = " ".join(ctx.sent)
            if "already playing" in said.lower():
                return MusicResult(True, "Music is already playing.")
            if "queue is empty" in said.lower():
                return MusicResult(True, "The queue is empty.")
            if "resum" in said.lower():
                return MusicResult(True, "Resuming the music.")
            if "playlist" in said.lower():
                return MusicResult(False, _clean(said) or "I can't play playlists.")
            if query:
                added = re.search(r"Added:\s*(.+)", said)
                if "Added to the queue" in said:
                    return MusicResult(True, f"Added {query} to the queue.")
                if added:
                    return MusicResult(True, f"Added {_clean(added.group(1))} to the queue.")
                return MusicResult(True, f"Playing {query}.")
            return MusicResult(True, "Playing the music.")
        if action == "skip":
            before = _title(getattr(cog, "current", None))
            await _invoke(cog.skip, cog, ctx)
            said = " ".join(ctx.sent).lower()
            if "nothing is playing" in said:
                return MusicResult(True, "Nothing is playing right now.")
            return MusicResult(True, f"Skipped {before}." if before else "Skipped.")
        if action == "stop":
            await _invoke(cog.stop, cog, ctx)
            return MusicResult(True, "Stopped the music and cleared the queue.")
        if action == "queue":
            await _invoke(cog.queue, cog, ctx)
            return MusicResult(True, queue_summary(cog))
        if action in ("pause", "resume"):
            vc = getattr(cog, "vc", None) or vc_session
            if vc is None:
                return MusicResult(True, "Nothing is playing right now.")
            if action == "pause":
                if getattr(vc, "is_playing", lambda: False)():
                    vc.pause()
                    return MusicResult(True, "Paused the music.")
                return MusicResult(True, "Nothing is playing right now.")
            if getattr(vc, "is_paused", lambda: False)():
                vc.resume()
                return MusicResult(True, "Resumed the music.")
            return MusicResult(True, "The music isn't paused.")
    except Exception as exc:
        dprint(f"[voice music] {action} failed: {type(exc).__name__}: {exc}")
        return MusicResult(False, "Sorry, that didn't work.")
    return MusicResult(False, "")


def queue_summary(cog) -> str:
    current = _title(getattr(cog, "current", None))
    queue = list(getattr(cog, "queue", None) or [])
    if not current and not queue:
        return "The queue is empty."
    parts = []
    if current:
        parts.append(f"Now playing {current}.")
    if queue:
        names = [_title(item) or "an untitled song" for item in queue[:3]]
        more = len(queue) - len(names)
        text = "Next up: " + ", then ".join(names)
        if more > 0:
            text += f", plus {more} more"
        parts.append(text + ".")
    else:
        parts.append("Nothing else is queued.")
    return " ".join(parts)
