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
_LEAD_BASE = r"hey|ok|okay|yo|so|and|now|please|can you|could you|would you|will you"


def _lead_pattern() -> str:
    from core.bot_identity import get_bot_name, get_extra_names, is_default_eche_name

    parts = [_LEAD_BASE]
    if is_default_eche_name():
        parts.extend(["eche", "ecchi"])
    else:
        parts.append(re.escape(get_bot_name()))
    for extra in get_extra_names():
        parts.append(re.escape(extra))
    return r"^(?:(?:" + "|".join(parts) + r")[,\s]+)*"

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


# --- music volume ----------------------------------------------------------
# "volume" and likely Whisper mishearings ("voluke", "volum", "valume", ...).
_VOLW = (
    r"(?:volumes?|volumn|volume|volum|voluke|voluem|volyume|vollume|volim|volome|volme|"
    r"valume|voulme|voulume|bolume|wolume)"
)
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"(?P<num>\d{1,3}|" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")"
_VOL_SET = re.compile(
    r"\b" + _VOLW + r"\b[\s,]*(?:(?:level|to|at|on|of|is)\s+)*" + _NUM + r"(?:\s*(?:%|percent))?\b"
    r"|\b(?:set|put|change|make|turn)\b[^.?!]{0,12}\b" + _VOLW + r"\b[\s,]*(?:(?:level|to|at|on)\s+)*" + _NUM.replace("num>", "num2>") + r"\b"
    r"|\b" + _NUM.replace("num>", "num3>") + r"\s+(?:on|for)\s+(?:the\s+)?" + _VOLW + r"\b",
    re.I,
)
_VOL_UP = re.compile(
    r"\b" + _VOLW + r"\s+up\b|\b(?:turn|crank|bump|bring|raise)\s+(?:the\s+|it\s+)?(?:music\s+)?" + _VOLW + r"\s+up\b"
    r"|\b(?:raise|increase)\s+(?:the\s+)?(?:music\s+)?" + _VOLW + r"\b"
    r"|\b(?:turn|crank)\s+(?:it|the music)\s+up\b|\bmusic\s+(?:up|louder)\b|\blouder\s+music\b",
    re.I,
)
_VOL_DOWN = re.compile(
    r"\b" + _VOLW + r"\s+down\b|\b(?:turn|bring|bring)\s+(?:the\s+|it\s+)?(?:music\s+)?" + _VOLW + r"\s+down\b"
    r"|\b(?:lower|decrease|reduce)\s+(?:the\s+)?(?:music\s+)?" + _VOLW + r"\b"
    r"|\bturn\s+(?:it|the music)\s+down\b|\bmusic\s+(?:down|quieter|softer)\b|\bquieter\s+music\b",
    re.I,
)
_VOL_ASK = re.compile(
    r"\b(?:what|which)(?:['\u2019]?s| is)?\s+(?:the\s+)?(?:music\s+)?" + _VOLW + r"\b"
    r"|\b" + _VOLW + r"\s+(?:level|check)\b|^\s*(?:the\s+)?(?:music\s+)?" + _VOLW + r"\s*$",
    re.I,
)
# Talking about someone's voice, not the music.
_VOL_NOT_MUSIC = re.compile(r"\b(?:your|voice|speech|speaking|mic|microphone)\b", re.I)


def _volume_number(word: str) -> int | None:
    word = (word or "").lower()
    if word.isdigit():
        return int(word)
    return _NUM_WORDS.get(word)


def volume_intent(text: str) -> MusicIntent | None:
    """Music volume request in an addressed clause, or None."""
    clause = addressed_clause(text)
    body = _ADDRESS_WAKE.sub(" ", clause)
    body = " ".join(re.sub(r"[^\w\s'%\u2019]+", " ", body).lower().split())
    if not body or not re.search(r"\b" + _VOLW + r"\b|\bmusic\b|\bturn (?:it|the music) (?:up|down)\b", body):
        return None
    if _VOL_NOT_MUSIC.search(body) and not re.search(r"\bmusic\b", body):
        return None
    m = _VOL_SET.search(body)
    if m:
        word = m.group("num") or m.group("num2") or m.group("num3")
        n = _volume_number(word)
        if n is not None:
            return MusicIntent("volume", direct=True, query=str(n))
    if _VOL_UP.search(body):
        return MusicIntent("volume", direct=True, query="up")
    if _VOL_DOWN.search(body):
        return MusicIntent("volume", direct=True, query="down")
    if _VOL_ASK.search(body):
        return MusicIntent("volume", direct=True, query="show")
    return None


@dataclass
class MusicIntent:
    action: str = ""        # skip, stop, pause, resume, queue, play
    direct: bool = False    # run without a model call
    query: str = ""

    @property
    def matched(self) -> bool:
        return bool(self.action)


# Wake names, including the spellings Whisper uses (see voice.turns.DEFAULT_ALIASES).
_WAKE = re.compile(r"\b(?:eche|echey|echee|etchy|etchi|ecchi|ehche)\b", re.I)
# A bare play/resume command: the whole addressed clause is just this.
_BARE_PLAY = re.compile(
    r"^(?:(?:hey|ok|okay|yo|so|and|now|please)\s+)*"
    r"(?:play(?:\s+(?:the\s+|some\s+)?music)?|start(?:\s+(?:the\s+|some\s+)?music)?|resume(?:\s+(?:the\s+)?music)?)"
    r"(?:\s+please)?$",
    re.I,
)
_BARE_RESUME = re.compile(r"\bresume\b", re.I)


class _WakeSpan:
    def __init__(self, span: tuple[int, int]):
        self._span = span

    def start(self) -> int:
        return self._span[0]


class _ContextualWake:
    """Existing wake names plus a leading "Actually" that starts a request."""

    @staticmethod
    def spans(text: str) -> list[tuple[int, int]]:
        from core.bot_identity import is_default_eche_name
        from voice.turns import extended_wake_spans, leading_actually_spans

        raw_spans = list(extended_wake_spans(text))
        if is_default_eche_name():
            raw_spans.extend(m.span() for m in _WAKE.finditer(text))
            raw_spans.extend(leading_actually_spans(text))
        spans = sorted(raw_spans)
        out: list[tuple[int, int]] = []
        for start, end in spans:
            if out and start < out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((start, end))
        return out

    def finditer(self, text: str):
        return iter(_WakeSpan(span) for span in self.spans(text))

    def search(self, text: str):
        return next(self.finditer(text), None)

    def sub(self, replacement: str, text: str) -> str:
        out = []
        pos = 0
        for start, end in self.spans(text):
            out.extend((text[pos:start], replacement))
            pos = end
        out.append(text[pos:])
        return "".join(out)


_ADDRESS_WAKE = _ContextualWake()


def addressed_clause(text: str) -> str:
    """The clause spoken to Eche, for a buffered/merged utterance.

    "startup lights or something. Ecchi Play!" -> "Ecchi Play!".
    "Ecchi. Play." -> "Ecchi. Play." (a clause that is only the name joins the next one).
    With no wake name, the whole text is returned.
    """
    raw = (text or "").replace("\r", "\n")
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", raw) if p.strip()]
    if not parts:
        return " "
    for i in range(len(parts) - 1, -1, -1):
        if _ADDRESS_WAKE.search(parts[i]):
            rest = _ADDRESS_WAKE.sub(" ", parts[i])
            if not re.search(r"\w", rest) and i + 1 < len(parts) and not _ADDRESS_WAKE.search(parts[i + 1]):
                return parts[i] + " " + parts[i + 1]
            trailing = _trailing_nickname_clause(parts[i])
            if trailing is not None:
                return trailing
            return _from_last_wake(parts[i])
    whole = " ".join(parts)
    # No sentence break before the name ("lights or something Ecchi Play!"):
    # the addressed clause starts at the last wake name.
    last = None
    for last in _ADDRESS_WAKE.finditer(whole):
        pass
    if last is not None and last.start() > 0:
        return whole[last.start():]
    return whole


def _trailing_nickname_clause(clause: str) -> str | None:
    """Move a final wake name to the front: "skip it, bot" -> "bot, skip it"."""
    from voice.turns import is_trailing_wake_name

    spans = _ADDRESS_WAKE.spans(clause)
    if not spans:
        return None
    start, end = spans[-1]
    name = clause[start:end]
    if not is_trailing_wake_name(name) or re.search(r"\w", clause[end:]):
        return None
    before = clause[:start].strip()
    chunks = [c.strip() for c in before.split(",") if re.search(r"\w", c)]
    if not chunks:
        return None
    index = len(chunks) - 1
    command = chunks[index]
    if command.lower() == "please" and index > 0:
        command = chunks[index - 1] + ", " + command
    return f"{name}, {command}"


def _from_last_wake(clause: str) -> str:
    last = None
    for last in _ADDRESS_WAKE.finditer(clause):
        pass
    if last is not None and last.start() > 0 and clause[:last.start()].strip():
        return clause[last.start():]
    return clause


def _bare_body(clause: str) -> str:
    """Lowercase words of a clause, wake name and punctuation removed."""
    body = _ADDRESS_WAKE.sub(" ", clause or "")
    body = re.sub(r"[^\w\s']+", " ", body)
    return " ".join(body.lower().split())


def music_intent(text: str) -> MusicIntent:
    """Classify a spoken line as a music request. Pure regex."""
    line = " ".join((text or "").split())
    if not line and not (text or "").strip():
        return MusicIntent()
    clause = addressed_clause(text)
    vol = volume_intent(text)
    if vol is not None:
        return vol
    bare = _bare_body(clause)
    if bare and _BARE_PLAY.match(bare):
        if _BARE_RESUME.search(bare):
            return MusicIntent("resume", direct=True)
        return MusicIntent("play", direct=True)
    line = " ".join(clause.split())
    body = re.sub(_lead_pattern(), "", line, flags=re.I)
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
        # "play" alone is handled above; other bare "play" phrasing stays vague.
        if not query and not _MUSIC_WORD.search(body) and "tool" not in body.lower():
            return MusicIntent()
        if re.search(r"\b(?:game|games|chess|cards|trivia|along|dead|dumb|pretend)\b", query, re.I):
            return MusicIntent()
        return MusicIntent("play", direct=False, query=query)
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
        if action == "volume":
            return _run_volume(guild, session, query)
        if action == "resume":
            vc = getattr(cog, "vc", None) or vc_session
            if vc is not None and getattr(vc, "is_paused", lambda: False)():
                vc.resume()
                return MusicResult(True, "Resumed the music.")
            # Not paused: start the queue the way ?play with no args does.
            action = "play"
            query = ""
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


def _run_volume(guild, session, query: str) -> MusicResult:
    """Set, step or report the guild's music volume (1-10). Speech is untouched."""
    from voice import music_volume as mv

    gid = getattr(guild, "id", None)
    if gid is None:
        gid = getattr(session, "guild_id", None)
    current = mv.get_level(gid)
    query = (query or "").strip().lower()
    if query == "show":
        return MusicResult(True, f"The music volume is {current} out of 10.")
    if query in ("up", "down"):
        target = current + (1 if query == "up" else -1)
        if target > mv.MAX_LEVEL:
            return MusicResult(True, "The music is already at volume 10, the loudest.")
        if target < mv.MIN_LEVEL:
            return MusicResult(True, "The music is already at volume 1, the quietest.")
        level = mv.set_level(gid, target)
        return MusicResult(True, f"Music volume {level}.")
    try:
        wanted = int(query)
    except ValueError:
        return MusicResult(False, "Tell me a music volume from 1 to 10.")
    if not mv.MIN_LEVEL <= wanted <= mv.MAX_LEVEL:
        return MusicResult(False, "Music volume goes from 1 to 10.")
    level = mv.set_level(gid, wanted)
    return MusicResult(True, f"Music volume set to {level}.")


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


def named_clauses_text(utterances) -> str:
    """Text of only the clauses that address Eche by name, for name-only addressing.

    Each utterance is split into clauses. A clause counts when it addresses
    Eche by name (same check the turn-taking uses). Text before the name in
    that clause is dropped. A clause that is only the name ("Ecchi.") also
    takes the next clause from the same speaker ("Ecchi. Play.").
    Returns "" when no clause names Eche.
    """
    from voice.turns import is_addressed_to_bot

    clauses: list[tuple[int, str]] = []
    for u in utterances or ():
        text = (getattr(u, "text", "") or "").replace("\r", "\n")
        sid = int(getattr(u, "speaker_id", 0) or 0)
        followup = bool(getattr(u, "followup_to_name", False))
        # Only the first clause gets the name. Prefixing every clause made a
        # later fragment ("Dev." from "Dr. Dev.") the last named clause, and
        # the command in the first clause was lost.
        first = followup
        for part in re.split(r"(?<=[.!?])\s+|\n+", text):
            part = part.strip()
            if part:
                if first and not is_addressed_to_bot(part):
                    from core.bot_identity import get_bot_name
                    part = f"{get_bot_name()}, " + part
                first = False
                clauses.append((sid, part))
    kept: list[str] = []
    i = 0
    while i < len(clauses):
        sid, clause = clauses[i]
        if is_addressed_to_bot(clause):
            trailing = _trailing_nickname_clause(clause)
            if trailing is not None:
                piece = trailing
            else:
                piece = _from_last_wake(clause) if _ADDRESS_WAKE.search(clause) else clause
            rest = _ADDRESS_WAKE.sub(" ", piece)
            if (
                not re.search(r"\w", rest)
                and i + 1 < len(clauses)
                and clauses[i + 1][0] == sid
                and not is_addressed_to_bot(clauses[i + 1][1])
            ):
                piece = piece + " " + clauses[i + 1][1]
                i += 1
            kept.append(piece)
        i += 1
    return " ".join(kept)
