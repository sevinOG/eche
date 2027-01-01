"""Per-guild light voice context store backed by bot memory channel (owner: Relay A).

Rolling recent utterances and Eche's replies, compacted into a short extractive
summary as the window rolls. Updates are local string work: no model calls.

Persistence follows the rest of Eche's home-server layout:
``bot memory`` / ``bot`` / ``voice``, one pinned message per guild whose first
line is ``Voice {guild_id}:``.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field, replace

# Same home-server bot channel as music-queue / reminders / episodic.
# discord_store has no THREAD_VOICE constant; the thread name is local.
THREAD_VOICE = "voice"

# Discord messages cap at 2000. Other pins in this bot stay at or under 1900.
_PIN_CAP = 1900
_WINDOW = 12
_SUMMARY_CHARS = 400
_LINE_CHARS = 180
_NAME_CHARS = 40
_DEFAULT_PROMPT_CHARS = 1500
_DEFAULT_ADDRESSING = "name"
_DEFAULT_BARGE_IN = "addressed_clear"
_DEFAULT_VOICE_MODEL = "main"
VALID_VOICE_MODELS = ("fast", "main")

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE = re.compile(r"\s+")
_HAS_WORD = re.compile(r"[0-9A-Za-z\u00C0-\u024F]")
_JUNK_LINE = re.compile(
    r"^(?:"
    r"\[(?:inaudible|unintelligible|silence|noise|blank|music|laughter|applause)\]"
    r"|\((?:inaudible|unintelligible|silence|noise|blank)\)"
    r"|inaudible|unintelligible|silence"
    r")$",
    re.IGNORECASE,
)


@dataclass
class VoiceSettings:
    voice_id: str | None = None
    addressing: str = "name"
    barge_in: str = "addressed_clear"
    voice_model: str = "main"


@dataclass
class _Event:
    kind: str  # "u" utterance, "r" reply
    ts: float
    speaker_id: str
    speaker_name: str
    text: str


@dataclass
class _GuildState:
    settings: VoiceSettings = field(default_factory=VoiceSettings)
    summary: str = ""
    events: list[_Event] = field(default_factory=list)
    loaded: bool = False


def record_header(guild_id) -> str:
    """First line of the per-guild pin. read_pinned matches this prefix."""
    return f"Voice {int(guild_id)}:"


def _guild_key(guild_id) -> int | None:
    try:
        if guild_id is None or isinstance(guild_id, bool):
            return None
        key = int(guild_id)
    except (TypeError, ValueError):
        return None
    if key <= 0:
        return None
    return key


def _as_float(value, default: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return time.time() if default is None else default
    if not math.isfinite(number):
        return time.time() if default is None else default
    return number


def _clean_text(value, limit: int = _LINE_CHARS) -> str:
    """Sanitize one transcript or reply line. Empty means drop it."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", "replace")
        except Exception:
            return ""
    try:
        text = str(value)
    except Exception:
        return ""
    text = _CONTROL.sub(" ", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _SPACE.sub(" ", text).strip()
    if not text:
        return ""
    if _JUNK_LINE.match(text):
        return ""
    if not _HAS_WORD.search(text):
        return ""
    if len(text) > limit:
        text = text[: max(0, limit - 1)].rstrip() + "…"
    return text


def _clean_name(value, fallback: str = "someone") -> str:
    name = _clean_text(value, _NAME_CHARS)
    if name:
        return name
    fallback_clean = _clean_text(fallback, _NAME_CHARS)
    return fallback_clean or "someone"


def _clean_id(value) -> str:
    if value is None or isinstance(value, bool):
        return ""
    try:
        text = str(value).strip()
    except Exception:
        return ""
    text = _CONTROL.sub("", text)
    text = _SPACE.sub("", text)
    return text[:64]


def _clean_setting_str(value, default: str) -> str:
    text = _clean_text(value, 64)
    return text or default


def _clean_voice_id(value) -> str | None:
    if value is None:
        return None
    text = _clean_text(value, 80)
    return text or None


def _clean_voice_model(value) -> str:
    clean = _clean_setting_str(value, _DEFAULT_VOICE_MODEL).lower()
    return clean if clean in VALID_VOICE_MODELS else _DEFAULT_VOICE_MODEL


def normalize_settings(settings) -> VoiceSettings:
    """Coerce anything settings-shaped into VoiceSettings with safe defaults."""
    if isinstance(settings, VoiceSettings):
        voice_id = settings.voice_id
        addressing = settings.addressing
        barge_in = settings.barge_in
        voice_model = settings.voice_model
    elif isinstance(settings, dict):
        voice_id = settings.get("voice_id")
        addressing = settings.get("addressing", _DEFAULT_ADDRESSING)
        barge_in = settings.get("barge_in", _DEFAULT_BARGE_IN)
        voice_model = settings.get("voice_model", _DEFAULT_VOICE_MODEL)
    else:
        voice_id = getattr(settings, "voice_id", None) if settings is not None else None
        addressing = (
            getattr(settings, "addressing", _DEFAULT_ADDRESSING)
            if settings is not None
            else _DEFAULT_ADDRESSING
        )
        barge_in = (
            getattr(settings, "barge_in", _DEFAULT_BARGE_IN)
            if settings is not None
            else _DEFAULT_BARGE_IN
        )
        voice_model = (
            getattr(settings, "voice_model", _DEFAULT_VOICE_MODEL)
            if settings is not None
            else _DEFAULT_VOICE_MODEL
        )
    return VoiceSettings(
        voice_id=_clean_voice_id(voice_id),
        addressing=_clean_setting_str(addressing, _DEFAULT_ADDRESSING),
        barge_in=_clean_setting_str(barge_in, _DEFAULT_BARGE_IN),
        voice_model=_clean_voice_model(voice_model),
    )


def _event_clause(event: _Event) -> str:
    snippet = event.text
    if len(snippet) > 80:
        snippet = snippet[:79].rstrip() + "…"
    if event.kind == "r":
        from core.bot_identity import get_bot_name
        return f"{get_bot_name()} said {snippet}"
    who = event.speaker_name or "someone"
    return f"{who} said {snippet}"


def _clip_summary(text: str, limit: int = _SUMMARY_CHARS) -> str:
    summary = _SPACE.sub(" ", (text or "").strip())
    if len(summary) <= limit:
        return summary
    cut = summary[-limit:]
    # Keep the newest clauses; drop a partial leading clause when we can.
    sep = cut.find("; ")
    if 0 <= sep < limit // 3:
        cut = cut[sep + 2 :]
    return cut.strip()


def _fold_into_summary(summary: str, events: list[_Event]) -> str:
    clauses = [_event_clause(event) for event in events if event.text]
    if not clauses:
        return _clip_summary(summary)
    added = "; ".join(clauses)
    if summary:
        return _clip_summary(summary + "; " + added)
    return _clip_summary(added)


def _fit_prompt(summary: str, events: list[_Event], max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    recent_lines = []
    for event in events:
        if event.kind == "r":
            from core.bot_identity import get_bot_name
            recent_lines.append(f"{get_bot_name()}: {event.text}")
        else:
            recent_lines.append(f"{event.speaker_name or 'someone'}: {event.text}")

    def assemble(use_summary: bool, lines: list[str]) -> str:
        parts: list[str] = []
        if use_summary and summary:
            parts.append("Earlier: " + summary)
        if lines:
            parts.append("Recent:")
            parts.extend(lines)
        return "\n".join(parts)

    text = assemble(True, recent_lines)
    if len(text) <= max_chars:
        return text

    # Prefer the live window over the compacted earlier summary.
    text = assemble(False, recent_lines)
    if len(text) <= max_chars:
        return text

    kept = list(recent_lines)
    while kept and len(assemble(False, kept)) > max_chars:
        kept.pop(0)
    text = assemble(False, kept)
    if len(text) <= max_chars:
        return text
    if not kept and summary:
        earlier = "Earlier: " + summary
        return earlier[:max_chars]
    return text[:max_chars]


def serialize_record(guild_id, state: _GuildState) -> str:
    """Pin body: header line plus one JSON object. Fits Discord's message cap."""
    header = record_header(guild_id)
    settings = normalize_settings(state.settings)
    payload = {
        "v": 1,
        "voice_id": settings.voice_id,
        "addressing": settings.addressing,
        "barge_in": settings.barge_in,
        "voice_model": settings.voice_model,
        "summary": _clip_summary(state.summary),
        "recent": [
            {
                "k": event.kind if event.kind in ("u", "r") else "u",
                "ts": event.ts,
                "sid": event.speaker_id,
                "name": event.speaker_name,
                "text": event.text,
            }
            for event in state.events[-_WINDOW:]
        ],
    }

    def pack(data: dict) -> str:
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return f"{header}\n{body}\n"

    text = pack(payload)
    recent = list(payload["recent"])
    while len(text) > _PIN_CAP and recent:
        recent.pop(0)
        payload["recent"] = recent
        text = pack(payload)
    if len(text) > _PIN_CAP:
        payload["summary"] = _clip_summary(payload.get("summary") or "", 80)
        text = pack(payload)
    if len(text) > _PIN_CAP:
        payload["summary"] = ""
        payload["recent"] = []
        text = pack(payload)
    return text[:_PIN_CAP]


def parse_record(content: str, guild_id) -> _GuildState:
    """Read a pin. Garbage, empty, or a mismatched header yields a fresh state."""
    state = _GuildState(loaded=True)
    raw = content or ""
    header = record_header(guild_id)
    if not raw.startswith(header) and not raw.lstrip().startswith("Voice "):
        # Still try JSON if someone stored a bare object.
        body = raw.strip()
    else:
        body = raw.split("\n", 1)[1] if "\n" in raw else ""
        body = body.strip()
    if not body:
        return state
    data = None
    try:
        data = json.loads(body)
    except (TypeError, ValueError, json.JSONDecodeError):
        data = _parse_legacy_lines(raw)
    if not isinstance(data, dict):
        return state
    try:
        state.settings = normalize_settings(data)
        summary = data.get("summary") or ""
        state.summary = _clip_summary(_clean_text(summary, _SUMMARY_CHARS) or str(summary)[:_SUMMARY_CHARS])
        recent = data.get("recent") or data.get("events") or []
        if isinstance(recent, list):
            for item in recent:
                event = _event_from_stored(item)
                if event is not None:
                    state.events.append(event)
        _roll(state)
    except Exception:
        return _GuildState(loaded=True)
    return state


def _parse_legacy_lines(content: str) -> dict | None:
    """Best-effort parse of a non-JSON pin so a hand-edited record still loads."""
    data: dict = {"recent": []}
    mode = ""
    summary_lines: list[str] = []
    try:
        lines = (content or "").splitlines()
    except Exception:
        return None
    for line in lines[1:]:
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("voice_id:"):
            data["voice_id"] = stripped.split(":", 1)[1].strip() or None
            continue
        if lower.startswith("addressing:"):
            data["addressing"] = stripped.split(":", 1)[1].strip()
            continue
        if lower.startswith("barge_in:"):
            data["barge_in"] = stripped.split(":", 1)[1].strip()
            continue
        if lower.startswith("voice_model:"):
            data["voice_model"] = stripped.split(":", 1)[1].strip()
            continue
        if lower in ("summary:", "earlier:"):
            mode = "summary"
            continue
        if lower in ("recent:", "log:"):
            mode = "recent"
            continue
        if mode == "summary" and stripped:
            summary_lines.append(stripped)
            continue
        if mode == "recent" and stripped:
            event = _event_from_legacy_line(stripped)
            if event is not None:
                data["recent"].append(event)
    if summary_lines:
        data["summary"] = " ".join(summary_lines)
    if len(data) == 1 and not data["recent"]:
        return None
    return data


def _event_from_legacy_line(line: str) -> dict | None:
    text = line.strip()
    from core.bot_identity import get_bot_name
    bot_name = get_bot_name()
    low = text.lower()
    if low.startswith("eche:") or low.startswith(bot_name.lower() + ":"):
        body = _clean_text(text.split(":", 1)[1])
        if not body:
            return None
        return {"k": "r", "ts": 0.0, "sid": "", "name": bot_name, "text": body}
    if ":" in text:
        name, body = text.split(":", 1)
        cleaned = _clean_text(body)
        if not cleaned:
            return None
        return {
            "k": "u",
            "ts": 0.0,
            "sid": "",
            "name": _clean_name(name),
            "text": cleaned,
        }
    return None


def _event_from_stored(item) -> _Event | None:
    if isinstance(item, str):
        parsed = _event_from_legacy_line(item)
        item = parsed
    if not isinstance(item, dict):
        return None
    kind = str(item.get("k") or item.get("kind") or "u").strip().lower()
    if kind in ("r", "reply", "eche"):
        kind = "r"
    else:
        kind = "u"
    text = _clean_text(item.get("text"))
    if not text:
        return None
    speaker_id = _clean_id(item.get("sid") or item.get("speaker_id"))
    if kind == "r":
        from core.bot_identity import get_bot_name
        name = get_bot_name()
    else:
        name = _clean_name(item.get("name") or item.get("speaker_name"), speaker_id or "someone")
    return _Event(
        kind=kind,
        ts=_as_float(item.get("ts"), 0.0),
        speaker_id=speaker_id,
        speaker_name=name,
        text=text,
    )


def _roll(state: _GuildState) -> None:
    extra = len(state.events) - _WINDOW
    if extra <= 0:
        return
    overflow = state.events[:extra]
    state.events = state.events[extra:]
    state.summary = _fold_into_summary(state.summary, overflow)


class VoiceContextStore:
    def __init__(self, bot=None) -> None:
        self.bot = bot
        self._guilds: dict[int, _GuildState] = {}

    def _state(self, guild_id) -> _GuildState | None:
        key = _guild_key(guild_id)
        if key is None:
            return None
        state = self._guilds.get(key)
        if state is None:
            state = _GuildState()
            self._guilds[key] = state
        return state

    async def load(self, guild_id) -> None:
        key = _guild_key(guild_id)
        if key is None:
            return
        state = _GuildState(loaded=True)
        if self.bot is None:
            self._guilds[key] = state
            return
        try:
            content = await self._read_pin(key)
        except Exception:
            # Keep whatever is already in memory if Discord cannot be read.
            existing = self._guilds.get(key)
            if existing is not None:
                existing.loaded = True
                return
            self._guilds[key] = state
            return
        if content:
            state = parse_record(content, key)
        self._guilds[key] = state

    def add_utterance(
        self, guild_id, speaker_id, speaker_name, text: str, ts: float
    ) -> None:
        try:
            state = self._state(guild_id)
            if state is None:
                return
            cleaned = _clean_text(text)
            if not cleaned:
                return
            sid = _clean_id(speaker_id)
            name = _clean_name(speaker_name, sid or "someone")
            state.events.append(
                _Event(
                    kind="u",
                    ts=_as_float(ts),
                    speaker_id=sid,
                    speaker_name=name,
                    text=cleaned,
                )
            )
            _roll(state)
        except Exception:
            return

    def add_reply(self, guild_id, text: str, ts: float) -> None:
        try:
            state = self._state(guild_id)
            if state is None:
                return
            cleaned = _clean_text(text)
            if not cleaned:
                return
            state.events.append(
                _Event(
                    kind="r",
                    ts=_as_float(ts),
                    speaker_id="",
                    speaker_name=__import__("core.bot_identity", fromlist=["get_bot_name"]).get_bot_name(),
                    text=cleaned,
                )
            )
            _roll(state)
        except Exception:
            return

    def prompt_context(self, guild_id, max_chars: int = 1500) -> str:
        try:
            try:
                limit = int(max_chars)
            except (TypeError, ValueError):
                limit = _DEFAULT_PROMPT_CHARS
            state = self._state(guild_id)
            if state is None:
                return ""
            if not state.summary and not state.events:
                return ""
            return _fit_prompt(state.summary, state.events, limit)
        except Exception:
            return ""

    def is_loaded(self, guild_id) -> bool:
        key = _guild_key(guild_id)
        if key is None:
            return False
        state = self._guilds.get(key)
        return bool(state is not None and state.loaded)

    def get_settings(self, guild_id) -> VoiceSettings:
        state = self._state(guild_id)
        if state is None:
            return VoiceSettings()
        return replace(normalize_settings(state.settings))

    def set_settings_memory(self, guild_id, settings: VoiceSettings) -> None:
        """Update settings in memory only; flush() writes them to the memory channel."""
        state = self._state(guild_id)
        if state is None:
            return
        try:
            state.settings = normalize_settings(settings)
        except Exception:
            state.settings = VoiceSettings()
        # A later read must not reload the old pin over a change whose write is still pending.
        state.loaded = True

    async def set_settings(self, guild_id, settings: VoiceSettings) -> None:
        state = self._state(guild_id)
        if state is None:
            return
        try:
            state.settings = normalize_settings(settings)
        except Exception:
            state.settings = VoiceSettings()
        await self.flush(guild_id)

    async def flush(self, guild_id) -> None:
        key = _guild_key(guild_id)
        if key is None or self.bot is None:
            return
        state = self._state(key)
        if state is None:
            return
        try:
            await self._write_pin(key, serialize_record(key, state))
        except Exception:
            return

    async def _voice_thread(self, *, create: bool):
        from core.discord_store import ensure_bot_thread, find_bot_thread

        if create:
            return await ensure_bot_thread(self.bot, THREAD_VOICE)
        return await find_bot_thread(self.bot, THREAD_VOICE)

    async def _read_pin(self, guild_id: int) -> str:
        from core.discord_store import read_pinned

        thread = await self._voice_thread(create=False)
        if thread is None:
            # First use: create the thread the same way other bot records do.
            thread = await self._voice_thread(create=True)
        if thread is None:
            return ""
        header = record_header(guild_id)
        message, pins_ok = await read_pinned(thread, header)
        if not pins_ok:
            raise RuntimeError("voice pin list unread")
        if message is None:
            return ""
        return getattr(message, "content", "") or ""

    async def _write_pin(self, guild_id: int, content: str) -> None:
        from core.discord_store import write_pinned

        thread = await self._voice_thread(create=True)
        if thread is None:
            return
        await write_pinned(thread, record_header(guild_id), content)
