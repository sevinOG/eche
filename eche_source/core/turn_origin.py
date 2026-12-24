# core/turn_origin.py
"""Where a turn came from, so wait notices and scheduler jobs can reply there.

Standalone Discord turns bind the live message (and its channel). Hosted
turns carry ``discord_channel_id`` / ``discord_message_id`` / ``room_id``.
Protocol v1 echoes this as ``channel_hint`` on wait-timer events.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass


@dataclass
class TurnOrigin:
    channel: object | None = None
    message: object | None = None
    discord_channel_id: int | None = None
    discord_message_id: int | None = None
    discord_thread_id: int | None = None
    room_id: str | None = None
    bot: object | None = None
    label: str | None = None

    def as_dict(self) -> dict:
        out = {}
        if self.discord_channel_id is not None:
            out["discord_channel_id"] = int(self.discord_channel_id)
        if self.discord_message_id is not None:
            out["discord_message_id"] = int(self.discord_message_id)
        if self.discord_thread_id is not None:
            out["discord_thread_id"] = int(self.discord_thread_id)
        if self.room_id:
            out["room_id"] = str(self.room_id)
        return out

    def channel_hint(self) -> dict | None:
        """Protocol v1 ``channel_hint``. ``channel_id`` is a string."""
        channel_id = self.discord_channel_id
        thread_id = self.discord_thread_id
        channel = self.channel
        if channel is not None:
            parent = getattr(channel, "parent_id", None) or getattr(getattr(channel, "parent", None), "id", None)
            cid = getattr(channel, "id", None)
            if parent and cid and int(parent) != int(cid):
                thread_id = _as_int(cid)
                channel_id = _as_int(parent) or channel_id
            elif cid is not None:
                channel_id = _as_int(cid)
        if channel_id is None and thread_id is None:
            return None
        hint = {
            "platform": "discord",
            "channel_id": str(channel_id if channel_id is not None else thread_id),
            "thread_id": str(thread_id) if thread_id is not None else None,
            "message_id": str(self.discord_message_id) if self.discord_message_id is not None else None,
            "label": self.label,
        }
        if hint["label"] is None and channel is not None:
            name = getattr(channel, "name", None)
            if name:
                hint["label"] = str(name)
        return hint


_current: contextvars.ContextVar[TurnOrigin | None] = contextvars.ContextVar(
    "eche_turn_origin", default=None
)


def current() -> TurnOrigin | None:
    return _current.get()


def _as_int(value) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def from_message(message, *, bot=None) -> TurnOrigin:
    channel = getattr(message, "channel", None)
    parent = getattr(channel, "parent_id", None) if channel is not None else None
    cid = getattr(channel, "id", None) if channel is not None else None
    thread_id = None
    channel_id = _as_int(cid)
    if parent and cid and int(parent) != int(cid):
        thread_id = _as_int(cid)
        channel_id = _as_int(parent)
    return TurnOrigin(
        channel=channel,
        message=message,
        discord_channel_id=channel_id,
        discord_message_id=_as_int(getattr(message, "id", None)),
        discord_thread_id=thread_id,
        bot=bot,
        label=str(getattr(channel, "name", "") or "") or None,
    )


@contextlib.contextmanager
def bind(origin: TurnOrigin | None = None, **fields):
    """Bind origin for this turn. Nested binds restore the previous origin."""
    if origin is None:
        origin = TurnOrigin(**fields) if fields else TurnOrigin()
    token = _current.set(origin)
    try:
        yield origin
    finally:
        _current.reset(token)


@contextlib.contextmanager
def bind_message(message, *, bot=None):
    with bind(from_message(message, bot=bot)) as origin:
        yield origin


def origin_payload() -> dict:
    origin = current()
    return origin.as_dict() if origin is not None else {}


def current_channel_hint() -> dict | None:
    origin = current()
    return origin.channel_hint() if origin is not None else None


@contextlib.contextmanager
def bind_hosted(*, discord_channel_id=None, discord_message_id=None, room_id=None, bot=None,
                channel=None, discord_thread_id=None, label=None):
    """Hosted turns: carry the originating Discord channel id to the reply sender."""
    origin = TurnOrigin(
        channel=channel,
        discord_channel_id=_as_int(discord_channel_id),
        discord_message_id=_as_int(discord_message_id),
        discord_thread_id=_as_int(discord_thread_id),
        room_id=str(room_id) if room_id else None,
        bot=bot,
        label=str(label) if label else None,
    )
    with bind(origin) as bound:
        yield bound
