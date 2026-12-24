# core/wait_notice.py
"""A short wait notice in the originating text channel while a job is queued.

The clock reaction (core.wait_clock) stays. Protocol v1 ``job.wait_timer``
events echo ``channel_hint``; this module uses that hint to post and edit
(rate-limited) position and ETA in the right channel. Standalone uses
``message.channel``. Hosted turns use the originating Discord channel id.
The notice is deleted when the run starts, or when the turn ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import time

EDIT_EVERY_S = 5.0
_POST_TIMEOUT_S = 5.0

_notices: dict[str, "WaitNotice"] = {}
_bot = None


def set_bot(bot) -> None:
    global _bot
    _bot = bot


def _dprint(text: str) -> None:
    try:
        from core.debuglog import dprint

        dprint(text)
    except Exception:
        pass


def notice_text(*, position: int, eta_s: float | int | None) -> str:
    pos = max(1, int(position or 1))
    if eta_s is None:
        eta = ""
    else:
        try:
            seconds = max(0, int(round(float(eta_s))))
        except (TypeError, ValueError):
            seconds = 0
        if seconds <= 0:
            eta = ""
        elif seconds < 60:
            eta = f", about {seconds}s"
        else:
            eta = f", about {max(1, seconds // 60)} min"
    if pos <= 1:
        return f"Waiting for the local model (next in line{eta})."
    return f"Waiting for the local model (position {pos}{eta})."


def _hint_key(hint: dict | None) -> str:
    if not isinstance(hint, dict):
        return ""
    thread = hint.get("thread_id")
    channel = hint.get("channel_id")
    return str(thread or channel or "")


def _origin_key() -> str:
    try:
        from core.turn_origin import current

        origin = current()
    except Exception:
        origin = None
    if origin is None:
        return ""
    if origin.discord_thread_id is not None:
        return str(origin.discord_thread_id)
    if origin.discord_channel_id is not None:
        return str(origin.discord_channel_id)
    channel = origin.channel
    cid = getattr(channel, "id", None) if channel is not None else None
    return str(cid) if cid is not None else ""


def resolve_channel(hint: dict | None = None):
    """The Discord channel named by ``channel_hint``, else the turn origin."""
    from core.turn_origin import current

    origin = current()
    if origin is not None and origin.channel is not None and not hint:
        return origin.channel
    bot = None
    if origin is not None:
        bot = origin.bot
        if origin.channel is not None:
            hint_key = _hint_key(hint) if hint else ""
            origin_key = _origin_key()
            if not hint_key or hint_key == origin_key:
                return origin.channel
    if bot is None:
        bot = _bot
    if bot is None:
        try:
            from core.gui_bridge import get_bot

            bot = get_bot()
        except Exception:
            bot = None
    channel_id = None
    if isinstance(hint, dict):
        channel_id = hint.get("thread_id") or hint.get("channel_id")
    if channel_id is None and origin is not None:
        channel_id = origin.discord_thread_id or origin.discord_channel_id
    if bot is None or channel_id is None:
        return origin.channel if origin is not None else None
    getter = getattr(bot, "get_channel", None)
    if getter is None:
        return None
    try:
        return getter(int(channel_id))
    except Exception:
        return None


class WaitNotice:
    def __init__(self, *, edit_every: float = EDIT_EVERY_S, hint: dict | None = None):
        self.edit_every = max(0.0, float(edit_every))
        self.hint = dict(hint) if isinstance(hint, dict) else None
        self.posted = None
        self.last_text = ""
        self.last_edit = 0.0
        self.started = False
        self.closed = False
        self._lock = asyncio.Lock()
        self._work: list[asyncio.Task] = []

    def _channel(self):
        return resolve_channel(self.hint)

    async def update(self, *, position: int, eta_s=None, channel_hint=None) -> None:
        if self.started or self.closed:
            return
        if isinstance(channel_hint, dict):
            self.hint = dict(channel_hint)
        text = notice_text(position=position, eta_s=eta_s)
        async with self._lock:
            if self.started or self.closed:
                return
            now = time.monotonic()
            if self.posted is None:
                await self._post(text)
                return
            if text == self.last_text:
                return
            if self.edit_every and (now - self.last_edit) < self.edit_every:
                return
            await self._edit(text)

    async def _post(self, text: str) -> None:
        channel = self._channel()
        send = getattr(channel, "send", None) if channel is not None else None
        if send is None:
            return
        try:
            self.posted = await asyncio.wait_for(send(text), _POST_TIMEOUT_S)
        except Exception as exc:
            _dprint(f"[wait-notice] post failed: {type(exc).__name__}")
            self.posted = None
            return
        self.last_text = text
        self.last_edit = time.monotonic()

    async def _edit(self, text: str) -> None:
        edit = getattr(self.posted, "edit", None)
        if edit is None:
            return
        try:
            await asyncio.wait_for(edit(content=text), _POST_TIMEOUT_S)
        except Exception as exc:
            _dprint(f"[wait-notice] edit failed: {type(exc).__name__}")
            return
        self.last_text = text
        self.last_edit = time.monotonic()

    async def clear(self) -> None:
        """Run started or turn ended: take the notice down."""
        self.started = True
        pending = [t for t in self._work if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=_POST_TIMEOUT_S)
        async with self._lock:
            posted = self.posted
            self.posted = None
            self.last_text = ""
        if posted is None:
            return
        delete = getattr(posted, "delete", None)
        if delete is None:
            edit = getattr(posted, "edit", None)
            if edit is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(edit(content="Starting now."), _POST_TIMEOUT_S)
            return
        try:
            await asyncio.wait_for(delete(), _POST_TIMEOUT_S)
        except Exception as exc:
            _dprint(f"[wait-notice] delete failed: {type(exc).__name__}")

    async def close(self) -> None:
        self.closed = True
        await self.clear()


_current_notice: WaitNotice | None = None


def current() -> WaitNotice | None:
    return _current_notice


async def _notice_update(notice: WaitNotice, *, position: int, eta_s=None, channel_hint=None) -> None:
    await notice.update(position=position, eta_s=eta_s, channel_hint=channel_hint)


async def _notice_clear(notice: WaitNotice) -> None:
    await notice.clear()


def _schedule(notice: WaitNotice, *, position: int, eta_s=None, channel_hint=None) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    notice._work.append(loop.create_task(
        _notice_update(notice, position=position, eta_s=eta_s, channel_hint=channel_hint)
    ))


def note_queued(*, position: int, eta_s=None, channel_hint=None) -> None:
    notice = None
    key = _hint_key(channel_hint) or _origin_key()
    if key:
        notice = _notices.get(key)
    if notice is None:
        notice = _current_notice
    if notice is None:
        return
    _schedule(notice, position=position, eta_s=eta_s, channel_hint=channel_hint)


def note_wait_timer(data: dict) -> None:
    """Handle a protocol v1 ``job.wait_timer`` (or ``job.queued``) payload."""
    if not isinstance(data, dict):
        return
    note_queued(
        position=int(data.get("position") or 1),
        eta_s=data.get("eta_s"),
        channel_hint=data.get("channel_hint"),
    )


def note_started(*, channel_hint=None) -> None:
    notice = None
    key = _hint_key(channel_hint) or _origin_key()
    if key:
        notice = _notices.get(key)
    if notice is None:
        notice = _current_notice
    if notice is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    notice._work.append(loop.create_task(_notice_clear(notice)))


@contextlib.asynccontextmanager
async def watching(*, hint: dict | None = None):
    """Show wait notices for this turn. Always cleared when the block ends."""
    global _current_notice
    from core.turn_origin import current_channel_hint

    bound = hint if hint is not None else current_channel_hint()
    notice = WaitNotice(hint=bound)
    previous = _current_notice
    _current_notice = notice
    key = _hint_key(bound) or _origin_key()
    previous_keyed = _notices.get(key) if key else None
    if key:
        _notices[key] = notice
    try:
        yield notice
    finally:
        _current_notice = previous
        if key:
            if previous_keyed is None:
                _notices.pop(key, None)
            else:
                _notices[key] = previous_keyed
        await notice.close()
