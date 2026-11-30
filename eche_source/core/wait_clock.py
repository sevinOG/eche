# core/wait_clock.py
"""A clock reaction on the user's Discord message while a reply is slow to start.

Waiting in the GPU queue, a model load, or the summarizer condensing memory can
take a while, and so can the generation itself. If nothing has been posted after
``DELAY_S`` the bot reacts with a clock on the user's message. The clock stays
until the reply is actually posted (the user asked for this 2026-11-30; it used
to go as soon as the model started), and always goes when the turn ends: error,
cancel, or the fallback line. Fast replies never get one.

Only the reply request itself counts as "started". It is marked with
``reply_call()``; summarizer, memory, and other calls in the same turn are not.
Everything runs on the event loop; nothing here blocks or raises.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars

EMOJI = "\u23f0"  # alarm clock
DELAY_S = 1.5
_REMOVE_TIMEOUT_S = 5.0

_current: contextvars.ContextVar["WaitClock | None"] = contextvars.ContextVar("eche_wait_clock", default=None)
_reply: contextvars.ContextVar[bool] = contextvars.ContextVar("eche_wait_clock_reply", default=False)


def _dprint(text: str) -> None:
    try:
        from core.debuglog import dprint

        dprint(text)
    except Exception:
        pass


class WaitClock:
    def __init__(self, message, *, delay: float = DELAY_S, emoji: str = EMOJI, me=None):
        self.message = message
        self.delay = max(0.0, float(delay))
        self.emoji = emoji
        self.me = me
        self.added = False
        self.started = False
        self.closed = False
        self._timer: asyncio.Task | None = None
        self._adding = False
        self._posting = False
        self._work: list[asyncio.Task] = []

    def start(self) -> None:
        try:
            self._timer = asyncio.get_running_loop().create_task(self._later())
        except RuntimeError:
            self._timer = None

    async def _later(self) -> None:
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            return
        if self.started or self.closed or self._posting:
            return
        self._adding = True
        await self._add()

    async def _add(self) -> None:
        add = getattr(self.message, "add_reaction", None)
        if add is None:
            return
        try:
            await add(self.emoji)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # no permission, message gone, ...
            _dprint(f"[wait-clock] add failed: {type(exc).__name__}")
            return
        self.added = True
        if self.started or self.closed:
            await self._remove()

    async def _remove(self) -> None:
        if not self.added:
            return
        self.added = False
        remove = getattr(self.message, "remove_reaction", None)
        try:
            if remove is not None:
                await remove(self.emoji, self.me)
        except Exception as exc:
            _dprint(f"[wait-clock] remove failed: {type(exc).__name__}")

    def posting(self) -> None:
        """The reply is about to be sent: no new clock, but one already there stays until posted()."""
        self._posting = True
        if self._timer is not None and not self._timer.done() and not self._adding:
            self._timer.cancel()

    async def posted(self) -> None:
        """The reply is on Discord: the clock goes now."""
        self.responding()
        pending = [t for t in self._work if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=_REMOVE_TIMEOUT_S)

    def responding(self) -> None:
        """Something was posted: no clock from now on, and one already there goes."""
        if self.started:
            return
        self.started = True
        if self._timer is not None and not self._timer.done() and not self._adding:
            self._timer.cancel()  # an add in progress finishes, sees started, and takes it back
        if self.added:
            try:
                self._work.append(asyncio.get_running_loop().create_task(self._remove()))
            except RuntimeError:
                pass

    async def close(self) -> None:
        """End of the turn, however it ended. Removes a clock that is still there."""
        self.closed = True
        timer = self._timer
        if timer is not None and not timer.done():
            if not self._adding:
                timer.cancel()  # still sleeping; an add in progress is let finish and takes it back
        pending = [t for t in [timer, *self._work] if t is not None and not t.done()]
        if pending:
            # asyncio.wait never raises the tasks' own errors or cancellations.
            await asyncio.wait(pending, timeout=_REMOVE_TIMEOUT_S)
        if self.added:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._remove(), _REMOVE_TIMEOUT_S)


def current() -> WaitClock | None:
    return _current.get()


@contextlib.asynccontextmanager
async def watching(message, *, delay: float = DELAY_S, me=None):
    """Wrap one Discord turn. The clock is gone when this block ends."""
    clock = WaitClock(message, delay=delay, me=me)
    token = _current.set(clock)
    clock.start()
    try:
        yield clock
    finally:
        _current.reset(token)
        await clock.close()


@contextlib.contextmanager
def reply_call():
    """Mark the request that produces the reply (not summarizer or memory calls)."""
    token = _reply.set(True)
    try:
        yield
    finally:
        _reply.reset(token)


@contextlib.contextmanager
def side_call():
    """Inside a reply turn, a call that is not the reply (the summarizer condensing memory)."""
    token = _reply.set(False)
    try:
        yield
    finally:
        _reply.reset(token)


def started() -> None:
    """Called where the reply request reaches the model. The clock stays: it
    goes when the reply is posted (or the turn ends), not when generation starts."""
    return None


def on_start(fn):
    """Queued reply jobs: kept for callers. The clock no longer goes when the
    job starts; it goes when the reply is posted or the turn ends."""
    return fn
