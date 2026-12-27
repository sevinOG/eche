# core/wait_clock.py
"""An hourglass reaction on the user's Discord message while Eche works on it.

Owner rule (2026-12-26): every message Eche is working on or replying to gets
the hourglass as soon as Eche starts working on it, whether or not the model is
loaded and whether or not there is a queue or load wait. The hourglass stays
until the reply is actually posted (the user asked for this 2026-11-30), and
always goes when the turn ends: error, cancel, or the fallback line. No wait
text message is ever posted.

Before this rule the hourglass only appeared after a real queue or model-load
wait of DELAY_S. That signal was also unreliable: the wait notes come from the
local queue worker task, whose context was copied when the worker started, so a
worker started by an earlier turn could not see the current turn's clock.

One clock per message: two turns on the same message (a retry, a second
handler) share a single reaction, and it goes when the last of them ends.
A remove that fails is tried once more, and an add that was interrupted is
cleaned up too, so no clock is left behind (live 2026-11-30: duplicate
clocks stayed on messages after the reply was posted).

Everything runs on the event loop; nothing here blocks or raises.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars

EMOJI = "\u23f3"  # hourglass
DELAY_S = 2.5  # old real-wait grace; kept for callers, no longer delays the hourglass
_REMOVE_TIMEOUT_S = 5.0
_REMOVE_RETRY_S = 1.0
# message id -> how many live clocks are showing on it.
_SHOWN: dict = {}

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
        # The hourglass only shows for a real wait: queued behind other work,
        # or the model actually loading. A slow reply on a loaded model gets none.
        self.real_wait = False
        self.wait_over = False
        self._loop = None

    def start(self) -> None:
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._timer = None

    async def show(self) -> None:
        """Eche started working on this message: put the hourglass on it now."""
        if self.started or self.closed or self._posting or self.added:
            return
        self._adding = True
        try:
            await self._add()
        finally:
            self._adding = False

    def allow(self) -> None:
        """A real wait began: start the delay, then react if still waiting."""
        self.real_wait = True
        self.wait_over = False
        if self.started or self.closed or self._posting:
            return
        if self._timer is not None and not self._timer.done():
            return
        if self.added:
            return  # already showing on this message
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._timer = loop.create_task(self._later())

    async def _later(self) -> None:
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            return
        if self.started or self.closed or self._posting or self.wait_over:
            return
        self._adding = True
        await self._add()

    def _key(self):
        mid = getattr(self.message, "id", None)
        return mid if mid is not None else id(self.message)

    def _who(self):
        """The bot user whose reaction is removed. remove_reaction(emoji, None) raises."""
        if self.me is not None:
            return self.me
        guild = getattr(self.message, "guild", None)
        me = getattr(guild, "me", None) if guild is not None else None
        if me is not None:
            return me
        state = getattr(self.message, "_state", None)
        return getattr(state, "user", None) if state is not None else None

    async def _add(self) -> None:
        add = getattr(self.message, "add_reaction", None)
        if add is None:
            return
        key = self._key()
        if _SHOWN.get(key, 0) > 0:
            # Another turn's clock is already on this message: share it.
            _SHOWN[key] += 1
            self.added = True
            if self.started or self.closed:
                await self._remove()
            return
        _SHOWN[key] = _SHOWN.get(key, 0) + 1
        try:
            await add(self.emoji)
        except asyncio.CancelledError:
            # The add may still have landed on Discord: count it as shown so
            # close() takes it back.
            self.added = True
            return
        except Exception as exc:  # no permission, message gone, ...
            _dprint(f"[wait-clock] add failed: {type(exc).__name__}")
            _release(key)
            return
        self.added = True
        if self.started or self.closed:
            await self._remove()

    async def _remove(self) -> None:
        if not self.added:
            return
        self.added = False
        if _release(self._key()) > 0:
            return  # another live clock still owns the reaction
        for attempt in range(2):
            try:
                await self._remove_once()
                return
            except Exception as exc:
                _dprint(f"[wait-clock] remove failed: {type(exc).__name__}")
            if attempt == 0:
                with contextlib.suppress(Exception):
                    await asyncio.sleep(_REMOVE_RETRY_S)

    async def _remove_once(self) -> None:
        who = self._who()
        remove = getattr(self.message, "remove_reaction", None)
        if remove is not None and who is not None:
            await remove(self.emoji, who)
            return
        clear = getattr(self.message, "clear_reaction", None)
        if clear is not None:
            await clear(self.emoji)
            return
        if remove is not None:
            raise RuntimeError("no bot user to remove the reaction for")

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


def _release(key) -> int:
    """One clock on ``key`` is gone. Returns how many are still showing."""
    left = max(0, int(_SHOWN.get(key, 0)) - 1)
    if left:
        _SHOWN[key] = left
    else:
        _SHOWN.pop(key, None)
    return left


def current() -> WaitClock | None:
    return _current.get()


@contextlib.asynccontextmanager
async def watching(message, *, delay: float = DELAY_S, me=None, bot=None):
    """Wrap one Discord turn. The hourglass goes on before the turn runs and is gone when this block ends."""
    clock = WaitClock(message, delay=delay, me=me)
    token = _current.set(clock)
    clock.start()
    await clock.show()
    from core.turn_origin import bind_message
    from core.wait_notice import watching as watching_notice

    try:
        with bind_message(message, bot=bot):
            async with watching_notice():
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
    """Queued local jobs: the wait notice comes down when the job's call
    really starts (the model is loaded by then). The clock reaction no longer
    goes when the job starts; it goes when the reply is posted or the turn ends."""
    import functools

    @functools.wraps(fn)
    async def wrapped(*args, **kwargs):
        try:
            from core.wait_notice import note_model_call_started

            note_model_call_started()
        except Exception:
            pass
        try:
            return await fn(*args, **kwargs)
        finally:
            try:
                from core.wait_notice import note_model_call_finished

                note_model_call_finished()
            except Exception:
                pass

    return wrapped


def real_wait_ended() -> None:
    """The real wait is over (model call started). An hourglass not yet added is
    not added; one already showing stays until the reply is posted or the turn ends."""
    clock = _current.get()
    if clock is None:
        return
    clock.wait_over = True
    timer = clock._timer
    if timer is not None and not timer.done() and not clock._adding:
        timer.cancel()
    clock._timer = None


def real_wait_began() -> None:
    """The turn is really waiting (GPU queue behind other work, or model loading)."""
    clock = _current.get()
    if clock is not None:
        clock.allow()
