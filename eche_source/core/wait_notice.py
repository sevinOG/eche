# core/wait_notice.py
"""Tracks real waits for one Discord turn. Posts no message.

The only wait signal is the hourglass reaction on the user's message
(core.wait_clock). A real wait is: the job waiting behind other work or for
the GPU (queue, GPU lock, GPU share, no room), or the model actually loading.
A job that starts right away with the model already loaded is not a wait.

Protocol v1 ``job.wait_timer`` events echo ``channel_hint``; it is used only to
find the turn. Nothing here sends, edits, or deletes a Discord message.
"""

from __future__ import annotations

import contextlib
import contextvars

# The hourglass appears only once a real wait has lasted this long.
GRACE_S = 2.5

_notices: dict[str, "TurnNotices"] = {}
_bot = None


def set_bot(bot) -> None:
    global _bot
    _bot = bot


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
    """The Discord channel named by ``channel_hint``, else the turn origin. Kept for callers."""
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


class TurnNotices:
    """Real-wait state for one Discord turn. Never posts a message."""

    def __init__(self, *, hint: dict | None = None, edit_every: float = 0.0):
        self.hint = dict(hint) if isinstance(hint, dict) else None
        self.closed = False
        self.suppressed = False  # a model call is running right now
        self.real_wait = False  # a real wait began at some point in this turn
        self.waiting = False  # a real wait is going on right now
        self.kinds: set[str] = set()

    @property
    def posted(self):
        return None  # nothing is ever posted

    @property
    def started(self):
        return self.suppressed

    def begin(self, kind: str) -> None:
        if self.closed or self.suppressed:
            return
        self.real_wait = True
        self.waiting = True
        self.kinds.add(kind)
        _tell_clock_began()

    def end(self) -> None:
        """The wait is over (the model call started, the reply went out, or the turn ended)."""
        if self.waiting:
            self.waiting = False
            _tell_clock_ended()

    async def update(self, *, position: int, eta_s=None, channel_hint=None) -> None:
        if isinstance(channel_hint, dict):
            self.hint = dict(channel_hint)
        try:
            pos = int(position or 1)
        except (TypeError, ValueError):
            pos = 1
        if pos > 1:
            self.begin("gpu")

    async def clear(self) -> None:
        self.end()

    async def end_waits(self) -> None:
        self.suppressed = True
        self.end()

    async def close(self) -> None:
        self.closed = True
        self.end()


WaitNotice = TurnNotices  # old name

_current_notice: TurnNotices | None = None
# The turn notice of the task that enqueued a job. The queue worker runs in its
# own task, whose context was copied when the worker started (possibly during an
# earlier turn), so channel lookups can land on the wrong turn. Each job carries
# its own turn notice instead (see local_queue).
_turn_notice: contextvars.ContextVar["TurnNotices | None"] = contextvars.ContextVar(
    "eche_turn_notice", default=None
)
_job_notice: contextvars.ContextVar["TurnNotices | None"] = contextvars.ContextVar(
    "eche_job_notice", default=None
)


def turn_notice():
    """The notice of the turn running in this task (captured when a job is enqueued)."""
    return _turn_notice.get()


@contextlib.contextmanager
def use_notice(notice):
    """Route notes made in this block (the queue worker) to ``notice``."""
    token = _job_notice.set(notice)
    try:
        yield
    finally:
        _job_notice.reset(token)


def current() -> TurnNotices | None:
    return _current_notice


def real_wait_active() -> bool:
    """True while this turn is really waiting (queued behind other work, GPU held, or model loading)."""
    notice = _lookup(None)
    return bool(notice is not None and notice.waiting and not notice.closed)


def _tell_clock_began() -> None:
    try:
        from core.wait_clock import real_wait_began

        real_wait_began()
    except Exception:
        pass


def _tell_clock_ended() -> None:
    try:
        from core.wait_clock import real_wait_ended

        real_wait_ended()
    except Exception:
        pass


def _lookup(channel_hint):
    bound = _job_notice.get()
    if bound is not None:
        return bound
    own = _turn_notice.get()
    if own is not None and not channel_hint:
        return own
    notice = None
    key = _hint_key(channel_hint) or _origin_key()
    if key:
        notice = _notices.get(key)
    if notice is None:
        notice = _current_notice
    return notice


def note_queued(*, position: int, eta_s=None, channel_hint=None, behind: bool | None = None) -> None:
    """The job is waiting in the GPU queue. Only a job behind other work counts."""
    notice = _lookup(channel_hint)
    if notice is None:
        return
    if isinstance(channel_hint, dict):
        notice.hint = dict(channel_hint)
    try:
        pos = max(1, int(position or 1))
    except (TypeError, ValueError):
        pos = 1
    if behind is None:
        behind = pos > 1
    if not behind:
        return
    notice.begin("gpu")


def note_wait_timer(data: dict) -> None:
    """Handle a protocol v1 ``job.wait_timer`` (or ``job.queued``) payload."""
    if not isinstance(data, dict):
        return
    behind = data.get("behind")
    note_queued(
        position=int(data.get("position") or 1),
        eta_s=data.get("eta_s"),
        channel_hint=data.get("channel_hint"),
        behind=bool(behind) if behind is not None else None,
    )


def note_loading(*, channel_hint=None) -> None:
    """The model is actually being loaded (or room is being made for it)."""
    notice = _lookup(channel_hint)
    if notice is None:
        return
    notice.begin("loading")


def note_gpu_wait(*, position: int = 1, channel_hint=None) -> None:
    note_queued(position=position, channel_hint=channel_hint, behind=True)


def note_model_call_started() -> None:
    """The queued function is running: the model is loaded and the call began."""
    note_started()


def note_model_call_finished() -> None:
    """That call is over. A later real wait in the same turn may count again."""
    notice = _lookup(None)
    if notice is not None and not notice.closed:
        notice.suppressed = False


def note_started(*, channel_hint=None) -> None:
    notice = _lookup(channel_hint)
    if notice is None:
        return
    notice.suppressed = True
    notice.end()


async def reply_sent() -> None:
    """Eche's response is out (or failed): the wait is over. Nothing to delete."""
    notice = _lookup(None)
    if notice is None:
        return
    notice.end()


@contextlib.asynccontextmanager
async def watching(*, hint: dict | None = None):
    """Track real waits for this turn."""
    global _current_notice
    from core.turn_origin import current_channel_hint

    bound = hint if hint is not None else current_channel_hint()
    notice = TurnNotices(hint=bound)
    previous = _current_notice
    _current_notice = notice
    token = _turn_notice.set(notice)
    key = _hint_key(bound) or _origin_key()
    previous_keyed = _notices.get(key) if key else None
    if key:
        _notices[key] = notice
    try:
        yield notice
    finally:
        _turn_notice.reset(token)
        _current_notice = previous
        if key:
            if previous_keyed is None:
                _notices.pop(key, None)
            else:
                _notices[key] = previous_keyed
        await notice.close()
