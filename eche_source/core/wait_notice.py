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
# Only post the notice when the wait has lasted this long. A job that starts
# right away (model already loaded) never shows it.
GRACE_S = 2.5
DISMISS_DENIED = "Only the person who asked, or the bot owner, can dismiss this."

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


def _requester_id():
    """Discord user id of whoever started this turn, if known."""
    try:
        from core.turn_origin import current

        origin = current()
    except Exception:
        return None
    message = getattr(origin, "message", None) if origin is not None else None
    author = getattr(message, "author", None) if message is not None else None
    uid = getattr(author, "id", None)
    try:
        return int(uid) if uid is not None else None
    except (TypeError, ValueError):
        return None


def _owner_ids(interaction=None) -> set[int]:
    ids: set[int] = set()
    try:
        from core.admin_tools import configured_owner_ids

        ids.update(int(x) for x in (configured_owner_ids() or []) if x)
    except Exception:
        pass
    client = getattr(interaction, "client", None)
    for attr in ("owner_id",):
        value = getattr(client, attr, None)
        if value:
            try:
                ids.add(int(value))
            except (TypeError, ValueError):
                pass
    owners = getattr(client, "owner_ids", None)
    for value in owners or ():
        try:
            ids.add(int(value))
        except (TypeError, ValueError):
            pass
    return ids


def make_dismiss_view(notice: "WaitNotice"):
    """A Dismiss button. Only the requester (or the bot owner) may use it."""
    try:
        import discord
    except Exception:
        return None

    class DismissView(discord.ui.View):
        def __init__(self):
            super().__init__(timeout=None)
            self.notice = notice

        @discord.ui.button(label="Dismiss", style=discord.ButtonStyle.secondary)
        async def dismiss(self, interaction: discord.Interaction, button: discord.ui.Button):
            uid = getattr(getattr(interaction, "user", None), "id", None)
            try:
                uid = int(uid) if uid is not None else None
            except (TypeError, ValueError):
                uid = None
            requester = self.notice.requester_id
            allowed = uid is not None and (
                (requester is not None and uid == requester) or uid in _owner_ids(interaction)
            )
            if not allowed:
                try:
                    await interaction.response.send_message(DISMISS_DENIED, ephemeral=True)
                except Exception as exc:
                    _dprint(f"[wait-notice] dismiss deny failed: {type(exc).__name__}")
                return
            await self.notice.dismiss()
            try:
                if not interaction.response.is_done():
                    await interaction.response.defer()
            except Exception:
                pass

    try:
        return DismissView()
    except Exception as exc:
        _dprint(f"[wait-notice] view failed: {type(exc).__name__}")
        return None


class _Target:
    """The originating text channel."""

    def __init__(self, hint: dict | None):
        self.hint = hint

    async def send(self, text: str, view):
        channel = resolve_channel(self.hint)
        send = getattr(channel, "send", None) if channel is not None else None
        if send is None:
            return None
        if view is not None:
            try:
                return await asyncio.wait_for(send(text, view=view), _POST_TIMEOUT_S)
            except TypeError:
                pass
        return await asyncio.wait_for(send(text), _POST_TIMEOUT_S)


class NoticeSlot:
    """One notice (GPU queue or model loading) for one turn. Posted at most once."""

    def __init__(self, turn: "TurnNotices", kind: str):
        self.turn = turn
        self.kind = kind
        self.posted = None
        self.posted_once = False
        self.dismissed = False
        self.active = False
        self.text = ""
        self.last_text = ""
        self.last_edit = 0.0
        self.grace_task: asyncio.Task | None = None
        self.lock = asyncio.Lock()

    @property
    def requester_id(self):
        return self.turn.requester_id

    def arm(self, text: str) -> None:
        self.text = text
        if self.turn.closed or self.dismissed or self.posted_once:
            if self.posted is not None and not self.turn.closed:
                self._schedule_edit()
            return
        self.active = True
        self.turn.real_wait = True
        _tell_clock()
        if self.grace_task is not None and not self.grace_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.grace_task = loop.create_task(self._after_grace())

    def _schedule_edit(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.turn.work.append(loop.create_task(self.edit_now()))

    async def _after_grace(self) -> None:
        try:
            await asyncio.sleep(max(0.0, float(self.turn.grace_s)))
        except asyncio.CancelledError:
            return
        if self.turn.closed or self.dismissed or not self.active or self.posted_once:
            return
        await self.post_now()

    def cancel_grace(self) -> None:
        task = self.grace_task
        self.grace_task = None
        if task is not None and not task.done():
            task.cancel()

    async def post_now(self) -> None:
        async with self.lock:
            if self.turn.closed or self.dismissed or self.posted_once or self.posted is not None:
                return
            if not self.active:
                return
            view = make_dismiss_view(self)
            self.posted_once = True  # even if the send fails, never try twice in a loop
            try:
                self.posted = await self.turn.target.send(self.text, view)
            except Exception as exc:
                _dprint(f"[wait-notice] post failed: {type(exc).__name__}")
                self.posted = None
                return
            self.last_text = self.text
            self.last_edit = time.monotonic()
            if self.turn.closed or not self.active:
                posted, self.posted = self.posted, None
                await _take_down(posted)

    async def edit_now(self) -> None:
        async with self.lock:
            if self.posted is None or self.text == self.last_text:
                return
            now = time.monotonic()
            if self.turn.edit_every and (now - self.last_edit) < self.turn.edit_every:
                return
            edit = getattr(self.posted, "edit", None)
            if edit is None:
                return
            try:
                await asyncio.wait_for(edit(content=self.text), _POST_TIMEOUT_S)
            except Exception as exc:
                _dprint(f"[wait-notice] edit failed: {type(exc).__name__}")
                return
            self.last_text = self.text
            self.last_edit = time.monotonic()

    async def take_down(self) -> None:
        self.active = False
        self.cancel_grace()
        async with self.lock:
            posted, self.posted = self.posted, None
        await _take_down(posted)

    async def dismiss(self) -> None:
        self.dismissed = True
        await self.take_down()


async def _take_down(posted) -> None:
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


def gpu_text(position: int) -> str:
    pos = max(1, int(position or 1))
    return f"Waiting for GPU (#{pos} in queue)."


def loading_text() -> str:
    return "Loading model..."


class TurnNotices:
    """Both notices for one Discord turn."""

    def __init__(self, *, hint: dict | None = None, edit_every: float = EDIT_EVERY_S):
        self.hint = dict(hint) if isinstance(hint, dict) else None
        self.edit_every = max(0.0, float(edit_every))
        self.grace_s = GRACE_S
        self.requester_id = _requester_id()
        self.target = _Target(self.hint)
        self.gpu = NoticeSlot(self, "gpu")
        self.loading = NoticeSlot(self, "loading")
        self.closed = False
        self.suppressed = False  # a model call is running right now
        self.real_wait = False
        self.work: list[asyncio.Task] = []

    # Back-compat for older callers/tests that treated the turn as one notice.
    @property
    def posted(self):
        return self.gpu.posted or self.loading.posted

    @property
    def started(self):
        return self.suppressed

    async def update(self, *, position: int, eta_s=None, channel_hint=None) -> None:
        """Direct update of the GPU notice (posts now, no grace)."""
        if isinstance(channel_hint, dict):
            self.hint = dict(channel_hint)
            self.target.hint = self.hint
        self.gpu.text = gpu_text(position)
        self.gpu.active = True
        if self.gpu.posted is None:
            await self.gpu.post_now()
        else:
            await self.gpu.edit_now()

    async def clear(self) -> None:
        await self.end_waits()

    async def end_waits(self) -> None:
        """The model call started: both notices come down."""
        self.suppressed = True
        me = asyncio.current_task()
        pending = [t for t in self.work if not t.done() and t is not me]
        if pending:
            await asyncio.wait(pending, timeout=_POST_TIMEOUT_S)
        await self.gpu.take_down()
        await self.loading.take_down()

    async def close(self) -> None:
        self.closed = True
        await self.end_waits()


WaitNotice = TurnNotices  # old name

_current_notice: TurnNotices | None = None


def current() -> TurnNotices | None:
    return _current_notice


def real_wait_active() -> bool:
    """True once this turn really waited (queued behind other work, or a model load)."""
    notice = _lookup(None)
    return bool(notice is not None and notice.real_wait and not notice.closed)


def _tell_clock() -> None:
    try:
        from core.wait_clock import real_wait_began

        real_wait_began()
    except Exception:
        pass


async def _notice_clear(notice: TurnNotices) -> None:
    await notice.end_waits()


def _lookup(channel_hint):
    notice = None
    key = _hint_key(channel_hint) or _origin_key()
    if key:
        notice = _notices.get(key)
    if notice is None:
        notice = _current_notice
    return notice


def note_queued(*, position: int, eta_s=None, channel_hint=None, behind: bool | None = None) -> None:
    """The job is waiting in the GPU queue. Only a job behind other work shows "Waiting for GPU"."""
    notice = _lookup(channel_hint)
    if notice is None:
        return
    if isinstance(channel_hint, dict):
        notice.hint = dict(channel_hint)
        notice.target.hint = notice.hint
    pos = max(1, int(position or 1))
    if behind is None:
        behind = pos > 1
    if not behind:
        return
    notice.gpu.arm(gpu_text(pos))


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
    # Queue wait is over once loading starts.
    if notice.gpu.active or notice.gpu.posted is not None:
        try:
            notice.work.append(asyncio.get_running_loop().create_task(notice.gpu.take_down()))
        except RuntimeError:
            pass
    notice.loading.arm(loading_text())


def note_gpu_wait(*, position: int = 1, channel_hint=None) -> None:
    note_queued(position=position, channel_hint=channel_hint, behind=True)


def note_model_call_started() -> None:
    """The queued function is running: the model is loaded and the call began."""
    note_started()


def note_model_call_finished() -> None:
    """That call is over. A later real wait in the same turn may show again,
    but a notice already shown once is not shown again."""
    notice = _lookup(None)
    if notice is not None and not notice.closed:
        notice.suppressed = False


def note_started(*, channel_hint=None) -> None:
    notice = _lookup(channel_hint)
    if notice is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    notice.work.append(loop.create_task(_notice_clear(notice)))


async def reply_sent() -> None:
    """Eche's response is out (or failed): delete both notices for this request.

    Safe when a notice was already dismissed or deleted (NotFound is ignored)."""
    notice = _lookup(None)
    if notice is None:
        return
    try:
        await notice.end_waits()
    except Exception as exc:
        _dprint(f"[wait-notice] cleanup failed: {type(exc).__name__}")


@contextlib.asynccontextmanager
async def watching(*, hint: dict | None = None):
    """Show wait notices for this turn. Always cleared when the block ends."""
    global _current_notice
    from core.turn_origin import current_channel_hint

    bound = hint if hint is not None else current_channel_hint()
    notice = TurnNotices(hint=bound)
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
