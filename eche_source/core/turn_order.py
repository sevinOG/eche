# core/turn_order.py
# Reply first, then memory and summary work, with a per-user barrier.
#
# A Discord turn must read and respond before any summarizer or memory-fold
# LLM call for that turn. Bookkeeping then runs at a lower queue priority.
# A queued reply for another user is taken before a pending summary, because
# there is one local model slot. Before the next reply to a user whose
# summary is still pending or running, that summary is allowed to finish, so
# the follow-up sees the updated memory.

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Awaitable, Callable

JobFn = Callable[[], Awaitable]

_pending: dict[str, list[asyncio.Task]] = defaultdict(list)
# Optional test runner: async (fn, *, priority, label). Production leaves this
# None and the job runs directly (the local model queue still serializes LLM
# calls when the job itself posts).
_runner = None


def reset() -> None:
    """Drop tracked work. Tests call this between cases."""
    global _runner
    _pending.clear()
    _runner = None


def set_runner(runner) -> None:
    """Install a test double for schedule_summary. ``None`` restores production."""
    global _runner
    _runner = runner


def summary_key(*, guild_id=None, channel_id=None, user_id=None) -> str:
    """The barrier is per speaker in a channel, so two people do not block each other."""
    return f"{guild_id if guild_id is not None else '-'}:{channel_id if channel_id is not None else '-'}:{user_id if user_id is not None else '-'}"


def key_from_message(message) -> str:
    return summary_key(
        guild_id=getattr(getattr(message, "guild", None), "id", None),
        channel_id=getattr(getattr(message, "channel", None), "id", None),
        user_id=getattr(getattr(message, "author", None), "id", None),
    )


# A stuck summary (a hung model call, a lock) must not silence this speaker.
# After this long the reply goes ahead; the summary keeps running.
SUMMARY_WAIT_S = 90.0


def _summary_wait_s() -> float:
    import os

    raw = (os.environ.get("ECHE_SUMMARY_WAIT_S") or "").strip()
    try:
        value = float(raw) if raw else SUMMARY_WAIT_S
    except ValueError:
        value = SUMMARY_WAIT_S
    return value if value > 0 else SUMMARY_WAIT_S


async def before_reply(key: str, *, timeout: float | None = None) -> bool:
    """Wait until this speaker's scheduled summaries have finished.

    Returns False when the wait gave up after ``timeout`` seconds. The reply
    then goes ahead and the summary is left running, not cancelled.
    A summary task never waits on itself.
    """
    loop = asyncio.get_running_loop()
    limit = _summary_wait_s() if timeout is None else float(timeout)
    deadline = loop.time() + limit
    me = asyncio.current_task()
    while True:
        tasks = [
            task for task in list(_pending.get(key) or [])
            if not task.done() and task is not me
        ]
        _pending[key] = tasks
        if not tasks:
            return True
        left = deadline - loop.time()
        if left <= 0:
            _note_timeout(key, len(tasks), limit)
            return False
        await asyncio.wait(tasks, timeout=left)


def _note_timeout(key: str, count: int, limit: float) -> None:
    try:
        from core.debuglog import dprint

        dprint(f"[turn_order] summary wait gave up after {limit:.0f}s ({count} pending) for {key}")
    except Exception:
        pass
    try:
        from core.gui_bridge import log as gui_log

        gui_log(
            f"A memory summary took over {limit:.0f}s; replying without waiting for it",
            channel="chat",
        )
    except Exception:
        pass


def schedule_summary(key: str, fn: JobFn) -> asyncio.Task:
    """Run bookkeeping in the background at summary priority. Does not wait."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as exc:
        raise RuntimeError("schedule_summary needs a running event loop") from exc

    async def _run():
        try:
            if _runner is not None:
                await _runner(fn, priority="summary", label="summary")
            else:
                from core import local_queue

                with local_queue.use_priority("summary"):
                    await fn()
        finally:
            bucket = _pending.get(key) or []
            _pending[key] = [task for task in bucket if not task.done() and task is not asyncio.current_task()]

    task = loop.create_task(_run(), name=f"eche-summary:{key}")
    _pending[key].append(task)
    return task
