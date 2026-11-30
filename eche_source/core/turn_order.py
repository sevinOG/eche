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


async def before_reply(key: str) -> None:
    """Wait until this speaker's scheduled summaries have finished."""
    while True:
        tasks = [task for task in list(_pending.get(key) or []) if not task.done()]
        _pending[key] = tasks
        if not tasks:
            return
        await asyncio.wait(tasks)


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
