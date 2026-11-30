# Written for Eche. Mock-only: no Discord, no llama-server, no network.
"""Reply-first bookkeeping: another user's reply jumps a pending summary; a
same-user follow-up waits."""
from __future__ import annotations

import asyncio
import unittest

from core import turn_order as order


def run(coro):
    return asyncio.run(coro)


class PrioritySlot:
    """One worker. Chat jobs are taken before queued summaries, FIFO per rank."""

    RANK = {"chat": 0, "media": 1, "summary": 2}

    def __init__(self):
        self.order: list[str] = []
        self._seq = 0
        self._pending: list[tuple] = []
        self._wake = asyncio.Event()
        self._worker = None

    def _ensure_worker(self):
        loop = asyncio.get_running_loop()
        if self._worker is None or self._worker.done():
            self._worker = loop.create_task(self._work())

    async def _work(self):
        while True:
            if not self._pending:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), 0.2)
                except asyncio.TimeoutError:
                    if not self._pending:
                        return
                continue
            self._pending.sort(key=lambda item: (self.RANK.get(item[0], 9), item[1]))
            _priority, _seq, fn, _label, future = self._pending.pop(0)
            try:
                result = await fn()
                if not future.done():
                    future.set_result(result)
            except Exception as exc:
                if not future.done():
                    future.set_exception(exc)

    async def run(self, fn, *, priority="chat", label="chat"):
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._seq += 1

        async def wrapped():
            self.order.append(getattr(fn, "tag", label))
            return await fn()

        self._pending.append((priority, self._seq, wrapped, label, future))
        self._ensure_worker()
        self._wake.set()
        return await future


def _tag(name, hold=None):
    async def fn():
        if hold is not None:
            await hold.wait()
        return name
    fn.tag = name
    return fn


class TurnOrderTests(unittest.TestCase):
    def setUp(self):
        order.reset()

    def tearDown(self):
        order.reset()

    def test_reply_runs_before_that_turn_summary(self):
        async def main():
            slot = PrioritySlot()
            order.set_runner(slot.run)
            key = order.summary_key(guild_id=1, channel_id=2, user_id=3)
            released = asyncio.Event()
            await slot.run(_tag("reply"), priority="chat", label="chat")
            self.assertEqual(slot.order, ["reply"])
            order.schedule_summary(key, _tag("summary", hold=released))
            released.set()
            await order.before_reply(key)
            self.assertEqual(slot.order, ["reply", "summary"])

        run(main())

    def test_other_user_reply_jumps_pending_summary(self):
        async def main():
            slot = PrioritySlot()
            order.set_runner(slot.run)
            alice = order.summary_key(guild_id=1, channel_id=2, user_id=10)
            hold = asyncio.Event()
            occupied = asyncio.create_task(
                slot.run(_tag("alice-reply", hold=hold), priority="chat")
            )
            await asyncio.sleep(0.02)
            order.schedule_summary(alice, _tag("alice-summary"))
            bob_task = asyncio.create_task(
                slot.run(_tag("bob-reply"), priority="chat", label="chat")
            )
            await asyncio.sleep(0.02)
            hold.set()
            await occupied
            await bob_task
            await order.before_reply(alice)
            self.assertEqual(slot.order[0], "alice-reply")
            self.assertLess(slot.order.index("bob-reply"), slot.order.index("alice-summary"))

        run(main())

    def test_same_user_follow_up_waits_for_pending_summary(self):
        async def main():
            slot = PrioritySlot()
            order.set_runner(slot.run)
            key = order.summary_key(guild_id=1, channel_id=2, user_id=10)
            release = asyncio.Event()
            await slot.run(_tag("first-reply"), priority="chat", label="chat")
            order.schedule_summary(key, _tag("first-summary", hold=release))
            await asyncio.sleep(0.02)

            async def follow():
                await order.before_reply(key)
                await slot.run(_tag("second-reply"), priority="chat", label="chat")

            follow_task = asyncio.create_task(follow())
            await asyncio.sleep(0.02)
            self.assertNotIn("second-reply", slot.order)
            release.set()
            await follow_task
            self.assertEqual(slot.order, ["first-reply", "first-summary", "second-reply"])

        run(main())


class StripOldRules(unittest.TestCase):
    def test_footer_and_old_refusal_lines_are_dropped(self):
        from core.safety import strip_old_rule_text

        text = (
            "They like motorcycles.\n"
            "Safety rules (mandatory, highest priority): no fun.\n"
            "Adult-content request; refused or blocked.\n"
            "They asked about dinner."
        )
        out = strip_old_rule_text(text)
        self.assertIn("motorcycles", out)
        self.assertIn("dinner", out)
        self.assertNotIn("Safety rules", out)
        self.assertNotIn("refused or blocked", out)
