"""No duplicate or stuck clock reactions. Fake messages only.

Live 2026-11-30: clock reactions stayed on messages after the reply was
posted. One clock per message, shared between turns; a failed remove is
tried again; a remove never passes member=None; an interrupted add is
taken back.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from core import wait_clock as W


class FakeMessage:
    def __init__(self, mid=1, guild_me=None, fail_removes=0, add_delay=0.0):
        self.id = mid
        self.events = []
        self.fail_removes = fail_removes
        self.add_delay = add_delay
        self.guild = SimpleNamespace(me=guild_me) if guild_me is not None else None

    async def add_reaction(self, emoji):
        if self.add_delay:
            await asyncio.sleep(self.add_delay)
        self.events.append(("add", emoji))

    async def remove_reaction(self, emoji, member):
        if member is None:
            raise AttributeError("'NoneType' object has no attribute 'id'")
        if self.fail_removes:
            self.fail_removes -= 1
            raise RuntimeError("HTTP 500")
        self.events.append(("remove", emoji, member))

    def shown(self):
        count = 0
        for event in self.events:
            count += 1 if event[0] == "add" else -1
        return count


ME = object()


def setup_function(_fn):
    W._SHOWN.clear()


def test_two_turns_on_one_message_share_one_clock():
    msg = FakeMessage()

    async def main():
        async with W.watching(msg, delay=0.01, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            async with W.watching(msg, delay=0.01, me=ME):
                W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
                await asyncio.sleep(0.05)
                assert [e[0] for e in msg.events] == ["add"]
            assert msg.shown() == 1  # the outer turn still waits
        assert msg.shown() == 0

    asyncio.run(main())
    assert [e[0] for e in msg.events] == ["add", "remove"]
    assert W._SHOWN == {}


def test_failed_remove_is_retried(monkeypatch):
    monkeypatch.setattr(W, "_REMOVE_RETRY_S", 0.0)
    msg = FakeMessage(fail_removes=1)

    async def main():
        async with W.watching(msg, delay=0.01, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.05)

    asyncio.run(main())
    assert msg.shown() == 0


def test_no_me_falls_back_to_the_guild_member():
    bot_member = object()
    msg = FakeMessage(guild_me=bot_member)

    async def main():
        async with W.watching(msg, delay=0.01, me=None):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.05)

    asyncio.run(main())
    assert msg.events[-1] == ("remove", W.EMOJI, bot_member)


def test_no_me_and_no_guild_uses_clear_reaction():
    msg = FakeMessage()
    cleared = []

    async def clear_reaction(emoji):
        cleared.append(emoji)

    msg.clear_reaction = clear_reaction

    async def main():
        async with W.watching(msg, delay=0.01, me=None):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.05)

    asyncio.run(main())
    assert cleared == [W.EMOJI]


def test_interrupted_add_is_taken_back():
    msg = FakeMessage()

    async def main():
        clock = W.WaitClock(msg, delay=0.0, me=ME)
        task = asyncio.get_running_loop().create_task(clock._add())
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await clock.close()

    msg.add_delay = 0.05
    asyncio.run(main())
    assert [e[0] for e in msg.events][-1:] == ["remove"]
    assert W._SHOWN == {}


def test_reply_posted_removes_the_clock_once():
    msg = FakeMessage()

    async def main():
        async with W.watching(msg, delay=0.01, me=ME) as clock:
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.05)
            clock.posting()
            await clock.posted()
            clock.posting()
            await clock.posted()  # a second chunk or post
        await asyncio.sleep(0.02)

    asyncio.run(main())
    assert [e[0] for e in msg.events] == ["add", "remove"]
