"""LDS-26: clock reaction while a Discord reply is slow to start. Fake messages only."""

from __future__ import annotations

import asyncio

import pytest

from core import wait_clock as W


class FakeMessage:
    def __init__(self, fail_add=False, add_delay=0.0):
        self.events = []
        self.fail_add = fail_add
        self.add_delay = add_delay

    async def add_reaction(self, emoji):
        if self.add_delay:
            await asyncio.sleep(self.add_delay)
        if self.fail_add:
            raise RuntimeError("Forbidden")
        self.events.append(("add", emoji))

    async def remove_reaction(self, emoji, member):
        self.events.append(("remove", emoji, member))


ME = object()


def run(coro):
    return asyncio.run(coro)


def test_fast_reply_still_gets_the_hourglass_and_loses_it_when_posted():
    msg = FakeMessage()

    async def main():
        async with W.watching(msg, delay=0.05, me=ME) as clock:
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            with W.reply_call():
                W.started()
            clock.posting()
            await clock.posted()
            await asyncio.sleep(0.1)

    run(main())
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]


def test_clock_stays_through_generation_until_the_reply_is_posted():
    # 2026-11-30: the user wants the clock up until the reply is actually posted.
    msg = FakeMessage()

    async def main():
        async with W.watching(msg, delay=0.02, me=ME) as clock:
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.06)  # queue / model load
            assert msg.events == [("add", W.EMOJI)]
            with W.reply_call():
                W.started()  # the model starts: the clock stays
            await asyncio.sleep(0.05)  # generating
            assert msg.events == [("add", W.EMOJI)]
            clock.posting()
            await asyncio.sleep(0.02)  # sending
            assert msg.events == [("add", W.EMOJI)]
            await clock.posted()
            assert msg.events[-1] == ("remove", W.EMOJI, ME)
            await asyncio.sleep(0.05)  # no clock comes back

    run(main())
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]


@pytest.mark.parametrize("ending", ["error", "cancel", "fallback"])
def test_clock_is_removed_however_the_turn_ends(ending):
    msg = FakeMessage()

    async def turn():
        async with W.watching(msg, delay=0.01, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.05)
            if ending == "error":
                raise ValueError("boom")
            if ending == "cancel":
                await asyncio.sleep(10)
            # fallback: the turn just ends without the reply ever starting

    async def main():
        task = asyncio.create_task(turn())
        if ending == "cancel":
            await asyncio.sleep(0.08)
            task.cancel()
        try:
            await task
        except (ValueError, asyncio.CancelledError):
            pass

    run(main())
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]


def test_side_calls_do_not_count_as_the_reply():
    msg = FakeMessage()

    async def main():
        async with W.watching(msg, delay=0.02, me=ME) as clock:
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            with W.reply_call():
                with W.side_call():
                    W.started()  # summarizer condensing memory
                    await asyncio.sleep(0.05)
                assert not clock.started
                assert msg.events == [("add", W.EMOJI)]
                W.started()

    run(main())
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]


def test_calls_outside_the_reply_mark_are_ignored():
    msg = FakeMessage()

    async def main():
        async with W.watching(msg, delay=0.02, me=ME) as clock:
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            W.started()
            assert not clock.started

    run(main())


def test_reply_starting_while_the_add_is_in_flight_still_removes():
    msg = FakeMessage(add_delay=0.05)

    async def main():
        async with W.watching(msg, delay=0.01, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.03)  # add_reaction is in flight
            with W.reply_call():
                W.started()
            await asyncio.sleep(0.1)

    run(main())
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]


def test_add_failure_is_swallowed():
    msg = FakeMessage(fail_add=True)

    async def main():
        async with W.watching(msg, delay=0.0, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.02)

    run(main())
    assert msg.events == []


def test_queue_job_start_removes_the_clock(tmp_path):
    """The queue worker runs the job in its own task; the clock still goes when the job starts."""
    from core.runtime.residency import GIB
    from tests.test_local_queue_llamacpp import World

    world = World(tmp_path)
    msg = FakeMessage()
    seen = {}

    async def fn():
        seen["events_at_start"] = list(msg.events)
        await asyncio.sleep(0.01)
        return "ok"

    async def main():
        async with W.watching(msg, delay=0.0, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.02)
            with W.reply_call():
                return await world.queue.run(
                    "m", fn, base="b", engine="llamacpp", chat=world.handle("chat"), footprint_bytes=GIB,
                )

    assert run(main()) == "ok"
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]


def test_send_reply_marks_responding():
    from cogs.events import on_message as om

    class Msg(FakeMessage):
        async def reply(self, content, **_k):
            self.events.append(("reply", content))

    msg = Msg()

    async def main():
        async with W.watching(msg, delay=0.0, me=ME) as clock:
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.02)
            try:
                await om._send_reply(msg, "hi")
            except Exception:
                pass
            assert clock.started

    run(main())
    assert ("add", W.EMOJI) in msg.events
    assert msg.events[-1][0] in ("remove", "reply")
    assert ("remove", W.EMOJI, ME) in msg.events


@pytest.mark.parametrize("fails", [False, True])
def test_send_reply_removes_the_clock_after_posting(fails):
    from types import SimpleNamespace

    from cogs.events import on_message as om

    msg = FakeMessage()
    order = []

    async def send(content, **_k):
        order.append(("send-start", list(msg.events)))
        await asyncio.sleep(0.02)
        if fails:
            raise RuntimeError("discord down")
        order.append(("sent", list(msg.events)))
        return SimpleNamespace(id=1)

    msg.channel = SimpleNamespace(id=3, send=send)
    msg.author = SimpleNamespace(id=1, display_name="ana")
    msg.guild = SimpleNamespace(id=2)
    msg.to_reference = lambda **_k: None

    async def main():
        async with W.watching(msg, delay=0.01, me=ME):
            W.real_wait_began()  # a real wait (queue/model load) gates the hourglass
            await asyncio.sleep(0.05)  # slow generation: the clock is up
            try:
                await om._send_reply(msg, "hello there")
            except RuntimeError:
                pass
            assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]

    run(main())
    # Still up while the message was being sent; gone right after.
    assert order[0] == ("send-start", [("add", W.EMOJI)])
    if not fails:
        assert order[1] == ("sent", [("add", W.EMOJI)])
    assert msg.events == [("add", W.EMOJI), ("remove", W.EMOJI, ME)]
