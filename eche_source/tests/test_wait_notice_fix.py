"""Hourglass-only wait signal: Eche posts no wait message at all (no "Loading
model...", no "Waiting for GPU (#N in queue)", no Dismiss button). The only
signal is the hourglass reaction, added only when a real wait (queued behind
other work, GPU held elsewhere, or the model loading) has lasted 2.5 s, and
removed when the reply posts or the turn ends.
Fakes only: no Discord, no llama-server, no network."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core import wait_clock as W
from core import wait_notice as notices
from core.turn_origin import bind_message, bind_hosted
from tests.test_local_queue import FakeOllama, job, make_queue
from tests.test_local_queue_llamacpp import World, _ok


def run(coro):
    return asyncio.run(coro)


class Channel:
    def __init__(self, cid=77):
        self.id = cid
        self.sent = []

    async def send(self, text, **kw):
        self.sent.append(text)
        return SimpleNamespace(content=text)


class Message:
    def __init__(self, channel):
        self.channel = channel
        self.id = 9
        self.guild = None
        self.author = SimpleNamespace(id=111)
        self.reactions = []

    async def add_reaction(self, emoji):
        self.reactions.append(("add", emoji))

    async def remove_reaction(self, emoji, member):
        self.reactions.append(("remove", emoji))


def test_no_dismiss_button_or_notice_text_left():
    import inspect

    src = inspect.getsource(notices)
    for gone in ("Dismiss", "Loading model", "Waiting for GPU", "import discord"):
        assert gone not in src


def test_grace_is_two_and_a_half_seconds():
    assert W.DELAY_S == 2.5
    assert notices.GRACE_S == 2.5


# --- plain queue (Ollama fakes) -------------------------------------------

def test_loaded_model_idle_queue_posts_no_message_shows_hourglass_and_turn_is_not_delayed():
    fake = FakeOllama(loaded={"m": 4})
    ch = Channel()
    msg = Message(ch)

    async def main():
        q = make_queue(fake)
        with bind_message(msg):
            start = asyncio.get_running_loop().time()
            async with W.watching(msg, delay=0.01, me=object()):
                order = []
                for i in range(3):
                    await q.run("m", job(fake, order, "m", str(i)), base="b")
                    await asyncio.sleep(0.05)
                assert not notices.current().real_wait
        return asyncio.get_running_loop().time() - start

    elapsed = run(main())
    assert ch.sent == []
    # Every message Eche works on gets the hourglass, loaded model or not,
    # and it goes when the turn ends.
    assert msg.reactions == [("add", "⏳"), ("remove", "⏳")]
    assert elapsed < 3.0


def test_queued_behind_other_work_posts_no_message_but_marks_real_wait():
    """Two Discord turns: the second waits behind the first and is a real wait."""
    fake = FakeOllama(loaded={"m": 4})
    ch1, ch2 = Channel(), Channel()
    msg1, msg2 = Message(ch1), Message(ch2)
    seen = {}

    async def turn_one(gate, order):
        with bind_message(msg1):
            async with notices.watching():
                await fake_q.run("m", job(fake, order, "m", "1", gate), base="b")

    async def turn_two(order):
        with bind_message(msg2):
            async with notices.watching() as turn:
                await fake_q.run("m", job(fake, order, "m", "2"), base="b")
                seen["real"] = turn.real_wait

    async def main():
        global fake_q
        fake_q = make_queue(fake)
        gate = asyncio.Event()
        order = []
        first = asyncio.create_task(turn_one(gate, order))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(turn_two(order))
        await asyncio.sleep(0.3)
        gate.set()
        await first
        await second

    run(main())
    assert seen["real"]
    assert ch1.sent == [] and ch2.sent == []


def test_queue_position_one_alone_is_not_a_wait():
    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                notices.note_queued(position=1)
                notices.note_wait_timer({"position": 1})
                assert not turn.real_wait
                notices.note_wait_timer({"position": 1, "behind": True})  # GPU held elsewhere
                assert turn.real_wait

    run(main())
    assert ch.sent == []


def test_wait_timer_with_channel_hint_posts_nothing():
    channel = Channel(cid=555)
    bot = SimpleNamespace(get_channel=lambda cid: channel if cid == 555 else None)

    async def main():
        with bind_hosted(discord_channel_id=555, discord_message_id=9, bot=bot):
            async with notices.watching() as notice:
                notices.note_wait_timer({"position": 3, "channel_hint": {"channel_id": "555"}})
                await notice.update(position=2)
                await asyncio.sleep(0.02)
                assert notice.real_wait

    run(main())
    assert channel.sent == []


# --- llama.cpp residency ----------------------------------------------------

def _llama_turn(world, handle, *, delay=0.01, hold=0.15):
    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with W.watching(msg, delay=delay, me=object()):
                await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)
                await asyncio.sleep(hold)
                during = list(ch.sent)
        return ch, msg, during

    return run(main())


def test_llamacpp_already_loaded_including_cpu_moe_spillover_posts_no_message(tmp_path):
    world = World(tmp_path)
    world.popen.add(stdout=b"load_tensors: offloaded 20/37 layers to GPU\nassigned to CPU (n-cpu-moe 17)\n", alive=True)
    handle = world.handle()

    async def first():
        await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)

    run(first())
    live = world.manager.live("chat")
    assert live is not None and not live.loading
    launches = len(world.popen.calls)
    for _ in range(3):
        ch, msg, during = _llama_turn(world, handle)
        assert during == []
        assert msg.reactions == [("add", "⏳"), ("remove", "⏳")]
    assert len(world.popen.calls) == launches  # no reload between messages
    assert world.stops == []


def test_llamacpp_loading_marks_real_wait_and_posts_no_message(tmp_path):
    world = World(tmp_path)
    handle = world.handle()
    ch = Channel()
    msg = Message(ch)
    seen = {}

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)
                seen["kinds"] = set(turn.kinds)

    run(main())
    assert "loading" in seen["kinds"]
    assert ch.sent == []


def test_reload_after_server_died_marks_loading_again(tmp_path):
    world = World(tmp_path)
    handle = world.handle()
    run(world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024))
    world.manager.live("chat").proc.returncode = 1  # the server exited between messages
    ch = Channel()
    msg = Message(ch)
    seen = {}

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)
                seen["kinds"] = set(turn.kinds)

    run(main())
    assert "loading" in seen["kinds"]
    assert len(world.popen.calls) == 2


# --- hourglass --------------------------------------------------------------

def test_hourglass_emoji_and_gating():
    assert W.EMOJI == "\u23f3"

    async def main():
        fast = Message(Channel())
        async with W.watching(fast, delay=0.01, me=object()):
            # Shown as soon as Eche starts working, even with the model loaded.
            assert fast.reactions == [("add", "⏳")]
            await asyncio.sleep(0.05)
        assert fast.reactions == [("add", "⏳"), ("remove", "⏳")]

        slow = Message(Channel())
        async with W.watching(slow, delay=0.01, me=object()) as clock:
            W.real_wait_began()
            await asyncio.sleep(0.05)
            assert slow.reactions == [("add", "\u23f3")]
            await clock.posted()
        assert slow.reactions[-1][0] == "remove"

    run(main())


def test_hourglass_shown_from_the_start_even_when_a_short_wait_ends_early():
    msg = Message(Channel())

    async def main():
        async with W.watching(msg, delay=0.1, me=object()):
            W.real_wait_began()
            await asyncio.sleep(0.02)
            W.real_wait_ended()  # model call started: hourglass stays until the reply
            await asyncio.sleep(0.15)
            assert msg.reactions == [("add", "⏳")]
        assert msg.reactions == [("add", "⏳"), ("remove", "⏳")]

    run(main())


def test_hourglass_shown_stays_until_reply_after_wait_ends():
    msg = Message(Channel())

    async def main():
        async with W.watching(msg, delay=0.01, me=object()) as clock:
            W.real_wait_began()
            await asyncio.sleep(0.05)
            assert msg.reactions == [("add", "\u23f3")]
            W.real_wait_ended()  # generation started: hourglass stays
            await asyncio.sleep(0.02)
            assert msg.reactions == [("add", "\u23f3")]
            await clock.posted()
            assert msg.reactions[-1] == ("remove", "\u23f3")

    run(main())


def test_hourglass_removed_when_turn_ends_with_error():
    msg = Message(Channel())

    async def main():
        with pytest.raises(RuntimeError):
            async with W.watching(msg, delay=0.01, me=object()):
                notices.note_loading()
                await asyncio.sleep(0.05)
                assert msg.reactions == [("add", "\u23f3")]
                raise RuntimeError("boom")

    run(main())
    assert msg.reactions == [("add", "\u23f3"), ("remove", "\u23f3")]


def test_reply_sent_posts_and_deletes_nothing():
    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with notices.watching():
                notices.note_queued(position=2, behind=True)
                notices.note_loading()
                await notices.reply_sent()
                await notices.reply_sent()

    run(main())
    assert ch.sent == []
