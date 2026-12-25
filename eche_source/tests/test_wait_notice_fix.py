"""Wait-notice fixes: once per request, only on a real wait, split GPU/loading
notices, requester-only Dismiss, hourglass reaction, cleanup after the reply.
Fakes only: no Discord, no llama-server, no network."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import discord
import pytest

from core import wait_clock as W
from core import wait_notice as notices
from core.turn_origin import bind_message
from tests.test_local_queue import FakeOllama, job, make_queue
from tests.test_local_queue_llamacpp import World, _ok

REQUESTER = 111
OTHER = 222
OWNER = 333


def run(coro):
    return asyncio.run(coro)


class Sent:
    def __init__(self, text, view):
        self.content = text
        self.view = view
        self.edits = []
        self.deleted = False
        self.delete_calls = 0

    async def edit(self, content=None, **_kw):
        self.content = content
        self.edits.append(content)

    async def delete(self):
        self.delete_calls += 1
        if self.deleted:
            raise discord.NotFound.__new__(discord.NotFound)
        self.deleted = True


class Channel:
    def __init__(self, cid=77):
        self.id = cid
        self.sent = []

    async def send(self, text, **kw):
        msg = Sent(text, kw.get("view"))
        self.sent.append(msg)
        return msg


class Message:
    def __init__(self, channel, author=REQUESTER):
        self.channel = channel
        self.id = 9
        self.guild = None
        self.author = SimpleNamespace(id=author)
        self.reactions = []

    async def add_reaction(self, emoji):
        self.reactions.append(("add", emoji))

    async def remove_reaction(self, emoji, member):
        self.reactions.append(("remove", emoji))


class Response:
    def __init__(self):
        self.messages = []
        self._done = False

    def is_done(self):
        return self._done

    async def send_message(self, text, ephemeral=False):
        self._done = True
        self.messages.append((text, ephemeral))

    async def defer(self):
        self._done = True


def interaction(uid):
    return SimpleNamespace(user=SimpleNamespace(id=uid), response=Response(), client=None)


async def press_dismiss(sent, uid):
    view = sent.view
    button = view.children[0]
    inter = interaction(uid)
    await button.callback(inter)
    return inter


def visible(channel):
    return [m for m in channel.sent if not m.deleted]


# --- plain queue (Ollama fakes) -------------------------------------------

def test_loaded_model_idle_queue_shows_no_notice_and_turn_is_not_delayed():
    fake = FakeOllama(loaded={"m": 4})
    ch = Channel()
    msg = Message(ch)

    async def main():
        q = make_queue(fake)
        with bind_message(msg):
            start = asyncio.get_running_loop().time()
            async with notices.watching() as turn:
                turn.grace_s = 0.05
                order = []
                for i in range(3):
                    await q.run("m", job(fake, order, "m", str(i)), base="b")
                    await asyncio.sleep(0.1)
                assert ch.sent == []
                assert not turn.real_wait
            return asyncio.get_running_loop().time() - start

    elapsed = run(main())
    assert elapsed < 3.0  # the old clear() waited out a 5 s self-deadlock


def test_queued_behind_other_work_posts_gpu_notice_once_with_position():
    fake = FakeOllama(loaded={"m": 4})
    ch = Channel()
    msg = Message(ch)

    async def main():
        q = make_queue(fake)
        with bind_message(msg):
            async with notices.watching() as turn:
                turn.grace_s = 0.05
                turn.edit_every = 0.0
                gate = asyncio.Event()
                order = []
                first = asyncio.create_task(q.run("m", job(fake, order, "m", "1", gate), base="b"))
                await asyncio.sleep(0.02)
                second = asyncio.create_task(q.run("m", job(fake, order, "m", "2"), base="b"))
                await asyncio.sleep(0.6)  # several queue polls / heartbeats
                assert len(ch.sent) == 1
                assert ch.sent[0].content.startswith("Waiting for GPU (#2 in queue)")
                assert turn.real_wait
                gate.set()
                await first
                await second
                await asyncio.sleep(0.05)
                assert len(ch.sent) == 1
                assert ch.sent[0].deleted

    run(main())


def test_position_change_edits_in_place():
    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                turn.edit_every = 0.0
                notices.note_queued(position=3, behind=True)
                await asyncio.sleep(0.01)
                turn.gpu.grace_s = 0
                await asyncio.sleep(notices.GRACE_S + 0.1)
                notices.note_queued(position=2, behind=True)
                await asyncio.sleep(0.05)
                assert len(ch.sent) == 1
                assert ch.sent[0].edits and "#2 in queue" in ch.sent[0].content

    run(main())


# --- llama.cpp residency ----------------------------------------------------

def _llama_turn(world, handle, *, grace=0.05, hold=0.15):
    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with W.watching(msg, delay=0.01, me=object()):
                turn = notices.current()
                turn.grace_s = grace
                await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)
                await asyncio.sleep(hold)
                during = [m.content for m in ch.sent]
        return ch, msg, during

    return run(main())


def test_llamacpp_already_loaded_including_cpu_moe_spillover_shows_nothing(tmp_path):
    world = World(tmp_path)
    world.popen.add(stdout=b"load_tensors: offloaded 20/37 layers to GPU\nassigned to CPU (n-cpu-moe 17)\n", alive=True)
    handle = world.handle()

    async def first():
        await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)

    run(first())
    live = world.manager.live("chat")
    assert live is not None and not live.loading  # spillover server is resident and serving
    launches = len(world.popen.calls)
    ch, msg, during = _llama_turn(world, handle)
    assert len(world.popen.calls) == launches  # no reload
    assert during == []
    assert msg.reactions == []


def test_llamacpp_loading_shows_loading_notice_once(tmp_path):
    world = World(tmp_path)
    handle = world.handle()
    ch = Channel()
    msg = Message(ch)

    async def slow_ok():
        await asyncio.sleep(0.0)
        return "ok"

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                turn.grace_s = 0.0
                # Make the load itself take longer than the grace period.
                real = world.manager.live

                async def fn():
                    await asyncio.sleep(0.1)
                    return "ok"

                await world.queue.run("m", fn, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)
                await asyncio.sleep(0.05)
                return [m.content for m in ch.sent]

    contents = run(main())
    assert contents == ["Loading model..."]


# --- dismiss ----------------------------------------------------------------

def test_dismiss_only_requester_or_owner(monkeypatch):
    from core import admin_tools

    monkeypatch.setattr(admin_tools, "configured_owner_ids", lambda: [OWNER])
    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                turn.grace_s = 0.0
                notices.note_queued(position=2, behind=True)
                await asyncio.sleep(0.05)
                sent = ch.sent[0]
                assert sent.view is not None
                inter = await press_dismiss(sent, OTHER)
                assert not sent.deleted
                assert inter.response.messages and inter.response.messages[0][1] is True
                assert "Only the person who asked" in inter.response.messages[0][0]
                await press_dismiss(sent, REQUESTER)
                assert sent.deleted
                # dismissed: not posted again this turn
                notices.note_queued(position=3, behind=True)
                await asyncio.sleep(0.05)
                assert len(ch.sent) == 1

        ch2 = Channel()
        with bind_message(Message(ch2)):
            async with notices.watching() as turn:
                turn.grace_s = 0.0
                notices.note_loading()
                await asyncio.sleep(0.05)
                assert ch2.sent[0].content == "Loading model..."
                await press_dismiss(ch2.sent[0], OWNER)
                assert ch2.sent[0].deleted

    run(main())


# --- hourglass --------------------------------------------------------------

def test_hourglass_emoji_and_gating():
    assert W.EMOJI == "\u23f3"

    async def main():
        fast = Message(Channel())
        async with W.watching(fast, delay=0.01, me=object()):
            await asyncio.sleep(0.05)  # slow reply, but model loaded and not queued
        assert fast.reactions == []

        slow = Message(Channel())
        async with W.watching(slow, delay=0.01, me=object()) as clock:
            W.real_wait_began()
            await asyncio.sleep(0.05)
            assert slow.reactions == [("add", "\u23f3")]
            await clock.posted()
        assert slow.reactions[-1][0] == "remove"

    run(main())


# --- cleanup once the reply is sent ----------------------------------------

def test_reply_sent_deletes_notices_even_if_already_dismissed():
    from cogs.events import on_message as om

    ch = Channel()
    msg = Message(ch)

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                turn.grace_s = 0.0
                notices.note_queued(position=2, behind=True)
                notices.note_loading()
                # loading takes the GPU notice down; post the GPU one first instead
                await asyncio.sleep(0.05)
        # fresh turn: both visible
        ch2 = Channel()
        msg2 = Message(ch2)
        async with W.watching(msg2, delay=0.01, me=object()):
            turn = notices.current()
            turn.grace_s = 0.0
            notices.note_queued(position=2, behind=True)
            await asyncio.sleep(0.05)
            gpu = ch2.sent[0]
            await press_dismiss(gpu, REQUESTER)  # user already dismissed it
            notices.note_loading()
            await asyncio.sleep(0.05)
            assert len(ch2.sent) == 2
            await notices.reply_sent()
            assert all(m.deleted for m in ch2.sent)
            await notices.reply_sent()  # idempotent, tolerates NotFound

    run(main())


def test_turn_end_after_error_deletes_notices():
    ch = Channel()
    msg = Message(ch)

    async def main():
        with pytest.raises(RuntimeError):
            async with W.watching(msg, delay=0.01, me=object()):
                turn = notices.current()
                turn.grace_s = 0.0
                notices.note_loading()
                await asyncio.sleep(0.05)
                assert ch.sent and not ch.sent[0].deleted
                raise RuntimeError("boom")
        assert ch.sent[0].deleted

    run(main())
