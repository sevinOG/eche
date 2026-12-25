"""A llama.cpp chat server that is up and loaded is not flagged as loading.

Fakes only: no llama-server, no Discord.
"""

from __future__ import annotations

import asyncio

from core import wait_notice as notices
from core.local_queue import _loaded_chat_server
from core.turn_origin import bind_message
from tests.test_local_queue_llamacpp import World, _ok
from tests.test_wait_notice_fix import Channel, Message


def run(coro):
    return asyncio.run(coro)


def _load(world, alias="chat"):
    handle = world.handle(alias)
    run(world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024))
    return handle


def _kinds(world, handle):
    msg = Message(Channel())
    seen = {}

    async def main():
        with bind_message(msg):
            async with notices.watching() as turn:
                await world.queue.run("m", _ok, base="b", engine="llamacpp", chat=handle, footprint_bytes=1024)
                seen["kinds"] = set(turn.kinds)

    run(main())
    return seen["kinds"]


def test_loaded_server_is_not_loading(tmp_path):
    world = World(tmp_path)
    handle = _load(world)
    launches = len(world.popen.calls)
    for _ in range(3):
        assert "loading" not in _kinds(world, handle)
    assert len(world.popen.calls) == launches


def test_stale_loading_flag_on_healthy_server_is_cleared(tmp_path):
    world = World(tmp_path)
    handle = _load(world)
    live = world.manager.live("chat")
    live.loading = True  # flag never cleared, server still answering
    launches = len(world.popen.calls)
    assert "loading" not in _kinds(world, handle)
    assert live.loading is False
    assert len(world.popen.calls) == launches


def test_alias_case_mismatch_finds_loaded_server(tmp_path):
    world = World(tmp_path)
    _load(world, "chat")
    launches = len(world.popen.calls)
    other = world.handle("Chat")
    assert "loading" not in _kinds(world, other)
    assert len(world.popen.calls) == launches  # no relaunch
    assert world.stops == []


def test_really_loading_server_is_still_loading(tmp_path):
    world = World(tmp_path)
    handle = _load(world)
    live = world.manager.live("chat")
    live.loading = True
    world.manager.probe_health = lambda server, timeout=1.0: "bad"
    assert _loaded_chat_server(world.manager, "chat") is None
    assert "loading" in _kinds(world, handle)


def test_first_load_is_loading(tmp_path):
    world = World(tmp_path)
    assert "loading" in _kinds(world, world.handle())
