"""Waerhouse Voice card Apply must not wait on the memory-channel pin write."""
from __future__ import annotations

import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice.context_store import VoiceContextStore, VoiceSettings  # noqa: E402
from voice.session import VoiceManager  # noqa: E402

GID = 1083466447164018738


class SlowStore(VoiceContextStore):
    def __init__(self):
        super().__init__(None)
        self.release = asyncio.Event()
        self.flushes = 0
        self.loads = 0

    async def load(self, guild_id):
        self.loads += 1
        await super().load(guild_id)

    async def flush(self, guild_id):
        self.flushes += 1
        await self.release.wait()


def test_update_returns_while_pin_write_is_stuck():
    async def run():
        store = SlowStore()
        mgr = VoiceManager(None, context_store=store)
        await asyncio.wait_for(
            mgr.update_guild_settings(GID, VoiceSettings(addressing="always")),
            timeout=1.0,
        )
        got = await mgr.get_guild_settings(GID)
        assert got.addressing == "always"
        await asyncio.sleep(0)
        assert store.flushes == 1
        store.release.set()
        await asyncio.sleep(0)

    asyncio.run(run())


def test_read_after_change_does_not_reload_from_discord():
    async def run():
        store = SlowStore()
        store.release.set()
        mgr = VoiceManager(None, context_store=store)
        await mgr.get_guild_settings(GID)
        loads = store.loads
        await mgr.update_guild_settings(GID, VoiceSettings(addressing="always"))
        got = await mgr.get_guild_settings(GID)
        assert got.addressing == "always"
        assert store.loads == loads

    asyncio.run(run())


def test_voice_control_error_keeps_request_id():
    from core import gui_bridge
    import inspect

    src = inspect.getsource(gui_bridge._handle_line)
    assert '"req": req' in src
