"""Voice settings control lines used by the Waerhouse Eche settings Voice section."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import asyncio

import pytest

from voice import control
from voice.context_store import VoiceSettings
from voice.session import StopResult, VoiceManager
from voice.voices import list_voices


@pytest.fixture(autouse=True)
def _no_discord_reload(monkeypatch):
    # With bot=None the store's load() resets in-memory state; a real bot reloads the Discord pin.
    from voice.context_store import VoiceContextStore

    async def keep(self, guild_id):
        return None

    monkeypatch.setattr(VoiceContextStore, 'load', keep)


def _bot(manager, guilds):
    by_id = {g.id: g for g in guilds}
    return SimpleNamespace(
        voice_manager=manager,
        guilds=guilds,
        get_guild=lambda gid: by_id.get(gid),
        get_cog=lambda name: None,
    )


def _guild(gid, name):
    return SimpleNamespace(id=gid, name=name)


@pytest.mark.parametrize(
    "line,ok",
    [
        ("VOICE_GET r1", True),
        ("VOICE_SET r1 123 af_bella auto never", True),
        ("VOICE_SET r1 123 - - always", True),
        ("VOICE_LEAVE r1 123", True),
        ("VOICE_GET", False),
        ("VOICE_GET r1 extra", False),
        ("VOICE_SET r1 123 af_bella auto", False),
        ("VOICE_SET r1 abc af_bella auto never", False),
        ("VOICE_SET r1 123 af_bella loud never", False),
        ("VOICE_SET r1 123 af_bella auto sometimes", False),
        ("VOICE_SET r1 123 'x' auto never", False),
        ("VOICE_LEAVE r1", False),
        ("VOICE_LEAVE r 1 2", False),
    ],
)
def test_parse(line, ok):
    assert (control.parse(line) is not None) is ok
    assert control.is_voice_control(line)


def test_other_lines_are_not_voice_control():
    assert not control.is_voice_control("STATUS")
    assert not control.is_voice_control("VOICE_OTHER r1")


def test_get_lists_guilds_and_all_voices():
    asyncio.run(_test_get_lists_guilds_and_all_voices())


async def _test_get_lists_guilds_and_all_voices():
    manager = VoiceManager(None)
    bot = _bot(manager, [_guild(2, "Zeta"), _guild(1, "alpha")])
    data = await control.handle(bot, "VOICE_GET abc")
    assert data["ok"] and data["req"] == "abc" and data["action"] == "get"
    assert [g["name"] for g in data["guilds"]] == ["alpha", "Zeta"]
    assert data["guilds"][0]["on"] is False
    assert data["guilds"][0]["voice_id"] == "af_heart"
    assert len(data["voices"]) == len(list_voices()) == 27
    assert data["addressing_modes"] == ["name", "auto", "always"]
    assert data["barge_in_modes"] == ["addressed_clear", "never", "always"]


def test_set_writes_same_store_as_voice_commands_and_keeps_dashes():
    asyncio.run(_test_set_writes_same_store_as_voice_commands_and_keeps_dashes())


async def _test_set_writes_same_store_as_voice_commands_and_keeps_dashes():
    manager = VoiceManager(None)
    bot = _bot(manager, [_guild(1, "alpha")])
    data = await control.handle(bot, "VOICE_SET r2 1 bm_george auto -")
    assert data["ok"] and data["note"] == "Voice settings saved."
    stored = await manager.get_guild_settings(1)
    assert stored == VoiceSettings(voice_id="bm_george", addressing="auto", barge_in="addressed_clear")
    row = data["guilds"][0]
    assert (row["voice_id"], row["addressing"], row["barge_in"]) == ("bm_george", "auto", "addressed_clear")

    await control.handle(bot, "VOICE_SET r3 1 - - never")
    stored = await manager.get_guild_settings(1)
    assert stored == VoiceSettings(voice_id="bm_george", addressing="auto", barge_in="never")


def test_set_applies_to_live_session():
    asyncio.run(_test_set_applies_to_live_session())


async def _test_set_applies_to_live_session():
    manager = VoiceManager(None)
    applied = []
    manager._sessions[1] = SimpleNamespace(
        active=True, voice_channel=SimpleNamespace(name="General"), apply_settings=applied.append
    )
    bot = _bot(manager, [_guild(1, "alpha")])
    data = await control.handle(bot, "VOICE_SET r4 1 af_bella - always")
    assert data["ok"]
    assert applied and applied[0].voice_id == "af_bella" and applied[0].barge_in == "always"
    assert data["guilds"][0]["on"] is True and data["guilds"][0]["channel"] == "General"


def test_set_rejects_unknown_voice_and_unknown_guild():
    asyncio.run(_test_set_rejects_unknown_voice_and_unknown_guild())


async def _test_set_rejects_unknown_voice_and_unknown_guild():
    manager = VoiceManager(None)
    bot = _bot(manager, [_guild(1, "alpha")])
    data = await control.handle(bot, "VOICE_SET r5 1 zz_nobody - -")
    assert not data["ok"] and "Unknown voice" in data["error"]
    assert (await manager.get_guild_settings(1)).voice_id is None
    data = await control.handle(bot, "VOICE_SET r6 99 af_bella - -")
    assert not data["ok"] and "not in that server" in data["error"]


def test_leave_stops_session():
    asyncio.run(_test_leave_stops_session())


async def _test_leave_stops_session():
    manager = VoiceManager(None)
    manager.stop_session = AsyncMock(
        return_value=StopResult(was_active=True, disconnected=True, stayed_for_music=False, unloaded_models=False)
    )
    bot = _bot(manager, [_guild(1, "alpha")])
    data = await control.handle(bot, "VOICE_LEAVE r7 1")
    assert data["ok"] and "left" in data["note"]
    manager.stop_session.assert_awaited_once_with(1)


def test_bad_line_and_missing_manager():
    asyncio.run(_test_bad_line_and_missing_manager())


async def _test_bad_line_and_missing_manager():
    data = await control.handle(SimpleNamespace(voice_manager=None, get_cog=lambda n: None), "VOICE_SET r8 1")
    assert not data["ok"] and data["req"] == "r8"
    data = await control.handle(SimpleNamespace(voice_manager=None, get_cog=lambda n: None, guilds=[]), "VOICE_GET r9")
    assert not data["ok"] and data["available"] is False


def test_gui_bridge_routes_voice_lines_to_event():
    asyncio.run(_test_gui_bridge_routes_voice_lines_to_event())


async def _test_gui_bridge_routes_voice_lines_to_event():
    from core import gui_bridge

    manager = VoiceManager(None)
    bot = _bot(manager, [_guild(1, "alpha")])
    seen = []
    with patch.object(gui_bridge, "emit", lambda name, data=None: seen.append((name, data))):
        await gui_bridge._handle_line(bot, "VOICE_SET br1 1 af_sky - -")
    assert seen and seen[0][0] == "voice_control"
    assert seen[0][1]["req"] == "br1" and seen[0][1]["ok"]
    assert (await manager.get_guild_settings(1)).voice_id == "af_sky"
