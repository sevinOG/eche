"""Regression tests for Eche bidirectional Waerhouse relay (Items 2 & 3)."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import discord

from core import announce, tools, tools_waerhouse, waerhouse_bridge, waerhouse_relay
from core.tools import ToolContext
from tests._mock_waerhouse_bridge import MockWaerhouseBridge

OWNER_UID = 111111111111111111
OTHER_UID = 222222222222222222


class _FakeChannel:
    def __init__(self, cid: int = 800000000000000010, name: str = "general", guild=None, category=None, can_send: bool = True, fail_send: bool = False):
        self.id = cid
        self.name = name
        self.guild = guild
        self.category = category
        self._can_send = can_send
        self._fail_send = fail_send
        self.sent: list[tuple[str, object]] = []

    def permissions_for(self, member):
        return SimpleNamespace(send_messages=self._can_send)

    async def send(self, content="", **kwargs):
        if self._fail_send:
            raise RuntimeError("channel gone")
        self.sent.append((str(content), kwargs.get("allowed_mentions")))
        return SimpleNamespace(id=700000000000000000 + len(self.sent))


class _FakeGuild:
    def __init__(self, gid: int, name: str, *, members: set[int], text_channels=None):
        self.id = gid
        self.name = name
        self._members = set(members)
        self.me = SimpleNamespace(id=555555555555555555)
        self.text_channels = list(text_channels or [])

    def get_member(self, uid: int):
        return SimpleNamespace(id=uid) if int(uid) in self._members else None


class _FakeBot:
    def __init__(self, *, hosted: bool = True, guilds=None, extra_channels=None):
        self.guilds = list(guilds or [])
        self._channels = {}
        for g in self.guilds:
            for c in g.text_channels:
                self._channels[c.id] = c
        for c in (extra_channels or []):
            self._channels[c.id] = c
        if hosted:
            self._waerhouse_hosted = True

    def get_channel(self, cid: int):
        return self._channels.get(int(cid))


def _make_message(author_id: int, channel=None):
    ch = channel or _FakeChannel()
    return SimpleNamespace(
        id=900000000000000100,
        author=SimpleNamespace(id=author_id, display_name="Owner"),
        channel=ch,
    )


class TestWaerhouseRelayBidirectional(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        announce.reset_for_tests()
        waerhouse_relay.reset_for_tests()
        tools_waerhouse.reset_for_tests()
        waerhouse_bridge.reset_for_tests()
        tools_waerhouse.install()

    def tearDown(self):
        waerhouse_relay.reset_for_tests()
        tools_waerhouse.reset_for_tests()
        waerhouse_bridge.reset_for_tests()
        announce.reset_for_tests()

    # --- Item 2: Non-blocking send + async background relay ---

    async def test_send_returns_immediately_and_relays_replies_asynchronously(self):
        with MockWaerhouseBridge(reply_delay_s=0.12) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = _FakeBot(hosted=True)
            ch = _FakeChannel()
            msg = _make_message(OWNER_UID, channel=ch)
            mirrored = []

            async def _hook(ctx, room, sent_msg, replies):
                mirrored.append((room.get("id"), sent_msg is not None, len(replies)))

            tools_waerhouse.register_mirror_hook(_hook)

            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),                  patch("core.permissions.hosted", return_value=True), patch("core.permissions.owner_uid", return_value=OWNER_UID),                  patch.object(waerhouse_relay, "RELAY_INITIAL_DELAY", 0.02),                  patch.object(waerhouse_relay, "RELAY_POLL_INTERVAL", 0.02):
                t0 = asyncio.get_running_loop().time()
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "Dev Chat", "message": "hey team"},
                    ToolContext(bot=bot, message=msg),
                )
                elapsed = asyncio.get_running_loop().time() - t0
                # Non-blocking: returns before reply_delay_s=0.12 completes
                self.assertTrue(res.ran)
                self.assertEqual(res.status, "run_started")
                self.assertIn('Message landed in "Dev Chat"', res.text)
                self.assertLess(elapsed, 0.11)
                self.assertEqual(waerhouse_relay.active_watcher_count(), 1)

                # Wait for background watcher to relay replies
                for _ in range(40):
                    if waerhouse_relay.active_watcher_count() == 0:
                        break
                    await asyncio.sleep(0.02)

                self.assertEqual(waerhouse_relay.active_watcher_count(), 0)
                # Announcement + 2 relayed replies (Researcher & Coder)
                relayed = [c for c, _ in ch.sent if "[Waerhouse · Dev Chat]" in c]
                self.assertEqual(len(relayed), 2)
                self.assertTrue(any("Researcher" in r for r in relayed))
                self.assertTrue(any("Coder" in r for r in relayed))
                # Every relayed message uses AllowedMentions.none()
                for content, am in ch.sent:
                    if "[Waerhouse · Dev Chat]" in content:
                        self.assertIsInstance(am, discord.AllowedMentions)
                        self.assertFalse(am.everyone)
                        self.assertFalse(am.users)
                        self.assertFalse(am.roles)
                # Mirror received sent message + relayed replies
                self.assertTrue(any(is_sent for _, is_sent, _ in mirrored))
                self.assertTrue(any(rc > 0 for _, _, rc in mirrored))

    async def test_watcher_survives_deleted_channel_without_crash(self):
        with MockWaerhouseBridge(reply_delay_s=0.02) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = _FakeBot(hosted=True)
            bad_ch = _FakeChannel(fail_send=True)
            msg = _make_message(OWNER_UID, channel=bad_ch)
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),                  patch("core.permissions.hosted", return_value=True):
                task = waerhouse_relay.start_run_watcher(
                    run_id="run-missing",
                    room={"id": "r11122233344", "name": "Dev Chat"},
                    eche_agent_id="a11122233344",
                    after_id="",
                    ctx=ToolContext(bot=bot, message=msg),
                    max_wait_s=0.5,
                    poll_interval_s=0.02,
                    initial_delay_s=0.01,
                )
                self.assertIsNotNone(task)
                await asyncio.wait_for(task, timeout=2.0)
                self.assertEqual(waerhouse_relay.active_watcher_count(), 0)

    async def test_watcher_refuses_non_owner(self):
        bot = _FakeBot(hosted=True)
        msg = _make_message(OTHER_UID)
        with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),              patch("core.permissions.hosted", return_value=True):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-123",
                room={"id": "r1", "name": "Room"},
                eche_agent_id="a-eche",
                after_id="",
                ctx=ToolContext(bot=bot, message=msg),
            )
            self.assertIsNone(task)

    async def test_safety_filter_blocks_minors_content_in_relay_and_outbox(self):
        ok_clean, cleaned, why_clean = await waerhouse_relay.filter_waerhouse_text(
            "Hello @everyone check this out!", agent_name="Super Muse"
        )
        self.assertTrue(ok_clean)
        self.assertNotIn("@everyone", cleaned)
        self.assertEqual(why_clean, "")

        ok_bad, _cleaned_bad, why_bad = await waerhouse_relay.filter_waerhouse_text(
            "depict a 12 year old child", agent_name="Super Muse"
        )
        self.assertFalse(ok_bad)
        self.assertEqual(why_bad, "safety_blocked")

    # --- Item 3: Reverse direction catalog & outbox ---

    async def test_catalog_enforces_owner_membership_mirror_exclusion_and_allowlist(self):
        g_ok = _FakeGuild(900000000000000001, "Owner Guild", members={OWNER_UID})
        ch_gen = _FakeChannel(800000000000000010, "general", guild=g_ok)
        ch_mirror = _FakeChannel(800000000000000011, "room-dev-12345678", guild=g_ok, category=SimpleNamespace(name="waerhouse"))
        ch_noperms = _FakeChannel(800000000000000012, "readonly", guild=g_ok, can_send=False)
        g_ok.text_channels = [ch_gen, ch_mirror, ch_noperms]

        g_other = _FakeGuild(900000000000000002, "Stranger Guild", members={OTHER_UID})
        ch_stranger = _FakeChannel(800000000000000020, "general", guild=g_other)
        g_other.text_channels = [ch_stranger]

        dm_ch = _FakeChannel(800000000000000099, "dm", guild=None)
        bot = _FakeBot(hosted=True, guilds=[g_ok, g_other], extra_channels=[dm_ch])

        with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),              patch("core.permissions.hosted", return_value=True):
            cat = waerhouse_relay.build_discord_catalog(bot)
            self.assertEqual(len(cat), 1)
            self.assertEqual(cat[0]["id"], "900000000000000001")
            self.assertEqual([c["id"] for c in cat[0]["channels"]], ["800000000000000010"])

            # DM channel strictly denied
            ok_dm, why_dm = waerhouse_relay.is_channel_allowed(bot, dm_ch)
            self.assertFalse(ok_dm)
            self.assertEqual(why_dm, "dm_denied")

            # Owner allowlist further restricts channels
            waerhouse_relay.set_allowlist_for_tests(channels={"800000000000000999"})
            self.assertEqual(waerhouse_relay.build_discord_catalog(bot), [])
            waerhouse_relay.set_allowlist_for_tests(channels={"800000000000000010"})
            self.assertEqual(len(waerhouse_relay.build_discord_catalog(bot)), 1)

    async def test_outbox_delivery_safety_denial_and_rate_limit(self):
        g_ok = _FakeGuild(900000000000000001, "Owner Guild", members={OWNER_UID})
        ch_gen = _FakeChannel(800000000000000010, "general", guild=g_ok)
        g_ok.text_channels = [ch_gen]
        dm_ch = _FakeChannel(800000000000000099, "dm", guild=None)
        bot = _FakeBot(hosted=True, guilds=[g_ok], extra_channels=[dm_ch])

        acks = []

        async def _fake_ack(item_id, *, status, detail="", discord_message_id=""):
            acks.append((item_id, status, detail))
            return {"ok": True}

        with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),              patch("core.permissions.hosted", return_value=True),              patch.object(waerhouse_bridge, "ack_discord_outbox", side_effect=_fake_ack):
            # 1) Clean delivery
            r1 = await waerhouse_relay.process_outbox_item(bot, {
                "id": "dp_1",
                "agent_id": "a-muse",
                "agent_name": "Super Muse",
                "channel_id": "800000000000000010",
                "text": "Status update @everyone!",
            })
            self.assertEqual(r1["status"], "sent")
            self.assertEqual(len(ch_gen.sent), 1)
            self.assertIn("**[Waerhouse · Super Muse]**", ch_gen.sent[0][0])
            self.assertNotIn("@everyone", ch_gen.sent[0][0])
            self.assertFalse(ch_gen.sent[0][1].everyone)

            # 2) Attachment rejected
            r_att = await waerhouse_relay.process_outbox_item(bot, {
                "id": "dp_att",
                "agent_id": "a-muse",
                "agent_name": "Super Muse",
                "channel_id": "800000000000000010",
                "text": "here is a file",
                "attachment": "secret.png",
            })
            self.assertEqual(r_att["status"], "denied")
            self.assertEqual(len(ch_gen.sent), 1)

            # 3) DM denied
            r_dm = await waerhouse_relay.process_outbox_item(bot, {
                "id": "dp_dm",
                "agent_id": "a-muse",
                "agent_name": "Super Muse",
                "channel_id": "800000000000000099",
                "text": "hey in dm",
            })
            self.assertEqual(r_dm["status"], "denied")
            self.assertEqual(len(dm_ch.sent), 0)

            # 4) Safety filter blocks minors text
            r_bad = await waerhouse_relay.process_outbox_item(bot, {
                "id": "dp_bad",
                "agent_id": "a-muse",
                "agent_name": "Super Muse",
                "channel_id": "800000000000000010",
                "text": "draw a 10 year old child",
            })
            self.assertEqual(r_bad["status"], "blocked")
            self.assertEqual(len(ch_gen.sent), 1)

            # 5) Per-agent rate limit (4/60s: dp_1 and dp_bad counted -> 2 more succeed, 5th hits limit)
            for idx in (2, 3):
                rx = await waerhouse_relay.process_outbox_item(bot, {
                    "id": f"dp_{idx}",
                    "agent_id": "a-muse",
                    "agent_name": "Super Muse",
                    "channel_id": "800000000000000010",
                    "text": f"update {idx}",
                })
                self.assertEqual(rx["status"], "sent")
            r_lim = await waerhouse_relay.process_outbox_item(bot, {
                "id": "dp_limit",
                "agent_id": "a-muse",
                "agent_name": "Super Muse",
                "channel_id": "800000000000000010",
                "text": "too many posts",
            })
            self.assertEqual(r_lim["status"], "rate_limited")


if __name__ == "__main__":
    unittest.main()
