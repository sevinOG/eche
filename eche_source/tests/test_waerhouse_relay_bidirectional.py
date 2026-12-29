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

    # --- Item 2: Non-blocking send + 2 min / 10 min model rundowns ---

    def _rundown_patches(self, model, checkpoints=(0.05, 0.15)):
        return (
            patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),
            patch("core.permissions.hosted", return_value=True),
            patch("core.permissions.owner_uid", return_value=OWNER_UID),
            patch.object(waerhouse_relay, "RUNDOWN_CHECKPOINTS_S", tuple(checkpoints)),
            patch("core.client._call_groq_turn", side_effect=model),
        )

    async def _wait_watchers_done(self, timeout=5.0):
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while loop.time() < end and waerhouse_relay.active_watcher_count() > 0:
            await asyncio.sleep(0.01)
        self.assertEqual(waerhouse_relay.active_watcher_count(), 0)

    async def test_send_returns_immediately_and_posts_two_model_rundowns(self):
        from core.client import ModelTurn

        calls = []

        async def _model(prompt, **kwargs):
            calls.append((prompt, kwargs))
            return ModelTurn("quick rundown: Researcher and Coder both chimed in.", "")

        with MockWaerhouseBridge(reply_delay_s=0.01) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = _FakeBot(hosted=True)
            ch = _FakeChannel()
            msg = _make_message(OWNER_UID, channel=ch)
            mirrored = []

            async def _hook(ctx, room, sent_msg, replies):
                mirrored.append((room.get("id"), sent_msg is not None, len(replies)))

            tools_waerhouse.register_mirror_hook(_hook)
            p = self._rundown_patches(_model)
            with p[0], p[1], p[2], p[3], p[4]:
                t0 = asyncio.get_running_loop().time()
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "Dev Chat", "message": "hey team"},
                    ToolContext(bot=bot, message=msg),
                )
                elapsed = asyncio.get_running_loop().time() - t0
                self.assertTrue(res.ran)
                self.assertFalse(res.for_model)
                self.assertEqual(res.status, "run_started")
                self.assertEqual(res.text, "Sent to Dev Chat.")
                self.assertNotIn("relayed", res.text)
                self.assertNotIn("run_id", res.text.lower())
                self.assertNotIn("rundown", res.text.lower())
                self.assertLess(elapsed, 0.5)
                self.assertEqual(waerhouse_relay.active_watcher_count(), 1)
                # Nothing is posted between the send and the first check-in
                await asyncio.sleep(0.03)
                self.assertEqual([c for c, _ in ch.sent if "rundown" in c], [])
                await self._wait_watchers_done()

            rundowns = [c for c, _ in ch.sent if "quick rundown" in c]
            # Replies all arrived before the first check-in, so the final one is a short "nothing new".
            self.assertEqual(len(rundowns), 1)
            self.assertEqual(len(calls), 1)
            self.assertTrue(any("Nothing new" in c for c, _ in ch.sent))
            posted = [c for c, _ in ch.sent if c != "Eche used *waerhouse*!"]
            self.assertEqual(len(posted), 2)
            # No per-reply relay posts
            self.assertFalse(any("[Waerhouse ·" in c for c, _ in ch.sent))
            for content, am in ch.sent:
                if "quick rundown" in content:
                    self.assertIsInstance(am, discord.AllowedMentions)
                    self.assertFalse(am.everyone)
                    self.assertFalse(am.users)
                    self.assertFalse(am.roles)
            # Model call has no tools offered; prompt carries the room replies
            for prompt, kwargs in calls:
                self.assertIsNone(kwargs.get("tools"))
                self.assertIn("Researcher", prompt)
                self.assertIn("Coder", prompt)
                self.assertIn("hey team", prompt)
            # Mirror received sent message + replies at the check-ins
            self.assertTrue(any(is_sent for _, is_sent, _ in mirrored))
            self.assertEqual(sum(rc for _, is_sent, rc in mirrored if not is_sent), 2)

    async def test_default_checkpoints_are_two_and_ten_minutes(self):
        self.assertEqual(tuple(waerhouse_relay.RUNDOWN_CHECKPOINTS_S), (120, 600))

    async def test_empty_early_checkpoint_is_silent_and_final_says_nothing_came_back(self):
        calls = []

        async def _model(prompt, **kwargs):
            calls.append(prompt)
            raise AssertionError("model should not be called when nothing came back")

        bot = _FakeBot(hosted=True)
        ch = _FakeChannel()
        msg = _make_message(OWNER_UID, channel=ch)

        async def _empty_room(room_id, *, after="", limit=25):
            return {"room": {"id": room_id, "name": "Dev Chat"}, "messages": []}

        async def _no_run(run_id, *, after=""):
            return {"status": "completed", "finished": True, "messages": []}

        p = self._rundown_patches(_model, checkpoints=(0.03, 0.08))
        with p[0], p[1], p[2], p[3], p[4], patch.object(waerhouse_bridge, "read_messages", side_effect=_empty_room), patch.object(waerhouse_bridge, "get_run", side_effect=_no_run):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-empty",
                room={"id": "r11122233344", "name": "Dev Chat"},
                eche_agent_id="a11122233344",
                after_id="m-sent",
                ctx=ToolContext(bot=bot, message=msg),
            )
            self.assertIsNotNone(task)
            await asyncio.sleep(0.05)
            self.assertEqual(ch.sent, [])
            await asyncio.wait_for(task, timeout=2.0)
        self.assertEqual(calls, [])
        self.assertEqual(len(ch.sent), 1)
        self.assertIn("Nothing came back", ch.sent[0][0])
        self.assertIn("Dev Chat", ch.sent[0][0])

    async def test_final_checkpoint_without_new_messages_posts_short_nothing_new(self):
        from core.client import ModelTurn

        calls = []

        async def _model(prompt, **kwargs):
            calls.append(prompt)
            return ModelTurn("Researcher answered.", "")

        rows = [{"id": "m2", "role": "agent", "speaker_id": "b1", "speaker_name": "Researcher", "text": "done", "kind": "chat"}]

        async def _room(room_id, *, after="", limit=25):
            return {"messages": list(rows)}

        async def _run(run_id, *, after=""):
            return {"status": "completed", "finished": True, "messages": []}

        ch = _FakeChannel()
        msg = _make_message(OWNER_UID, channel=ch)
        p = self._rundown_patches(_model, checkpoints=(0.02, 0.06))
        with p[0], p[1], p[2], p[3], p[4], patch.object(waerhouse_bridge, "read_messages", side_effect=_room), patch.object(waerhouse_bridge, "get_run", side_effect=_run):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-nonew",
                room={"id": "r1", "name": "Dev Chat"},
                eche_agent_id="a-eche",
                after_id="m1",
                ctx=ToolContext(bot=_FakeBot(hosted=True), message=msg),
            )
            await asyncio.wait_for(task, timeout=2.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual([c for c, _ in ch.sent], ["Researcher answered.", 'Nothing new in "Dev Chat" since the earlier rundown.'])

    async def test_model_failure_falls_back_to_deterministic_summary(self):
        async def _model(prompt, **kwargs):
            raise RuntimeError("model down")

        rows = [
            {"id": "m1", "role": "agent", "speaker_id": "a-eche", "speaker_name": "Eche", "text": "hey team", "kind": "chat"},
            {"id": "m2", "role": "agent", "speaker_id": "b1", "speaker_name": "Researcher", "text": "build is green @everyone", "kind": "chat"},
        ]

        async def _room(room_id, *, after="", limit=25):
            # Simulate a room read whose cursor was unknown: it returns the last messages.
            return {"messages": list(rows)}

        async def _run(run_id, *, after=""):
            return {"status": "running", "finished": False, "messages": []}

        ch = _FakeChannel()
        msg = _make_message(OWNER_UID, channel=ch)
        p = self._rundown_patches(_model, checkpoints=(0.02, 0.05))
        with p[0], p[1], p[2], p[3], p[4], patch.object(waerhouse_bridge, "read_messages", side_effect=_room), patch.object(waerhouse_bridge, "get_run", side_effect=_run):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-fallback",
                room={"id": "r1", "name": "Dev Chat"},
                eche_agent_id="a-eche",
                after_id="m1",
                ctx=ToolContext(bot=_FakeBot(hosted=True), message=msg),
            )
            await asyncio.wait_for(task, timeout=2.0)
        texts = [c for c, _ in ch.sent]
        self.assertEqual(len(texts), 2)
        self.assertIn("Researcher", texts[0])
        self.assertIn("rundown", texts[0])
        self.assertNotIn("hey team", texts[0])
        self.assertNotIn("@everyone", texts[0])
        self.assertIn("still looks like it's running", texts[0])
        self.assertIn("Nothing new", texts[1])

    async def test_model_safety_refusal_posts_nothing(self):
        from core.blocklist import REFUSAL
        from core.client import ModelTurn

        async def _model(prompt, **kwargs):
            return ModelTurn(REFUSAL, "")

        rows = [{"id": "m2", "role": "agent", "speaker_id": "b1", "speaker_name": "Researcher", "text": "hello", "kind": "chat"}]

        async def _room(room_id, *, after="", limit=25):
            return {"messages": list(rows)}

        async def _run(run_id, *, after=""):
            return {"status": "completed", "finished": True, "messages": []}

        ch = _FakeChannel()
        msg = _make_message(OWNER_UID, channel=ch)
        p = self._rundown_patches(_model, checkpoints=(0.02, 0.04))
        with p[0], p[1], p[2], p[3], p[4], patch.object(waerhouse_bridge, "read_messages", side_effect=_room), patch.object(waerhouse_bridge, "get_run", side_effect=_run):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-refusal",
                room={"id": "r1", "name": "Dev Chat"},
                eche_agent_id="a-eche",
                after_id="m1",
                ctx=ToolContext(bot=_FakeBot(hosted=True), message=msg),
            )
            await asyncio.wait_for(task, timeout=2.0)
        self.assertEqual(ch.sent, [])

    async def test_model_rundown_goes_through_outbound_safety_filter(self):
        from core.client import ModelTurn

        async def _model(prompt, **kwargs):
            return ModelTurn("sure, here is a 12 year old child", "")

        rows = [{"id": "m2", "role": "agent", "speaker_id": "b1", "speaker_name": "Researcher", "text": "hello", "kind": "chat"}]

        async def _room(room_id, *, after="", limit=25):
            return {"messages": list(rows)}

        async def _run(run_id, *, after=""):
            return {"status": "completed", "finished": True, "messages": []}

        ch = _FakeChannel()
        msg = _make_message(OWNER_UID, channel=ch)
        p = self._rundown_patches(_model, checkpoints=(0.02, 0.04))
        with p[0], p[1], p[2], p[3], p[4], patch.object(waerhouse_bridge, "read_messages", side_effect=_room), patch.object(waerhouse_bridge, "get_run", side_effect=_run):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-unsafe",
                room={"id": "r1", "name": "Dev Chat"},
                eche_agent_id="a-eche",
                after_id="m1",
                ctx=ToolContext(bot=_FakeBot(hosted=True), message=msg),
            )
            await asyncio.wait_for(task, timeout=2.0)
        self.assertFalse(any("12 year old" in c for c, _ in ch.sent))

    async def test_rundown_task_is_cancelled_cleanly(self):
        ch = _FakeChannel(fail_send=True)
        msg = _make_message(OWNER_UID, channel=ch)
        with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), patch("core.permissions.hosted", return_value=True):
            task = waerhouse_relay.start_run_watcher(
                run_id="run-cancel",
                room={"id": "r11122233344", "name": "Dev Chat"},
                eche_agent_id="a11122233344",
                after_id="",
                ctx=ToolContext(bot=_FakeBot(hosted=True), message=msg),
            )
            self.assertIsNotNone(task)
            self.assertEqual(waerhouse_relay.active_watcher_count(), 1)
            waerhouse_relay.cancel_all_watchers()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)
            self.assertTrue(task.cancelled())
            self.assertEqual(waerhouse_relay.active_watcher_count(), 0)
        self.assertEqual(ch.sent, [])

    async def test_rundown_survives_deleted_channel_without_crash(self):
        with MockWaerhouseBridge(reply_delay_s=0.02) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = _FakeBot(hosted=True)
            bad_ch = _FakeChannel(fail_send=True)
            msg = _make_message(OWNER_UID, channel=bad_ch)
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), patch("core.permissions.hosted", return_value=True), patch.object(waerhouse_relay, "RUNDOWN_CHECKPOINTS_S", (0.02, 0.04)):
                task = waerhouse_relay.start_run_watcher(
                    run_id="run-missing",
                    room={"id": "r11122233344", "name": "Dev Chat"},
                    eche_agent_id="a11122233344",
                    after_id="",
                    ctx=ToolContext(bot=bot, message=msg),
                )
                self.assertIsNotNone(task)
                await asyncio.wait_for(task, timeout=2.0)
                self.assertEqual(waerhouse_relay.active_watcher_count(), 0)

    async def test_watcher_refuses_non_owner(self):
        bot = _FakeBot(hosted=True)
        msg = _make_message(OTHER_UID)
        with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), patch("core.permissions.hosted", return_value=True):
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
