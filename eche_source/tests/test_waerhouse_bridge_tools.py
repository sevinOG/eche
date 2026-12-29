"""Tests for Package B: Eche Waerhouse bridge client and owner-only tools."""

from __future__ import annotations

from core import waerhouse_relay

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests._mock_waerhouse_bridge import MockWaerhouseBridge, derive_bridge_token

from core import announce, permissions, tools, tools_waerhouse, waerhouse_bridge
from core.tools import ACCESS_HOSTED_OWNER, ToolContext


OWNER_UID = 111111111111111111
ADMIN_UID = 222222222222222222
USER_UID = 333333333333333333


class _FakeChannel:
    def __init__(self, cid: int = 999999999999999999):
        self.id = cid
        self.guild = SimpleNamespace(id=888888888888888888)
        self.sent: list[tuple[str, object]] = []

    async def send(self, content: str, *, allowed_mentions=None, reference=None):
        self.sent.append((content, allowed_mentions))
        return SimpleNamespace(id=len(self.sent), content=content)


def _make_message(uid: int, *, bot: bool = False, webhook_id=None, channel=None):
    ch = channel or _FakeChannel()
    author = SimpleNamespace(id=uid, bot=bot, display_name=f"User{uid}")
    msg = SimpleNamespace(
        id=777777777777777777,
        author=author,
        channel=ch,
        webhook_id=webhook_id,
        content="test",
    )
    msg.to_reference = lambda fail_if_not_exists=False: None
    return msg


class _FakeBot:
    def __init__(self, owner_tier_source=None):
        self.owner_tier_source = owner_tier_source
        self.user = SimpleNamespace(id=444444444444444444)

    async def is_owner(self, user):
        return getattr(user, "id", None) in (OWNER_UID, ADMIN_UID)


class TestWaerhouseBridgeConfig(unittest.TestCase):
    def tearDown(self):
        waerhouse_bridge.reset_for_tests()

    def test_configure_validates_loopback_and_hex64(self):
        tok = "a" * 64
        self.assertFalse(waerhouse_bridge.is_configured())
        self.assertTrue(waerhouse_bridge.configure("http://127.0.0.1:8765", tok))
        self.assertTrue(waerhouse_bridge.is_configured())

        # Bad URLs / tokens fail closed and clear previous config.
        for bad_url in (
            "http://0.0.0.0:8765",
            "http://localhost:8765",
            "https://127.0.0.1:8765",
            "http://127.0.0.1:0",
            "http://127.0.0.1:70000",
            "http://127.0.0.1:8765/api",
            "http://192.168.1.5:8765",
            "",
        ):
            waerhouse_bridge.configure("http://127.0.0.1:8765", tok)
            self.assertFalse(waerhouse_bridge.configure(bad_url, tok), bad_url)
            self.assertFalse(waerhouse_bridge.is_configured())

        for bad_tok in ("", "A" * 64, "a" * 63, "a" * 65, "g" * 64):
            waerhouse_bridge.configure("http://127.0.0.1:8765", tok)
            self.assertFalse(waerhouse_bridge.configure("http://127.0.0.1:8765", bad_tok))
            self.assertFalse(waerhouse_bridge.is_configured())

    def test_never_reads_env_directly(self):
        waerhouse_bridge.reset_for_tests()
        with patch.dict(
            os.environ,
            {"ECHE_WAERHOUSE_BRIDGE_URL": "http://127.0.0.1:9999"},
            clear=False,
        ):
            self.assertFalse(waerhouse_bridge.is_configured())


class TestWaerhouseBridgeTools(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.runtime_file = Path(self._tmpdir.name) / "waerhouse_runtime.json"
        self.runtime_file.write_text(
            json.dumps({"owner_uid": str(OWNER_UID)}), encoding="utf-8"
        )
        permissions._reset_for_tests()
        announce.reset_for_tests()
        waerhouse_bridge.reset_for_tests()
        tools_waerhouse.reset_for_tests()
        tools_waerhouse.install()

    def tearDown(self):
        permissions._reset_for_tests()
        announce.reset_for_tests()
        waerhouse_bridge.reset_for_tests()
        tools_waerhouse.reset_for_tests()
        self._tmpdir.cleanup()

    def _hosted_bot(self, path: Path | None = None) -> _FakeBot:
        bot = _FakeBot(owner_tier_source=str(path or self.runtime_file))
        permissions.register_bot(bot)
        return bot

    async def test_standalone_never_offers_or_executes(self):
        with MockWaerhouseBridge() as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = _FakeBot(owner_tier_source=None)
            permissions.register_bot(bot)
            with patch.dict(os.environ, {"ECHE_OWNER_ID": str(OWNER_UID)}, clear=False):
                os.environ.pop(permissions.ENV_FILE, None)
                names = tools.visible_names(
                    speaker_is_owner=True,
                    admin_enabled=True,
                    speaker_is_hosted_owner=False,
                )
                self.assertFalse(tools_waerhouse.WAERHOUSE_TOOLS & names)

                msg = _make_message(OWNER_UID)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg))
                self.assertFalse(res.ran)
                self.assertEqual(msg.channel.sent, [])

    async def test_unconfigured_bridge_never_offers_or_executes(self):
        bot = self._hosted_bot()
        with patch.dict(os.environ, {"ECHE_OWNER_ID": str(OWNER_UID)}, clear=False):
            names = tools.visible_names(
                speaker_is_owner=True,
                admin_enabled=True,
                speaker_is_hosted_owner=True,
            )
            self.assertFalse(tools_waerhouse.WAERHOUSE_TOOLS & names)
            msg = _make_message(OWNER_UID)
            res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg))
            self.assertFalse(res.ran)
            self.assertEqual(msg.channel.sent, [])

    async def test_owner_tier_gating_refuses_non_owner_admin_bot_webhook_corrupt_file(self):
        with MockWaerhouseBridge() as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            with patch.dict(
                os.environ,
                {"ECHE_OWNER_ID": f"{OWNER_UID},{ADMIN_UID}"},
                clear=False,
            ), patch("core.admin_tools.configured_owner_raw", return_value=f"{OWNER_UID},{ADMIN_UID}"):
                # Hosted non-owner
                msg_user = _make_message(USER_UID)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg_user))
                self.assertFalse(res.ran)
                self.assertEqual(msg_user.channel.sent, [])

                # Hosted Admin (in ECHE_OWNER_ID, NOT owner_uid in waerhouse_runtime.json)
                msg_admin = _make_message(ADMIN_UID)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg_admin))
                self.assertFalse(res.ran)
                self.assertEqual(msg_admin.channel.sent, [])

                # Bot user with owner UID
                msg_bot = _make_message(OWNER_UID, bot=True)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg_bot))
                self.assertFalse(res.ran)

                # Webhook with owner UID
                msg_wh = _make_message(OWNER_UID, webhook_id=555555555555555555)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg_wh))
                self.assertFalse(res.ran)

                # Corrupt waerhouse_runtime.json -> fail closed
                self.runtime_file.write_text("{not-json", encoding="utf-8")
                permissions._reset_for_tests()
                permissions.register_bot(bot)
                msg_owner = _make_message(OWNER_UID)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg_owner))
                self.assertFalse(res.ran)

                # Missing waerhouse_runtime.json -> fail closed
                self.runtime_file.unlink()
                permissions._reset_for_tests()
                permissions.register_bot(bot)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg_owner))
                self.assertFalse(res.ran)

    async def test_hosted_owner_works_with_admin_and_default_tools_off(self):
        with MockWaerhouseBridge() as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),                  patch("core.admin_tools.admin_tools_enabled", return_value=False),                  patch("core.tools.default_tools_enabled", return_value=False):
                specs = tools.specs_for(
                    speaker_is_owner=True,
                    admin_enabled=False,
                    speaker_is_hosted_owner=True,
                )
                spec_names = {s["function"]["name"] for s in specs}
                self.assertTrue(tools_waerhouse.WAERHOUSE_TOOLS.issubset(spec_names))

                msg = _make_message(OWNER_UID)
                res = await tools.execute("waerhouse_channels", {}, ToolContext(bot=bot, message=msg))
                self.assertTrue(res.ran)
                self.assertTrue(res.for_model)
                self.assertIn("Dev Chat", res.text)
                self.assertIn("[Eche DM]", res.text)
                # Announcement posted first with "Eche used *waerhouse*!"
                self.assertEqual(len(msg.channel.sent), 1)
                self.assertEqual(msg.channel.sent[0][0], "Eche used *waerhouse*!")

    async def test_send_missing_unknown_and_ambiguous_room_lists_without_sending(self):
        with MockWaerhouseBridge() as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)):
                # Missing room
                msg = _make_message(OWNER_UID)
                res = await tools.execute(
                    "waerhouse_send",
                    {"message": "hello team"},
                    ToolContext(bot=bot, message=msg),
                )
                self.assertTrue(res.ran)
                self.assertEqual(res.status, "needs_room")
                self.assertIn("Dev Chat", res.text)
                self.assertEqual(srv.state["messages"]["r11122233344"], [])

                # Unknown room
                announce.reset_for_tests()
                res2 = await tools.execute(
                    "waerhouse_send",
                    {"room": "Nonexistent Room", "message": "hello"},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res2.ran)
                self.assertEqual(res2.status, "needs_room")
                self.assertEqual(srv.state["messages"]["r11122233344"], [])

                # Ambiguous room (two rooms with identical name)
                srv.state["rooms"].append(
                    {
                        "id": "r44455566677",
                        "name": "Dev Chat",
                        "kind": "group",
                        "default_reply": "all",
                        "is_eche_dm": False,
                        "members": [
                            {"id": "a1b2c3d4e5f6", "name": "Eche", "enabled": True, "is_self": True},
                            {"id": "b99988877766", "name": "Researcher", "enabled": True, "is_self": False},
                        ],
                    }
                )
                srv.state["messages"]["r44455566677"] = []
                announce.reset_for_tests()
                res3 = await tools.execute(
                    "waerhouse_send",
                    {"room": "Dev Chat", "message": "hello"},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res3.ran)
                self.assertEqual(res3.status, "needs_room")
                self.assertIn("r11122233344", res3.text)
                self.assertIn("r44455566677", res3.text)
                self.assertEqual(srv.state["messages"]["r11122233344"], [])
                self.assertEqual(srv.state["messages"]["r44455566677"], [])

    async def test_send_valid_room_posts_polls_and_invokes_mirror_hook(self):
        with MockWaerhouseBridge(reply_delay_s=0.05) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            mirrored = []

            async def _hook(ctx, room, sent_msg, replies):
                mirrored.append((room["id"], sent_msg.get("text"), len(replies)))

            tools_waerhouse.register_mirror_hook(_hook)

            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),                  patch.object(waerhouse_bridge, "INITIAL_POLL_DELAY", 0.02),                  patch.object(waerhouse_bridge, "POLL_INTERVAL", 0.02):
                msg = _make_message(OWNER_UID)
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "dev chat", "message": "check latest build"},
                    ToolContext(bot=bot, message=msg),
                )
                self.assertTrue(res.ran)
                self.assertFalse(res.for_model)
                self.assertEqual(res.status, "run_started")
                self.assertEqual(res.text, "Sent to Dev Chat.")
                self.assertNotIn("run_id", res.text.lower())
                self.assertNotIn("rundown", res.text.lower())
                self.assertNotIn("waking up", res.text.lower())
                self.assertIn("run_id=", res.detail)
                self.assertEqual(msg.channel.sent[0][0], "Eche used *waerhouse*!")
                self.assertEqual(mirrored[0], ("r11122233344", "check latest build", 0))
                waerhouse_relay.cancel_all_watchers()

    async def test_mirror_hook_error_never_breaks_tool_reply(self):
        with MockWaerhouseBridge(reply_delay_s=0.03) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()

            async def _broken_hook(ctx, room, sent_msg, replies):
                raise RuntimeError("mirror down")

            tools_waerhouse.register_mirror_hook(_broken_hook)

            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),                  patch.object(waerhouse_bridge, "INITIAL_POLL_DELAY", 0.01),                  patch.object(waerhouse_bridge, "POLL_INTERVAL", 0.01):
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "r11122233344", "message": "ping"},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res.ran)
                self.assertEqual(res.status, "run_started")
                self.assertEqual(res.text, "Sent to Dev Chat.")
                waerhouse_relay.cancel_all_watchers()

    async def test_send_sole_member_dm_returns_posted_no_other_members(self):
        with MockWaerhouseBridge() as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)):
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "r33344455566", "message": "note to self"},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res.ran)
                self.assertFalse(res.for_model)
                self.assertEqual(res.status, "posted_no_other_members")
                self.assertEqual(res.text, "Sent to Eche.")

    async def test_send_timeout_returns_in_progress_and_read_checks_run(self):
        with MockWaerhouseBridge(reply_delay_s=0.35) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)),                  patch.object(waerhouse_bridge, "INITIAL_POLL_DELAY", 0.02),                  patch.object(waerhouse_bridge, "POLL_INTERVAL", 0.02),                  patch.object(tools_waerhouse, "_clamp_wait", return_value=0.06):
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "Dev Chat", "message": "slow run"},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res.ran)
                self.assertFalse(res.for_model)
                self.assertEqual(res.status, "run_started")
                self.assertEqual(res.text, "Sent to Dev Chat.")
                self.assertIn("run_id=", res.detail)
                waerhouse_relay.cancel_all_watchers()

                # Extract run_id from debug detail and check back after completion
                run_id = res.detail.split("run_id=")[1].split()[0].strip()
                await asyncio.sleep(0.4)
                announce.reset_for_tests()
                res_read = await tools.execute(
                    "waerhouse_read",
                    {"room": "Dev Chat", "run_id": run_id},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res_read.ran)
                self.assertEqual(res_read.status, "completed")
                self.assertIn("Researcher", res_read.text)

                # Also test reading recent room history without run_id
                announce.reset_for_tests()
                res_hist = await tools.execute(
                    "waerhouse_read",
                    {"room": "Dev Chat", "limit": 10},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res_hist.ran)
                self.assertIn("slow run", res_hist.text)
                self.assertIn("Researcher", res_hist.text)

    def test_waerhouse_injection_and_manifest_integrity(self):
        self.assertEqual(tools_waerhouse.waerhouse_injection(enabled=False), "")
        prompt = tools_waerhouse.waerhouse_injection(enabled=True)
        self.assertIn("waerhouse_channels", prompt)
        self.assertIn("waerhouse_send", prompt)
        self.assertIn("waerhouse_read", prompt)

        from core.media_scan import (
            embedded_manifest_sha256,
            manifest_file_sha256,
            official_hash_ok,
            official_pins_ok,
        )

        self.assertEqual(embedded_manifest_sha256(), manifest_file_sha256())
        self.assertEqual(official_pins_ok(), "")
        self.assertTrue(official_hash_ok("core.tools", ROOT / "core" / "tools.py"))

    async def test_deliver_tool_calls_uses_allowed_mentions_none_for_waerhouse(self):
        import discord
        from cogs.events.on_message import OnMessage

        with MockWaerhouseBridge(reply_delay_s=0.03) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            cog = OnMessage(bot)
            msg = _make_message(OWNER_UID)
            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), \
                 patch.object(cog, "_speak_lookup", return_value=("@everyone Researcher says hi", False)):
                ran, *_ = await cog._deliver_tool_calls(
                    msg,
                    [{"name": "waerhouse_channels", "arguments": {}}],
                    "list waerhouse rooms",
                )
            self.assertTrue(ran)
            self.assertGreaterEqual(len(msg.channel.sent), 2)
            # First message is announcement, second is the relayed reply with AllowedMentions.none()
            self.assertEqual(msg.channel.sent[0][0], "Eche used *waerhouse*!")
            mentions = msg.channel.sent[1][1]
            self.assertIsInstance(mentions, discord.AllowedMentions)
            self.assertFalse(mentions.everyone)
            self.assertFalse(mentions.users)
            self.assertFalse(mentions.roles)

    async def test_lazy_mirror_hook_and_agent_context_snippet_injection(self):
        from core import waerhouse_mirror as wm

        with MockWaerhouseBridge(reply_delay_s=0.03) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._hosted_bot()
            called = []

            async def _fake_exchange(ctx, room, sent_msg, replies):
                called.append((room.get("id"), len(replies)))

            with patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), \
                 patch.object(waerhouse_bridge, "INITIAL_POLL_DELAY", 0.01), \
                 patch.object(waerhouse_bridge, "POLL_INTERVAL", 0.01), \
                 patch.object(wm, "on_waerhouse_exchange", side_effect=_fake_exchange), \
                 patch.object(wm, "waerhouse_agent_context_snippet", return_value="Waerhouse agent context:\n[Waerhouse agent Researcher] recent messages:\n- (Dev Chat) earlier note"):
                # Empty when disabled
                self.assertEqual(tools_waerhouse.waerhouse_injection(enabled=False), "")
                # Explicit agent_ids includes snippet
                inj_explicit = tools_waerhouse.waerhouse_injection(
                    enabled=True, agent_ids=[("b99988877766", "Researcher")]
                )
                self.assertIn("earlier note", inj_explicit)

                # Send triggers lazy on_waerhouse_exchange and remembers room agents
                res = await tools.execute(
                    "waerhouse_send",
                    {"room": "Dev Chat", "message": "status check"},
                    ToolContext(bot=bot, message=_make_message(OWNER_UID)),
                )
                self.assertTrue(res.ran)
                self.assertEqual(called, [("r11122233344", 0)])
                waerhouse_relay.cancel_all_watchers()
                self.assertEqual(res.text, "Sent to Dev Chat.")
                self.assertFalse(res.for_model)
                # Room agents are still remembered for waerhouse_injection on subsequent turns
                self.assertIn("earlier note", tools_waerhouse.waerhouse_injection(enabled=True))

                # Subsequent waerhouse_injection(enabled=True) automatically includes snippet
                inj_auto = tools_waerhouse.waerhouse_injection(enabled=True)
                self.assertIn("earlier note", inj_auto)

    def test_derive_bridge_token_domain(self):
        # Verify Contract v1 domain matches mock_waerhouse_bridge
        import hashlib, hmac
        key = "0" * 64
        expected = hmac.new(key.encode("ascii"), b"waerhouse-eche-bridge-v1", hashlib.sha256).hexdigest()
        self.assertEqual(derive_bridge_token(key), expected)


if __name__ == "__main__":
    unittest.main()
