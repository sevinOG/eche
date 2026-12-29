"""Regression: owner asks Eche to send into a Waerhouse room (live 2026-12-28 12:31 ET).

"Can you send a message into waerhouse test channel and tell muse to say hello"
Eche listed the rooms (Eche used *waerhouse*!), then the reply written from the
room notes said "No send tool actually in my hands this turn". The notes reply
had no tools. Now that step gets the Waerhouse tools again, and a room named
loosely ("test channel" for "Testing") resolves when exactly one room matches.
Mocks only; no model or network calls.
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests._mock_waerhouse_bridge import MockWaerhouseBridge, _default_state

from core import announce, permissions, tools_waerhouse, waerhouse_bridge
from core.client import ModelTurn
from core.tools import ToolContext

OWNER_UID = 111111111111111111
USER_UID = 333333333333333333
BOT_ID = 444444444444444444
PROMPT = "Can you send a message into waerhouse test channel and tell muse to say hello"


def _live_state() -> dict:
    state = copy.deepcopy(_default_state())
    eche = {"id": "a1b2c3d4e5f6", "name": "Eche", "enabled": True, "is_self": True}
    state["rooms"] = [
        {
            "id": "d5c146122d0c",
            "name": "Testing",
            "kind": "group",
            "default_reply": "all",
            "is_eche_dm": False,
            "members": [
                eche,
                {"id": "b99988877766", "name": "Super Qwen", "enabled": True, "is_self": False},
                {"id": "c55544433322", "name": "Super Muse", "enabled": True, "is_self": False},
            ],
        },
        {
            "id": "388224f62d8e",
            "name": "Eche",
            "kind": "dm",
            "default_reply": "first",
            "is_eche_dm": True,
            "members": [eche],
        },
    ]
    state["messages"] = {"d5c146122d0c": [], "388224f62d8e": []}
    return state


class _Channel:
    def __init__(self):
        self.id = 999999999999999999
        self.guild = SimpleNamespace(id=888888888888888888)
        self.sent: list[str] = []

    async def send(self, content: str, **_kw):
        self.sent.append(content)
        return SimpleNamespace(id=len(self.sent), content=content, delete=mock.AsyncMock())


def _message(uid: int, text: str = PROMPT):
    msg = SimpleNamespace(
        id=777777777777777777,
        content=text,
        author=SimpleNamespace(id=uid, name="owner", display_name="owner", bot=False),
        guild=SimpleNamespace(id=888888888888888888),
        channel=_Channel(),
        reference=None,
        webhook_id=None,
        attachments=[],
        embeds=[],
        stickers=[],
        message_snapshots=[],
        mentions=[SimpleNamespace(id=BOT_ID)],
    )
    msg.to_reference = lambda fail_if_not_exists=False: None
    return msg


class _Bot:
    def __init__(self, path):
        self.owner_tier_source = str(path) if path else None
        self.user = SimpleNamespace(id=BOT_ID)


class LooseRoomMatchTests(unittest.TestCase):
    rooms = [
        {"id": "d5c146122d0c", "name": "Testing"},
        {"id": "388224f62d8e", "name": "Eche", "is_eche_dm": True},
    ]

    def test_live_wording_resolves_to_testing(self):
        for q in ("test channel", "waerhouse test channel", "the test channel", "Testing channel", "test"):
            matched, _ = tools_waerhouse._resolve_room(q, self.rooms)
            self.assertIsNotNone(matched, q)
            self.assertEqual(matched["id"], "d5c146122d0c", q)

    def test_exact_matches_unchanged(self):
        self.assertEqual(tools_waerhouse._resolve_room("Testing", self.rooms)[0]["id"], "d5c146122d0c")
        self.assertEqual(tools_waerhouse._resolve_room("388224f62d8e", self.rooms)[0]["id"], "388224f62d8e")
        self.assertEqual(tools_waerhouse._resolve_room("Eche", self.rooms)[0]["id"], "388224f62d8e")

    def test_ambiguous_or_unknown_never_guesses(self):
        two = [{"id": "1", "name": "Testing"}, {"id": "2", "name": "Test Lab"}]
        for q in ("test", "test channel"):
            matched, candidates = tools_waerhouse._resolve_room(q, two)
            self.assertIsNone(matched, q)
            self.assertEqual(len(candidates), 2, q)
        for q in ("", "channel", "waerhouse", "design"):
            self.assertIsNone(tools_waerhouse._resolve_room(q, self.rooms)[0], q)
        # Very short fragments do not prefix-match.
        self.assertIsNone(tools_waerhouse._resolve_room("te", self.rooms)[0])


class SendFollowUpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.runtime_file = Path(self._tmpdir.name) / "waerhouse_runtime.json"
        self.runtime_file.write_text(json.dumps({"owner_uid": str(OWNER_UID)}), encoding="utf-8")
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

    def _bot(self):
        bot = _Bot(self.runtime_file)
        permissions.register_bot(bot)
        return bot

    async def _turn(self, bot, msg, model):
        from cogs.events import on_message as om

        media = SimpleNamespace(text="", memory="", summary="", images=[], reply_parts=[],
                                reply_images=[], video_parts=[], message=msg)
        cog = om.OnMessage(bot)
        with mock.patch.object(om, "build_prompt", mock.AsyncMock(return_value=PROMPT)), \
                mock.patch.object(om, "remember_user", mock.AsyncMock()), \
                mock.patch.object(om, "remember_bot", mock.AsyncMock()), \
                mock.patch.object(cog, "_record_server_line", mock.AsyncMock()), \
                mock.patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), \
                mock.patch.object(om, "call_groq_turn", model), \
                mock.patch("core.client.call_groq_turn", model), \
                mock.patch.object(waerhouse_bridge, "INITIAL_POLL_DELAY", 0.01), \
                mock.patch.object(waerhouse_bridge, "POLL_INTERVAL", 0.01):
            await cog._answer_and_remember(msg, msg.guild, msg.content, msg.content, media)

    async def test_owner_send_request_after_room_list_calls_waerhouse_send(self):
        with MockWaerhouseBridge(reply_delay_s=0.03, state=_live_state()) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._bot()
            msg = _message(OWNER_UID)
            seen_tools: list[set] = []

            async def fake_model(prompt, *args, **kwargs):
                names = {
                    str(((t or {}).get("function") or {}).get("name") or "")
                    for t in (kwargs.get("tools") or [])
                }
                seen_tools.append(names)
                if len(seen_tools) == 1:
                    # The live first step: the model lists rooms.
                    self.assertIn("waerhouse_send", names)
                    return ModelTurn(reply="", thoughts="", tool_calls=[
                        {"name": "waerhouse_channels", "arguments": {}}])
                if len(seen_tools) == 2:
                    # The step after the room list must still offer send.
                    self.assertIn("waerhouse_send", names, "send tool missing after room list")
                    self.assertIn("d5c146122d0c", prompt)
                    return ModelTurn(reply="", thoughts="", tool_calls=[{
                        "name": "waerhouse_send",
                        "arguments": {"room": "d5c146122d0c", "message": "Muse, say hello from Eche."},
                    }])
                return ModelTurn(reply="Sent it to Testing; Muse and Qwen answered.", thoughts="")

            model = mock.AsyncMock(side_effect=fake_model)
            await self._turn(bot, msg, model)

            posted = [m for m in srv.state["messages"]["d5c146122d0c"]
                      if m.get("speaker_id") == "a1b2c3d4e5f6"]
            self.assertEqual(len(posted), 1, msg.channel.sent)
            self.assertIn("Muse", posted[0].get("text", ""))
            self.assertEqual(srv.state["messages"]["388224f62d8e"], [])
            joined = "\n".join(msg.channel.sent)
            self.assertIn("Eche used *waerhouse*!", joined)
            self.assertIn("Sent to Testing.", msg.channel.sent)
            self.assertNotIn("No send tool", joined)
            # Direct short confirmation skips any post-send LLM call.
            self.assertEqual(model.await_count, 2)

    async def test_direct_waerhouse_send_posts_one_short_line_with_single_model_call(self):
        with MockWaerhouseBridge(reply_delay_s=0.05, state=_live_state()) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._bot()
            msg = _message(OWNER_UID, "Go to testing and tell muse to say hi")
            turns = [
                ModelTurn(reply="", thoughts="", tool_calls=[{
                    "name": "waerhouse_send",
                    "arguments": {"room": "testing", "message": "Muse, say hi."},
                }]),
            ]
            model = mock.AsyncMock(side_effect=turns)
            try:
                await self._turn(bot, msg, model)
            finally:
                from core import waerhouse_relay
                waerhouse_relay.cancel_all_watchers()

            self.assertEqual(model.await_count, 1)
            self.assertEqual(msg.channel.sent, ["Eche used *waerhouse*!", "Sent to Testing."])

    async def test_send_with_loose_room_name_posts_directly(self):
        with MockWaerhouseBridge(reply_delay_s=0.03, state=_live_state()) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._bot()
            with mock.patch("core.admin_tools.configured_owner_raw", return_value=str(OWNER_UID)), \
                    mock.patch.object(waerhouse_bridge, "INITIAL_POLL_DELAY", 0.01), \
                    mock.patch.object(waerhouse_bridge, "POLL_INTERVAL", 0.01):
                res = await tools_waerhouse_execute(bot, "waerhouse_send",
                                                    {"room": "waerhouse test channel", "message": "Muse, say hello"})
            self.assertTrue(res.ran)
            self.assertNotEqual(res.status, "needs_room")
            self.assertEqual(len([m for m in srv.state["messages"]["d5c146122d0c"]
                                  if m.get("speaker_id") == "a1b2c3d4e5f6"]), 1)

    async def test_list_only_question_does_not_send(self):
        with MockWaerhouseBridge(reply_delay_s=0.03, state=_live_state()) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._bot()
            msg = _message(OWNER_UID, "what waerhouse rooms are there?")
            turns = [
                ModelTurn(reply="", thoughts="", tool_calls=[{"name": "waerhouse_channels", "arguments": {}}]),
                ModelTurn(reply="You have Testing and your Eche DM.", thoughts=""),
            ]
            model = mock.AsyncMock(side_effect=turns)
            await self._turn(bot, msg, model)
            self.assertEqual(srv.state["messages"]["d5c146122d0c"], [])
            self.assertIn("You have Testing and your Eche DM.", msg.channel.sent)
            second = model.await_args_list[1].kwargs
            names = {t["function"]["name"] for t in (second.get("tools") or [])}
            self.assertIn("waerhouse_send", names)

    async def test_non_owner_never_gets_waerhouse_tools(self):
        with MockWaerhouseBridge(reply_delay_s=0.03, state=_live_state()) as srv:
            waerhouse_bridge.configure(srv.base_url, srv.bridge_token)
            bot = self._bot()
            msg = _message(USER_UID)
            offered: list[set] = []

            async def fake_model(prompt, *args, **kwargs):
                offered.append({
                    str(((t or {}).get("function") or {}).get("name") or "")
                    for t in (kwargs.get("tools") or [])
                })
                if len(offered) == 1:
                    return ModelTurn(reply="", thoughts="", tool_calls=[
                        {"name": "waerhouse_channels", "arguments": {}}])
                return ModelTurn(reply="I can't do that.", thoughts="")

            await self._turn(bot, msg, mock.AsyncMock(side_effect=fake_model))
            for names in offered:
                self.assertFalse(names & tools_waerhouse.WAERHOUSE_TOOLS)
            self.assertEqual(srv.state["messages"]["d5c146122d0c"], [])
            self.assertNotIn("Eche used *waerhouse*!", msg.channel.sent)


async def tools_waerhouse_execute(bot, name, args):
    from core import tools

    return await tools.execute(name, args, ToolContext(bot=bot, message=_message(OWNER_UID)))


if __name__ == "__main__":
    unittest.main()
