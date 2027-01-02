# tests/test_text_tool_call_fallback.py
# Live 2027-01-01 21:35 ET, #unc-chat, provider OpenRouter: Eche posted
#   {"name": "asset", "arguments": {"prompt": "Less monkey more logo", "kind": "image"}}
# The call was recovered from the text, but the asset intent gate declined it
# ("Less monkey more logo" has no request wording), and the declined-tool chat
# retry only runs when the reply is empty. The reply was the JSON, so the JSON
# was posted. A typed call is now removed from the reply, so the retry runs and
# the JSON is never posted. Mocks only; no media.
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import tools as T  # noqa: E402
from core import tools_asset  # noqa: E402

BOT_ID = 1486240665951142079
PAYLOAD = '{"name": "asset", "arguments": {"prompt": "Less monkey more logo", "kind": "image"}}'


def _msg(text):
    return SimpleNamespace(
        id=601,
        content=text,
        author=SimpleNamespace(id=284007193181945857, name="itscrazy", display_name="its crazy", bot=False),
        guild=SimpleNamespace(id=9),
        channel=SimpleNamespace(id=2),
        reference=None,
        attachments=[],
        embeds=[],
        stickers=[],
        message_snapshots=[],
        mentions=[SimpleNamespace(id=BOT_ID)],
    )


class ParserTests(unittest.TestCase):
    names = {"asset"}

    def test_exact_payload(self):
        self.assertEqual(
            T.calls_from_model_text(PAYLOAD, self.names),
            [{"name": "asset", "arguments": {"prompt": "Less monkey more logo", "kind": "image"}}],
        )
        self.assertEqual(T.strip_typed_tool_calls(PAYLOAD, self.names), "")

    def test_fenced(self):
        text = "~~~json\n" + PAYLOAD + "\n~~~"
        text = text.replace("~~~", "\x60\x60\x60")
        self.assertEqual(T.calls_from_model_text(text, self.names)[0]["name"], "asset")
        self.assertEqual(T.strip_typed_tool_calls(text, self.names), "")

    def test_tool_call_tags(self):
        text = "<tool_call>\n" + PAYLOAD + "\n</tool_call>"
        self.assertEqual(T.calls_from_model_text(text, self.names)[0]["name"], "asset")
        self.assertEqual(T.strip_typed_tool_calls(text, self.names), "")

    def test_unknown_name_left_alone(self):
        text = '{"name": "launch_rocket", "arguments": {"prompt": "Less monkey more logo"}}'
        self.assertEqual(T.calls_from_model_text(text, self.names), [])
        self.assertEqual(T.strip_typed_tool_calls(text, self.names), text)

    def test_prose_plus_json_keeps_prose(self):
        text = "On it! " + PAYLOAD
        self.assertEqual(T.calls_from_model_text(text, self.names)[0]["name"], "asset")
        self.assertEqual(T.strip_typed_tool_calls(text, self.names), "On it!")

    def test_parameters_string_arguments_and_openai_shape(self):
        self.assertEqual(
            T.calls_from_model_text('{"name": "asset", "parameters": {"prompt": "logo"}}', self.names),
            [{"name": "asset", "arguments": {"prompt": "logo"}}],
        )
        self.assertEqual(
            T.calls_from_model_text(json.dumps({"name": "asset", "arguments": json.dumps({"prompt": "logo"})}), self.names),
            [{"name": "asset", "arguments": {"prompt": "logo"}}],
        )
        self.assertEqual(
            T.calls_from_model_text(
                json.dumps({"type": "function", "function": {"name": "asset", "arguments": json.dumps({"prompt": "logo"})}}),
                self.names,
            ),
            [{"name": "asset", "arguments": {"prompt": "logo"}}],
        )

    def test_several_calls(self):
        text = PAYLOAD + "\n" + PAYLOAD.replace("Less", "More")
        calls = T.calls_from_model_text(text, self.names)
        self.assertEqual([c["arguments"]["prompt"] for c in calls], ["Less monkey more logo", "More monkey more logo"])
        self.assertEqual(T.strip_typed_tool_calls(text, self.names), "")
        arr = "[" + PAYLOAD + "]"
        self.assertEqual(len(T.calls_from_model_text(arr, self.names)), 1)
        self.assertEqual(T.strip_typed_tool_calls(arr, self.names), "")

    def test_blob_guard(self):
        self.assertTrue(T.looks_like_tool_call_blob(PAYLOAD))
        self.assertFalse(T.looks_like_tool_call_blob("Sure! " + PAYLOAD))
        self.assertFalse(T.looks_like_tool_call_blob('{"hello": "world"}'))
        self.assertFalse(T.looks_like_tool_call_blob("plain reply"))


class DiscordTurnTests(unittest.TestCase):
    def _run(self, turns, *, decline):
        from cogs.events import on_message as om

        msg = _msg("Less monkey more logo")
        media = SimpleNamespace(text="", memory="", summary="", images=[], reply_parts=[],
                                reply_images=[], message=msg)
        cog = om.OnMessage(SimpleNamespace(user=SimpleNamespace(id=BOT_ID)))
        sent: list[str] = []

        async def fake_send(message, content, **kw):
            sent.append(content)

        model = mock.AsyncMock(side_effect=list(turns))
        offered = [{"type": "function", "function": {"name": "asset"}}]
        ran: list[dict] = []

        async def fake_asset(ctx, arguments):
            ran.append(arguments)
            if decline:
                return T.ToolResult(text="", declined=True, name="asset")
            return T.ToolResult(text="", ran=True, name="asset", quiet=True)

        tool = T.Tool(name="asset", description="", handler=fake_asset)
        with mock.patch.object(om, "_send_reply", fake_send), \
                mock.patch.object(om, "build_prompt", mock.AsyncMock(return_value="prompt")), \
                mock.patch.object(om, "author_is_owner", mock.AsyncMock(return_value=False)), \
                mock.patch.object(om, "admin_tools_enabled", lambda: False), \
                mock.patch.object(om, "specs_for", lambda **_kw: offered), \
                mock.patch.object(om, "visible_names", lambda **_kw: {"asset"}), \
                mock.patch.object(om, "remember_user", mock.AsyncMock()), \
                mock.patch.object(om, "remember_bot", mock.AsyncMock()), \
                mock.patch.object(cog, "_record_server_line", mock.AsyncMock()), \
                mock.patch.object(T, "default_tools_enabled", return_value=True), \
                mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
                mock.patch.dict(T._TOOLS, {"asset": tool}), \
                mock.patch("core.announce.announce_tool_use", mock.AsyncMock()), \
                mock.patch.object(om, "call_groq_turn", model):
            asyncio.run(cog._answer_and_remember(msg, None, msg.content, msg.content, media))
        return sent, ran, model.await_count

    def _variants(self):
        fence = "\x60\x60\x60"
        return (PAYLOAD, fence + "json\n" + PAYLOAD + "\n" + fence, "<tool_call>" + PAYLOAD + "</tool_call>")

    def test_typed_call_runs_asset(self):
        from core.client import ModelTurn

        for text in self._variants():
            sent, ran, _ = self._run([ModelTurn(reply=text, thoughts="")], decline=False)
            self.assertEqual(len(ran), 1, text)
            self.assertEqual(ran[0]["prompt"], "Less monkey more logo")
            self.assertFalse(any('"arguments"' in s for s in sent), sent)

    def test_typed_call_declined_never_posts_json(self):
        from core.client import ModelTurn

        for text in self._variants():
            sent, ran, count = self._run(
                [ModelTurn(reply=text, thoughts=""), ModelTurn(reply="Want me to make the logo?", thoughts="")],
                decline=True,
            )
            self.assertEqual(len(ran), 1, text)
            self.assertEqual(count, 2, text)
            self.assertEqual(sent, ["Want me to make the logo?"], text)

    def test_declined_retry_that_prints_json_again_is_not_posted(self):
        from core.client import ModelTurn

        sent, ran, _ = self._run(
            [ModelTurn(reply=PAYLOAD, thoughts=""), ModelTurn(reply=PAYLOAD, thoughts=""),
             ModelTurn(reply=PAYLOAD, thoughts="")],
            decline=True,
        )
        self.assertFalse(any('"arguments"' in s for s in sent), sent)
        self.assertTrue(sent)

    def test_prose_plus_json_declined_keeps_prose(self):
        from core.client import ModelTurn

        sent, ran, _ = self._run([ModelTurn(reply="Sure thing. " + PAYLOAD, thoughts="")], decline=True)
        self.assertEqual(sent, ["Sure thing."])

    def test_unknown_name_is_left_alone(self):
        from core.client import ModelTurn

        text = '{"name": "launch_rocket", "arguments": {"to": "moon"}}'
        sent, ran, _ = self._run([ModelTurn(reply=text, thoughts="")], decline=False)
        self.assertEqual(ran, [])
        self.assertEqual(sent, [text])


if __name__ == "__main__":
    unittest.main()
