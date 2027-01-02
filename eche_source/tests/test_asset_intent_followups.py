# tests/test_asset_intent_followups.py
# Live 2027-01-01 21:35 ET: "Less monkey more logo", a reply to the earlier
# "Generate a logo/avatar for an agent named chimpbot" turn, was declined as
# no-request-wording although the model chose the asset tool. The gate now
# also allows (a) a refinement that replies to, or shortly follows, an
# image/asset turn, and (b) a short bare visual request ("logo", "pfp").
# Mocks only; nothing is generated.
from __future__ import annotations

import asyncio
import datetime as dt
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import asset_intent as AI  # noqa: E402
from core import tools_asset as TA  # noqa: E402

BASE = dt.datetime(2027, 1, 1, 21, 35, tzinfo=dt.timezone.utc)
EARLIER = "Generate a logo/avatar for an agent named chimpbot"
PROMPT = "Less monkey more logo"


def _item(who, text, minutes, attachments=None):
    return SimpleNamespace(author=SimpleNamespace(id=who), content=text, embeds=[],
                           attachments=attachments or [],
                           created_at=BASE - dt.timedelta(minutes=minutes))


def _ctx(text, history, *, replied_to=None, voice=False):
    class Channel:
        id = 3

        def history(self, limit=None, before=None):
            async def gen():
                for item in history[:limit]:
                    yield item
            return gen()

    ref = SimpleNamespace(resolved=replied_to) if replied_to is not None else None
    message = SimpleNamespace(content=text, reference=ref, channel=Channel(),
                              created_at=None if voice else BASE,
                              author=SimpleNamespace(id=5), guild=SimpleNamespace(id=2, me=SimpleNamespace(id=99)))
    if voice:
        message._real_channel = message.channel
    return SimpleNamespace(message=message, bot=SimpleNamespace(user=SimpleNamespace(id=99)))


def _run(ctx, prompt=PROMPT):
    rows = []
    with mock.patch("core.audit.record", side_effect=lambda ev, **f: rows.append((ev, f)) or {}), \
            mock.patch.object(TA, "_allowed", side_effect=RuntimeError("past the gate")):
        try:
            result = asyncio.run(TA.make_asset(ctx, {"prompt": prompt}))
        except RuntimeError:
            return "passed", rows
    return ("declined" if result.declined else "other"), rows


class WordingTests(unittest.TestCase):
    def test_refinements(self):
        for text in ("Less monkey more logo", "make it blue", "again", "redo", "another one",
                     "more like a fox", "same but darker", "it but in blue"):
            self.assertTrue(AI.is_refinement(text), text)
        for text in ("what the heck man", "lmao ok how about now", "describe the image", ""):
            self.assertFalse(AI.is_refinement(text), text)

    def test_visual_noun_requests(self):
        for text in ("logo", "avatar", "pfp", "wallpaper of mountains", "a logo for chimpbot",
                     "logo please", "<@99> avatar"):
            self.assertTrue(AI.is_visual_noun_request(text), text)
        for text in ("nice logo", "I like that logo", "the logo is ugly", "your logo", "what logo",
                     "lol", "what the heck man", ""):
            self.assertFalse(AI.is_visual_noun_request(text), text)


class GateTests(unittest.TestCase):
    def test_935_reply_to_image_turn(self):
        earlier = _item(5, EARLIER, 1)
        outcome, rows = _run(_ctx("Less monkey more logo", [], replied_to=earlier))
        self.assertEqual(outcome, "passed")
        self.assertIn("refinement-after-image-turn", [f.get("reason") for ev, f in rows if ev == "asset-request"])

    def test_refinement_shortly_after_image_turn(self):
        for text in ("Less monkey more logo", "more like a fox"):
            outcome, _ = _run(_ctx(text, [_item(99, "Eche used *asset*!", 1), _item(5, EARLIER, 2)]), prompt=text)
            self.assertEqual(outcome, "passed", text)

    def test_refinement_after_posted_picture(self):
        pic = _item(99, "", 1, attachments=[SimpleNamespace(content_type="image/png", filename="asset.png")])
        outcome, _ = _run(_ctx("Less monkey more logo", [pic]))
        self.assertEqual(outcome, "passed")

    def test_refinement_without_image_turn_declined(self):
        history = [_item(99, "hey, how's it going?", 1), _item(5, "not much", 2)]
        outcome, _ = _run(_ctx("Less monkey more logo", history))
        self.assertEqual(outcome, "declined")

    def test_refinement_long_after_image_turn_declined(self):
        outcome, _ = _run(_ctx("Less monkey more logo", [_item(5, EARLIER, 45)]))
        self.assertEqual(outcome, "declined")

    def test_visual_noun_request_passes(self):
        for text in ("logo", "avatar", "pfp", "wallpaper of mountains"):
            outcome, _ = _run(_ctx(text, []), prompt=text)
            self.assertEqual(outcome, "passed", text)

    def test_unrelated_chat_still_declined(self):
        history = [_item(99, "Eche used *asset*!", 1), _item(5, EARLIER, 2)]
        for text in ("what the heck man", "lmao ok how about now", "nice logo", "I like that logo",
                     "the logo is ugly"):
            outcome, _ = _run(_ctx(text, history), prompt="a logo")
            self.assertEqual(outcome, "declined", text)

    def test_voice_turn_shares_gate(self):
        # A spoken turn has no reply reference; the channel history decides.
        outcome, _ = _run(_ctx("Less monkey more logo", [_item(5, EARLIER, 1)], voice=True))
        self.assertEqual(outcome, "passed")
        outcome, _ = _run(_ctx("Less monkey more logo", [_item(5, "hello there", 1)], voice=True))
        self.assertEqual(outcome, "declined")
        outcome, _ = _run(_ctx("logo", [], voice=True), prompt="logo")
        self.assertEqual(outcome, "passed")


if __name__ == "__main__":
    unittest.main()
