"""A picture is never watched (live 2026-12-31 13:21 ET).

Someone posted a JPEG meme; a user replied to it with only "@eche". The model called
watch_video, "Eche used watch_video!" was posted, and watch_video answered that the
attachment "isn't a video or audio file". A picture on the message or on the message it
replies to goes to the chat model as vision input, and a watch_video call on such a turn
is declined before the usage line is posted.

Mocks only: no real picture, clip or model is used.
"""
from __future__ import annotations

import asyncio
import io
import os
import sys
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

import unittest  # noqa: E402

from PIL import Image  # noqa: E402

from tests.test_refinement import ModelTurn  # noqa: E402
from tests.test_watch_auto import BOT_ID, ChatTurn, author, message, video  # noqa: E402
from tests.test_chat_media_view import Att, msg as media_msg  # noqa: E402
from core import chat_media as cm  # noqa: E402
from core import message_media as mm  # noqa: E402
from core import tools as T  # noqa: E402
from core import tools_watch as W  # noqa: E402
from core import watch_auto as A  # noqa: E402


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (480, 640), (120, 110, 100)).save(buf, "JPEG")
    return buf.getvalue()


def jpeg(name="meme.jpg", kind="image/jpeg"):
    return Att(jpeg_bytes(), name, kind, 557)


def meme_post(attachments=None):
    return SimpleNamespace(
        id=8001, content="maybe i should do a little hallucinatin", author=author(43),
        attachments=[jpeg()] if attachments is None else list(attachments), embeds=[],
        message_snapshots=[],
    )


def bare_reply(replied):
    m = message("<@1>", replied=replied)
    m.mentions = [SimpleNamespace(id=BOT_ID)]
    return m


class ReplyJpegIsVisionInput(unittest.TestCase):
    def test_replied_to_jpeg_is_collected_as_a_reply_picture(self):
        orig = media_msg("meme", [jpeg()], mid=50)
        reply = media_msg("", [], ref=orig, mid=51)

        async def go():
            media = await mm.collect_discord_media(reply)
            cm.prepare_viewed(media, reply)
            return media

        media = asyncio.run(go())
        self.assertEqual(len(media.reply_images), 1)
        self.assertEqual(len(media.reply_parts), 1)
        self.assertEqual(media.reply_parts[0]["type"], "image_url")

    def test_auto_watch_does_not_pick_a_replied_to_jpeg(self):
        call, reason = asyncio.run(A.plan(bare_reply(meme_post()), "(no content)", bot_user_id=BOT_ID))
        self.assertIsNone(call)
        self.assertEqual(reason, "none")


class PictureOnlyCheck(unittest.TestCase):
    def check(self, m, args=None):
        return asyncio.run(W.picture_only_turn(m, args or {}))

    def test_bare_reply_to_jpeg(self):
        self.assertTrue(self.check(bare_reply(meme_post())))

    def test_jpeg_on_the_message_itself(self):
        self.assertTrue(self.check(message("<@1> what's this", [jpeg()])))

    def test_png_without_content_type(self):
        self.assertTrue(self.check(message("<@1>", [jpeg("pic.png", None)])))

    def test_video_reply_is_not_picture_only(self):
        self.assertFalse(self.check(bare_reply(meme_post([video()]))))

    def test_voice_message_is_not_picture_only(self):
        self.assertFalse(self.check(message("<@1>", [video("voice-message.ogg", "audio/ogg")])))

    def test_picture_plus_video_is_watched(self):
        self.assertFalse(self.check(message("<@1>", [jpeg(), video()])))

    def test_naming_a_video_keeps_the_look_back(self):
        self.assertFalse(self.check(message("<@1> watch the video", replied=meme_post())))

    def test_pointing_at_a_message_is_left_alone(self):
        self.assertFalse(self.check(bare_reply(meme_post()), {"message_id": "123456789012345678"}))

    def test_no_attachment_is_left_alone(self):
        self.assertFalse(self.check(message("<@1> hello")))


class ModelCallsWatchOnJpeg(ChatTurn):
    def setUp(self):
        super().setUp()
        self.watch_tools = {"watch_video", "web_search"}
        self.announced = mock.AsyncMock(return_value=True)
        p = mock.patch("core.announce.announce_tool", self.announced)
        # Insert, don't append: ChatTurn.tearDown stops patches in list order, and this
        # patch sits on top of ChatTurn's own announce_tool patch. Stopping it last would
        # put that mock back and leak it into every later test.
        self.patches.insert(0, p)
        p.start()

    def test_bare_reply_to_jpeg_declines_watch_without_announcing(self):
        img = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/"}}
        media = SimpleNamespace(text="Replied-to message:\nAttachment: meme.jpg (image/jpeg, 8 KB)",
                                images=[], summary="", memory="", reply_images=[], reply_parts=[img],
                                video_parts=[])
        self.first.side_effect = [
            ModelTurn(reply="", tool_calls=[{"name": "watch_video", "arguments": {}}]),
            ModelTurn(reply="A stone face that says go ahead, get in. Bold move."),
        ]
        self.answer(bare_reply(meme_post()), media)
        self.announced.assert_not_called()
        self.assertEqual(self.watch_calls, 0)
        self.assertEqual(self.sent, ["A stone face that says go ahead, get in. Bold move."])
        self.assertNotIn(W.NOT_A_VIDEO, " ".join(self.sent))
        # The replied-to picture reached every model call as vision input.
        for call in self.first.call_args_list:
            self.assertEqual(call.kwargs.get("images"), [img])

    def test_real_video_reply_still_watches(self):
        theirs = meme_post([video()])
        self.answer(message("<@1> what's going on here", replied=theirs))
        self.assertEqual(self.watch_calls, 1)
        self.announced.assert_called()

    def test_execute_declines_picture_before_usage_line(self):
        ctx = T.ToolContext(bot=None, message=bare_reply(meme_post()))
        with mock.patch.object(T, "default_tools_enabled", lambda: True), \
                mock.patch.object(T, "tool_prompt_enabled", lambda _n: True), \
                mock.patch("core.announce.announce_tool_use", mock.AsyncMock(return_value=True)) as ann:
            result = asyncio.run(T.execute("watch_video", {}, ctx))
        self.assertTrue(result.declined)
        self.assertFalse(result.ran)
        ann.assert_not_called()
