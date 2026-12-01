# tests/test_discord_reply_chunks.py
# Channel replies used to be hard-trimmed to ~64 tokens and ended with an
# ellipsis (live 2026-12-01: a search answer about the 970 Pro was cut at
# "health drops and..."). A long reply is now posted in full, split across
# Discord messages at paragraph, sentence, or word boundaries. Mocks only.
from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import client as C  # noqa: E402
from core.client import ModelTurn  # noqa: E402
from cogs.events import on_message as om  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def _long_reply(*, paragraphs: int = 16, sentence: str | None = None) -> str:
    sentence = sentence or (
        "The 970 Pro is generally regarded as one of Samsung's more reliable "
        "consumer NVMe drives and is explicitly listed as unaffected in 2023 "
        "reports of rapid health drops and firmware trouble on other models."
    )
    blocks = []
    for i in range(paragraphs):
        blocks.append(f"Paragraph {i + 1}. {sentence}")
    return "\n\n".join(blocks)


class DiscordChunkTests(unittest.TestCase):
    def test_chunks_stay_under_the_limit_and_drop_nothing(self):
        text = _long_reply()
        self.assertGreater(len(text), C.REPLY_MAX_CHARS)
        chunks = C.discord_chunks(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), C.REPLY_MAX_CHARS)
            self.assertFalse(chunk.endswith("\u2026"))
            self.assertFalse(chunk.endswith("..."))
        joined = " ".join(chunks)
        for word in text.split():
            self.assertIn(word, joined)
        # Reconstructing from chunks covers every character of content.
        compact_src = "".join(text.split())
        compact_out = "".join(joined.split())
        self.assertEqual(compact_out, compact_src)

    def test_search_style_reply_is_not_ended_with_an_ellipsis(self):
        # The live cut started after a finished sentence and died mid-quote.
        text = (
            'Nah, that\'s not it. "The 970 Pro... is generally regarded as one '
            "of Samsung's more reliable consumer NVMe drives\" and is "
            '"explicitly listed as unaffected in 2023 reports of rapid health '
            'drops and firmware recalls on some later consumer drives."'
        )
        chunks = C.discord_chunks(text)
        self.assertEqual(chunks, [text])
        self.assertFalse(chunks[0].endswith("\u2026"))

    def test_legacy_64_token_setting_uses_the_new_default(self):
        with mock.patch.object(C, "_completion_setting", return_value=64):
            self.assertEqual(C.channel_completion_tokens(), C.CHAT_COMPLETION_TOKENS)
        with mock.patch.object(C, "_completion_setting", return_value=256):
            self.assertEqual(C.channel_completion_tokens(), 256)
        self.assertGreaterEqual(C.CHAT_COMPLETION_TOKENS, 1024)
        self.assertEqual(C.LEGACY_CHAT_COMPLETION_TOKENS, 64)


class PostChunksTests(unittest.TestCase):
    def test_long_reply_is_sent_in_full_across_messages(self):
        text = _long_reply()
        self.assertGreater(len(text), C.REPLY_MAX_CHARS)
        posted = []

        async def send(chunk, **_k):
            posted.append(chunk)
            return SimpleNamespace(id=len(posted))

        msg = SimpleNamespace(
            channel=SimpleNamespace(send=send),
            to_reference=lambda **_k: None,
        )
        with mock.patch.object(om, "_public_reply", lambda _m, content: content):
            run(om._post_chunks(msg, text))
        self.assertGreater(len(posted), 1)
        compact_src = "".join(text.split())
        compact_out = "".join("".join(posted).split())
        self.assertEqual(compact_out, compact_src)
        for chunk in posted:
            self.assertLessEqual(len(chunk), C.REPLY_MAX_CHARS)
            self.assertFalse(chunk.endswith("\u2026"))
            self.assertNotIn("\u2026", chunk[-4:] if chunk else "")


class SettleKeepsTextTests(unittest.TestCase):
    def test_cut_search_reply_is_not_trimmed_to_an_ellipsis(self):
        cut = (
            'Nah, that\'s not it. "The 970 Pro... is generally regarded as one '
            "of Samsung's more reliable consumer NVMe drives\" and is "
            '"explicitly listed as unaffected in 2023 reports of rapid health '
            "drops and"
        )
        turn = ModelTurn(cut, "", [], False, True)

        async def fake(*_a, **_k):
            return ModelTurn("", "", [], False, False)

        with mock.patch.object(C, "call_groq_turn", fake):
            out = run(C.settle_cut_reply(turn, "prompt", 1, max_completion_tokens=64))
        self.assertEqual(out.reply, cut)
        self.assertFalse(out.reply.endswith("\u2026"))
        # The first finished sentence is not kept at the expense of the rest.
        self.assertIn("rapid health drops and", out.reply)

    def test_call_path_does_not_fit_a_long_reply_to_the_visible_cap(self):
        # Thinking headroom used to let the model write more than the channel
        # cap, then fit_channel_length trimmed it with an ellipsis. The helper
        # still shortens when called directly; the Discord call no longer uses it.
        long = _long_reply()
        fitted = C.fit_channel_length(long, 64)
        self.assertNotEqual(fitted, long)
        self.assertTrue(fitted.endswith("\u2026"))
        src = Path(C.__file__).read_text()
        after = src.split("cut = reply_was_cut(reason) and not calls and not quota", 1)[1]
        before_overflow = after.split("def _is_overflow_reply", 1)[0]
        self.assertNotIn("fit_channel_length", before_overflow)
        self.assertNotIn("trim_cut_text", before_overflow)


if __name__ == "__main__":
    unittest.main()
