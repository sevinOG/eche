# tests/test_thread_plan_echo.py
# Live 2026-11-30 20:49-20:50 ET (gemma-4-26B, 4096 ctx). "Open a thread and
# write a short story" opened a thread whose eight posts were the plan, one
# numbered line at a time ("1. Introduce ... 2. Describe ..."). The next two
# asks (no "thread" word) had the model call the thread tool with no text;
# the tool declined, and the empty-output marker "..." was posted as the
# reply both times, so Eche looked like it had stopped answering.
# Mocks only. No media, no network.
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

from core import tools as T  # noqa: E402
from core import tools_thread as TT  # noqa: E402
from core import turn_order  # noqa: E402

BOT_ID = 1486240665951142079

PLAN = (
    "1. Introduce the narrator and his talking vintage car, and the garage at night.\n"
    "2. Describe how their banter turns into flirting under the hood light.\n"
    "3. End with the two of them driving off at dawn."
)


class EchoDetectTests(unittest.TestCase):
    def test_copied_plan_lines_are_an_echo(self):
        self.assertTrue(TT.echoes_plan(
            "1. Introduce the narrator and his talking vintage car, and the garage at night.", PLAN))
        self.assertTrue(TT.echoes_plan(
            "2. Describe how their banter turns into flirting under the hood light.\n"
            "3. End with the two of them driving off at dawn.", PLAN))
        # A cut copy with an ellipsis is still the plan line.
        self.assertTrue(TT.echoes_plan("Describe how their banter turns into flirting\u2026", PLAN))

    def test_real_post_is_not_an_echo(self):
        post = (
            "The garage smelled of oil and rain. Marcus ran a hand along the fender, "
            "and the old car purred his name in a voice like warm gravel."
        )
        self.assertFalse(TT.echoes_plan(post, PLAN))

    def test_post_with_one_plan_line_and_prose_is_not_an_echo(self):
        post = (
            "1. Introduce the narrator and his talking vintage car, and the garage at night.\n"
            "The garage smelled of oil and rain, and the car spoke first."
        )
        self.assertFalse(TT.echoes_plan(post, PLAN))

    def test_no_plan_lines_never_echoes(self):
        self.assertFalse(TT.echoes_plan("anything at all here", ""))
        self.assertFalse(TT.echoes_plan("", PLAN))


def _turn(reply, cut=False):
    return SimpleNamespace(reply=reply, cut=cut, quota=False, tool_calls=[])


class ExecuteEchoTests(unittest.TestCase):
    def _run(self, replies):
        sent: list[str] = []

        class FakeThread:
            async def send(self, text):
                sent.append(text)

        model = mock.AsyncMock(side_effect=[_turn(r) for r in replies])
        ctx = SimpleNamespace(message=SimpleNamespace(content="x"))
        with mock.patch("core.client.call_groq_turn", model), \
                mock.patch.object(TT, "_search_tools", lambda: []):
            body = asyncio.run(TT._execute(ctx, FakeThread(), PLAN, [], "story"))
        return body, sent, model

    def test_echo_is_not_posted_and_the_round_is_asked_again(self):
        prose = "The garage smelled of oil and rain. The car said his name like a secret."
        body, sent, model = self._run([
            "1. Introduce the narrator and his talking vintage car, and the garage at night.",
            prose,
            "DONE",
        ])
        self.assertEqual(sent, [prose])
        self.assertEqual(body, prose)
        retry_prompt = model.await_args_list[1].args[0]
        self.assertIn(TT._ECHO_NUDGE, retry_prompt)
        # The nudge is dropped once a real post went up.
        self.assertNotIn(TT._ECHO_NUDGE, model.await_args_list[2].args[0])

    def test_a_model_that_only_echoes_posts_nothing_and_stops(self):
        line = "2. Describe how their banter turns into flirting under the hood light."
        body, sent, model = self._run([line] * (TT.THREAD_STEPS + 2))
        self.assertEqual(sent, [])
        self.assertEqual(body, "")
        self.assertEqual(model.await_count, TT._PLAN_ECHO_RETRIES + 1)


class ExecuteShapeTests(unittest.TestCase):
    def test_execute_rules_ask_for_the_post_not_the_plan_line(self):
        from core.prompt_text import system_text

        text = system_text(job="execute")
        self.assertIn("not the plan line", text)
        self.assertNotIn("Write the next point that is not in Already posted", text)
        self.assertNotIn("still write the plan", text)

    def test_new_rule_lines_are_dropped_if_the_model_repeats_them(self):
        from core import client

        self.assertTrue(client._INSTRUCTION_ECHO.match(
            "Write the post for the next plan line that is not in Already posted, and nothing else."))
        self.assertTrue(client._INSTRUCTION_ECHO.match("If those results are empty, still write the post."))


class PlaceholderTests(unittest.TestCase):
    def test_placeholder_marks(self):
        from cogs.events.on_message import placeholder_reply

        for text in ("...", " \u2026 ", ". . .", "--", "\u2014"):
            self.assertTrue(placeholder_reply(text), text)
        for text in ("", "   ", "ok", "lol...", "\U0001F602", "?", "no."):
            self.assertFalse(placeholder_reply(text), text)


def _msg(text):
    return SimpleNamespace(
        id=602,
        content=text,
        author=SimpleNamespace(id=284007193181945857, name="archwigger", display_name="i doubt it", bot=False),
        guild=SimpleNamespace(id=9),
        channel=SimpleNamespace(id=2),
        reference=None,
        attachments=[],
        embeds=[],
        stickers=[],
        message_snapshots=[],
        mentions=[SimpleNamespace(id=BOT_ID)],
    )


class DeclinedThreadReplyTests(unittest.TestCase):
    def setUp(self):
        turn_order.reset()

    def tearDown(self):
        turn_order.reset()

    def _answer(self, first, second):
        from cogs.events import on_message as om

        msg = _msg("write a short story about a man and a talking car")
        media = SimpleNamespace(text="", memory="", summary="", images=[], reply_parts=[],
                                reply_images=[], message=msg)
        cog = om.OnMessage(SimpleNamespace(user=SimpleNamespace(id=BOT_ID)))
        sent: list[str] = []

        async def fake_send(message, content):
            sent.append(content)

        model = mock.AsyncMock(side_effect=[first, second])
        offered = [{"type": "function", "function": {"name": "thread"}},
                   {"type": "function", "function": {"name": "duckduckgo"}}]
        with mock.patch.object(om, "_send_reply", fake_send), \
                mock.patch.object(om, "build_prompt", mock.AsyncMock(return_value="prompt")), \
                mock.patch.object(om, "author_is_owner", mock.AsyncMock(return_value=False)), \
                mock.patch.object(om, "admin_tools_enabled", lambda: False), \
                mock.patch.object(om, "specs_for", lambda **_kw: offered), \
                mock.patch.object(om, "visible_names", lambda **_kw: {"thread", "duckduckgo"}), \
                mock.patch.object(om, "remember_user", mock.AsyncMock()), \
                mock.patch.object(om, "remember_bot", mock.AsyncMock()), \
                mock.patch.object(cog, "_record_server_line", mock.AsyncMock()), \
                mock.patch.object(T, "default_tools_enabled", return_value=True), \
                mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
                mock.patch("core.audit.record", side_effect=lambda event, **kw: {}), \
                mock.patch.object(om, "call_groq_turn", model):
            asyncio.run(cog._answer_and_remember(msg, None, msg.content, msg.content, media))
        return sent, model

    def test_empty_marker_with_a_declined_thread_call_gets_the_retry(self):
        from core.client import ModelTurn

        first = ModelTurn(reply="...", thoughts="", tool_calls=[{"name": "thread", "arguments": {}}])
        second = ModelTurn(reply="The garage smelled of oil and rain.", thoughts="")
        sent, model = self._answer(first, second)
        self.assertEqual(model.await_count, 2)
        names = {t["function"]["name"] for t in (model.await_args_list[1].kwargs.get("tools") or [])}
        self.assertNotIn("thread", names)
        self.assertEqual(sent, ["The garage smelled of oil and rain."])

    def test_a_second_empty_marker_posts_the_fallback_not_dots(self):
        from cogs.events import on_message as om
        from core.client import ModelTurn

        first = ModelTurn(reply="...", thoughts="", tool_calls=[{"name": "thread", "arguments": {}}])
        second = ModelTurn(reply="...", thoughts="")
        sent, _model = self._answer(first, second)
        self.assertEqual(len(sent), 1)
        self.assertNotEqual(sent, ["..."])
        self.assertIn(sent[0], set(om.EMPTY_REPLY_TEXTS.values()) | {om.EMPTY_REPLY_FALLBACK})


class BarrierTimeoutTests(unittest.TestCase):
    def setUp(self):
        turn_order.reset()

    def tearDown(self):
        turn_order.reset()

    def test_a_stuck_summary_does_not_silence_the_speaker(self):
        async def main():
            gate = asyncio.Event()

            async def stuck():
                await gate.wait()

            task = turn_order.schedule_summary("k", stuck)
            ok = await turn_order.before_reply("k", timeout=0.05)
            self.assertFalse(ok)
            self.assertFalse(task.done())  # left running, not cancelled
            gate.set()
            await task
            self.assertTrue(await turn_order.before_reply("k", timeout=0.05))

        asyncio.run(main())

    def test_a_summary_never_waits_on_itself(self):
        async def main():
            seen = []

            async def job():
                seen.append(await turn_order.before_reply("k", timeout=5))

            await turn_order.schedule_summary("k", job)
            self.assertEqual(seen, [True])

        asyncio.run(main())

    def test_env_wait_bound(self):
        with mock.patch.dict("os.environ", {"ECHE_SUMMARY_WAIT_S": "12"}):
            self.assertEqual(turn_order._summary_wait_s(), 12.0)
        with mock.patch.dict("os.environ", {"ECHE_SUMMARY_WAIT_S": "bad"}):
            self.assertEqual(turn_order._summary_wait_s(), turn_order.SUMMARY_WAIT_S)


class ThreadDeadlineTests(unittest.TestCase):
    def test_no_round_starts_after_the_deadline(self):
        sent: list[str] = []

        class FakeThread:
            async def send(self, text):
                sent.append(text)

        prose = ["The garage smelled of oil and rain, and the car spoke first.",
                 "Marcus laughed and leaned on the warm fender to answer it."]
        model = mock.AsyncMock(side_effect=[_turn(p) for p in prose] + [_turn("never")] * 8)
        ticks = iter([0.0, 0.0, 1.0, 999.0, 999.0, 999.0])
        ctx = SimpleNamespace(message=SimpleNamespace(content="x"))

        async def main():
            loop = asyncio.get_running_loop()
            with mock.patch.object(loop, "time", lambda: next(ticks, 999.0)), \
                    mock.patch("core.client.call_groq_turn", model), \
                    mock.patch.object(TT, "_search_tools", lambda: []), \
                    mock.patch.object(TT, "_thread_deadline_s", lambda: 100.0):
                return await TT._execute(ctx, FakeThread(), PLAN, [], "story")

        body = asyncio.run(main())
        self.assertEqual(model.await_count, 2)
        self.assertEqual(sent, prose)
        self.assertIn(prose[1], body)

    def test_env_deadline(self):
        with mock.patch.dict("os.environ", {"ECHE_THREAD_DEADLINE_S": "30"}):
            self.assertEqual(TT._thread_deadline_s(), 30.0)
        with mock.patch.dict("os.environ", {"ECHE_THREAD_DEADLINE_S": "-1"}):
            self.assertEqual(TT._thread_deadline_s(), TT.THREAD_DEADLINE_S)


if __name__ == "__main__":
    unittest.main()
