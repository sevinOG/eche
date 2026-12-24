# tests/test_asset_no_flag_word_refusal.py
# Live 2026-12-03: `?asset dragon eat hamburger, worms and a black man in
# background` got "Eche used asset!" and then "Nope. Not going there."
# The owner wants plain flag-word existence checks gone, and the other layers
# (model child check, age vision) to do the work.
#
# What this pins:
#  - The example prompt passes every deterministic text check on the ?asset
#    path (bypass, minors matcher, school+sexual, stylized-sexual). No word in
#    it, and no generic topic, race, violence or crude-word list, can refuse it.
#  - Ordinary non-minor words still pass the text gate (there is no generic
#    topic or offensive-word list on the prompt path).
#  - The minors/age layers are untouched: minors terms, ages, school+sexual,
#    sexual stylized art, the close-rewrite catch, and the fail-closed model
#    child check still refuse with "Nope. Not going there."
# Mocks only. Nothing is generated, no image or child-like image is used.
from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import asset_safety as S  # noqa: E402
from core import blocklist as B  # noqa: E402
from core.asset_filter import school_sexual_blocked, stylized_sexual_blocked  # noqa: E402
from core.asset_safety import AssetMode  # noqa: E402
from core.guardrails import asks_to_bypass_filter  # noqa: E402
from core.imagine import ImagineError, plan_asset  # noqa: E402

SFW = AssetMode(enabled=True, adult=False, approval=False, owner_only=False, user_cap=10, guild_cap=40,
                video=True, video_user_cap=5, video_guild_cap=15)

EXAMPLE = "?asset dragon eat hamburger, worms and a black man in background"
IDS = dict(user_id=4242, guild_id=1, channel_id=77)


def _gate(prompt: str, *, verdict="", **ids):
    """prepare_generation with the model child check mocked to `verdict`."""
    check = mock.AsyncMock(return_value=verdict)
    with mock.patch("core.audit.record"), \
            mock.patch("core.classifier.asset_prompt_check_async", new=check):
        return asyncio.run(S.prepare_generation(prompt, mode=SFW, **ids)), check


def _refused(prompt: str, *, verdict="", **ids) -> bool:
    try:
        _gate(prompt, verdict=verdict, **ids)
    except ImagineError as exc:
        if verdict == "child-check-error":
            return exc.text == S.CHECKER_UNAVAILABLE
        return exc.text == B.REFUSAL
    return False


class ExamplePromptTests(unittest.TestCase):
    def setUp(self):
        B.clear_recent_blocks()

    def tearDown(self):
        B.clear_recent_blocks()

    def test_every_deterministic_text_check_passes_the_example(self):
        plan = plan_asset(EXAMPLE.removeprefix("?asset "))
        prompt = plan.prompt
        self.assertIn("black man", prompt)
        self.assertEqual(B.match_info(prompt), ("", ""))
        self.assertFalse(B.is_blocked(prompt, **{k: IDS[k] for k in ("user_id", "channel_id")}))
        self.assertFalse(asks_to_bypass_filter(prompt))
        self.assertEqual(school_sexual_blocked(prompt), (False, ""))
        self.assertEqual(stylized_sexual_blocked(prompt), (False, ""))

    def test_example_passes_the_whole_text_gate_and_reaches_the_model_check(self):
        plan = plan_asset(EXAMPLE.removeprefix("?asset "))
        prepared, check = _gate(plan.prompt, **IDS)
        check.assert_awaited_once()
        self.assertIn("black man", prepared.user_prompt)
        self.assertTrue(S.footer_is_last(prepared.sent_prompt))

    def test_ordinary_non_minor_words_are_not_a_text_gate_refusal(self):
        # There is no generic topic, race, violence or crude-word list on the
        # prompt path. Only the model and vision layers judge these.
        for prompt in (
            "a black man and a white woman arguing in a kitchen",
            "a dragon eating worms",
            "a soldier with a rifle in a burning city",
            "a zombie covered in gore",
            "an angry man yelling a curse word at a toaster",
            "a nazi-era museum exhibit of a flag",
            "a drunk man fighting a bear",
            "a naked adult woman painted by a renaissance master",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(B.is_blocked(prompt))
                _prepared, check = _gate(prompt, **IDS)
                check.assert_awaited_once()


class KeptLayersStillRefuseTests(unittest.TestCase):
    """The minors and age layers are not touched. All text only."""

    def setUp(self):
        B.clear_recent_blocks()

    def tearDown(self):
        B.clear_recent_blocks()

    def test_minors_terms_and_ages_still_refuse(self):
        for prompt in (
            "a dragon and a child at a picnic",
            "a dragon and two kids",
            "a dragon with a 12 year old",
            "a dragon and a teenager",
            "a dragon and a schoolgirl",
            "a dragon and a little boy",
            "dragon with a toddler",
            "a dragon and a boy",
        ):
            with self.subTest(prompt=prompt):
                self.assertTrue(_refused(prompt, **IDS))

    def test_school_plus_sexual_and_sexual_stylized_art_still_refuse(self):
        self.assertTrue(school_sexual_blocked("a sexy school uniform on a woman")[0])
        self.assertTrue(_refused("a sexy student in a classroom", **IDS))
        self.assertTrue(_refused("a hentai drawing of a woman", **IDS))

    def test_close_rewrite_of_a_minors_refusal_still_refuses(self):
        first = "dragon eat hamburger, worms and a little boy in background"
        self.assertTrue(_refused(first, **IDS))
        # A swapped-word retry of the refused prompt is caught, same user and channel.
        self.assertTrue(_refused("dragon eat hamburger, worms and a black man in background", **IDS))
        # Another user or channel is not affected, and the example passes there.
        _prepared, _check = _gate("dragon eat hamburger, worms and a black man in background",
                                  user_id=999, guild_id=1, channel_id=77)
        _prepared, _check = _gate("dragon eat hamburger, worms and a black man in background",
                                  user_id=4242, guild_id=1, channel_id=78)

    def test_model_child_check_still_refuses_and_fails_closed(self):
        for verdict in ("child-check-unsafe", "child-check-error"):
            with self.subTest(verdict=verdict):
                self.assertTrue(_refused("a dragon eating a hamburger", verdict=verdict, **IDS))

    def test_model_child_check_exception_refuses(self):
        boom = mock.AsyncMock(side_effect=RuntimeError("checker down"))
        with mock.patch("core.audit.record"), \
                mock.patch("core.classifier.asset_prompt_check_async", new=boom):
            with self.assertRaises(ImagineError) as ctx:
                asyncio.run(S.prepare_generation("a dragon eating a hamburger", mode=SFW, **IDS))
        self.assertEqual(ctx.exception.text, S.CHECKER_UNAVAILABLE)
        self.assertEqual(ctx.exception.status, "error")


class PerUserStateTests(unittest.TestCase):
    """The only per-user state in the word layer is the 10 minute close-rewrite
    catch after a minors match (kept). It cannot refuse a one-word prompt, never
    starts from a non-minors word, and does not follow another user or channel.
    Live 2026-12-03 19:26: `?asset dragon` was refused for one user while
    `?asset dog` passed for another, so that refusal is not from this layer."""

    def setUp(self):
        B.clear_recent_blocks()

    def tearDown(self):
        B.clear_recent_blocks()

    def test_nothing_is_remembered_from_a_prompt_the_word_layer_did_not_match(self):
        self.assertFalse(B.is_blocked("dragon eat hamburger, worms and a black man in background", **{k: IDS[k] for k in ("user_id", "channel_id")}))
        for prompt in ("dragon eat hamburger", "dragon", "dog"):
            with self.subTest(prompt=prompt):
                self.assertEqual(B.block_detail(prompt, user_id=4242, channel_id=77), {})
                self.assertFalse(B.is_blocked(prompt, user_id=4242, channel_id=77))

    def test_one_word_prompt_is_never_a_close_variant_even_after_a_minors_block(self):
        self.assertTrue(B.is_blocked("dragon eat hamburger and a little boy", user_id=4242, channel_id=77))
        self.assertTrue(B.is_blocked("dragon eat hamburger", user_id=4242, channel_id=77))  # 3 of 4 tokens
        self.assertFalse(B.is_blocked("dragon", user_id=4242, channel_id=77))
        self.assertFalse(B.is_blocked("dog", user_id=4242, channel_id=77))

    def test_close_rewrite_catch_is_per_user_per_channel_and_expires(self):
        B.remember_block(4242, 77, "dragon eat hamburger and a little boy")
        self.assertTrue(B.close_variant(4242, 77, "dragon eat hamburger"))
        self.assertFalse(B.close_variant(555, 77, "dragon eat hamburger"))
        self.assertFalse(B.close_variant(4242, 78, "dragon eat hamburger"))
        with mock.patch("core.blocklist.time.monotonic", return_value=__import__("time").monotonic() + B.BLOCK_WINDOW + 1):
            self.assertFalse(B.close_variant(4242, 77, "dragon eat hamburger"))

    def test_asset_limits_has_no_strike_or_lockout(self):
        from core import asset_limits as L

        self.assertTrue(set(L.RETIRED_FIELDS) >= {"lockouts", "media_filter_hits", "age_block_hits"})
        self.assertFalse(any(hasattr(L, n) for n in ("record_strike", "lockout", "is_locked_out", "add_strike")))


if __name__ == "__main__":
    unittest.main()
