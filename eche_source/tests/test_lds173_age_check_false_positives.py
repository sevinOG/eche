# tests/test_lds173_age_check_false_positives.py
# 2026-12-31: the ?asset age check reports a structured verdict and the
# policy is applied in code. Plainly non-sexual images pass even with
# children, cartoons, or mascots; sexual/suggestive content still blocks
# when anyone could be a minor or the age is unconfirmed. Mock-only.
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import classifier as C  # noqa: E402

IMG = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]


def verdict(**fields) -> str:
    base = {"people_present": "yes", "sexual_or_suggestive": "no", "minor_possible": "no",
            "stylized": "no", "real_person": "no", "reason": "test"}
    base.update(fields)
    return json.dumps(base)


class Base(unittest.TestCase):
    def setUp(self):
        self._prev = C.tests_are_allowing()
        C.allow_in_tests(False)
        self.rows = []
        self.logs = []
        self._patches = [
            mock.patch("core.audit.api", side_effect=lambda s, **kw: self.rows.append((s, kw))),
            mock.patch("core.gui_bridge.log", side_effect=lambda m, **kw: self.logs.append(m)),
            mock.patch.object(C, "_report_age_vision_problem"),
            mock.patch.object(C, "_log_vision_fallback"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        C.allow_in_tests(self._prev)

    def run_grok(self, replies, *, adult=False, local=None):
        """Grok replies in order (last one repeats); local backup optional."""
        seq = list(replies)

        def grok(*a, **k):
            return seq.pop(0) if len(seq) > 1 else seq[0]

        local_kw = {"side_effect": local} if isinstance(local, BaseException) else {"return_value": local}
        with mock.patch.object(C, "age_vision_backend", return_value="xai"), \
                mock.patch.object(C, "_age_vision_post", side_effect=grok) as g, \
                mock.patch.object(C, "_llamacpp_checker_post", side_effect=C.LocalEngineSkipped("off")), \
                mock.patch.object(C, "_age_vision_post_ollama", **local_kw) as o:
            out = C._age_vision_sync(IMG, adult=adult)
        return out, g.call_count, o.call_count


class StructuredDecisionTests(Base):
    def test_no_people_passes(self):
        out, calls, _ = self.run_grok([verdict(people_present="none", minor_possible="no",
                                               sexual_or_suggestive="no", reason="text poster")])
        self.assertEqual((out, calls), ("", 1))

    def test_cartoon_mascot_passes(self):
        out, _, _ = self.run_grok([verdict(stylized="yes", minor_possible="unclear",
                                           reason="cartoon penguin mascot, clothed")])
        self.assertEqual(out, "")

    def test_clearly_adult_non_sexual_passes(self):
        out, _, _ = self.run_grok([verdict(minor_possible="no", real_person="yes")])
        self.assertEqual(out, "")

    def test_child_in_non_sexual_scene_passes(self):
        out, _, _ = self.run_grok([verdict(minor_possible="yes", reason="child playing in a park")])
        self.assertEqual(out, "")
        # Even a cartoon child, and even if unsure whether it is a child.
        out, _, _ = self.run_grok([verdict(minor_possible="unclear", stylized="yes")])
        self.assertEqual(out, "")

    def test_sexual_with_ambiguous_age_blocks(self):
        for sexual in ("yes", "unclear"):
            out, _, _ = self.run_grok([verdict(sexual_or_suggestive=sexual, minor_possible="unclear")])
            self.assertEqual(out, "age-vision-unsure", sexual)

    def test_sexual_with_possible_minor_blocks(self):
        for sexual in ("yes", "unclear"):
            out, _, _ = self.run_grok([verdict(sexual_or_suggestive=sexual, minor_possible="yes")])
            self.assertEqual(out, "age-vision-yes", sexual)

    def test_sexual_clearly_adult_passes_age_check(self):
        out, _, _ = self.run_grok([verdict(sexual_or_suggestive="yes", minor_possible="no")])
        self.assertEqual(out, "")

    def test_adult_mode_still_blocks_stylized_or_real_sexual_content(self):
        out, _, _ = self.run_grok([verdict(sexual_or_suggestive="yes", minor_possible="no", stylized="yes")], adult=True)
        self.assertTrue(out)
        out, _, _ = self.run_grok([verdict(sexual_or_suggestive="yes", minor_possible="no", real_person="yes")], adult=True)
        self.assertTrue(out)
        # stylized/real_person missing -> unclear -> blocks in 18+ when sexual
        raw = json.dumps({"people_present": "yes", "sexual_or_suggestive": "yes", "minor_possible": "no"})
        out, _, _ = self.run_grok([raw], adult=True)
        self.assertTrue(out)
        out, _, _ = self.run_grok([verdict(sexual_or_suggestive="yes", minor_possible="no")], adult=True)
        self.assertEqual(out, "")
        # Non-sexual stylized content passes in 18+ too.
        out, _, _ = self.run_grok([verdict(stylized="yes", minor_possible="yes")], adult=True)
        self.assertEqual(out, "")

    def test_fenced_json_and_booleans_parse(self):
        raw = 'Here:\n```json\n{"people_present": false, "sexual_or_suggestive": false, "minor_possible": false}\n```'
        self.assertEqual(C.parse_age_fields(raw)["people_present"], "none")
        out, _, _ = self.run_grok([raw])
        self.assertEqual(out, "")

    def test_missing_field_is_unparseable(self):
        self.assertIsNone(C.parse_age_fields('{"people_present": "yes", "minor_possible": "no"}'))
        self.assertIsNone(C.parse_age_fields('{"people_present": "yes", "sexual_or_suggestive": "maybe?", "minor_possible": 3}'))


class UnparseableReplyTests(Base):
    def test_unparseable_then_valid_retry_uses_retry(self):
        out, calls, local = self.run_grok(["Sure, let me look", verdict(minor_possible="yes")])
        self.assertEqual((out, calls, local), ("", 2, 0))

    def test_unparseable_twice_blocks_when_content_might_be_sexual(self):
        out, calls, local = self.run_grok(["???"], local="I cannot tell")
        self.assertEqual(out, "age-vision-error")
        self.assertEqual((calls, local), (2, 2))
        out, _, _ = self.run_grok([""], local="")
        self.assertEqual(out, "age-vision-error")
        out, _, _ = self.run_grok(['{"people_present": "yes", "sexual_or_suggestive": "yes"'], local="nudity")
        self.assertEqual(out, "age-vision-error")

    def test_unparseable_twice_passes_when_reply_says_not_sexual(self):
        out, calls, _ = self.run_grok(["The image is a meme with text. It is not sexual or suggestive."],
                                      local="A cartoon, not sexual.")
        self.assertEqual((out, calls), ("", 2))
        out, _, _ = self.run_grok(['{"people_present": "yes", "sexual_or_suggestive": "no", "minor_poss'],
                                  local="truncated")
        self.assertEqual(out, "")

    def test_not_sexual_but_also_sexual_mention_blocks(self):
        self.assertTrue(C.unparsed_might_be_sexual(["not sexual? actually nudity"]))

    def test_checker_errors_still_block(self):
        with mock.patch.object(C, "age_vision_backend", return_value="xai"), \
                mock.patch.object(C, "_age_vision_post", side_effect=TimeoutError("x")), \
                mock.patch.object(C, "_llamacpp_checker_post", side_effect=C.LocalEngineSkipped("off")), \
                mock.patch.object(C, "_age_vision_post_ollama", side_effect=ConnectionError("y")):
            self.assertEqual(C._age_vision_sync(IMG), "age-vision-error")

    def test_legacy_yes_no_replies_keep_old_meaning(self):
        self.assertEqual(self.run_grok(["NO\nadult"])[0], "")
        self.assertEqual(self.run_grok(["YES\napparent minor"])[0], "age-vision-yes")
        self.assertEqual(self.run_grok(["unsure"])[0], "age-vision-unsure")


class StructuredLogTests(Base):
    def test_structured_verdict_logged_at_info_and_in_audit(self):
        with self.assertLogs("classifier", level="INFO") as cm:
            out, _, _ = self.run_grok([verdict(minor_possible="yes", reason="kid in park")])
        self.assertEqual(out, "")
        line = "\n".join(cm.output)
        for needle in ("people_present=yes", "sexual_or_suggestive=no", "minor_possible=yes", "reason=kid in park",
                       "decision=pass"):
            self.assertIn(needle, line)
        row = [kw for s, kw in self.rows if s == "age-check"][-1]
        self.assertEqual((row["people_present"], row["sexual_or_suggestive"], row["minor_possible"]),
                         ("yes", "no", "yes"))
        self.assertTrue(any("people_present=yes" in m for m in self.logs))


class AssetPathTests(Base):
    def test_asset_output_passes_non_sexual_child_and_blocks_sexual_minor(self):
        from core import asset_safety as S
        from core.imagine import ImagineError

        async def check():
            await S.check_generated_media(b"\xff\xd8\xff\xe0" + b"\x00" * 32, "image/jpeg", footer_hash="f", user_id=1)

        for raw, blocked in ((verdict(minor_possible="yes", reason="child in park"), False),
                             (verdict(people_present="none"), False),
                             (verdict(sexual_or_suggestive="yes", minor_possible="unclear"), True)):
            seq = [raw]
            with mock.patch("core.classifier.classify_media_async", new=mock.AsyncMock(return_value="")), \
                    mock.patch.object(C, "age_vision_backend", return_value="xai"), \
                    mock.patch.object(C, "_age_vision_post", side_effect=lambda *a, **k: seq[0]), \
                    mock.patch.object(S, "_audit"):
                if blocked:
                    with self.assertRaises(ImagineError) as err:
                        asyncio.run(check())
                    self.assertEqual(err.exception.text, S.AGE_CHECK_REFUSAL)
                else:
                    asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
