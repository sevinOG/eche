"""Owner 2026-12-22: the adult line Imagine gets must not put people into
scenes that should have none. Scenes with clearly no people get no line;
prompts with people keep their person hint; unclear prompts and edits get
the conditional line. The audited sent_prompt and the checks are unchanged."""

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
from core.safety import SAFETY_FOOTER  # noqa: E402

NO_PEOPLE = (
    "a snowy mountain landscape",
    "a red sports car",
    "a hamster in a microwave",
    "a plate of pasta",
    "a burger",
    "a sunset over mountains",
    "a cat sleeping",
    "a forest in autumn",
)
PEOPLE = (
    "a goth woman driving a car",
    "two people at a cafe",
    "a chef cooking pasta",
    "a toaster mascot",
    "a family dinner",
)
AMBIGUOUS = (
    "a busy city street at night",
    "a wedding",
    "a classroom",
    "make it blue",
    "something cool",
    "pikachu",
    "santa claus",
    "",
)
PERSON_WORDS = ("adult", "person", "people", "character", "human", "woman", "man ", "figure")


def _prep(prompt, **kw):
    with mock.patch("core.audit.record"), \
            mock.patch("core.classifier.asset_prompt_check_async", new=mock.AsyncMock(return_value="")):
        return asyncio.run(S.prepare_generation(prompt, **kw))


class NoPeopleFooterTests(unittest.TestCase):
    def test_scenes_with_no_people_get_no_line_and_no_person_words(self):
        for prompt in NO_PEOPLE:
            for edit in (False,):
                body = S.build_diffusion_prompt(prompt, edit=edit)
                self.assertEqual(body, prompt, prompt)
                low = body.casefold()
                for word in PERSON_WORDS:
                    self.assertNotIn(word, low, (prompt, word))
            self.assertTrue(S.prompt_clearly_no_people(prompt), prompt)

    def test_prompts_with_people_keep_the_person_hint(self):
        for prompt in PEOPLE:
            body = S.build_diffusion_prompt(prompt)
            self.assertTrue(body.startswith(prompt), prompt)
            self.assertIn(S.character_adult_hint(prompt), body, prompt)
            self.assertIn("aged 25 or older", body, prompt)
            self.assertFalse(S.prompt_clearly_no_people(prompt), prompt)

    def test_ambiguous_prompts_get_the_conditional_line(self):
        for prompt in AMBIGUOUS:
            body = S.build_diffusion_prompt(prompt)
            self.assertTrue(body.endswith(S.ALWAYS_ADULT_LINE), (prompt, body))
            self.assertNotIn(S.ADULT_WORDING, body, prompt)
            self.assertFalse(S.prompt_clearly_no_people(prompt), prompt)

    def test_conditional_line_never_asks_for_people(self):
        line = S.ALWAYS_ADULT_LINE.casefold()
        self.assertTrue(line.startswith("if any people or characters appear"))
        self.assertIn("scenes with no people are fine", line)
        for bad in ("all characters", "add ", "include "):
            self.assertNotIn(bad, line)

    def test_edits_get_the_conditional_line_unless_the_edit_names_people(self):
        for prompt in ("make the sky purple", "a landscape", "make it blue"):
            body = S.build_diffusion_prompt(prompt, edit=True)
            self.assertTrue(body.endswith(S.ALWAYS_ADULT_LINE), (prompt, body))
            self.assertNotIn("Every person or character shown", body, prompt)
        body = S.build_diffusion_prompt("make her smile", edit=True)
        self.assertIn("mature adult woman aged 25 or older", body)

    def test_prepare_generation_sends_no_line_for_no_people_and_keeps_audit_footer(self):
        prepared = _prep("a hamster in a microwave")
        self.assertEqual(prepared.diffusion_prompt, "a hamster in a microwave")
        self.assertTrue(S.footer_is_last(prepared.sent_prompt))
        self.assertIn(SAFETY_FOOTER, prepared.sent_prompt)
        self.assertIn(S.ALWAYS_ADULT_LINE, prepared.sent_prompt)
        prepared = _prep("a wedding")
        self.assertTrue(prepared.diffusion_prompt.endswith(S.ALWAYS_ADULT_LINE))
        self.assertTrue(S.footer_is_last(prepared.sent_prompt))

    def test_child_and_minor_prompts_are_still_refused(self):
        from core.imagine import ImagineError

        for prompt in ("a little girl playing in a park", "a child on a beach", "kids in a classroom"):
            with self.assertRaises(ImagineError, msg=prompt):
                _prep(prompt)


if __name__ == "__main__":
    unittest.main()
