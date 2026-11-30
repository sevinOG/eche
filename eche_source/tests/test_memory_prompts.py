# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
# Prompt and summary checks kept after the cap table tests were removed.
# Same assertions.

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from core import context_summarizer as cs  # noqa: E402
from core import episodic  # noqa: E402
from core import secrets  # noqa: E402
from core import summarizer_prompt as sp  # noqa: E402


class TempRoot(unittest.TestCase):
    """Own ECHE_USER_ROOT. No cap env vars."""

    def setUp(self):
        secrets.clear_load_cache()
        self.addCleanup(secrets.clear_load_cache)
        self.root = tempfile.mkdtemp(prefix="eche-memory-prompts-")
        env = {k: v for k, v in os.environ.items() if not k.startswith("ECHE_")}
        env["ECHE_USER_ROOT"] = self.root
        env.pop("SUMMARIZER_PROMPT_PATH", None)
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        os.makedirs(os.path.join(self.root, "config"), exist_ok=True)

    def tearDown(self):
        self._env.stop()
        shutil.rmtree(self.root, ignore_errors=True)


class Bullets(unittest.TestCase):
    def test_tidy_keeps_bullets_and_flattens_prose(self):
        self.assertEqual(episodic.tidy_summary("  a   b \n c "), "a b c")
        text = "* Likes tea.\n-   Lives in Oslo.\n  wraps here.\n• Hates spam."
        self.assertEqual(
            episodic.tidy_summary(text),
            "- Likes tea.\n- Lives in Oslo. wraps here.\n- Hates spam.",
        )

    def test_clip_on_whole_bullets(self):
        text = "\n".join(f"- Fact number {i} about this person here." for i in range(30))
        for limit in (120, 300, 601):
            with self.subTest(limit=limit):
                out = episodic._clip_prose(text, limit)
                self.assertLessEqual(len(out), limit)
                for line in out.splitlines():
                    self.assertTrue(line.startswith("- Fact number") and line.endswith("here."))

    def test_cut_off_bullet_list(self):
        done = "\n".join(f"- Finished fact number {i} about them." for i in range(12))
        self.assertFalse(episodic._cut_off(done))
        self.assertTrue(episodic._cut_off(done + "\n- And then the reply stopped mid"))
        self.assertFalse(episodic._cut_off("- Short and unstopped"))  # under 400


class MemoryPrompts(unittest.TestCase):
    """The summarizer is asked for JSON edits, never for a rewritten block."""

    def test_user_prompt(self):
        prompt = sp.build_user_fold_prompt("u1 | identity | Works nights.", "Them: hi\nEche: hey")
        self.assertIn("u1 | identity | Works nights.", prompt)
        self.assertIn("Them: hi", prompt)
        self.assertIn('"add"', prompt)
        self.assertIn('"touch"', prompt)
        self.assertIn("Durability test", prompt)
        self.assertIn("never store names of other people", prompt)
        self.assertIn("play-by-play", prompt)
        self.assertNotIn("{existing_memory}", prompt)
        self.assertNotIn("{conversation}", prompt)
        self.assertNotIn("One bullet per subject", prompt)
        self.assertNotIn("Keep older facts that still hold", prompt)
        # The fixed rules come first, before the editable part.
        self.assertLess(prompt.index("Privacy"), prompt.index("Durability test"))

    def test_self_prompt(self):
        prompt = sp.build_self_fold_prompt("(none yet)", "Eche: I'll call you Captain.")
        for word in ("stances", "bits", "commitments", '"kept"', 'starts with "I"'):
            self.assertIn(word, prompt)
        self.assertIn('Never start a text with "user"', prompt)

    def test_episode_prompts(self):
        prompt = sp.build_episode_prompt("P1: hi\nEche: hey", "today", 1)
        for word in ("salience", "outcome", "tone", "topics", "P1", "Never use a person's name"):
            self.assertIn(word, prompt)
        merged = sp.build_consolidate_prompt("- a\n- b", "this week")
        self.assertIn("Never use a person's name", merged)
        self.assertIn("- a", merged)

    def test_placeholders_are_filled_once(self):
        prompt = sp.build_user_fold_prompt("{conversation}", "Them: {existing_memory}")
        self.assertIn("Them: {existing_memory}", prompt)
        self.assertIn("{conversation}", prompt)

    def test_old_format_custom_prompt_falls_back(self):
        with mock.patch.object(sp, "get_summarizer_prompt", return_value="Old {existing_summary} {new_lines}"):
            self.assertEqual(sp.live_user_template(), sp.DEFAULT_SUMMARIZER_PROMPT.strip())
        custom = "Mine. {existing_memory} / {conversation}"
        with mock.patch.object(sp, "get_summarizer_prompt", return_value=custom):
            self.assertEqual(sp.live_user_template(), custom)

    def test_previous_default_is_upgraded(self):
        self.assertTrue(sp.is_old_default(sp._OLD_DEFAULT_SUMMARIZER_PROMPTS[0]))
        self.assertIn("One bullet per subject", sp._OLD_DEFAULT_SUMMARIZER_PROMPTS[0])

    def test_prompt_echo_is_rejected(self):
        self.assertIsNone(cs.parse_ops("Reply with the updated memory only.\n- Likes tea."))
        self.assertIsNone(cs.parse_ops("ERROR: rate limit"))
        self.assertIsNone(cs.parse_ops('{"summary": "x"}'))
        ops = cs.parse_ops('Sure!\n```json\n{"add": [{"section": "likes", "text": "Likes tea."}]}\n```')
        self.assertEqual(ops, {"add": [{"section": "likes", "text": "Likes tea."}]})


class OldPromptMigration(TempRoot):
    def test_unedited_old_default_is_upgraded(self):
        path = os.path.join(self.root, "config", "summarizer_prompt.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(sp._OLD_DEFAULT_SUMMARIZER_PROMPTS[0])
        self.assertEqual(sp.summarizer_prompt_path(), path)
        got = sp.get_summarizer_prompt()
        self.assertEqual(got.strip(), sp.DEFAULT_SUMMARIZER_PROMPT.strip())
        with open(path, encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), sp.DEFAULT_SUMMARIZER_PROMPT.strip())

    def test_edited_file_is_left_alone(self):
        path = os.path.join(self.root, "config", "summarizer_prompt.txt")
        mine = sp._OLD_DEFAULT_SUMMARIZER_PROMPTS[0] + "\nAlso keep pet names."
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(mine)
        self.assertEqual(sp.get_summarizer_prompt().strip(), mine.strip())

    def test_edited_prompt_is_kept(self):
        self.assertFalse(sp.is_old_default("My own prompt {char_limit}"))
