# Per-guild voice context store: rolling window, compaction, prompt bound,
# garbage transcripts, settings, and bot-memory persistence.
# Offline: no network, no Discord, no model, no API keys.
#
# Run from eche_source:  python -m pytest -q tests/test_voice_context_store.py

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice.context_store import (  # noqa: E402
    THREAD_VOICE,
    VoiceContextStore,
    VoiceSettings,
    parse_record,
    record_header,
    serialize_record,
)


GUILD = 1083466447164018738
OTHER = 1183815265402753094


def run(coro):
    return asyncio.run(coro)


class FakeMemory:
    """In-process stand-in for bot memory / bot / voice pins."""

    def __init__(self):
        self.thread = SimpleNamespace(id=77, name=THREAD_VOICE)
        self.pins: dict[str, SimpleNamespace] = {}
        self.ensure_calls = 0
        self.find_calls = 0
        self.writes: list[tuple[str, str]] = []
        self.fail_read = False
        self.fail_write = False
        self.missing_thread = False

    async def ensure_bot_thread(self, bot, name):
        self.ensure_calls += 1
        if name != THREAD_VOICE or self.missing_thread:
            return None
        return self.thread

    async def find_bot_thread(self, bot, name):
        self.find_calls += 1
        if name != THREAD_VOICE or self.missing_thread:
            return None
        if self.ensure_calls == 0 and not self.pins:
            return None
        return self.thread

    async def read_pinned(self, thread, header):
        if self.fail_read:
            return None, False
        pin = self.pins.get(header)
        return pin, True

    async def write_pinned(self, thread, header, content):
        if self.fail_write:
            return None, "edit-failed"
        pin = self.pins.get(header) or SimpleNamespace(id=len(self.pins) + 1, content="")
        pin.content = content
        self.pins[header] = pin
        self.writes.append((header, content))
        return pin, "edited"

    def patches(self):
        return (
            mock.patch("core.discord_store.ensure_bot_thread", self.ensure_bot_thread),
            mock.patch("core.discord_store.find_bot_thread", self.find_bot_thread),
            mock.patch("core.discord_store.read_pinned", self.read_pinned),
            mock.patch("core.discord_store.write_pinned", self.write_pinned),
        )


class VoiceSettingsTests(unittest.TestCase):
    def test_defaults(self):
        settings = VoiceSettings()
        self.assertIsNone(settings.voice_id)
        self.assertEqual(settings.addressing, "name")
        self.assertEqual(settings.barge_in, "addressed_clear")

        store = VoiceContextStore()
        got = store.get_settings(GUILD)
        self.assertEqual(got, VoiceSettings())
        self.assertIsNot(got, store.get_settings(GUILD))

    def test_round_trip_in_memory(self):
        store = VoiceContextStore()
        wanted = VoiceSettings(voice_id="alloy", addressing="always", barge_in="off")
        run(store.set_settings(GUILD, wanted))
        got = store.get_settings(GUILD)
        self.assertEqual(got.voice_id, "alloy")
        self.assertEqual(got.addressing, "always")
        self.assertEqual(got.barge_in, "off")
        # Other guilds keep the defaults.
        self.assertEqual(store.get_settings(OTHER), VoiceSettings())

    def test_garbage_settings_fall_back(self):
        store = VoiceContextStore()
        run(store.set_settings(GUILD, VoiceSettings(voice_id="  ", addressing="", barge_in=None)))
        got = store.get_settings(GUILD)
        self.assertIsNone(got.voice_id)
        self.assertEqual(got.addressing, "name")
        self.assertEqual(got.barge_in, "addressed_clear")


class RollingAndCompactionTests(unittest.TestCase):
    def test_recent_utterances_and_replies_appear_in_prompt(self):
        store = VoiceContextStore()
        store.add_utterance(GUILD, 1, "Alice", "are we raiding tonight", 1.0)
        store.add_reply(GUILD, "I can check the calendar.", 2.0)
        store.add_utterance(GUILD, 2, "Bob", "bring snacks", 3.0)
        text = store.prompt_context(GUILD)
        self.assertIn("Alice: are we raiding tonight", text)
        self.assertIn("Eche: I can check the calendar.", text)
        self.assertIn("Bob: bring snacks", text)
        self.assertNotIn("Earlier:", text)

    def test_window_rolls_oldest_into_summary(self):
        store = VoiceContextStore()
        for i in range(14):
            store.add_utterance(GUILD, 1, "Alice", f"line {i} about the raid", float(i))
        state = store._guilds[GUILD]
        self.assertEqual(len(state.events), 12)
        self.assertTrue(state.summary)
        self.assertIn("line 0", state.summary)
        self.assertIn("line 1", state.summary)
        self.assertNotIn("line 0 about the raid", store.prompt_context(GUILD).split("Recent:")[-1])
        prompt = store.prompt_context(GUILD)
        self.assertIn("Earlier:", prompt)
        self.assertIn("Alice: line 13 about the raid", prompt)
        self.assertIn("Alice: line 2 about the raid", prompt)

    def test_replies_compact_as_eche(self):
        store = VoiceContextStore()
        store.add_reply(GUILD, "hello there", 1.0)
        for i in range(12):
            store.add_utterance(GUILD, 1, "Alice", f"follow up {i}", float(i + 2))
        self.assertIn("Eche said hello there", store._guilds[GUILD].summary)

    def test_guilds_are_isolated(self):
        store = VoiceContextStore()
        store.add_utterance(GUILD, 1, "Alice", "home server talk", 1.0)
        store.add_utterance(OTHER, 2, "Bob", "other server talk", 1.0)
        self.assertIn("Alice: home server talk", store.prompt_context(GUILD))
        self.assertNotIn("Bob", store.prompt_context(GUILD))
        self.assertIn("Bob: other server talk", store.prompt_context(OTHER))


class PromptBoundTests(unittest.TestCase):
    def test_default_and_custom_max_chars(self):
        store = VoiceContextStore()
        for i in range(12):
            store.add_utterance(
                GUILD,
                1,
                "Alice",
                f"this is a fairly long spoken sentence number {i} with extra words",
                float(i),
            )
        default = store.prompt_context(GUILD)
        self.assertLessEqual(len(default), 1500)
        tight = store.prompt_context(GUILD, max_chars=80)
        self.assertLessEqual(len(tight), 80)
        self.assertTrue(tight)
        empty = store.prompt_context(GUILD, max_chars=0)
        self.assertEqual(empty, "")

    def test_never_exceeds_max_chars_after_compaction(self):
        store = VoiceContextStore()
        for i in range(40):
            store.add_utterance(GUILD, 1, "Speaker", "word " * 20 + str(i), float(i))
            store.add_reply(GUILD, "reply " * 20 + str(i), float(i) + 0.5)
        for limit in (1, 10, 50, 200, 1500, 4000):
            text = store.prompt_context(GUILD, max_chars=limit)
            self.assertLessEqual(len(text), limit)

    def test_empty_guild_prompt_is_empty(self):
        store = VoiceContextStore()
        self.assertEqual(store.prompt_context(GUILD), "")
        self.assertEqual(store.prompt_context("nope"), "")


class GarbageInputTests(unittest.TestCase):
    def test_drops_empty_and_unintelligible_lines(self):
        store = VoiceContextStore()
        junk = [
            None,
            "",
            "   ",
            "...",
            "???",
            "!!!",
            "[inaudible]",
            "(unintelligible)",
            "silence",
            "\x00\x01",
            b"",
        ]
        for item in junk:
            store.add_utterance(GUILD, 1, "Alice", item, 1.0)
            store.add_reply(GUILD, item, 1.0)
        self.assertEqual(store.prompt_context(GUILD), "")
        self.assertEqual(store._guilds[GUILD].events, [])

    def test_sanitizes_noisy_but_usable_lines(self):
        store = VoiceContextStore()
        store.add_utterance(GUILD, 1, "  Alice\n", "  hello\x00   there  ", "not-a-time")
        store.add_reply(GUILD, "sure\nthing", float("nan"))
        text = store.prompt_context(GUILD)
        self.assertIn("Alice: hello there", text)
        self.assertIn("Eche: sure thing", text)

    def test_never_crashes_on_bad_ids_or_types(self):
        store = VoiceContextStore()
        store.add_utterance(None, None, None, "hello", 1.0)
        store.add_utterance("guild", object(), object(), object(), object())
        store.add_reply([], {"x": 1}, "ts")
        store.add_utterance(GUILD, 1, None, "still here", 1.0)
        self.assertIn("still here", store.prompt_context(GUILD))
        self.assertEqual(store.prompt_context(None), "")
        self.assertEqual(store.get_settings("bad"), VoiceSettings())

    def test_parse_garbage_pin_starts_fresh(self):
        state = parse_record("not a voice record {{{", GUILD)
        self.assertEqual(state.events, [])
        self.assertEqual(state.summary, "")
        self.assertEqual(state.settings, VoiceSettings())
        empty = parse_record("", GUILD)
        self.assertEqual(empty.settings, VoiceSettings())


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.memory = FakeMemory()
        self.bot = SimpleNamespace()
        self._patches = self.memory.patches()
        for patch in self._patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_flush_writes_bot_memory_pin_and_load_restores(self):
        store = VoiceContextStore(self.bot)
        store.add_utterance(GUILD, 42, "Alice", "save this line", 10.0)
        store.add_reply(GUILD, "saved", 11.0)
        run(store.set_settings(GUILD, VoiceSettings(voice_id="nova", addressing="name", barge_in="off")))
        run(store.flush(GUILD))

        header = record_header(GUILD)
        self.assertIn(header, self.memory.pins)
        body = self.memory.pins[header].content
        self.assertTrue(body.startswith(header))
        self.assertLessEqual(len(body), 1900)
        payload = json.loads(body.split("\n", 1)[1])
        self.assertEqual(payload["voice_id"], "nova")
        self.assertEqual(payload["barge_in"], "off")
        self.assertEqual(THREAD_VOICE, "voice")
        self.assertGreaterEqual(self.memory.ensure_calls, 1)

        loaded = VoiceContextStore(self.bot)
        run(loaded.load(GUILD))
        self.assertEqual(loaded.get_settings(GUILD).voice_id, "nova")
        self.assertEqual(loaded.get_settings(GUILD).barge_in, "off")
        prompt = loaded.prompt_context(GUILD)
        self.assertIn("Alice: save this line", prompt)
        self.assertIn("Eche: saved", prompt)

    def test_settings_round_trip_through_pin(self):
        store = VoiceContextStore(self.bot)
        run(
            store.set_settings(
                GUILD,
                VoiceSettings(voice_id="echo", addressing="always", barge_in="addressed_clear"),
            )
        )
        other = VoiceContextStore(self.bot)
        run(other.load(GUILD))
        got = other.get_settings(GUILD)
        self.assertEqual(got.voice_id, "echo")
        self.assertEqual(got.addressing, "always")
        self.assertEqual(got.barge_in, "addressed_clear")

    def test_load_missing_pin_uses_defaults(self):
        store = VoiceContextStore(self.bot)
        run(store.load(GUILD))
        self.assertEqual(store.get_settings(GUILD), VoiceSettings())
        self.assertEqual(store.prompt_context(GUILD), "")

    def test_load_without_bot_stays_in_memory(self):
        store = VoiceContextStore(None)
        store.add_utterance(GUILD, 1, "Alice", "local only", 1.0)
        run(store.flush(GUILD))
        run(store.load(GUILD))
        # load with no bot resets to a fresh in-memory record
        self.assertEqual(store.prompt_context(GUILD), "")
        self.assertEqual(self.memory.writes, [])

    def test_serialize_parse_round_trip(self):
        store = VoiceContextStore()
        store.add_utterance(GUILD, 7, "Alice", "round trip", 3.5)
        run(store.set_settings(GUILD, VoiceSettings(voice_id="fable")))
        packed = serialize_record(GUILD, store._guilds[GUILD])
        restored = parse_record(packed, GUILD)
        self.assertEqual(restored.settings.voice_id, "fable")
        self.assertEqual(restored.events[0].text, "round trip")
        self.assertEqual(restored.events[0].speaker_name, "Alice")

    def test_guilds_write_separate_pins(self):
        store = VoiceContextStore(self.bot)
        store.add_utterance(GUILD, 1, "Alice", "guild one", 1.0)
        store.add_utterance(OTHER, 2, "Bob", "guild two", 1.0)
        run(store.flush(GUILD))
        run(store.flush(OTHER))
        self.assertIn(record_header(GUILD), self.memory.pins)
        self.assertIn(record_header(OTHER), self.memory.pins)
        self.assertNotEqual(
            self.memory.pins[record_header(GUILD)].content,
            self.memory.pins[record_header(OTHER)].content,
        )

    def test_failed_memory_read_does_not_crash(self):
        self.memory.fail_read = True
        store = VoiceContextStore(self.bot)
        store.add_utterance(GUILD, 1, "Alice", "keep me", 1.0)
        run(store.load(GUILD))
        self.assertIn("keep me", store.prompt_context(GUILD))

    def test_failed_write_does_not_crash(self):
        self.memory.fail_write = True
        store = VoiceContextStore(self.bot)
        store.add_utterance(GUILD, 1, "Alice", "still local", 1.0)
        run(store.flush(GUILD))
        self.assertIn("still local", store.prompt_context(GUILD))


if __name__ == "__main__":
    unittest.main()
