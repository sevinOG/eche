# tests/test_waerhouse_mirror.py
# Offline checks for the owner-only Waerhouse mirror (Package C).
# Mocks only: no network, no real Discord, no image generation.

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

import discord  # noqa: E402

from core import discord_store as ds  # noqa: E402
from core import waerhouse_mirror as wm  # noqa: E402

_ids = itertools.count(800000000000000000)
HOME = 900000000000000001
OWNER = 111111111111111111
BOT_ID = 555555555555555555


def run(coro):
    return asyncio.run(coro)


class FakeMember:
    def __init__(self, user_id):
        self.id = user_id

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return getattr(other, "id", None) == self.id


class FakeMessage:
    def __init__(self, channel, content, mid=None):
        self.id = mid or next(_ids)
        self.channel = channel
        self.content = content
        self.pinned = False

    async def pin(self):
        self.pinned = True
        if self not in self.channel.pinned_messages:
            self.channel.pinned_messages.append(self)

    async def edit(self, *, content=None, allowed_mentions=None, **_kw):
        self.channel.edits.append((content, allowed_mentions))
        self.content = content
        return self


class FakeThread:
    def __init__(self, name, parent):
        self.id = next(_ids)
        self.name = name
        self.parent_id = parent.id
        self.parent = parent
        self.guild = parent.guild
        self.archived = False
        self.messages = []
        self.pinned_messages = []
        self.edits = []

    async def send(self, content, *, allowed_mentions=None, **_kw):
        msg = FakeMessage(self, content)
        self.messages.append(msg)
        self.sent_mentions.append(allowed_mentions)
        return msg

    sent_mentions: list = None

    def __init_extra__(self):
        self.sent_mentions = []

    async def pins(self, limit=None):
        return list(self.pinned_messages)

    async def history(self, limit=40):
        for msg in reversed(self.messages):
            yield msg

    async def fetch_message(self, mid):
        for msg in self.messages:
            if msg.id == mid:
                return msg
        raise discord.NotFound(mock.Mock(status=404, reason="Not Found"), "Unknown Message")

    async def edit(self, **kw):
        if "archived" in kw:
            self.archived = kw["archived"]
        return self

    async def archived_threads(self, limit=100):
        if False:
            yield None


def _thread(name, parent):
    t = FakeThread.__new__(FakeThread)
    FakeThread.__init__(t, name, parent)
    t.sent_mentions = []
    return t


class FakeChannel:
    def __init__(self, name, guild, category=None):
        self.id = next(_ids)
        self.name = name
        self.guild = guild
        self.category = category
        self.threads = []
        self.overwrites = {}
        self.perm_calls = []
        self.messages = []
        self.sent_mentions = []

    def overwrites_for(self, target):
        return self.overwrites.get(target, discord.PermissionOverwrite())

    async def set_permissions(self, target, *, overwrite=None, reason=None):
        self.perm_calls.append((target, overwrite))
        self.overwrites[target] = overwrite

    async def send(self, content, *, allowed_mentions=None, **_kw):
        msg = FakeMessage(self, content)
        self.messages.append(msg)
        self.sent_mentions.append(allowed_mentions)
        return msg

    async def create_thread(self, *, name, type=None, auto_archive_duration=None, reason=None):
        thread = _thread(name, self)
        self.threads.append(thread)
        return thread

    async def archived_threads(self, limit=100):
        if False:
            yield None


class FakeCategory(FakeChannel):
    def __init__(self, name, guild):
        super().__init__(name, guild)
        self.text_channels = []

    async def create_text_channel(self, name, *, overwrites=None, reason=None):
        channel = FakeChannel(name, self.guild, self)
        channel.created_overwrites = overwrites
        if overwrites:
            channel.overwrites.update(overwrites)
        self.text_channels.append(channel)
        return channel


class FakeGuild:
    def __init__(self, member_ids=(OWNER,)):
        self.id = HOME
        self.categories = []
        self.default_role = FakeMember(HOME)
        self.me = FakeMember(BOT_ID)
        self.member_ids = set(member_ids)
        self.created_categories = []

    async def create_category(self, name, *, overwrites=None, reason=None):
        category = FakeCategory(name, self)
        category.created_overwrites = overwrites
        if overwrites:
            category.overwrites.update(overwrites)
        self.categories.append(category)
        self.created_categories.append(category)
        return category

    def get_member(self, uid):
        return FakeMember(uid) if uid in self.member_ids else None

    async def fetch_member(self, uid):
        if uid in self.member_ids:
            return FakeMember(uid)
        raise discord.NotFound(mock.Mock(status=404, reason="Not Found"), "Unknown Member")

    async def active_threads(self):
        return []


class FakeBot:
    def __init__(self, guild):
        self.guild = guild

    def get_guild(self, gid):
        return self.guild if self.guild is not None and gid == HOME else None


ROOM = {"id": "r11122233344", "name": "Dev Chat"}
SENT = {"id": "m00112233445", "speaker_id": "a1b2c3d4e5f6", "speaker_name": "Eche", "text": "Status? @everyone"}
REPLY = {
    "id": "m00112233446",
    "speaker_id": "b99988877766",
    "speaker_name": "Researcher",
    "text": "Green. @here",
    "kind": "chat",
}


class MirrorTestCase(unittest.TestCase):
    def setUp(self):
        ds.clear_caches()
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(
            os.environ,
            {"ECHE_USER_ROOT": self.tmp.name, "HOME_SERVER_ID": str(HOME)},
        )
        self.env.start()
        self.hosted = mock.patch("core.permissions.hosted", return_value=True)
        self.uid = mock.patch("core.permissions.owner_uid", return_value=OWNER)
        self.hosted.start()
        self.uid.start()
        self.guild = FakeGuild()
        self.bot = FakeBot(self.guild)

    def tearDown(self):
        self.uid.stop()
        self.hosted.stop()
        self.env.stop()
        self.tmp.cleanup()
        ds.clear_caches()

    def category(self):
        return wm.find_category(self.guild)

    def memories(self):
        return os.path.join(self.tmp.name, "memories")


class OverwriteTests(MirrorTestCase):
    def test_category_overwrites_owner_only(self):
        cat = run(wm.ensure_category(self.bot))
        self.assertIsNotNone(cat)
        self.assertEqual(cat.name, "waerhouse")
        ow = cat.created_overwrites
        everyone = ow[self.guild.default_role]
        self.assertIs(everyone.view_channel, False)
        bot_ow = ow[self.guild.me]
        for flag in (
            "view_channel", "send_messages", "read_message_history", "manage_messages",
            "manage_channels", "create_public_threads", "send_messages_in_threads", "manage_threads",
        ):
            self.assertIs(getattr(bot_ow, flag), True, flag)
        owner_targets = [k for k in ow if getattr(k, "id", None) == OWNER]
        self.assertEqual(len(owner_targets), 1)
        owner_ow = ow[owner_targets[0]]
        self.assertIs(owner_ow.view_channel, True)
        self.assertIs(owner_ow.read_message_history, True)
        self.assertIs(owner_ow.send_messages, False)

    def test_room_channel_gets_same_overwrites(self):
        ch = run(wm.ensure_room_channel(self.bot, ROOM["id"], ROOM["name"]))
        ow = ch.created_overwrites
        self.assertIs(ow[self.guild.default_role].view_channel, False)
        owner_ow = [v for k, v in ow.items() if getattr(k, "id", None) == OWNER][0]
        self.assertIs(owner_ow.send_messages, False)
        self.assertIs(owner_ow.view_channel, True)

    def test_missing_owner_member_fails_closed(self):
        self.guild.member_ids.clear()
        self.assertIsNone(run(wm.ensure_category(self.bot)))
        self.assertIsNone(run(wm.ensure_room_channel(self.bot, ROOM["id"], ROOM["name"])))
        self.assertIsNone(run(wm.ensure_agent_context_thread(self.bot, "b99988877766", "Researcher")))
        self.assertEqual(run(wm.mirror_exchange(self.bot, ROOM, SENT, [REPLY])), 0)
        self.assertEqual(self.guild.categories, [])

    def test_missing_owner_uid_fails_closed(self):
        with mock.patch("core.permissions.owner_uid", return_value=None):
            self.assertIsNone(run(wm.ensure_room_channel(self.bot, ROOM["id"], ROOM["name"])))
        self.assertEqual(self.guild.categories, [])

    def test_standalone_fails_closed(self):
        with mock.patch("core.permissions.hosted", return_value=False):
            self.assertIsNone(run(wm.ensure_category(self.bot)))
        self.assertEqual(self.guild.categories, [])

    def test_no_home_guild_fails_closed(self):
        self.bot.guild = None
        self.assertIsNone(run(wm.ensure_category(self.bot)))

    def test_existing_public_category_is_repaired(self):
        cat = FakeCategory("waerhouse", self.guild)
        self.guild.categories.append(cat)
        run(wm.ensure_category(self.bot))
        self.assertIs(cat.overwrites[self.guild.default_role].view_channel, False)
        self.assertEqual(len(self.guild.created_categories), 0)

    def test_unrepairable_channel_is_not_posted_to(self):
        ch = run(wm.ensure_room_channel(self.bot, ROOM["id"], ROOM["name"]))
        ch.overwrites.clear()

        async def boom(*_a, **_k):
            raise RuntimeError("forbidden")

        ch.set_permissions = boom
        self.assertEqual(run(wm.mirror_exchange(self.bot, ROOM, SENT, [REPLY])), 0)
        self.assertEqual(ch.messages, [])


class NamingTests(MirrorTestCase):
    def test_room_name_and_idempotent(self):
        self.assertEqual(wm.room_channel_name("r11122233344", "Dev Chat"), "room-dev-chat-r1112223")
        a = run(wm.ensure_room_channel(self.bot, "r11122233344", "Dev Chat"))
        b = run(wm.ensure_room_channel(self.bot, "r11122233344", "Dev Chat"))
        self.assertIs(a, b)
        self.assertEqual(a.name, "room-dev-chat-r1112223")
        self.assertEqual(len(self.category().text_channels), 1)

    def test_renamed_room_reuses_channel_by_id(self):
        a = run(wm.ensure_room_channel(self.bot, "r11122233344", "Dev Chat"))
        b = run(wm.ensure_room_channel(self.bot, "r11122233344", "Renamed"))
        self.assertIs(a, b)
        self.assertEqual(len(self.category().text_channels), 1)

    def test_bad_ids_refused(self):
        self.assertIsNone(run(wm.ensure_room_channel(self.bot, "../etc", "x")))
        self.assertIsNone(run(wm.ensure_room_channel(self.bot, "", "x")))
        self.assertIsNone(wm.agent_memory_dir("../../x"))
        self.assertEqual(self.guild.categories, [])

    def test_slug_fallback(self):
        self.assertEqual(wm.room_channel_name("r11122233344", "!!!"), "room-room-r1112223")
        self.assertEqual(wm.agent_channel_name("b99988877766", "Researcher"), "agent-researcher-b9998887")


class MirrorPostTests(MirrorTestCase):
    def test_posts_sent_and_replies_without_mentions(self):
        posted = run(wm.mirror_exchange(self.bot, ROOM, SENT, [REPLY]))
        self.assertEqual(posted, 1)
        ch = self.category().text_channels[0]
        self.assertEqual(ch.messages[0].content, "[Eche → Waerhouse] Status? @everyone\n[Researcher] Green. @here")
        for am in ch.sent_mentions:
            self.assertIsInstance(am, discord.AllowedMentions)
            self.assertFalse(am.everyone)
            self.assertFalse(am.users)
            self.assertFalse(am.roles)

    def test_repeat_read_does_not_duplicate(self):
        run(wm.mirror_exchange(self.bot, ROOM, SENT, [REPLY]))
        self.assertEqual(run(wm.mirror_exchange(self.bot, ROOM, None, [REPLY])), 0)
        ch = self.category().text_channels[0]
        self.assertEqual(len(ch.messages), 1)

    def test_read_only_replies(self):
        run(wm.mirror_exchange(self.bot, ROOM, None, [REPLY]))
        ch = self.category().text_channels[0]
        self.assertEqual(ch.messages[0].content, "[Researcher] Green. @here")

    def test_chunking(self):
        big = dict(REPLY, id="big1", text="x" * 5000)
        posted = run(wm.mirror_exchange(self.bot, ROOM, None, [big]))
        ch = self.category().text_channels[0]
        self.assertGreaterEqual(posted, 3)
        for msg in ch.messages:
            self.assertLessEqual(len(msg.content), 1950)
        for am in ch.sent_mentions:
            self.assertFalse(am.everyone)
        joined = "".join(m.content for m in ch.messages)
        self.assertEqual(joined.count("x"), 5000)

    def test_chunk_text_lines(self):
        chunks = wm.chunk_text("\n".join(["a" * 1000, "b" * 1000, "c" * 10]))
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= 1950 for c in chunks))

    def test_error_reply_marked(self):
        self.assertEqual(wm.format_reply(dict(REPLY, kind="error")), "[Researcher (error)] Green. @here")


class AgentContextTests(MirrorTestCase):
    def test_agent_channel_thread_and_pins(self):
        thread = run(wm.ensure_agent_context_thread(self.bot, "b99988877766", "Researcher"))
        self.assertIsNotNone(thread)
        self.assertEqual(thread.name, "context")
        self.assertEqual(thread.parent.name, "agent-researcher-b9998887")
        contents = [m.content for m in thread.pinned_messages]
        self.assertTrue(any(c.startswith("Context for Researcher:") for c in contents), contents)
        self.assertTrue(any(c.startswith("Eche with Researcher:") for c in contents), contents)
        for am in thread.sent_mentions:
            self.assertFalse(am.everyone)
        again = run(wm.ensure_agent_context_thread(self.bot, "b99988877766", "Researcher"))
        self.assertEqual(again.id, thread.id)
        self.assertEqual(len(self.category().text_channels), 1)
        self.assertEqual(len(thread.parent.threads), 1)

    def test_record_replies_isolated_storage(self):
        changed = run(wm.record_agent_replies(self.bot, ROOM, [REPLY]))
        self.assertEqual(changed, 1)
        path = os.path.join(self.memories(), "wh-agent-b99988877766", "recent.json")
        self.assertTrue(os.path.isfile(path))
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(data["messages"][0]["text"], "Green. @here")
        names = os.listdir(self.memories())
        self.assertFalse([n for n in names if n.startswith("user-")], names)
        # second time: nothing new
        self.assertEqual(run(wm.record_agent_replies(self.bot, ROOM, [REPLY])), 0)

    def test_record_updates_context_pin(self):
        run(wm.record_agent_replies(self.bot, ROOM, [REPLY]))
        ch = [c for c in self.category().text_channels if c.name.startswith("agent-")][0]
        thread = ch.threads[0]
        pin = [m for m in thread.pinned_messages if m.content.startswith("Context for Researcher:")][0]
        self.assertIn("Green. @here", pin.content)
        for _content, am in thread.edits:
            self.assertFalse(am.everyone)

    def test_record_local_even_when_owner_missing(self):
        self.guild.member_ids.clear()
        self.assertEqual(run(wm.record_agent_replies(self.bot, ROOM, [REPLY])), 1)
        self.assertTrue(os.path.isfile(os.path.join(self.memories(), "wh-agent-b99988877766", "recent.json")))
        self.assertEqual(self.guild.categories, [])

    def test_snippet(self):
        self.assertEqual(wm.waerhouse_agent_context_snippet([("b99988877766", "Researcher")]), "")
        run(wm.record_agent_replies(self.bot, ROOM, [REPLY]))
        text = wm.waerhouse_agent_context_snippet([("b99988877766", "Researcher")])
        self.assertIn("[Waerhouse agent Researcher]", text)
        self.assertIn("Green. @here", text)
        self.assertIn("not the owner", text)

    def test_mem_search_reads_only_user_channels(self):
        run(wm.record_agent_replies(self.bot, ROOM, [REPLY]))
        run(wm.mirror_exchange(self.bot, ROOM, SENT, [REPLY]))
        # mem_search reads the Discord pin of bot memory / user-{id} / context.
        self.assertIsNone(ds.find_category(self.guild))
        self.assertEqual(ds.list_user_channels(self.guild), [])
        from core import tools_mem_search

        source = inspect.getsource(tools_mem_search)
        self.assertNotIn("wh-agent", source)
        self.assertNotIn("waerhouse_mirror", source)


class HookTests(MirrorTestCase):
    def test_hook_signature(self):
        sig = inspect.signature(wm.on_waerhouse_exchange)
        self.assertEqual(list(sig.parameters), ["ctx", "room", "sent_msg", "replies"])
        self.assertTrue(inspect.iscoroutinefunction(wm.on_waerhouse_exchange))

    def test_hook_mirrors_and_records(self):
        ctx = mock.Mock(bot=self.bot)
        self.assertIsNone(run(wm.on_waerhouse_exchange(ctx, ROOM, SENT, [REPLY])))
        names = sorted(c.name for c in self.category().text_channels)
        self.assertEqual(names, ["agent-researcher-b9998887", "room-dev-chat-r1112223"])
        self.assertTrue(os.path.isfile(os.path.join(self.memories(), "wh-agent-b99988877766", "recent.json")))

    def test_hook_never_raises(self):
        ctx = mock.Mock(bot=self.bot)
        with mock.patch.object(wm, "mirror_exchange", side_effect=RuntimeError("boom")):
            self.assertIsNone(run(wm.on_waerhouse_exchange(ctx, ROOM, SENT, [REPLY])))
        self.assertIsNone(run(wm.on_waerhouse_exchange(None, None, None, None)))
        self.assertIsNone(run(wm.on_waerhouse_exchange(ctx, "bad", "bad", "bad")))


if __name__ == "__main__":
    unittest.main()
