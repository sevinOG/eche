"""mem_search: read up to 3 tagged users' stored memory and answer the speaker.

Mock-only: no Discord, no llama-server, no network.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

import core.tools_mem_search as M
from core import announce as A
from core import prompt_text
from core import tools as T
from core.tools import ToolContext, execute

GUILD = 500
HOME = 900


def _run(coro):
    return asyncio.run(coro)


def member(uid, name, *, display=None, nick=None, bot=False):
    return SimpleNamespace(id=uid, name=name, display_name=display or name, nick=nick, global_name=None, bot=bot)


SPEAKER = member(1, "asker", display="Asker")
ALICE = member(100000000000000001, "alice", display="Alice")
BOB = member(100000000000000002, "bob", display="Bobby", nick="Bob")
CARA = member(100000000000000003, "cara")
DAN = member(100000000000000004, "dan")
BOT = member(100000000000000009, "helper", bot=True)
TWIN_A = member(100000000000000011, "twin", display="Twin A", nick="twin")
TWIN_B = member(100000000000000012, "other", display="Twin B", nick="twin")


class Guild:
    def __init__(self, members, gid=GUILD):
        self.id = gid
        self.members = list(members)

    def get_member(self, uid):
        for m in self.members:
            if m.id == uid:
                return m
        return None

    def get_member_named(self, name):
        return None


class Channel:
    def __init__(self):
        self.id = 77
        self.guild = SimpleNamespace(id=GUILD)
        self.sent = []

    async def send(self, text, **_kw):
        self.sent.append(text)
        return SimpleNamespace(id=1)


def message(content, *, guild=True, mentions=None):
    return SimpleNamespace(
        id=5,
        content=content,
        author=SPEAKER,
        guild=Guild([SPEAKER, ALICE, BOB, CARA, DAN, BOT, TWIN_A, TWIN_B]) if guild else None,
        channel=Channel(),
        mentions=mentions or [],
    )


def pin(summary, recent=()):
    text = f"Context for someone:\nSummary:\n{summary}\n"
    if recent:
        text += "New:\n" + "\n".join(recent) + "\n"
    return text


STORE = {
    ALICE.id: pin("Alice likes racing games and snow maps.", ["Alice: I finished the mountain track"]),
    BOB.id: pin("Bob builds keyboards."),
    CARA.id: pin("Cara paints miniatures."),
    DAN.id: pin("Dan plays poker."),
    SPEAKER.id: pin("Asker is the one asking."),
}


@pytest.fixture
def store():
    reads = []

    async def fake_read(bot, uid):
        reads.append(uid)
        return STORE.get(uid), True

    with mock.patch.object(M, "read_stored_memory", new=fake_read):
        yield reads


@pytest.fixture(autouse=True)
def _reset():
    A.reset_for_tests()
    yield
    A.reset_for_tests()


def ctx_for(msg):
    return ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=msg)


# --- parsing ---------------------------------------------------------------

def test_split_mentions_ids_and_names_by_comma():
    assert M.split_users("<@100000000000000001>, 100000000000000002, cara") == [
        "<@100000000000000001>", "100000000000000002", "cara",
    ]
    assert M.split_users("<@!100000000000000001>,<@100000000000000002>") == [
        "<@!100000000000000001>", "<@100000000000000002>",
    ]
    assert M.split_users("<@100000000000000001> <@100000000000000002>") == [
        "<@100000000000000001>", "<@100000000000000002>",
    ]
    assert M.split_users(["alice", "bob, cara"]) == ["alice", "bob", "cara"]
    assert M.split_users("alice, Alice") == ["alice"]
    assert M.split_users("") == []
    assert M.split_users(None) == []


def test_schema_is_one_comma_separated_string():
    tool = T._TOOLS["mem_search"]
    props = tool.parameters["properties"]
    assert list(props) == ["users"]
    assert props["users"]["type"] == "string"
    assert tool.parameters["required"] == ["users"]


def test_three_users_all_read(store):
    msg = message("what do you think about @alice, @bob and @cara")
    result = _run(M.mem_search(ctx_for(msg), {"users": f"<@{ALICE.id}>, <@{BOB.id}>, cara"}))
    assert store == [ALICE.id, BOB.id, CARA.id]
    assert "racing games" in result.text
    assert "keyboards" in result.text
    assert "miniatures" in result.text
    assert result.for_model is True
    assert M.CAPPED not in result.text


def test_more_than_three_are_capped_with_note(store):
    msg = message("compare them")
    result = _run(M.mem_search(ctx_for(msg), {"users": "alice, bob, cara, dan"}))
    assert store == [ALICE.id, BOB.id, CARA.id]
    assert DAN.id not in store
    assert "poker" not in result.text
    assert M.CAPPED in result.text


def test_names_resolve_by_nick_and_display_name(store):
    msg = message("thoughts on Bob?")
    result = _run(M.mem_search(ctx_for(msg), {"users": "@Bob"}))
    assert store == [BOB.id]
    assert "Bobby: Bob builds keyboards." in result.text


# --- guards ----------------------------------------------------------------

def test_bot_is_skipped(store):
    msg = message("what do you think about helper")
    result = _run(M.mem_search(ctx_for(msg), {"users": f"<@{BOT.id}>, alice"}))
    assert store == [ALICE.id]
    assert M.IS_BOT in result.text


def test_user_outside_guild_is_not_found(store):
    msg = message("what do you think about them")
    result = _run(M.mem_search(ctx_for(msg), {"users": "<@100000000000000077>"}))
    assert store == []
    assert M.NOT_FOUND in result.text


def test_unknown_name_is_not_found(store):
    msg = message("what do you think about zed")
    result = _run(M.mem_search(ctx_for(msg), {"users": "zed"}))
    assert store == []
    assert M.NOT_FOUND in result.text


def test_ambiguous_name_reads_nothing(store):
    msg = message("what do you think about twin")
    result = _run(M.mem_search(ctx_for(msg), {"users": "twin"}))
    assert store == []
    assert M.AMBIGUOUS in result.text


def test_dm_only_reads_the_speaker(store):
    msg = message("what do you think about alice", guild=False)
    result = _run(M.mem_search(ctx_for(msg), {"users": f"<@{ALICE.id}>, alice"}))
    assert store == []
    assert result.text.count(M.DM_ONLY_SELF) == 2

    result = _run(M.mem_search(ctx_for(msg), {"users": "me"}))
    assert store == [SPEAKER.id]
    assert "the one asking" in result.text


def test_read_error_fails_closed():
    async def boom(bot, uid):
        raise RuntimeError("discord down")

    msg = message("what do you think about alice")
    with mock.patch.object(M, "read_stored_memory", new=boom):
        result = _run(M.mem_search(ctx_for(msg), {"users": "alice"}))
    assert M.UNREADABLE in result.text
    assert "racing" not in result.text


def test_no_users_given(store):
    msg = message("what do you think")
    result = _run(M.mem_search(ctx_for(msg), {}))
    assert store == []
    assert result.text == M.NO_USERS


# --- truncation ------------------------------------------------------------

def test_long_memory_is_truncated_per_user(store):
    STORE[DAN.id + 0] = STORE[DAN.id]
    big = pin("word " * 400)
    STORE[ALICE.id] = big
    try:
        msg = message("what do you think about alice, bob, cara")
        result = _run(M.mem_search(ctx_for(msg), {"users": "alice, bob, cara"}))
    finally:
        STORE[ALICE.id] = pin("Alice likes racing games and snow maps.", ["Alice: I finished the mountain track"])
    alice_line = [l for l in result.text.splitlines() if l.startswith("- Alice")][0]
    assert len(alice_line) <= M.PER_USER_CHARS + len("- Alice: ")
    assert alice_line.endswith("\u2026")
    assert "keyboards" in result.text
    assert len(result.text) <= M.TOTAL_CHARS


def test_summary_includes_recent_lines_and_filters_mentions():
    text = M.summarize_pin(pin("Likes <@123456789012345678> chess.", ["Alice: gg"]))
    assert "<@123456789012345678>" not in text
    assert "chess" in text
    assert "Recent: Alice: gg" in text
    assert M.summarize_pin(None) == M.NOTHING
    assert M.summarize_pin(pin("(none yet)")) == M.NOTHING


# --- read-only storage -----------------------------------------------------

def test_read_stored_memory_never_creates_channels():
    import core.discord_store as ds

    home = SimpleNamespace(categories=[])
    bot = SimpleNamespace(get_guild=lambda gid: home)
    with mock.patch("core.context_manager.get_home_guild", return_value=home), \
            mock.patch.object(ds, "ensure_user_thread", side_effect=AssertionError("created")), \
            mock.patch.object(ds, "write_pinned", side_effect=AssertionError("wrote")):
        content, ok = _run(M.read_stored_memory(bot, ALICE.id))
    assert ok is True
    assert content is None


def test_read_stored_memory_reads_existing_pin():
    import core.discord_store as ds

    pinned = SimpleNamespace(content=pin("Alice likes racing."))
    thread = SimpleNamespace(name="context")
    channel = SimpleNamespace(name=f"user-{ALICE.id}")

    async def find_thread(ch, name):
        assert ch is channel and name == ds.THREAD_CONTEXT
        return thread

    async def read_pinned(parent, header):
        assert parent is thread and header == ds.USER_CONTEXT_HEADER
        return pinned, True

    with mock.patch("core.context_manager.get_home_guild", return_value=object()), \
            mock.patch.object(ds, "user_channel", return_value=channel), \
            mock.patch.object(ds, "find_thread", new=find_thread), \
            mock.patch.object(ds, "read_pinned", new=read_pinned):
        content, ok = _run(M.read_stored_memory(object(), ALICE.id))
    assert ok and "racing" in content


# --- announcement and routing ---------------------------------------------

def test_announcement_says_mem_search():
    assert A.tool_line("mem_search") == "Eche used *mem search*!"
    assert A.tool_line("web_search") == "Eche used *search*!"
    assert A.tool_line("context_raw") == "Eche used *context*!"


def test_announce_goes_out_before_any_memory_lookup():
    events = []
    msg = message("what do you think about alice")

    async def send(text, **_kw):
        events.append(("announce", text))
        return SimpleNamespace(id=1)

    msg.channel.send = send

    async def fake_read(bot, uid):
        events.append(("read", uid))
        return STORE.get(uid), True

    with mock.patch.object(T, "default_tools_enabled", return_value=True), \
            mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
            mock.patch.object(T, "_audit_tool"), \
            mock.patch.object(M, "read_stored_memory", new=fake_read):
        result = _run(execute("mem_search", {"users": "alice"}, ctx_for(msg)))
    assert result.ran and result.for_model
    assert events[0] == ("announce", "Eche used *mem search*!")
    assert ("read", ALICE.id) in events
    assert events.index(("announce", "Eche used *mem search*!")) < events.index(("read", ALICE.id))
    assert sum(1 for e in events if e[0] == "announce") == 1


def test_prompt_catalog_offers_mem_search_for_tagged_people():
    specs = [{"type": "function", "function": {"name": "mem_search"}},
             {"type": "function", "function": {"name": "context_raw"}}]
    catalog = prompt_text.tool_catalog(specs)
    assert "mem_search:" in catalog
    assert "what do you think about @someone" in catalog
    offered = T.specs_for(speaker_is_owner=False)
    assert "mem_search" in {s["function"]["name"] for s in offered} or not T.default_tools_enabled()


def test_follow_prompt_answers_the_asker():
    text = M.follow_prompt("=== MOST RECENT MESSAGE ===\nAsker:\nwhat do you think about alice", "- Alice: likes racing")
    assert "likes racing" in text
    assert "person who asked" in text
