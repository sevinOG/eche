"""mem_search follow-up: tagged users come from the message's own @mentions.

Mock-only: no Discord, no llama-server, no network.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

import core.tools_mem_search as M
from core import announce as A
from core.tools import ToolContext, execute

GUILD = 500
ECHE = 42



def member(uid, name, *, display=None, nick=None, bot=False):
    return SimpleNamespace(id=uid, name=name, display_name=display or name, nick=nick, global_name=None, bot=bot)


SPEAKER = member(1, "asker", display="Asker")
ALICE = member(100000000000000001, "alice", display="Alice")
BOB = member(100000000000000002, "bob", display="Bobby", nick="Bob")
CARA = member(100000000000000003, "cara")
DAN = member(100000000000000004, "dan")
BOT = member(100000000000000009, "helper", bot=True)
ECHE_USER = member(ECHE, "Eche", bot=True)


class Guild:
    def __init__(self, members):
        self.id = GUILD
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


def message(content, *, mentions=(), guild=True, reference=None):
    return SimpleNamespace(
        id=5,
        content=content,
        author=SPEAKER,
        guild=Guild([SPEAKER, ALICE, BOB, CARA, DAN, BOT, ECHE_USER]) if guild else None,
        channel=Channel(),
        mentions=list(mentions),
        reference=reference,
    )


def pin(summary, recent=()):
    text = f"Context for someone:\nSummary:\n{summary}\n"
    if recent:
        text += "New:\n" + "\n".join(recent) + "\n"
    return text


STORE = {
    ALICE.id: pin("Alice likes racing games."),
    BOB.id: pin("Bob builds keyboards."),
    CARA.id: pin("Cara paints miniatures."),
    DAN.id: pin("Dan plays poker."),
}


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def reads():
    log = []

    async def fake_read(bot, uid):
        log.append(uid)
        return STORE.get(uid), True

    with mock.patch.object(M, "read_stored_memory", new=fake_read):
        yield log


@pytest.fixture(autouse=True)
def _reset():
    A.reset_for_tests()
    yield
    A.reset_for_tests()


BOT_OBJ = SimpleNamespace(user=ECHE_USER)
OFFERED = {"mem_search", "web_search", "context_raw"}


def ctx_for(msg):
    return ToolContext(bot=BOT_OBJ, message=msg)


def ids(targets):
    return [t.id if not isinstance(t, str) else t for t in targets]


# --- parsing mentions from the message -------------------------------------

def test_mentions_taken_from_message_text_in_order_deduped():
    msg = message(
        f"<@{ECHE}> yo what's <@{ALICE.id}> like, and <@!{BOB.id}>? <@{ALICE.id}>",
        mentions=[ECHE_USER, ALICE, BOB],
    )
    assert ids(M.mentioned_targets(msg, BOT_OBJ)) == [ALICE.id, BOB.id]


def test_eche_speaker_and_bots_are_left_out():
    msg = message(
        f"<@{ECHE}> <@{SPEAKER.id}> <@{BOT.id}> <@{CARA.id}> thoughts?",
        mentions=[ECHE_USER, SPEAKER, BOT, CARA],
    )
    assert ids(M.mentioned_targets(msg, BOT_OBJ)) == [CARA.id]


def test_reply_ping_is_not_a_tag():
    # Replying to Alice's message pings her: she is in message.mentions but
    # there is no <@id> in the text.
    ref = SimpleNamespace(resolved=SimpleNamespace(author=ALICE))
    msg = message(f"<@{ECHE}> lol nice one", mentions=[ECHE_USER, ALICE], reference=ref)
    assert M.mentioned_targets(msg, BOT_OBJ) == []
    assert M.auto_call(msg, BOT_OBJ, OFFERED) is None


def test_typed_at_name_counts_and_resolves():
    msg = message("<@42> yo what's @alice like")
    assert M.mentioned_targets(msg, BOT_OBJ) == ["@alice"]
    result = _run_with_store(msg, {})
    assert "Alice: Alice likes racing games." in result.text


def test_email_and_everyone_are_not_tags():
    msg = message("<@42> mail me at bob@example.com @everyone thoughts?")
    assert M.mentioned_targets(msg, BOT_OBJ) == []


def _run_with_store(msg, args):
    async def fake_read(bot, uid):
        return STORE.get(uid), True

    with mock.patch.object(M, "read_stored_memory", new=fake_read):
        return _run(M.mem_search(ctx_for(msg), args))


# --- fallback to mentions ---------------------------------------------------

@pytest.mark.parametrize("args", [{}, {"users": ""}, {"users": "the tagged users"}, {"users": "@____"}, {"users": "them"}])
def test_missing_or_garbled_argument_falls_back_to_mentions(reads, args):
    msg = message(f"<@{ECHE}> who's funnier <@{ALICE.id}> or <@{BOB.id}>", mentions=[ECHE_USER, ALICE, BOB])
    result = _run(M.mem_search(ctx_for(msg), args))
    assert reads == [ALICE.id, BOB.id]
    assert "racing games" in result.text and "keyboards" in result.text
    assert "users from: mentions" in result.detail


def test_good_argument_is_kept(reads):
    msg = message(f"<@{ECHE}> what about <@{ALICE.id}>", mentions=[ECHE_USER, ALICE])
    _run(M.mem_search(ctx_for(msg), {"users": "cara"}))
    assert reads == [CARA.id]


def test_each_user_is_a_separate_lookup_and_cap_holds(reads):
    msg = message(
        f"<@{ALICE.id}> <@{BOB.id}> <@{CARA.id}> <@{DAN.id}> thoughts?",
        mentions=[ALICE, BOB, CARA, DAN],
    )
    result = _run(M.mem_search(ctx_for(msg), {}))
    assert reads == [ALICE.id, BOB.id, CARA.id]
    assert M.CAPPED in result.text
    assert len(result.text) <= M.TOTAL_CHARS


def test_mention_of_user_outside_guild_is_not_found(reads):
    msg = message("<@100000000000000077> thoughts?", mentions=[])
    result = _run(M.mem_search(ctx_for(msg), {}))
    assert reads == []
    assert M.NOT_FOUND in result.text


def test_dm_mentions_of_others_are_not_read(reads):
    msg = message(f"what's <@{ALICE.id}> like", mentions=[ALICE], guild=False)
    result = _run(M.mem_search(ctx_for(msg), {}))
    assert reads == []
    assert M.DM_ONLY_SELF in result.text


# --- trigger rules ----------------------------------------------------------

@pytest.mark.parametrize("text", [
    "yo what's <@{a}> like",
    "<@{a}> <@{b}> thoughts?",
    "who's funnier <@{a}> or <@{b}>",
    "what do you think about <@{a}>",
    "tell me about <@{a}>",
    "<@{a}> vibe check",
])
def test_casual_questions_about_tagged_people_trigger(text):
    text = text.format(a=ALICE.id, b=BOB.id)
    msg = message(f"<@{ECHE}> " + text, mentions=[ECHE_USER, ALICE, BOB])
    assert M.auto_call(msg, BOT_OBJ, OFFERED) == {"name": "mem_search", "arguments": {}}


@pytest.mark.parametrize("text", [
    "<@{e}>",
    "<@{e}> hello",
    "lol nice one",
    "tell <@{a}> I said hi",
    "thanks <@{a}>",
    "<@{bot}> thoughts?",
])
def test_plain_pings_and_statements_do_not_trigger(text):
    text = text.format(e=ECHE, a=ALICE.id, bot=BOT.id)
    msg = message(text, mentions=[ECHE_USER, ALICE, BOT])
    assert M.auto_call(msg, BOT_OBJ, OFFERED) is None


def test_not_offered_or_dm_does_not_trigger():
    msg = message(f"<@{ALICE.id}> thoughts?", mentions=[ALICE])
    assert M.auto_call(msg, BOT_OBJ, {"web_search"}) is None
    dm = message(f"<@{ALICE.id}> thoughts?", mentions=[ALICE], guild=False)
    assert M.auto_call(dm, BOT_OBJ, OFFERED) is None


def test_on_message_wires_auto_trigger_only_when_no_tool_called():
    import inspect
    from cogs.events import on_message as OM

    src = inspect.getsource(OM)
    assert "plan_mem_search(message, self.bot, names)" in src
    assert "if not calls and not quota_reply and not auto_call and not memory_call:" in src


# --- announce once ----------------------------------------------------------

def test_one_announce_before_separate_lookups_from_mentions(reads):
    events = []
    msg = message(f"<@{ECHE}> <@{ALICE.id}> <@{BOB.id}> thoughts?", mentions=[ECHE_USER, ALICE, BOB])

    async def send(text, **_kw):
        events.append(("announce", text))
        return SimpleNamespace(id=1)

    msg.channel.send = send
    original = M.read_stored_memory

    async def logged(bot, uid):
        events.append(("read", uid))
        return await original(bot, uid)

    with mock.patch.object(M, "read_stored_memory", new=logged), \
            mock.patch("core.tools.default_tools_enabled", return_value=True), \
            mock.patch("core.tools.tool_prompt_enabled", return_value=True), \
            mock.patch("core.tools._audit_tool"):
        result = _run(execute("mem_search", {}, ctx_for(msg)))
    assert result.ran
    announces = [e for e in events if e[0] == "announce"]
    assert announces == [("announce", "Eche used *mem search*!")]
    assert events[0][0] == "announce"
    assert [e for e in events if e[0] == "read"] == [("read", ALICE.id), ("read", BOB.id)]
