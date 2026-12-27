"""Context mix-up, declined-tool usage lines, mem search over-trigger, raw mentions.

Mock-only: no Discord, no llama-server, no network.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest import mock

import pytest

import core.tools_context  # noqa: F401
import core.tools_web_search  # noqa: F401
import core.tools_mem_search as M
from core import announce as A
from core import builder
from core import personal_recent as pr
from core.guardrails import asks_to_see_memory
from core.tools import ToolContext, ToolResult, execute

HOUR = 3600.0





@pytest.fixture
def isolated_root(monkeypatch, tmp_path):
    import os

    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    os.makedirs(tmp_path / "config", exist_ok=True)
    from core import ctx_budget

    ctx_budget.clear_state()
    yield tmp_path
    ctx_budget.clear_state()


def _run(coro):
    return asyncio.run(coro)


class Posted:
    def __init__(self, text, channel):
        self.text = text
        self.channel = channel
        self.deleted = False

    async def delete(self):
        self.deleted = True


class Channel:
    def __init__(self, cid=4242):
        self.id = cid
        self.guild = SimpleNamespace(id=2)
        self.posts: list[Posted] = []

    async def send(self, text, **_kw):
        post = Posted(text, self)
        self.posts.append(post)
        return post

    def visible(self):
        return [p.text for p in self.posts if not p.deleted]


def _message(channel, content):
    return SimpleNamespace(
        id=11,
        content=content,
        author=SimpleNamespace(id=44, name="speaker", bot=False),
        guild=SimpleNamespace(id=55),
        channel=channel,
        reference=None,
        attachments=[],
        mentions=[],
    )


@pytest.fixture(autouse=True)
def _reset():
    A.reset_for_tests()
    yield
    A.reset_for_tests()


@pytest.fixture
def gates():
    import core.tools as T

    with mock.patch.object(T, "default_tools_enabled", return_value=True), \
            mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
            mock.patch("core.tools._audit_tool"):
        yield


# --- (1) no usage line for a declined tool ---------------------------------

def test_declined_context_call_leaves_no_usage_line(gates):
    channel = Channel()
    msg = _message(channel, "Are ur reactions broken now")
    with mock.patch("core.tools_context.read_raw_context", new=mock.AsyncMock(return_value="")) as read:
        result = _run(execute("context_raw", {}, ToolContext(bot=object(), message=msg)))
    assert result.declined and not result.ran
    read.assert_not_called()
    assert "Eche used *context*!" in [p.text for p in channel.posts]  # announce-first still sends
    assert channel.visible() == []  # ...and it is taken back when the tool declines


def test_real_context_request_keeps_usage_line(gates):
    channel = Channel()
    msg = _message(channel, "Show me raw context")
    with mock.patch("core.tools_context.read_raw_context", new=mock.AsyncMock(return_value="Context for s:\nSummary:\nLikes tea.\n")):
        result = _run(execute("context_raw", {}, ToolContext(bot=object(), message=msg)))
    assert result.ran and not result.declined
    assert channel.visible() == ["Eche used *context*!"]


def test_retracted_line_does_not_block_a_later_real_announce(gates):
    channel = Channel()
    msg = _message(channel, "Are ur reactions broken now")
    _run(execute("context_raw", {}, ToolContext(bot=object(), message=msg)))
    assert channel.visible() == []
    _run(A.announce_tool_use(channel, "context_raw"))
    assert channel.visible() == ["Eche used *context*!"]


# --- (3) context tool only when the current message asks --------------------





def test_show_me_raw_context_counts_as_asking():
    assert asks_to_see_memory("Show me raw context")
    assert asks_to_see_memory("show me my raw context")
    assert asks_to_see_memory("show me my context")


def test_unrelated_message_does_not_ask_for_memory():
    assert not asks_to_see_memory("Are ur reactions broken now")
    assert not asks_to_see_memory("Tell him its not k2")


# --- (2) timestamps on saved recent messages --------------------------------










def _stamp_file(uid, side, when):
    import json
    from core.personal_recent import _path

    path = _path(uid, side)
    data = json.load(open(path))
    data["times"] = list(when)
    json.dump(data, open(path, "w"))


def _build(uid, text):
    async def uc(*_a):
        return "likes tea", []

    async def bc(*_a):
        return "none", []

    with mock.patch.object(builder, "load_user_context", uc), mock.patch.object(builder, "load_bot_context", bc):
        return _run(builder.build_prompt(SimpleNamespace(), SimpleNamespace(id=1), uid, "sam", text))





def test_old_saved_messages_are_dated_and_not_live(isolated_root):
    now = time.time()
    pr.push(77, "user", "Show me raw context")
    pr.push(77, "bot", "Here is what I remember.")
    _stamp_file(77, "user", [now - 7.5 * HOUR])
    _stamp_file(77, "bot", [now - 7.5 * HOUR + 30])
    out = _build(77, "Are ur reactions broken now")
    assert builder._EARLIER_HEADER in out
    assert "=== RECENT CONVERSATION (live, in order) ===" not in out
    assert "Show me raw context [" in out
    assert "hours ago]" in out
    assert "not the messages just before the latest one" in out


def test_recent_saved_messages_stay_live_with_times(isolated_root):
    now = time.time()
    pr.push(78, "user", "hey eche")
    pr.push(78, "bot", "hey sam")
    _stamp_file(78, "user", [now - 120])
    _stamp_file(78, "bot", [now - 60])
    out = _build(78, "how are you")
    assert "=== RECENT CONVERSATION (live, in order) ===" in out
    assert builder._EARLIER_HEADER not in out
    live = out[out.index("=== RECENT CONVERSATION (live, in order) ==="):]
    assert "sam: hey eche [" in live
    assert "Eche: hey sam [" in live


def test_old_and_live_rows_are_split(isolated_root):
    now = time.time()
    pr.push(79, "user", "Show me raw context")
    _stamp_file(79, "user", [now - 7 * HOUR])
    pr.push(79, "user", "you around?")
    out = _build(79, "hello")
    earlier = out.index(builder._EARLIER_HEADER)
    live = out.index("=== RECENT CONVERSATION (live, in order) ===")
    assert earlier < out.index("Show me raw context") < live < out.index("you around?")





# --- (a) mem search only when asking about the tagged person ----------------





def _mem_message(content, reference=None):
    guild = SimpleNamespace(id=5, get_member=lambda uid: None, members=[])
    return SimpleNamespace(
        id=9, content=content, author=SimpleNamespace(id=1, name="asker", bot=False),
        guild=guild, channel=Channel(88), mentions=[], reference=reference,
    )





def test_tell_tagged_person_does_not_run_mem_search():
    msg = _mem_message("Tell <@823053176872894464> about smoking that shit")
    assert M.auto_call(msg, None, {"mem_search"}) is None
    with mock.patch.object(M, "read_stored_memory", new=mock.AsyncMock()) as read:
        result = _run(M.mem_search(ToolContext(bot=None, message=msg), {"users": "<@823053176872894464>"}))
    assert result.declined
    read.assert_not_called()


def test_reply_tell_him_does_not_run_mem_search():
    ref = SimpleNamespace(resolved=SimpleNamespace(author=SimpleNamespace(id=42, bot=True)))
    msg = _mem_message("Tell him its not k2", reference=ref)
    with mock.patch.object(M, "read_stored_memory", new=mock.AsyncMock()) as read:
        result = _run(M.mem_search(ToolContext(bot=None, message=msg), {"users": "823053176872894464"}))
    assert result.declined
    read.assert_not_called()


def test_opinion_about_tagged_person_still_runs_mem_search():
    msg = _mem_message("what do you think about <@823053176872894464>")
    assert M.wants_mem_search(msg.content)
    assert M.wants_mem_search("tell me about <@823053176872894464>")
    assert M.wants_mem_search("<@823053176872894464> thoughts?")


def test_declined_mem_search_leaves_no_usage_line(gates):
    channel = Channel(91)
    msg = _message(channel, "Tell <@823053176872894464> about smoking that shit")
    result = _run(execute("mem_search", {}, ToolContext(bot=object(), message=msg)))
    assert result.declined
    assert channel.visible() == []


# --- (b) mentions render ----------------------------------------------------





def test_broken_mentions_are_repaired():
    from cogs.events.on_message import fix_mentions

    uid = "823053176872894464"
    good = f"<@{uid}>"
    assert fix_mentions(f"hey {good}") == f"hey {good}"
    assert fix_mentions(f"hey \\<@{uid}>") == f"hey {good}"
    assert fix_mentions(f"hey <@ {uid}>") == f"hey {good}"
    assert fix_mentions(f"hey <@\u200b{uid}>") == f"hey {good}"
    assert fix_mentions(f"hey `<@{uid}>`") == f"hey {good}"
    assert fix_mentions(f"hey \uff1c\uff20{uid}\uff1e") == f"hey {good}"
