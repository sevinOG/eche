"""Discord context loss, live 2026-12-21 ~5:00 PM ET. Mocks only."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from core import ctx_budget as budget
from core import personal_recent
from core import tools_context as tc
from core.guardrails import asks_to_see_memory

REVIEW = "Based on your memory of me give me my 2026 in review and my likely fute in 2027"
SECOND_REPLY = (
    "My bad. I gave you a summary of your recent chats instead of an actual reading.\n\n"
    "2026 was a trip for you\u2014lots of deep dives into chemistry, questioning the fabric of "
    "morality, and obsessing over the aesthetics of the abstract. You spent a lot of time trying "
    "to find the line between chaos and structure. 2027? You'll probably be looking for even "
    "weirder ways to lose yourself in the sensory details of the world, likely with some very "
    "strange botanical experiments involved.\n\n"
    "Want me to actually try and predict something specific, or should we keep it vague?"
)


def _ctx(content):
    return SimpleNamespace(bot=None, message=SimpleNamespace(
        content=content, author=SimpleNamespace(id=42, name="fr")))


def test_memory_named_but_not_asked_to_be_shown_declines():
    assert not asks_to_see_memory(REVIEW)
    read = mock.AsyncMock(return_value="Context for fr:\nSummary:\nLikes cats.\n")
    with mock.patch.object(tc, "read_raw_context", read):
        out = asyncio.run(tc.show_own_context(_ctx(REVIEW), {}))
    assert out.declined
    assert not out.for_model
    assert "Likes cats" not in out.text
    read.assert_not_called()


def test_plain_show_me_my_memory_still_dumps():
    read = mock.AsyncMock(return_value="Context for fr:\nSummary:\nLikes cats.\n")
    with mock.patch.object(tc, "read_raw_context", read):
        out = asyncio.run(tc.show_own_context(_ctx("show me my memory"), {}))
    assert not out.declined
    assert "Likes cats." in out.text


def _prompt(head_lines, latest):
    return "\n\n".join(head_lines) + "\n\n=== MOST RECENT MESSAGE ===\nfr:\n" + latest


def test_clip_keeps_newest_conversation_not_old_summaries(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    old = ["About this person:\n" + ("old profile fact. " * 150)]
    recent = [
        "Recent messages from them:\nthats not my 2026 in review or my likely future in 2027",
        "Your own recent replies to them, as you posted them:\n" + SECOND_REPLY,
    ]
    prompt = _prompt(old + recent, "Yeah do a specific one")
    out = budget.fit_user_turn(prompt, fixed_tokens=2195, reply_tokens=1024)
    assert len(out) < len(prompt)
    assert "Yeah do a specific one" in out
    assert "predict something specific" in out
    assert "old profile fact. old profile fact." not in out


def test_stored_reply_keeps_its_closing_question():
    stored = personal_recent.clip_message(SECOND_REPLY, 409)
    assert len(stored) <= 409
    assert stored.startswith("My bad.")
    assert stored.endswith("or should we keep it vague?")
    short = personal_recent.clip_message("x" * 50, 20)
    assert len(short) <= 20


def test_replied_to_message_goes_into_the_prompt():
    from cogs.events import on_message as om

    me = SimpleNamespace(id=1)
    bot = SimpleNamespace(user=me)
    earlier = SimpleNamespace(id=10, content=SECOND_REPLY, author=me, attachments=[])
    msg = SimpleNamespace(id=11, reference=SimpleNamespace(resolved=earlier))
    block = om._replied_to_block(msg, bot)
    assert "predict something specific" in block
    assert "Eche" in block
    assert om._replied_to_block(SimpleNamespace(id=12, reference=None), bot) == ""
