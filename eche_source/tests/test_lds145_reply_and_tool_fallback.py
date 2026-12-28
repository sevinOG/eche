"""Regression tests for reply-context clipping, tool-fail fallback, and failed-turn history (live 2026-12-28)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

from cogs.events import on_message as om
from core import ctx_budget as budget
from core import tools as T
from core import tools_asset
from core.client import ModelTurn

BOT_ID = 1486240665951142079

LOTUS_COMPARISON = (
    "Different plants, same family, same basic alkaloid profile: "
    "blue lotus (Nymphaea caerulea) leans gentler and dreamier with apomorphine and nuciferine, "
    "while red lotus (Nelumbo nucifera) is warmer and heavier. "
    + ("Details about tea infusion and resin strength. " * 22)
    + "Want a breakdown of extracts next?"
)


def _msg(text: str, *, reference=None):
    return SimpleNamespace(
        id=901,
        content=text,
        author=SimpleNamespace(
            id=186263638472916992,
            name="entirely",
            display_name="entirely",
            bot=False,
        ),
        guild=SimpleNamespace(id=9, name="Home"),
        channel=SimpleNamespace(id=2),
        reference=reference,
        attachments=[],
        embeds=[],
        stickers=[],
        message_snapshots=[],
        mentions=[SimpleNamespace(id=BOT_ID)],
    )


def _media(msg):
    return SimpleNamespace(
        text="",
        memory="",
        summary="",
        images=[],
        reply_parts=[],
        reply_images=[],
        message=msg,
    )


# --- Bug 1: Replied-to message and recent history clipped under tight 4096 budget ---


def test_fit_user_turn_shrinks_reply_reserve_when_starved_positive_room(monkeypatch):
    """Live 2026-12-28: fixed=2944 + reply=1024 + margin=64 left only 64 tokens (204 chars)."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    old_mem = "About this person:\n" + ("old background fact. " * 180)
    replied = (
        "The message they are replying to, your earlier message (Eche):\n"
        + LOTUS_COMPARISON
        + "\n(Their latest message below answers or refers to that message.)"
    )
    prompt = (
        f"{old_mem}\n\n{replied}\n\n"
        "=== MOST RECENT MESSAGE ===\nentirely:\nDo the same comparison but about vaping extract"
    )
    assert len(prompt) > 4500

    out = budget.fit_user_turn(prompt, fixed_tokens=2944, reply_tokens=1024)
    assert len(out) > 1000
    assert "Do the same comparison but about vaping extract" in out
    assert "blue lotus (Nymphaea caerulea)" in out
    assert "red lotus (Nelumbo nucifera)" in out
    assert "Want a breakdown of extracts next?" in out


def test_fit_user_turn_preserves_start_and_end_of_oversized_replied_to_block(monkeypatch):
    """When even head_room is smaller than the replied-to block, keep start (names) and end."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    huge_reply = (
        "The message they are replying to, your earlier message (Eche):\n"
        "Different plants: blue lotus (Nymphaea caerulea) vs red lotus (Nelumbo nucifera). "
        + ("middle filler sentence. " * 120)
        + "Closing question about vaping extracts?"
        + "\n(Their latest message below answers or refers to that message.)"
    )
    prompt = (
        f"{huge_reply}\n\n"
        "=== MOST RECENT MESSAGE ===\nentirely:\nDo the same comparison but about vaping extract"
    )
    # Tight fixed_tokens so head_room is smaller than huge_reply
    out = budget.fit_user_turn(prompt, fixed_tokens=3600, reply_tokens=1024)
    assert "blue lotus (Nymphaea caerulea)" in out
    assert "Closing question about vaping extracts?" in out
    assert "Do the same comparison but about vaping extract" in out


def test_replied_to_block_keeps_full_standard_discord_message_and_cached_fallback():
    me = SimpleNamespace(id=BOT_ID)
    bot = SimpleNamespace(user=me)
    body_1900 = "Blue lotus vs red lotus: " + ("x" * 1850) + " :end"
    earlier = SimpleNamespace(id=10, content=body_1900, author=me, attachments=[])
    msg = SimpleNamespace(id=11, reference=SimpleNamespace(resolved=earlier, cached_message=None))
    block = om._replied_to_block(msg, bot)
    assert body_1900 in block
    assert "[…]" not in block

    # Cached message fallback when resolved is None
    msg_cached = SimpleNamespace(
        id=12,
        reference=SimpleNamespace(resolved=None, cached_message=earlier),
    )
    assert body_1900 in om._replied_to_block(msg_cached, bot)

    # Very long Nitro message (> 2400 chars) keeps both start and end
    long_body = "START_BLUE_RED_LOTUS " + ("m" * 3000) + " END_EXTRACT_QUESTION"
    earlier_long = SimpleNamespace(id=13, content=long_body, author=me, attachments=[])
    msg_long = SimpleNamespace(id=14, reference=SimpleNamespace(resolved=earlier_long))
    long_block = om._replied_to_block(msg_long, bot)
    assert "START_BLUE_RED_LOTUS" in long_block
    assert "END_EXTRACT_QUESTION" in long_block
    assert "[…]" in long_block


# --- Bug 2: Tool loop / declined retry makes one final no-tools call before fallback ---


def _run_turn(turns, *, text="Blue and red lotus", deliver_side_effect=None):
    msg = _msg(text)
    media = _media(msg)
    cog = om.OnMessage(SimpleNamespace(user=SimpleNamespace(id=BOT_ID)))
    sent: list[str] = []
    remember_user = mock.AsyncMock()
    remember_bot = mock.AsyncMock()
    record_line = mock.AsyncMock()
    model = mock.AsyncMock(side_effect=turns)
    offered = [
        {"type": "function", "function": {"name": "asset"}},
        {"type": "function", "function": {"name": "duckduckgo"}},
    ]

    async def fake_send(_message, content):
        sent.append(content)

    def run_now(_key, coro_fn):
        asyncio.get_event_loop().create_task(coro_fn())

    patches = [
        mock.patch.object(om, "_send_reply", fake_send),
        mock.patch.object(om, "build_prompt", mock.AsyncMock(return_value="=== MOST RECENT MESSAGE ===\nentirely:\n" + text)),
        mock.patch.object(om, "author_is_owner", mock.AsyncMock(return_value=False)),
        mock.patch.object(om, "admin_tools_enabled", lambda: False),
        mock.patch.object(om, "specs_for", lambda **_kw: offered),
        mock.patch.object(om, "visible_names", lambda **_kw: {"asset", "duckduckgo"}),
        mock.patch.object(om, "remember_user", remember_user),
        mock.patch.object(om, "remember_bot", remember_bot),
        mock.patch.object(cog, "_record_server_line", record_line),
        mock.patch("core.turn_order.schedule_summary", side_effect=run_now),
        mock.patch.object(T, "default_tools_enabled", return_value=True),
        mock.patch.object(T, "tool_prompt_enabled", return_value=True),
        mock.patch.object(tools_asset, "run_asset", mock.AsyncMock(side_effect=AssertionError("declined"))),
        mock.patch.object(om, "call_groq_turn", model),
    ]
    if deliver_side_effect is not None:
        patches.append(mock.patch.object(cog, "_deliver_tool_calls", mock.AsyncMock(side_effect=deliver_side_effect)))

    for p in patches:
        p.start()
    try:
        async def _go():
            await cog._answer_and_remember(msg, None, text, text, media)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        asyncio.run(_go())
    finally:
        for p in reversed(patches):
            p.stop()
    return sent, model, remember_user, remember_bot, record_line


def test_declined_retry_toolcall_recovers_with_final_no_tools_call():
    first = ModelTurn("", "", [{"name": "asset", "arguments": {"prompt": "lotus", "kind": "image"}}])
    second = ModelTurn("", "", [{"name": "duckduckgo", "arguments": {"query": "blue red lotus vape"}}])
    third = ModelTurn("Vaping blue lotus extract feels lighter and dreamier than red lotus extract.", "", [])
    sent, model, remember_user, remember_bot, _ = _run_turn([first, second, third])

    assert sent == ["Vaping blue lotus extract feels lighter and dreamier than red lotus extract."]
    assert model.await_count == 3
    final_kwargs = model.await_args_list[2].kwargs
    assert final_kwargs["tools"] is None
    assert final_kwargs["include_tool_note"] is False
    remember_user.assert_awaited_once()
    remember_bot.assert_awaited_once()
    assert remember_bot.await_args.args[-1] == sent[0]


def test_declined_retry_empty_recovers_with_final_no_tools_call():
    first = ModelTurn("", "", [{"name": "asset", "arguments": {"prompt": "lotus", "kind": "image"}}])
    second = ModelTurn("", "", [])
    third = ModelTurn("Here is the blue vs red lotus extract breakdown.", "", [])
    sent, model, _, _, _ = _run_turn([first, second, third])

    assert sent == ["Here is the blue vs red lotus extract breakdown."]
    assert model.await_count == 3
    assert model.await_args_list[2].kwargs["tools"] is None


def test_tool_delivery_error_recovers_with_final_no_tools_call():
    first = ModelTurn("", "", [{"name": "duckduckgo", "arguments": {"query": "blue red lotus"}}])
    second = ModelTurn("Blue lotus extract is milder when vaped; red lotus hits heavier.", "", [])
    sent, model, _, _, _ = _run_turn(
        [first, second],
        deliver_side_effect=RuntimeError("search backend down"),
    )

    assert sent == ["Blue lotus extract is milder when vaped; red lotus hits heavier."]
    assert model.await_count == 2
    assert model.await_args_list[1].kwargs["tools"] is None
    assert model.await_args_list[1].kwargs["include_tool_note"] is False


# --- Bug 3: Failed turn history & follow-up "what" keeps prior context ---


def test_failed_turn_records_factual_note_and_keeps_user_question():
    first = ModelTurn("", "", [{"name": "asset", "arguments": {"prompt": "lotus", "kind": "image"}}])
    second = ModelTurn("", "", [{"name": "duckduckgo", "arguments": {"query": "lotus"}}])
    third = ModelTurn("", "", [])
    sent, model, remember_user, remember_bot, record_line = _run_turn([first, second, third])

    assert sent == [om.empty_reply_text(om.EMPTY_DECLINED_TOOLCALL)]
    assert model.await_count == 3
    remember_user.assert_awaited_once()
    assert remember_user.await_args.args[-1] == "Blue and red lotus"
    remember_bot.assert_awaited_once()
    stored_bot = remember_bot.await_args.args[-1]
    assert stored_bot == om.EMPTY_HISTORY_NOTES[om.EMPTY_DECLINED_TOOLCALL]
    assert om.empty_reply_text(om.EMPTY_DECLINED_TOOLCALL) not in stored_bot
    record_line.assert_awaited_once()
    assert record_line.await_args.kwargs["reply"] == stored_bot


def test_safety_withholding_is_never_recorded_in_bot_history():
    # Safety withholdings (rules quote / reasoning leak) must remain unremembered.
    assert om.EMPTY_RULES_QUOTE not in om.EMPTY_HISTORY_NOTES
    assert om.EMPTY_REASONING_LEAK not in om.EMPTY_HISTORY_NOTES


def test_followup_what_turn_retains_prior_question_and_failure_note(monkeypatch):
    """Live 2026-12-28 Turn 3: 'what' was clipped from 3310 -> 178 chars, losing the lotus turns."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()
    old_mem = "About this person:\n" + ("old profile note. " * 120)
    recent = (
        "=== RECENT CONVERSATION (live, in order) ===\n"
        "entirely: Do the same comparison but about vaping extract\n"
        "Eche: Remind me which pair it was and I'll run the breakdown.\n"
        "entirely: Blue and red lotus\n"
        f"Eche: {om.EMPTY_HISTORY_NOTES[om.EMPTY_DECLINED_TOOLCALL]}"
    )
    prompt = f"{old_mem}\n\n{recent}\n\n=== MOST RECENT MESSAGE ===\nentirely:\nwhat"
    out = budget.fit_user_turn(prompt, fixed_tokens=2944, reply_tokens=1024)
    assert "Do the same comparison but about vaping extract" in out
    assert "Blue and red lotus" in out
    assert om.EMPTY_HISTORY_NOTES[om.EMPTY_DECLINED_TOOLCALL] in out
    assert "what" in out
