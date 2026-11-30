"""llama.cpp models that think with thinking off: close the think block, give real room. Mocks only."""

from __future__ import annotations

import asyncio
import json

import pytest

from core import client
from core import ctx_budget as budget


@pytest.fixture
def llama(monkeypatch, tmp_path):
    for name in ("ECHE_RUNTIME_URL", "ECHE_RUNTIME_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setenv("GROQ_MODEL", "Inkling-2-Mini-Uncensored-AD-Q4_K")
    budget.clear_state()
    client._THINKS_ANYWAY.clear()
    monkeypatch.setattr(budget, "chat_ctx", lambda: 6144)
    monkeypatch.setattr(client, "channel_completion_tokens", lambda: 80)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)
    monkeypatch.setattr(client, "_think_room", lambda: 1024)

    async def same(messages):
        return messages

    async def allow(*_a, **_k):
        return False

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "_output_blocked", allow)
    sent, replies = [], []

    async def post(url, payload, headers, timeout=90):
        sent.append(json.loads(json.dumps({k: v for k, v in payload.items() if not k.startswith("_")})))
        return replies.pop(0)

    monkeypatch.setattr(client, "_ollama_post", post)
    monkeypatch.setattr(client, "_async_post", post)
    yield sent, replies
    client._THINKS_ANYWAY.clear()
    budget.clear_state()


def _msg(content="", reasoning="", finish="stop"):
    m = {"role": "assistant", "content": content}
    if reasoning:
        m["reasoning_content"] = reasoning
    return {"choices": [{"message": m, "finish_reason": finish}]}


def _turn(user=4321):
    return asyncio.run(client.call_groq_turn(
        "=== MOST RECENT MESSAGE ===\nana: hey", user_id=user, include_tool_note=False, job="plain",
    ))


def _last(payload):
    return payload["messages"][-1]


def test_channel_retry_closes_the_think_block_with_real_room(llama):
    sent, replies = llama
    replies.append(_msg("", "Okay, the user says hey. I should", "length"))
    replies.append(_msg("hey! what's up"))
    assert _turn().reply == "hey! what's up"
    assert len(sent) == 2
    assert sent[0]["max_tokens"] == 80
    assert _last(sent[0])["role"] != "assistant"
    assert sent[1]["max_tokens"] == 80 + client.CHANNEL_TRACE_RETRY_ROOM
    assert _last(sent[1]) == {"role": "assistant", "content": client.NO_THINK_PREFILL}
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_model_that_ignores_the_toggle_thinks_in_tags_next_time(llama):
    # 2026-11-30 14:09 ET: after an empty-think prefill Inkling reasoned in plain prose and it
    # was posted. A model that always thinks now thinks in its tags with room for the trace.
    sent, replies = llama
    replies.append(_msg("", "thinking...", "length"))
    replies.append(_msg("first"))
    _turn()
    replies.append(_msg("second", "a short trace"))
    assert _turn().reply == "second"
    assert len(sent) == 3  # no wasted call the second time
    assert _last(sent[2])["role"] != "assistant"
    assert sent[2]["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent[2]["max_tokens"] == 80 + 1024


def test_text_after_a_think_close_is_the_reply(llama):
    sent, replies = llama
    replies.append(_msg("<think>hmm</think>\n\nhello there"))
    assert _turn().reply == "hello there"
    assert len(sent) == 1


def test_thinking_on_gives_the_channel_room_for_the_trace(llama, monkeypatch):
    sent, replies = llama
    monkeypatch.setattr(client, "reasoning_enabled", lambda: True)
    replies.append(_msg("hi!", "short trace"))
    assert _turn().reply == "hi!"
    assert sent[0]["max_tokens"] == 80 + 1024  # under a quarter of 6144
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert _last(sent[0])["role"] != "assistant"


def test_thinking_on_room_is_capped_at_a_quarter_window(llama, monkeypatch):
    sent, replies = llama
    monkeypatch.setattr(client, "reasoning_enabled", lambda: True)
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    replies.append(_msg("hi!"))
    _turn()
    assert sent[0]["max_tokens"] == 1024


def test_desktop_chat_keeps_its_budget(llama):
    sent, replies = llama
    replies.append(_msg("hi"))
    _turn("local")
    assert sent[0]["max_tokens"] == client.local_completion_tokens()


def test_summarizer_call_retries_after_a_trace_and_then_prefills(llama):
    sent, replies = llama
    replies.append(_msg("", "Let me think about the memory edits", "length"))
    replies.append(_msg('{"add": [], "update": []}'))
    raw = asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=616))
    assert json.loads(raw) == {"add": [], "update": []}
    assert len(sent) == 2
    assert _last(sent[1])["content"] == client.NO_THINK_PREFILL
    replies.append(_msg('{"kept": []}'))
    asyncio.run(client.call_groq_raw("Summarize again", max_completion_tokens=616))
    assert len(sent) == 3
    assert _last(sent[2])["content"] == client.NO_THINK_PREFILL


def test_summarizer_on_a_well_behaved_model_is_one_call(llama):
    sent, replies = llama
    replies.append(_msg('{"add": []}'))
    asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=616))
    assert len(sent) == 1
    assert _last(sent[0])["role"] == "user"
