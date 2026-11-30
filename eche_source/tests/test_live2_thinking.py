"""llama.cpp models that think with thinking off: real room, think in tags, no prose retry. Mocks only."""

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


def test_channel_first_call_thinks_in_tags_with_trace_room(llama):
    # Inkling thinks with thinking off. The first channel call now lets it
    # think in its tags (trace kept out of the reply) instead of wasting a
    # trace-only call after every start.
    sent, replies = llama
    replies.append(_msg("hey!"))
    assert _turn().reply == "hey!"
    assert sent[0]["max_tokens"] == 80 + 1024
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}


def test_channel_retry_thinks_in_tags_with_real_room_and_no_prefill(llama):
    # Live 2026-11-30 15:29/15:35 ET: the empty-<think> retry made Inkling write its planning
    # as prose, and it was posted. The retry now keeps thinking in tags.
    sent, replies = llama
    replies.append(_msg("", "Okay, the user says hey. I should", "length"))
    replies.append(_msg("hey! what's up"))
    assert _turn().reply == "hey! what's up"
    assert len(sent) == 2
    assert _last(sent[0])["role"] != "assistant"
    assert sent[1]["max_tokens"] == 80 + 1024
    assert _last(sent[1])["role"] != "assistant"
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}


@pytest.mark.parametrize("prose", [
    'Keep it short and casual. Draft: "hey whats up" Hmm, that\'s decent.',
    'The message "the" is ambiguous. Maybe they want me to finish it.',
    "So the image is the result of that edit. The user asks what it's supposed to be.",
])
def test_channel_retry_that_is_still_planning_is_never_posted(llama, prose):
    sent, replies = llama
    replies.append(_msg("", "thinking...", "length"))
    replies.append(_msg(prose))
    assert _turn().reply == ""
    assert len(sent) == 2


def test_native_inkling_sections_keep_only_the_text(llama):
    sent, replies = llama
    replies.append(_msg(
        "<|message_model|><|content_thinking|>Keep it short. Draft: \"yo\"<|end_message|>"
        "<|message_model|><|content_text|>yo, what's good?<|end_message|><|content_model_end_sampling|>"
    ))
    assert _turn().reply == "yo, what's good?"
    assert len(sent) == 1


def test_native_unclosed_thinking_is_a_trace_not_a_reply(llama):
    sent, replies = llama
    replies.append(_msg("<|content_thinking|>The user asks about cats. I should", finish="length"))
    replies.append(_msg("<|content_thinking|>ok<|end_message|><|content_text|>cats rule<|end_message|>"))
    assert _turn().reply == "cats rule"
    assert len(sent) == 2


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
    assert sent[2]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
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
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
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


def test_summarizer_prose_call_retries_in_tags_with_room(llama):
    sent, replies = llama
    replies.append(_msg("", "Let me think about the memory edits", "length"))
    replies.append(_msg('{"add": [], "update": []}'))
    raw = asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=616))
    assert json.loads(raw) == {"add": [], "update": []}
    assert len(sent) == 2
    # Known think-anyway models start in tags, so a usable first reply needs
    # no second call; a trace-only first reply still retries in tags.
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    if len(sent) == 2:
        assert _last(sent[1])["content"] != client.NO_THINK_PREFILL
        assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
        assert sent[1]["max_tokens"] == sent[0]["max_tokens"] + 1024
    else:
        assert len(sent) == 1
    replies.append(_msg('{"kept": []}'))
    asyncio.run(client.call_groq_raw("Summarize again", max_completion_tokens=616))
    assert len(sent) == 3
    assert _last(sent[2])["content"] != client.NO_THINK_PREFILL
    assert sent[2]["chat_template_kwargs"]["enable_thinking"] is True


def test_summarizer_json_call_keeps_the_prefill(llama):
    sent, replies = llama
    client._THINKS_ANYWAY.add("inkling-2-mini-uncensored-ad-q4_k")
    replies.append(_msg('{"kept": []}'))
    asyncio.run(client.call_groq_json("Summarize", max_completion_tokens=616))
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert _last(sent[0])["content"] == client.NO_THINK_PREFILL


def test_summarizer_on_a_well_behaved_model_is_one_call(llama):
    sent, replies = llama
    replies.append(_msg('{"add": []}'))
    asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=616))
    assert len(sent) == 1
    assert _last(sent[0])["role"] == "user"
