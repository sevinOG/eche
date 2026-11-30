"""LDS-26: memory over the window is condensed by the summarizer, not dropped. Mocks only."""

from __future__ import annotations

import asyncio

import pytest

from core import client, ctx_condense
from core import context_summarizer as cs
from core import ctx_budget as budget
from core import wait_clock

LATEST = "=== MOST RECENT MESSAGE ===\nana: what was the name of my cat again?"


def _prompt(about_lines=150, recent_lines=150):
    about = "About this person:\n" + "\n".join(
        f"- fact {i}: ana likes thing number {i} and talked about it at length" for i in range(about_lines))
    recent = "Recent messages from them:\n" + "\n".join(
        f"ana: message {i} about the cat Miso and other plans for the weekend" for i in range(recent_lines))
    return f"Today is Monday.\n\n{about}\n\n{recent}\n\n{LATEST}"


@pytest.fixture
def summarizer(monkeypatch):
    ctx_condense.clear_cache()
    budget.clear_state()
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    calls = []

    async def completion(prompt, limit):
        calls.append({"prompt": prompt, "reply_mark": wait_clock._reply.get()})
        return "- ana's cat is Miso\n- weekend plans with friends"

    monkeypatch.setattr(cs, "_memory_completion", completion)
    yield calls
    ctx_condense.clear_cache()
    budget.clear_state()


def run(coro):
    return asyncio.run(coro)


def test_condenses_big_sections_and_keeps_the_latest_message(summarizer):
    prompt = _prompt()
    room = 1500
    assert budget.est_tokens(prompt) > room
    out = run(ctx_condense.condense_to_fit(prompt, available_tokens=room))
    assert out.endswith(LATEST)
    assert "About this person:" in out and "Recent messages from them:" in out
    assert "Today is Monday." in out  # small sections stay word for word
    assert "Miso" in out
    assert budget.est_tokens(out) <= room
    assert 1 <= len(summarizer) <= ctx_condense.MAX_CALLS
    assert all("Memory:" in c["prompt"] for c in summarizer)


def test_summarizer_calls_are_not_the_reply(summarizer):
    async def main():
        with wait_clock.reply_call():
            return await ctx_condense.condense_to_fit(_prompt(), available_tokens=1500)

    run(main())
    assert summarizer and all(c["reply_mark"] is False for c in summarizer)


def test_fitting_prompt_is_untouched(summarizer):
    prompt = _prompt(5, 5)
    assert run(ctx_condense.condense_to_fit(prompt, available_tokens=3000)) == prompt
    assert summarizer == []


def test_bad_summary_falls_back_to_the_old_clipping(summarizer, monkeypatch):
    async def bad(prompt, limit):
        return "ERROR: llama.cpp (local) HTTP 400"

    monkeypatch.setattr(cs, "_memory_completion", bad)
    prompt = _prompt()
    assert run(ctx_condense.condense_to_fit(prompt, available_tokens=1500)) == prompt


def test_slow_summarizer_times_out_to_the_old_clipping(summarizer, monkeypatch):
    async def slow(prompt, limit):
        await asyncio.sleep(5)
        return "x"

    monkeypatch.setattr(cs, "_memory_completion", slow)
    monkeypatch.setattr(ctx_condense, "TIMEOUT_S", 0.05)
    prompt = _prompt()
    assert run(ctx_condense.condense_to_fit(prompt, available_tokens=1500)) == prompt


def test_same_sections_are_cached(summarizer):
    prompt = _prompt()
    first = run(ctx_condense.condense_to_fit(prompt, available_tokens=1500))
    n = len(summarizer)
    second = run(ctx_condense.condense_to_fit(prompt, available_tokens=1500))
    assert first == second
    assert len(summarizer) == n


def test_no_marker_is_left_to_the_clipper(summarizer):
    prompt = "x " * 9000
    assert run(ctx_condense.condense_to_fit(prompt, available_tokens=500)) == prompt


# ------------------------------------------------------------- in call_groq_turn


@pytest.fixture
def llama(monkeypatch, tmp_path, summarizer):
    for name in ("ECHE_RUNTIME_URL", "ECHE_RUNTIME_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setenv("GROQ_MODEL", "inkling-2-mini")
    monkeypatch.setattr(client, "channel_completion_tokens", lambda: 61)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)

    async def same(messages):
        return messages

    async def allow(*_a, **_k):
        return False

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "_output_blocked", allow)
    sent, replies = [], []

    async def post(url, payload, headers, timeout=90):
        sent.append(dict(payload))
        return replies.pop(0)

    monkeypatch.setattr(client, "_ollama_post", post)
    return sent, replies, summarizer


def _ok(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def _user(payload):
    return [m for m in payload["messages"] if m["role"] == "user"][-1]["content"]


def test_discord_turn_replies_before_the_summarizer(llama):
    # The reply goes out first. Memory condense runs afterwards (core.turn_order)
    # so this call must not wait on the summarizer. The latest message stays.
    sent, replies, calls = llama
    replies.append(_ok("Your cat is Miso."))
    turn = asyncio.run(client.call_groq_turn(_prompt(300, 300), user_id=4321, include_tool_note=False, job="plain"))
    assert turn.reply == "Your cat is Miso."
    assert calls == []
    user = _user(sent[0])
    assert user.endswith(LATEST)
    # The visible target stays 61; llama.cpp gets trace room on top (quarter of the window).
    assert sent[0]["max_tokens"] == budget.clamp_reply_tokens(61 + client._think_room())


def test_overflow_400_retries_once_under_a_smaller_window(llama, monkeypatch):
    sent, replies, calls = llama
    replies.append({"error": "exceed_context_size_error: the request exceeds the available context size"})
    replies.append(_ok("Miso!"))
    # The estimate says it fits, the server disagrees.
    turn = asyncio.run(client.call_groq_turn(_prompt(40, 40), user_id=4321, include_tool_note=False, job="plain"))
    assert turn.reply == "Miso!"
    assert len(sent) == 2
    assert budget.est_tokens(_user(sent[1])) <= budget.est_tokens(_user(sent[0]))
    assert _user(sent[1]).endswith(LATEST)


def test_second_overflow_is_reported_not_looped(llama):
    sent, replies, _calls = llama
    err = {"error": "exceed_context_size_error"}
    replies.extend([err, err])
    turn = asyncio.run(client.call_groq_turn(_prompt(40, 40), user_id=4321, include_tool_note=False, job="plain"))
    assert len(sent) == 2
    assert turn.reply  # a clear error turn, not silence
