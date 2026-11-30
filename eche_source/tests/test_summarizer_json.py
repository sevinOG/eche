"""Summarizer JSON on llama.cpp: a JSON-sized budget, the server's JSON mode, and a repair
for replies cut at the token cap that keeps only complete items. Mocks only.

Live 2026-11-30 13:57 ET (llama-server.log): every failed summarizer call stopped exactly at
its cap (616, 616, 616 tokens for memory edits, 316 for the episode summary); the calls that
landed stopped under it (245, 490).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from core import client
from core import context_summarizer as cs
from core import ctx_budget as budget
from core import episodic
from core.episodic import repair_json_object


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

    monkeypatch.setattr(client, "_async_post", post)
    yield sent, replies
    client._THINKS_ANYWAY.clear()
    budget.clear_state()


def _msg(content, finish="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]}


# ------------------------------------------------------------- budget


def test_json_budget_scales_and_respects_the_window():
    assert budget.json_reply_tokens(1200, ctx=6144) == 1024
    assert budget.json_reply_tokens(cs.OPS_CHARS, ctx=6144) == 2400 // 3 + 256
    assert budget.json_reply_tokens(9000, ctx=6144) == 2048
    assert budget.json_reply_tokens(9000, ctx=32768) == 2048
    assert budget.json_reply_tokens(2400, ctx=2048) == 2048 // 3
    # Bigger than the old caps that every failing call hit.
    assert budget.json_reply_tokens(cs.OPS_CHARS, ctx=6144) > budget.summary_tokens(cs.OPS_CHARS) == 616
    assert budget.json_reply_tokens(1200, ctx=6144) > budget.summary_tokens(1200) == 316


# ------------------------------------------------------------- JSON mode on the wire


def test_json_call_asks_llamacpp_for_json_with_the_full_budget(llama):
    sent, replies = llama
    replies.append(_msg('{"add": []}'))
    with client.json_reply():
        raw = asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=2048))
    assert raw == '{"add": []}'
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[0]["max_tokens"] == 2048  # not cut to the chat reply quarter (1536)
    assert client.last_raw_finish() in ("", "stop")  # contextvar set inside the run's task


def test_plain_raw_call_has_no_json_mode(llama):
    sent, replies = llama
    replies.append(_msg("a prose summary."))
    asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=2048))
    assert "response_format" not in sent[0]
    assert sent[0]["max_tokens"] == 1536 + client._think_room()


def test_server_without_json_mode_is_asked_again_without_it(llama):
    sent, replies = llama
    replies.append({"error": "llama.cpp (local) HTTP 400: unsupported response_format"})
    replies.append(_msg('{"add": []}'))
    with client.json_reply():
        raw = asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=1024))
    assert raw == '{"add": []}'
    assert len(sent) == 2 and "response_format" not in sent[1]


def test_json_mode_and_think_prefill_together(llama):
    sent, replies = llama
    client._THINKS_ANYWAY.add("inkling-2-mini-uncensored-ad-q4_k")
    replies.append(_msg('{"summary": "s"}'))
    with client.json_reply():
        raw = asyncio.run(client.call_groq_raw("Summarize", max_completion_tokens=1024))
    assert json.loads(raw) == {"summary": "s"}
    assert sent[0]["messages"][-1] == {"role": "assistant", "content": client.NO_THINK_PREFILL}
    assert sent[0]["response_format"] == {"type": "json_object"}


def test_memory_edits_use_json_mode_and_condense_stays_prose(llama):
    sent, replies = llama
    replies.append(_msg('{"add": [{"section": "likes", "text": "Likes tea."}]}'))
    ops = asyncio.run(cs._ask_ops("edit prompt"))
    assert ops == {"add": [{"section": "likes", "text": "Likes tea."}]}
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[0]["max_tokens"] == budget.json_reply_tokens(cs.OPS_CHARS)
    replies.append(_msg("- Likes tea."))
    asyncio.run(cs._memory_completion("condense prompt", 800))
    assert "response_format" not in sent[1]
    assert sent[1]["max_tokens"] == budget.summary_tokens(800) + client._think_room()


def test_episode_summary_uses_json_mode(llama):
    sent, replies = llama
    replies.append(_msg('{"summary": "P1 asked about tea.", "outcome": "resolved"}'))
    data = asyncio.run(episodic._summarize_json("episode prompt"))
    assert data["outcome"] == "resolved"
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[0]["max_tokens"] == 1024


# ------------------------------------------------------------- failure reasons


def test_cut_reply_logs_its_reason(llama, capsys):
    sent, replies = llama
    replies.append(_msg('{"add": [{"section": "likes", "text": "Likes t', "length"))

    async def run():
        ops = await cs._ask_ops("edit prompt")
        return ops, client.last_raw_finish()

    ops, finish = asyncio.run(run())
    assert ops is None and finish == "length"
    out = capsys.readouterr().out
    assert "cut at the token cap before the JSON closed" in out
    assert "Likes t" not in out  # never the reply text


def test_failure_reason_categories(monkeypatch):
    monkeypatch.setattr(client, "last_raw_finish", lambda: "stop")
    assert "thinking trace" in episodic.summary_failure("<think>still going")
    assert "prose" in episodic.summary_failure("I think the memory should change.")
    monkeypatch.setattr(client, "last_raw_finish", lambda: "length")
    assert episodic.summary_failure('{"a": "b').startswith("cut at the token cap")


# ------------------------------------------------------------- repair


@pytest.mark.parametrize("raw, want", [
    ('{"add": [{"section": "likes", "text": "Likes tea."}], "update": [],}', {"add": [{"section": "likes", "text": "Likes tea."}], "update": []}),
    ('{\u201cadd\u201d: [{\u201csection\u201d: \u201clikes\u201d, \u201ctext\u201d: \u201cLikes tea.\u201d}]}', {"add": [{"section": "likes", "text": "Likes tea."}]}),
    # Cut inside the second item: the partial item is dropped whole.
    ('{"add": [{"section": "likes", "text": "Likes tea."}, {"section": "dislikes", "text": "Hates co',
     {"add": [{"section": "likes", "text": "Likes tea."}]}),
    # Cut inside an item's second field: never keep a half item.
    ('{"remove": ["m1"], "add": [{"section": "likes", "te', {"remove": ["m1"], "add": []}),
    ('{"remove": ["m1", "m2", "m', {"remove": ["m1", "m2"]}),
    ('```json\n{"summary": "P1 asked about tea.", "outcome": "resolved", "topics": ["tea", "co',
     {"summary": "P1 asked about tea.", "outcome": "resolved", "topics": ["tea"]}),
    # Cut inside the summary string: the summary is dropped, not finished.
    ('{"outcome": "ongoing", "summary": "P1 and P2 planned', {"outcome": "ongoing"}),
])
def test_repair(raw, want):
    assert repair_json_object(raw) == want


@pytest.mark.parametrize("raw", [
    '{"add": [{"section": "likes", "text": "Lik',   # nothing complete
    '{"add": [',
    '{',
    '<think>{"add": [{"text": "x"}], "re',           # still the trace
    'no json at all',
    '{"a": ]',                                       # mismatched
])
def test_repair_never_invents(raw):
    assert repair_json_object(raw) is None


def test_parse_ops_keeps_complete_items_from_a_cut_reply(capsys):
    raw = '{"add": [{"section": "likes", "text": "Likes tea."}, {"section": "likes", "text": "Likes co'
    assert cs.parse_ops(raw) == {"add": [{"section": "likes", "text": "Likes tea."}]}
    assert "repaired" in capsys.readouterr().out


def test_cut_reply_with_nothing_complete_is_not_no_change():
    # An empty edit list would read as "nothing to change" and drop the buffer.
    assert cs.parse_ops('{"add": [{"section": "likes", "text": "Lik') is None


def test_inner_item_of_a_cut_list_is_not_the_answer():
    raw = '{"add": [{"section": "likes", "text": "Likes tea."}, {"section": "likes", "text": "Likes co'
    # Without repair an inner item is never returned as if it were the edit list.
    assert episodic._parse_json(raw) == {"add": [{"section": "likes", "text": "Likes tea."}]}


def test_stray_brace_in_prose_still_finds_the_object():
    assert episodic._parse_json('prose {broken then {"remove": []}') == {"remove": []}
