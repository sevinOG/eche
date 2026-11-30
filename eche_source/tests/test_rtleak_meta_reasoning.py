"""LDS-26: Meta (Muse) replies lost to private reasoning get room and a retry. No live API."""

from __future__ import annotations

import asyncio

import pytest

from core import client
from core import ctx_budget as budget


class _Resp:
    def __init__(self, data, status=200):
        self._data = data
        self.status_code = status
        self.text = str(data)
        self.headers = {}

    def json(self):
        return self._data


def _choice(content, finish="stop", completion=None):
    data = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]}
    if completion is not None:
        data["usage"] = {"completion_tokens": completion}
    return data


@pytest.fixture
def meta(monkeypatch, tmp_path):
    for name in ("ECHE_RUNTIME_URL", "ECHE_RUNTIME_KEY", "GROQ_API_KEY", "META_API_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setenv("ECHE_PROVIDER", "meta")
    monkeypatch.setenv("GROQ_MODEL", "muse-wonder-1.0")
    monkeypatch.setenv("META_API_KEY", "sk-meta-test-not-real")
    budget.clear_state()
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    monkeypatch.setattr(client, "channel_completion_tokens", lambda: 80)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)
    monkeypatch.setattr(client, "_api_key", lambda: "sk-meta-test-not-real")

    async def same(messages):
        return messages

    async def allow(*_a, **_k):
        return False

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "_output_blocked", allow)
    monkeypatch.setattr(client, "_audit_http", lambda *a, **k: None)
    bodies, replies = [], []

    def post(url, json=None, headers=None, timeout=None):
        assert url.startswith("https://api.meta.ai/")
        bodies.append(dict(json))
        return replies.pop(0)

    monkeypatch.setattr(client.requests, "post", post)
    yield bodies, replies
    budget.clear_state()


def _turn():
    return asyncio.run(client.call_groq_turn(
        "=== MOST RECENT MESSAGE ===\nana: hey", user_id=4321, include_tool_note=False, job="plain",
    ))


def test_first_call_asks_minimal_reasoning_with_room(meta):
    bodies, replies = meta
    replies.append(_Resp(_choice("Hey!")))
    assert _turn().reply == "Hey!"
    assert bodies[0]["reasoning_effort"] == "minimal"
    # Cloud headroom (eche-live-fixes-2), the reasoning room included once.
    assert bodies[0]["max_tokens"] == 80 + client.CLOUD_REPLY_HEADROOM
    assert not any(str(k).startswith("_") for k in bodies[0])


def test_budget_lost_to_reasoning_retries_once_with_more_room(meta):
    # Live 2026-11-30: finish_reason=length, completion_tokens == max_tokens, no text.
    bodies, replies = meta
    replies.append(_Resp(_choice("", "length", completion=336)))
    replies.append(_Resp(_choice("Doing good, you?")))
    assert _turn().reply == "Doing good, you?"
    assert len(bodies) == 2
    assert bodies[1]["max_tokens"] == 80 + client.META_RETRY_ROOM
    assert bodies[1]["reasoning_effort"] == "minimal"


def test_second_empty_reply_stops(meta):
    bodies, replies = meta
    replies.append(_Resp(_choice("", "length")))
    replies.append(_Resp(_choice("", "length")))
    assert _turn().reply.strip(" .\u2026") == ""  # no text; the cut path or the fallback takes over
    assert len(bodies) == 2


def test_rejected_effort_is_dropped_and_asked_again(meta):
    bodies, replies = meta
    replies.append(_Resp({"error": {"message": "Unsupported value for reasoning_effort"}}, status=400))
    replies.append(_Resp(_choice("Hi.")))
    assert _turn().reply == "Hi."
    assert "reasoning_effort" not in bodies[1]


def test_thinking_on_uses_the_model_default(meta, monkeypatch):
    bodies, replies = meta
    monkeypatch.setattr(client, "reasoning_enabled", lambda: True)
    replies.append(_Resp(_choice("Hi.")))
    assert _turn().reply == "Hi."
    assert "reasoning_effort" not in bodies[0]
    # Cloud headroom (eche-live-fixes-2), the reasoning room included once.
    assert bodies[0]["max_tokens"] == 80 + client.CLOUD_REPLY_HEADROOM


def test_none_effort_never_goes_out(meta):
    body = client._request_body({"model": "m", "reasoning_effort": "none", "reasoning": {"x": 1}})
    assert "reasoning_effort" not in body and "reasoning" not in body
    body = client._request_body({"model": "m", "reasoning_effort": "low"})
    assert body["reasoning_effort"] == "low"
