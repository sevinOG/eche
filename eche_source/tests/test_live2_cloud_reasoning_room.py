"""Cloud replies lost to reasoning: headroom on max_tokens, a real repair budget, trim not fallback.

Live 2026-11-30 13:16 ET: OpenRouter deepseek/deepseek-v4.1-flash-1017 used 80/80 (length),
the repair 160/160 (length), and the turn ended in the fallback line. No live API here.
"""

from __future__ import annotations

import asyncio

import pytest

from core import client
from core import ctx_budget as budget
from core.client import ModelTurn


class _Resp:
    def __init__(self, data, status=200):
        self._data = data
        self.status_code = status
        self.text = str(data)
        self.headers = {}

    def json(self):
        return self._data


def _reply(content, finish="stop", reasoning_tokens=0, completion=None):
    data = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]}
    usage = {"completion_tokens": completion or 0}
    if reasoning_tokens:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    data["usage"] = usage
    return data


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    for name in ("ECHE_RUNTIME_URL", "ECHE_RUNTIME_KEY", "GROQ_API_KEY", "OPENROUTER_API_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setenv("ECHE_PROVIDER", "openrouter")
    monkeypatch.setenv("GROQ_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    budget.clear_state()
    monkeypatch.setattr(budget, "chat_ctx", lambda: 32768)
    monkeypatch.setattr(client, "channel_completion_tokens", lambda: 80)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)
    monkeypatch.setattr(client, "_api_key", lambda: "sk-or-test-not-real")

    async def same(messages):
        return messages

    async def allow(*_a, **_k):
        return False

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "_output_blocked", allow)
    monkeypatch.setattr(client, "_audit_http", lambda *a, **k: None)
    bodies, replies = [], []

    def post(url, json=None, headers=None, timeout=None):
        bodies.append(dict(json))
        return _Resp(replies.pop(0))

    monkeypatch.setattr(client.requests, "post", post)
    yield bodies, replies
    budget.clear_state()


def _turn(user=4321):
    return asyncio.run(client.call_groq_turn(
        "=== MOST RECENT MESSAGE ===\nana: hey", user_id=user, include_tool_note=False, job="plain",
    ))


def test_channel_call_gets_reasoning_headroom(cloud):
    bodies, replies = cloud
    replies.append(_reply("hey! not much, you?", completion=300, reasoning_tokens=290))
    turn = _turn()
    assert turn.reply == "hey! not much, you?"
    assert len(bodies) == 1
    assert bodies[0]["max_tokens"] == max(80 * 4, 80 + client.CLOUD_REPLY_HEADROOM)
    assert bodies[0]["reasoning"] == {"effort": "none", "exclude": True}
    assert "_visible" not in bodies[0]


def test_reasoning_that_still_eats_the_budget_retries_with_real_room(cloud):
    bodies, replies = cloud
    replies.append(_reply("", "length", reasoning_tokens=592, completion=592))
    replies.append(_reply("hey there."))
    turn = _turn()
    assert turn.reply == "hey there."
    assert len(bodies) == 2
    assert bodies[1]["max_tokens"] >= 80 + 1024


def test_thinking_on_keeps_channel_reasoning_low_and_private(cloud, monkeypatch):
    bodies, replies = cloud
    monkeypatch.setattr(client, "reasoning_enabled", lambda: True)
    replies.append(_reply("sure."))
    _turn()
    assert bodies[0]["reasoning"] == {"effort": "low", "exclude": True}
    assert bodies[0]["max_tokens"] > 80


def test_long_output_is_kept_in_full_not_trimmed_to_the_channel(cloud):
    bodies, replies = cloud
    long = " ".join(f"Sentence number {i} goes on about things." for i in range(80))
    text = long + " and then it was cut mid"
    replies.append(_reply(text, "length", completion=592))
    turn = _turn()
    assert turn.reply == text
    assert turn.cut
    assert budget.est_tokens(turn.reply) > 80
    assert not turn.reply.endswith("\u2026")


def test_desktop_chat_has_no_cloud_headroom(cloud):
    bodies, replies = cloud
    replies.append(_reply("hi"))
    _turn("local")
    assert bodies[0]["max_tokens"] == client.local_completion_tokens()


@pytest.mark.parametrize("backend", ["cloud", "openrouter", "xai", "meta"])
def test_every_cloud_backend_gets_headroom(monkeypatch, backend):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 32768)
    got = client._first_call_tokens(80, local_chat=False, backend=backend)
    if backend == "meta":
        got += client.META_REASONING_ROOM
    assert got >= 80 + client.CLOUD_REPLY_HEADROOM
    assert client._first_call_tokens(80, local_chat=True, backend=backend) == 80


def test_headroom_never_beats_a_quarter_window(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 2048)
    assert client._first_call_tokens(80, local_chat=False, backend="openrouter") == 512


def test_repair_has_a_real_budget_and_keeps_the_full_reply():
    long = " ".join(f"Line {i} of a long repaired answer." for i in range(60))
    model = []

    async def fake(prompt, **kw):
        model.append(kw)
        return ModelTurn(long, "", [], False, False)

    turn = ModelTurn("", "", [], False, True)
    orig = client.call_groq_turn
    client.call_groq_turn = fake
    try:
        out = asyncio.run(client.settle_cut_reply(turn, "prompt", 1, max_completion_tokens=80))
    finally:
        client.call_groq_turn = orig
    assert model[0]["max_completion_tokens"] == 80 + client.REPAIR_ROOM
    assert out.reply == long
    assert budget.est_tokens(out.reply) > 80
    assert not out.cut


def test_empty_repair_keeps_the_original_cut_text():
    async def fake(prompt, **kw):
        return ModelTurn("", "", [], False, True)

    orig = client.call_groq_turn
    client.call_groq_turn = fake
    try:
        out = asyncio.run(client.settle_cut_reply(ModelTurn("so the thing is", "", [], False, True),
                                                  "prompt", 1, max_completion_tokens=80))
    finally:
        client.call_groq_turn = orig
    assert out.reply == "so the thing is"
    assert "\u2026" not in out.reply


def test_fit_channel_length():
    assert client.fit_channel_length("short.", 80) == "short."
    text = "word " * 400
    out = client.fit_channel_length(text, 20)
    assert out.endswith("\u2026") and budget.est_tokens(out) <= 20
