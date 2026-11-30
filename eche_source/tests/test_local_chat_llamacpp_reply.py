"""Local desktop chat on llama.cpp: its own token budget, no silent trace-only
reply, --no-reasoning-preserve, readable HTTP errors, and a live server log.

No GPU, no real llama-server, no network.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time

import pytest

from core import client
from core import ctx_budget as budget


@pytest.fixture
def llama(monkeypatch, tmp_path):
    for name in ("ECHE_RUNTIME_URL", "ECHE_RUNTIME_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setenv("GROQ_MODEL", "inkling-2-mini")
    budget.clear_state()
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    monkeypatch.setattr(client, "channel_completion_tokens", lambda: 61)
    monkeypatch.setattr(client, "thread_completion_tokens", lambda: 316)
    monkeypatch.setattr(client, "reasoning_enabled", lambda: False)

    async def same(messages):
        return messages

    async def allow(*_a, **_k):
        return False

    monkeypatch.setattr(client, "_outgoing_messages_async", same)
    monkeypatch.setattr(client, "_output_blocked", allow)
    sent: list[dict] = []
    replies: list[dict] = []

    async def post(url, payload, headers, timeout=90):
        sent.append(dict(payload))
        return replies.pop(0)

    monkeypatch.setattr(client, "_ollama_post", post)
    yield sent, replies
    budget.clear_state()


def _msg(content="", reasoning="", finish="stop"):
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"choices": [{"message": message, "finish_reason": finish}]}


def _turn(user_id):
    return asyncio.run(client.call_groq_turn(
        "USER:\nhello", user_id=user_id, include_tool_note=False, job="plain",
    ))


def test_local_budget_is_not_the_discord_cap(llama):
    sent, replies = llama
    assert client.local_completion_tokens() == 512
    replies.append(_msg("Hi there."))
    assert _turn("local").reply == "Hi there."
    assert sent[-1]["max_tokens"] == 512
    replies.append(_msg("Hi there."))
    assert _turn(1234).reply == "Hi there."
    # Discord: the 61-token target plus trace room, under a quarter of 4096.
    assert sent[-1]["max_tokens"] == 1024


def test_local_budget_respects_a_small_window(llama, monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 2048)
    assert client.local_completion_tokens() == 512
    monkeypatch.setattr(client, "thread_completion_tokens", lambda: 4000)
    assert client.local_completion_tokens() == 512  # a quarter of 2048


def test_local_trace_only_retries_once_thinking_in_tags(llama):
    sent, replies = llama
    replies.append(_msg("", "Let me think about hello...", "length"))
    replies.append(_msg("Hello back."))
    turn = _turn("local")
    assert turn.reply == "Hello back."
    assert len(sent) == 2
    assert sent[1]["max_tokens"] == 1024
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}


def test_local_trace_only_twice_shows_the_trace(llama):
    sent, replies = llama
    replies.append(_msg("", "Thinking one", "length"))
    replies.append(_msg("<think>Thinking two</think>", "", "length"))
    turn = _turn("local")
    assert len(sent) == 2
    assert turn.reply.startswith(client.TRACE_ONLY_NOTE)
    assert "Thinking two" in turn.reply
    assert turn.cut is False


def test_discord_trace_only_retries_in_tags_with_room(llama):
    # Live 2026-11-30: every channel reply stopped at n_gen=80 with only a trace.
    sent, replies = llama
    replies.append(_msg("", "Thinking about it", "length"))
    replies.append(_msg("Hey, doing good."))
    turn = _turn(4321)
    assert turn.reply == "Hey, doing good."
    assert len(sent) == 2
    assert sent[0]["max_tokens"] == 1024
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "none"}
    assert sent[1]["max_tokens"] == 1024
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert sent[1]["messages"][-1]["role"] != "assistant"  # no empty-think prefill


def test_discord_retries_even_when_thinking_is_on(llama, monkeypatch):
    sent, replies = llama
    monkeypatch.setattr(client, "reasoning_enabled", lambda: True)
    replies.append(_msg("", "Thinking about it", "length"))
    replies.append(_msg("Sure."))
    assert _turn(4321).reply == "Sure."
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}


def test_discord_retry_budget_stays_under_a_quarter_window(llama, monkeypatch):
    sent, replies = llama
    monkeypatch.setattr(budget, "chat_ctx", lambda: 2048)
    replies.append(_msg("", "Thinking", "length"))
    replies.append(_msg("Ok."))
    assert _turn(4321).reply == "Ok."
    assert sent[1]["max_tokens"] == 512


def test_discord_trace_only_twice_stays_silent(llama):
    sent, replies = llama
    replies.append(_msg("", "Thinking about it", "length"))
    replies.append(_msg("", "Still thinking", "length"))
    turn = _turn(4321)
    assert turn.reply == ""  # on_message posts the fallback and logs empty-trace
    assert "Still thinking" not in turn.reply
    assert len(sent) == 2


def test_strip_tags_keeps_a_reply_written_in_brackets():
    from core.local_chat import _strip_tags

    assert _strip_tags("<b>hi</b>  there") == "hi there"
    assert _strip_tags("<hello friend>") == "hello friend"
    assert _strip_tags("   ") == ""


def test_reply_local_uses_the_local_budget(monkeypatch, tmp_path):
    from core import local_chat

    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setattr(client, "local_completion_tokens", lambda: 777)
    seen = {}

    async def fake_call(prompt, user_id=None, max_completion_tokens=None, job="plain"):
        seen.update(user_id=user_id, tokens=max_completion_tokens, job=job)
        return "ok reply", ""

    monkeypatch.setattr(client, "call_groq", fake_call)
    monkeypatch.setattr(local_chat, "apply_local_provider", lambda cfg: "llamacpp")
    assert asyncio.run(local_chat.reply_local("hi")) == "ok reply"
    assert seen == {"user_id": "local", "tokens": 777, "job": "plain"}


# ------------------------------------------------------------ HTTP error body


class _Resp:
    def __init__(self, status, body: bytes):
        self.status_code = status
        self._body = body

    def iter_content(self, n):
        yield self._body


def test_http_500_shows_a_short_scrubbed_body(monkeypatch):
    from core.providers import llamacpp

    monkeypatch.setenv("ECHE_RUNTIME_KEY", "host-secret-0123456789")
    key = "launch-key-abcdefghijkl"
    body = (
        b'{"error":{"code":500,"message":"failed to parse chat template '
        + key.encode() + b' host-secret-0123456789","type":"server_error"}}'
    )
    out = llamacpp._json_body(_Resp(500, body), (key,))
    text = out["error"]
    assert text.startswith("llama.cpp (local) HTTP 500: failed to parse chat template")
    assert key not in text and "host-secret-0123456789" not in text
    assert len(text) <= 28 + llamacpp._ERROR_BODY_CHARS
    public = client._public_error(text)
    assert "failed to parse chat template" in public


def test_http_error_body_caps_and_drops_tracebacks():
    from core.providers import llamacpp

    long = llamacpp._json_body(_Resp(500, b"x" * 5000))["error"]
    assert long.endswith("...") and len(long) <= 28 + llamacpp._ERROR_BODY_CHARS
    tb = b'Traceback (most recent call last):\n  File "a.py", line 1\nValueError: bad'
    assert llamacpp._json_body(_Resp(500, tb))["error"] == "llama.cpp (local) HTTP 500: ValueError: bad"
    assert llamacpp._json_body(_Resp(503, b""))["error"] == "llama.cpp (local) HTTP 503."


# ------------------------------------------------- --no-reasoning-preserve argv


def test_help_parse_finds_no_reasoning_preserve():
    from core.runtime import config

    text = "--reasoning-preserve, --no-reasoning-preserve\n    preserve reasoning\n"
    assert config._parse_help(text).no_reasoning_preserve is True
    assert config._parse_help("-rea, --reasoning [on|off]\n").no_reasoning_preserve is False


@pytest.mark.parametrize("kind,has_flag,expect", [
    ("chat", True, True),
    ("checker", True, False),
    ("chat", False, False),
])
def test_argv_adds_no_reasoning_preserve_for_chat_only(monkeypatch, tmp_path, kind, has_flag, expect):
    from core.runtime import config, server
    from core.runtime.config import ServerFlags

    exe = tmp_path / "llama-server"
    exe.write_bytes(b"x")
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    flags = ServerFlags(reasoning=True, jinja=True, no_reasoning_preserve=has_flag)
    monkeypatch.setattr(config, "probe_flags", lambda _exe: flags)
    monkeypatch.setattr(config, "validate_server_path", lambda value: exe)
    manager = server.ServerManager(bind_port=lambda: 23456, log_path=tmp_path / "l.log")
    try:
        argv, _key, _port = manager._argv(server.Launch("a", kind, str(exe), "m.gguf"), "on")
    finally:
        server.reset_for_tests()
    assert ("--no-reasoning-preserve" in argv) is expect
    assert argv[argv.index("--reasoning") + 1] == "off"


# ------------------------------------------------------------- server log


def test_new_server_output_reaches_the_log_while_it_runs(tmp_path):
    from core.runtime import server

    log = tmp_path / "logs" / "llama-server.log"
    manager = server.ServerManager(log_path=log)
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import sys,time;sys.stderr.write('main: server is listening\\n');sys.stderr.flush();time.sleep(5)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        managed = server.ManagedServer("qwen", "chat", 4321, "k" * 24, proc, 0, 0.0)
        manager._absorb(managed)
        deadline = time.monotonic() + 3
        text = ""
        while time.monotonic() < deadline:
            text = log.read_text(encoding="utf-8") if log.is_file() else ""
            if "server is listening" in text:
                break
            time.sleep(0.05)
        assert proc.poll() is None, "the child must still be running"
        assert "--- llama-server start kind=chat alias=qwen port=4321 ---" in text
        assert "server is listening" in text
    finally:
        proc.kill()
        proc.wait()
        server.reset_for_tests()


def test_read_stream_prefers_read1():
    from core.runtime import server

    class Stream:
        def __init__(self):
            self.parts = [b"one\n", b"two\n", b""]

        def read1(self, n):
            return self.parts.pop(0)

        def read(self, n):
            raise AssertionError("read blocks until n bytes on a pipe")

    manager = server.ServerManager(log_path=None)
    manager._write_log = lambda text: None
    managed = server.ManagedServer("x", "chat", 1, "k" * 24, None, 0, 0.0)
    try:
        manager._read_stream(managed, Stream())
    finally:
        server.reset_for_tests()
    assert managed.output() == "one\ntwo\n"
