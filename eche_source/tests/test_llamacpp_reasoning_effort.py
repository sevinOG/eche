"""llama.cpp gets reasoning_effort through chat_template_kwargs. Mocks only.

Inkling 2's chat_template.jinja (thinkingmachines/Inkling-2-Mini, read
2026-11-30) ignores enable_thinking, reads reasoning_effort, and defaults it
to 0.9 when unset. An unknown effort name raises in that template.
"""

from __future__ import annotations

import pytest

from core import client
from core.providers import llamacpp


def test_template_kwargs_names():
    assert client.llama_template_kwargs(False) == {"enable_thinking": False, "reasoning_effort": "none"}
    assert client.llama_template_kwargs(True) == {"enable_thinking": True, "reasoning_effort": "low"}


def test_effort_names_are_ones_the_inkling_template_accepts():
    accepted = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
    assert client.LLAMA_EFFORT_OFF in accepted
    assert client.LLAMA_EFFORT_ON in accepted


def test_wire_body_keeps_template_effort_and_drops_top_level():
    body = llamacpp._wire_body({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
        "_private": 1,
    })
    assert "reasoning_effort" not in body
    # Unknown template: "none" becomes "off" (Qwen4 rejects "none").
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off"}
    assert "_private" not in body


def test_wire_body_moves_a_top_level_effort_into_the_template():
    body = llamacpp._wire_body({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"})
    assert body["chat_template_kwargs"] == {"reasoning_effort": "off"}


@pytest.mark.parametrize("effort", ["bogus", 5, None])
def test_wire_body_never_forwards_an_unknown_effort(effort):
    body = llamacpp._wire_body({"messages": [], "reasoning_effort": effort})
    assert "chat_template_kwargs" not in body


@pytest.mark.parametrize("raw, reply, trace", [
    ("<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>hi!<|end_message|>"
     "<|content_model_end_sampling|>", "hi!", "plan"),
    ("<|content_thinking|>The user asks... I should", "", "The user asks... I should"),
    ("<|content_text|>just text<|end_message|>", "just text", ""),
    ("lead words<|content_thinking|>more<|end_message|><|content_text|>answer", "answer", "lead words\nmore"),
])
def test_native_sections_split(raw, reply, trace):
    assert client._split_native(raw) == (reply, trace)
    assert client._strip_think(raw) == reply


def test_plain_text_is_not_touched():
    assert client._split_native("hello") is None
    assert client._strip_think("hello <b>there</b>") == "hello <b>there</b>"


def test_trace_text_reads_native_thinking():
    msg = {"content": "<|content_thinking|>secret plan<|end_message|><|content_text|>ok<|end_message|>"}
    assert "secret plan" in client._trace_text(msg)
    assert client._message_text(msg) == "ok"


_QWEN4_JINJA_500 = (
    b'{"error":{"code":500,"message":"\n------------\n'
    b'While executing CallExpression at line 100, column 24 in source:\n'
    b"...low', 'off') -%}    {{- raise_exception('Unexpected reasoning effort ' ~ reason...\n"
    b'                                           ^\n'
    b'Error: Jinja Exception: Unexpected reasoning effort none. '
    b'Supported efforts are xhigh, high, low and off.","type":"server_error"}}'
)


class _FakeResp:
    def __init__(self, status_code: int, body: bytes):
        self.status_code = status_code
        self.content = body


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def post(self, url, *, json=None, headers=None, timeout=None, allow_redirects=False, stream=True):
        self.sent.append({"url": url, "json": json})
        return self.responses.pop(0)


def test_error_detail_extracts_jinja_exception_line():
    detail = llamacpp._error_detail(_QWEN4_JINJA_500)
    assert detail.startswith("Error: Jinja Exception: Unexpected reasoning effort none.")


def test_post_managed_retries_and_caches_when_qwen4_template_rejects_effort_none(monkeypatch):
    llamacpp.clear_template_effort_cache()
    try:
        session = _FakeSession([
            _FakeResp(500, _QWEN4_JINJA_500),
            _FakeResp(200, b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'),
            _FakeResp(200, b'{"choices":[{"message":{"role":"assistant","content":"cached"}}]}'),
        ])
        from core.runtime import server as rt_server
        monkeypatch.setattr(rt_server, "loopback_session", lambda: session)
        fake_server = type("Srv", (), {"alias": "atomic_qwen4", "port": 50767, "api_key": "secret-key-1234"})()
        payload = {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": client.llama_template_kwargs(False),
        }

        first = llamacpp._post_managed(fake_server, payload, timeout=30.0)
        assert first["choices"][0]["message"]["content"] == "ok"
        assert len(session.sent) == 2
        assert session.sent[0]["json"]["chat_template_kwargs"] == {
            "enable_thinking": False,
            "reasoning_effort": "off",
        }
        assert session.sent[1]["json"]["chat_template_kwargs"] == {"enable_thinking": False}

        # Second call uses cached adaptation immediately with no 500 retry.
        second = llamacpp._post_managed(fake_server, payload, timeout=30.0)
        assert second["choices"][0]["message"]["content"] == "cached"
        assert len(session.sent) == 3
        assert session.sent[2]["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        llamacpp.clear_template_effort_cache()


def test_post_host_rewrites_effort_none_to_off_when_enable_thinking_absent(monkeypatch):
    llamacpp.clear_template_effort_cache()
    try:
        session = _FakeSession([
            _FakeResp(500, _QWEN4_JINJA_500),
            _FakeResp(200, b'{"choices":[{"message":{"role":"assistant","content":"done"}}]}'),
        ])
        monkeypatch.setattr(llamacpp, "_open_session", lambda: session)
        monkeypatch.setattr(llamacpp, "_refresh_props", lambda _url: None)
        payload = {
            "model": "atomic_qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
        }

        out = llamacpp._host_post_sync("http://127.0.0.1:8080", payload, timeout=30.0)
        assert out["choices"][0]["message"]["content"] == "done"
        assert len(session.sent) == 2
        # Sent as "off" up front; this fake still rejects it, so the retry uses "none".
        assert session.sent[0]["json"]["chat_template_kwargs"] == {"reasoning_effort": "off"}
        assert session.sent[1]["json"]["chat_template_kwargs"] == {"reasoning_effort": "none"}
    finally:
        llamacpp.clear_template_effort_cache()


def test_post_managed_does_not_retry_unrelated_http_500(monkeypatch):
    llamacpp.clear_template_effort_cache()
    try:
        session = _FakeSession([
            _FakeResp(500, b'{"error":{"code":500,"message":"out of memory"}}'),
        ])
        from core.runtime import server as rt_server
        monkeypatch.setattr(rt_server, "loopback_session", lambda: session)
        fake_server = type("Srv", (), {"alias": "atomic_qwen4", "port": 50768, "api_key": "secret-key-1234"})()
        payload = {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": client.llama_template_kwargs(False),
        }

        out = llamacpp._post_managed(fake_server, payload, timeout=30.0)
        assert out == {"error": "llama.cpp (local) HTTP 500: out of memory"}
        assert len(session.sent) == 1
    finally:
        llamacpp.clear_template_effort_cache()
