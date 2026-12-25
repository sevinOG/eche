"""llama.cpp reasoning effort for the Qwen4 template (accepts xhigh, high, low, off).

Mocks only: no llama-server, no network.
"""

from __future__ import annotations

import pytest

from core import client
from core.providers import llamacpp

QWEN_LEVELS = ["low", "high", "xhigh"]  # llama.cpp probes with enable_thinking=true, so "off" is not listed
INKLING_LEVELS = ["none", "minimal", "low", "medium", "high", "max"]


def wire(kwargs=None, effort=None, levels=None):
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    if kwargs is not None:
        payload["chat_template_kwargs"] = kwargs
    if effort is not None:
        payload["reasoning_effort"] = effort
    return llamacpp._wire_body(payload, levels=levels).get("chat_template_kwargs")


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self.content = body

    def json(self):
        import json
        return json.loads(self.content)


class _Session:
    def __init__(self, responses, levels=None):
        self.responses = list(responses)
        self.sent = []
        self.levels = levels
        self.props_calls = 0

    def post(self, url, *, json=None, headers=None, timeout=None, allow_redirects=False, stream=True):
        self.sent.append(json)
        return self.responses.pop(0)

    def get(self, url, *, headers=None, timeout=None, allow_redirects=False):
        self.props_calls += 1
        if self.levels is None:
            return _Resp(404, b"{}")
        import json
        return _Resp(200, json.dumps({"chat_template_caps": {"reasoning_effort_levels": self.levels}}).encode())


def _server():
    return type("Srv", (), {"alias": "atomic_qwen4", "port": 50767, "api_key": "k"})()


def _ok(text="ok"):
    return _Resp(200, ('{"choices":[{"message":{"role":"assistant","content":"%s"}}]}' % text).encode())


OFF = client.llama_template_kwargs(False)
ON = client.llama_template_kwargs(True)


def test_eche_still_builds_none_for_off_and_low_for_on():
    assert OFF == {"enable_thinking": False, "reasoning_effort": "none"}
    assert ON == {"enable_thinking": True, "reasoning_effort": "low"}


# --- unknown template ------------------------------------------------------

def test_off_with_enable_thinking_false_sends_off_not_none():
    assert wire(dict(OFF)) == {"enable_thinking": False, "reasoning_effort": "off"}



def test_blank_effort_is_off():
    assert wire({"enable_thinking": False, "reasoning_effort": ""}) == {"enable_thinking": False, "reasoning_effort": "off"}
    assert wire({"enable_thinking": False, "reasoning_effort": None}) == {"enable_thinking": False, "reasoning_effort": "off"}


def test_top_level_none_becomes_off():
    assert wire(effort="none") == {"reasoning_effort": "off"}


def test_enable_thinking_false_alone_is_left_alone():
    assert wire({"enable_thinking": False}) == {"enable_thinking": False}


def test_on_path_low_is_kept():
    assert wire(dict(ON)) == {"enable_thinking": True, "reasoning_effort": "low"}



def test_on_path_invalid_effort_is_clamped():
    assert wire({"enable_thinking": True, "reasoning_effort": "none"})["reasoning_effort"] == "low"
    assert wire({"enable_thinking": True, "reasoning_effort": "off"})["reasoning_effort"] == "low"
    assert wire({"enable_thinking": True, "reasoning_effort": "bogus"})["reasoning_effort"] == "low"
    assert wire({"enable_thinking": True, "reasoning_effort": "HIGH"})["reasoning_effort"] == "high"


# --- template levels from /props -------------------------------------------

def test_qwen_levels_off_sends_off():
    assert wire(dict(OFF), levels=QWEN_LEVELS) == {"enable_thinking": False, "reasoning_effort": "off"}


def test_qwen_levels_on_medium_clamps_to_listed_level():
    got = wire({"enable_thinking": True, "reasoning_effort": "medium"}, levels=QWEN_LEVELS)
    assert got["reasoning_effort"] in QWEN_LEVELS
    assert wire(dict(ON), levels=QWEN_LEVELS) == ON


def test_inkling_levels_keep_none_when_off():
    assert wire(dict(OFF), levels=INKLING_LEVELS) == {"enable_thinking": False, "reasoning_effort": "none"}
    assert wire({"enable_thinking": False}, levels=INKLING_LEVELS) == {
        "enable_thinking": False, "reasoning_effort": "none"}
    assert wire(dict(ON), levels=INKLING_LEVELS) == ON


def test_managed_post_reads_props_and_never_sends_none_to_qwen(monkeypatch):
    llamacpp.clear_template_effort_cache()
    llamacpp.clear_template_levels_cache()
    session = _Session([_ok(), _ok()], levels=QWEN_LEVELS)
    from core.runtime import server as rt_server
    monkeypatch.setattr(rt_server, "loopback_session", lambda: session)
    payload = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": dict(OFF)}
    llamacpp._post_managed(_server(), payload, timeout=5)
    llamacpp._post_managed(_server(), payload, timeout=5)
    assert [s["chat_template_kwargs"]["reasoning_effort"] for s in session.sent] == ["off", "off"]
    assert session.props_calls == 1  # cached


def test_managed_post_keeps_none_for_inkling(monkeypatch):
    llamacpp.clear_template_effort_cache()
    llamacpp.clear_template_levels_cache()
    session = _Session([_ok()], levels=INKLING_LEVELS)
    from core.runtime import server as rt_server
    monkeypatch.setattr(rt_server, "loopback_session", lambda: session)
    payload = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": dict(OFF)}
    llamacpp._post_managed(_server(), payload, timeout=5)
    assert session.sent[0]["chat_template_kwargs"]["reasoning_effort"] == "none"


def test_inkling_rejecting_off_retries_with_none(monkeypatch):
    llamacpp.clear_template_effort_cache()
    llamacpp.clear_template_levels_cache()
    err = b'{"error":{"code":500,"message":"Jinja Exception: Unknown reasoning_effort: off"}}'
    session = _Session([_Resp(500, err), _ok()])  # no props: levels unknown, sends off
    from core.runtime import server as rt_server
    monkeypatch.setattr(rt_server, "loopback_session", lambda: session)
    payload = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": dict(OFF)}
    out = llamacpp._post_managed(_server(), payload, timeout=5)
    assert out["choices"][0]["message"]["content"] == "ok"
    assert session.sent[1]["chat_template_kwargs"]["reasoning_effort"] == "none"


def test_other_providers_unaffected(monkeypatch):
    monkeypatch.setenv("ECHE_PROVIDER", "xai")
    assert client._provider_backend() == "xai"
