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
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "none"}
    assert "_private" not in body


def test_wire_body_moves_a_top_level_effort_into_the_template():
    body = llamacpp._wire_body({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"})
    assert body["chat_template_kwargs"] == {"reasoning_effort": "none"}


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
