"""Reasoning written as plain prose is never posted, and the audit says so. Mocks only.

Live 2026-11-30 14:09 ET (Inkling on llama.cpp, after an empty think block): "So the image is
the result of that edit. The user asks what it's supposed to be. I should describe it. ..."
was posted and the on_message row said outcome=success.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from cogs.events import on_message as om
from core.client import reasoning_prose

LIVE = ("So the image is the result of that edit. The user asks what it's supposed to be. "
        "I should describe it. The image shows a mushroom with a helmet-like cap.\u2026")


@pytest.mark.parametrize("text", [
    LIVE,
    "Okay, the user wants a joke about cats.",
    "They said hi. I should respond warmly and keep it short. Let me think of something fun.",
    "I need to answer in character. My reply should be short.",
])
def test_reasoning_prose_is_caught(text):
    assert reasoning_prose(text)


@pytest.mark.parametrize("text", [
    "lol that's a mushroom wearing a helmet",
    "let me see what I can do",
    "I should go to bed honestly",
    "you asked what it's supposed to be: a mushroom in a stahlhelm",
    "the user manual says to hold the button for 5 seconds",
    "",
])
def test_normal_replies_pass(text):
    assert not reasoning_prose(text)


def _message():
    return SimpleNamespace(author=SimpleNamespace(id=1, display_name="ana"), guild=SimpleNamespace(id=2),
                           channel=SimpleNamespace(id=3))


def test_public_reply_keeps_reasoning_out_with_its_own_outcome():
    outcomes, rows, lines = [], [], []
    with mock.patch("core.audit_hooks.note_outcome", lambda o, **d: outcomes.append((o, d))), \
            mock.patch("core.audit.record", lambda event, **f: rows.append(dict(f, event=event))), \
            mock.patch("core.gui_bridge.log", lambda line, channel=None: lines.append(line)):
        out = om._public_reply(_message(), LIVE)
    assert out == om.EMPTY_REPLY_FALLBACK
    assert outcomes == [(om.EMPTY_REASONING_LEAK, {"reason": om.EMPTY_REASONING_LEAK})]
    assert rows[-1]["reason"] == om.EMPTY_REASONING_LEAK
    assert any("Reasoning kept out of Discord" in line for line in lines)
    assert not any("mushroom" in line for line in lines)  # never the text


def test_fallback_line_itself_is_never_flagged():
    with mock.patch("core.audit_hooks.note_outcome") as note:
        assert om._public_reply(_message(), om.EMPTY_REPLY_FALLBACK) == om.EMPTY_REPLY_FALLBACK
    note.assert_not_called()


def test_empty_reply_log_takes_an_outcome():
    outcomes = []
    with mock.patch("core.audit_hooks.note_outcome", lambda o, **d: outcomes.append(o)), \
            mock.patch("core.audit.record"), mock.patch("core.gui_bridge.log"):
        om._log_empty_reply(_message(), om.EMPTY_REASONING_LEAK, outcome=om.EMPTY_REASONING_LEAK)
        om._log_empty_reply(_message(), om.EMPTY_TRACE)
    assert outcomes == [om.EMPTY_REASONING_LEAK, "fallback"]


def test_main_path_checks_before_the_reply_is_mirrored_or_sent():
    import inspect

    src = inspect.getsource(om)
    check = src.index("_reasoning_leak(message, reply, log=False)")
    assert check < src.index('gui_log(f"Replied to {message.author.display_name}"')
    assert "outcome=empty_reason if empty_reason in (EMPTY_REASONING_LEAK, EMPTY_RULES_QUOTE)" in src


def test_send_reply_posts_the_fallback_for_a_leak():
    posted = []

    async def send(content, **_k):
        posted.append(content)
        return SimpleNamespace(id=9)

    msg = SimpleNamespace(author=SimpleNamespace(id=1, display_name="ana"), guild=SimpleNamespace(id=2),
                          channel=SimpleNamespace(id=3, send=send), to_reference=lambda **_k: None)
    with mock.patch("core.audit.record"), mock.patch("core.gui_bridge.log"):
        asyncio.run(om._send_reply(msg, LIVE))
    assert posted == [om.EMPTY_REPLY_FALLBACK]
