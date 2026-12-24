"""Summarizer JSON from local models, backend errors kept out of Discord, setup check off the loop."""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace
from unittest import mock

import pytest

from core import context_summarizer as cs
from core.episodic import first_json_object


@pytest.mark.parametrize("raw, want", [
    ('{"add": []}', {"add": []}),
    ('<think>let me plan {not json}</think>\n{"add": [{"text": "likes tea"}]}', {"add": [{"text": "likes tea"}]}),
    ('Here you go:\n```json\n{"update": []}\n```\nDone.', {"update": []}),
    ('```\n{"kept": [1]}\n```', {"kept": [1]}),
    ('Sure! {"add": []} and that is all {really}', {"add": []}),
    ('{"add": [], "note": "a } brace"} trailing }', {"add": [], "note": "a } brace"}),
    ('prose {broken then {"remove": []}', {"remove": []}),
])
def test_first_json_object(raw, want):
    assert first_json_object(raw) == want


@pytest.mark.parametrize("raw", ["", "<think>still thinking {\"add\": []}", "no json here", "ERROR: x"])
def test_unusable_replies(raw):
    assert cs.parse_ops(raw) is None or raw == ""


def test_parse_ops_handles_think_and_fences():
    raw = "<think>ok</think>\n```json\n{\"add\": [{\"text\": \"x\"}], \"junk\": 1}\n```"
    assert cs.parse_ops(raw) == {"add": [{"text": "x"}]}


def test_episode_summary_parser_uses_it():
    from core.episodic import _parse_json

    assert _parse_json('<think>x</think>```json\n{"summary": "s"}\n```') == {"summary": "s"}


# ------------------------------------------------------------- Discord errors


def _message():
    return SimpleNamespace(author=SimpleNamespace(id=1, display_name="ana"), guild=SimpleNamespace(id=2),
                           channel=SimpleNamespace(id=3))


def test_backend_error_text_is_never_posted():
    from cogs.events import on_message as om

    raw = ("Sorry, I hit a backend error: llama.cpp (local) HTTP 500: ------------ While executing "
           "CallExpression at line 106 ... raise_exception('System message must be at the beginning.') "
           "Bearer sk-live-SECRET123456789 --api-key Zx9_long_key_value_here")
    lines, rows = [], []
    with mock.patch("core.gui_bridge.log", lambda line, channel=None: lines.append(line)), \
            mock.patch("core.audit.record", lambda event, **f: rows.append(dict(f, event=event))):
        out = om._public_reply(_message(), raw)
    assert out == "The model server returned an error (HTTP 5xx), so I couldn't answer. Try again in a moment."
    assert any("Backend error kept out of Discord" in l and "HTTP 500" in l for l in lines)
    assert not any("SECRET123456789" in l or "Zx9_long" in l for l in lines)
    assert rows and rows[-1]["reason"] == om.EMPTY_BACKEND_ERROR


def test_normal_replies_pass_through():
    from cogs.events import on_message as om

    assert om._public_reply(_message(), "Sorry, I hit a snag with that idea") == "Sorry, I hit a snag with that idea"
    assert om._public_reply(_message(), "hello") == "hello"


def test_send_reply_posts_the_fallback(monkeypatch):
    from cogs.events import on_message as om

    posted = []

    class Msg(SimpleNamespace):
        async def reply(self, content, **_k):
            posted.append(content)
            return SimpleNamespace(id=9)

    async def send(content, **_k):
        posted.append(content)
        return SimpleNamespace(id=9)

    msg = Msg(author=SimpleNamespace(id=1, display_name="ana"), guild=SimpleNamespace(id=2),
              channel=SimpleNamespace(id=3, send=send))
    msg.to_reference = lambda **_k: None
    with mock.patch("core.audit.record"), mock.patch("core.gui_bridge.log"):
        asyncio.run(om._send_reply(msg, "Sorry, I hit a backend error: HTTP 500 boom"))
    assert posted and posted[0] == "The model server returned an error (HTTP 5xx), so I couldn't answer. Try again in a moment."


# ------------------------------------------------------------- startup stall


def test_startup_safety_model_check_runs_off_the_loop():
    from core.bot import Eche

    src = inspect.getsource(Eche.setup_hook)
    assert "await asyncio.to_thread(warn_if_unconfigured)" in src
    assert "\n            warn_if_unconfigured()" not in src
