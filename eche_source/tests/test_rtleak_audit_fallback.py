"""LDS-26: a fallback reply is not 'on_message outcome=success' in the audit."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

from core import audit_hooks


def _rows(fn, *args):
    rows = []

    def activity(event, **extra):
        rows.append(dict(extra, event=event))

    with mock.patch("core.audit.activity", activity):
        wrapped = audit_hooks.wrap_callable(fn, "on_message", "listener")
        asyncio.run(wrapped(*args))
    return rows


def _message():
    return SimpleNamespace(
        author=SimpleNamespace(id=1, display_name="ana"),
        guild=SimpleNamespace(id=2),
        channel=SimpleNamespace(id=3),
        content="hi",
    )


def test_plain_turn_is_success():
    async def on_message(message):
        return None

    rows = _rows(on_message, _message())
    assert rows[-1]["outcome"] == "success"


def test_empty_trace_fallback_is_labelled():
    from cogs.events import on_message as om

    async def on_message(message):
        with mock.patch("core.audit.record"):
            om._log_empty_reply(message, om.EMPTY_TRACE, cut=False)

    rows = _rows(on_message, _message())
    assert rows[-1]["outcome"] == "fallback"
    assert rows[-1]["reason"] == "empty-trace"
    assert rows[-1]["user_id"] == 1


def test_note_outside_a_listener_is_ignored():
    audit_hooks.note_outcome("fallback", reason="x")  # no wrapper: nothing to do, no error


def test_note_does_not_leak_into_the_next_turn():
    calls = {"n": 0}

    async def on_message(message):
        calls["n"] += 1
        if calls["n"] == 1:
            audit_hooks.note_outcome("fallback", reason="empty-trace")

    first = _rows(on_message, _message())
    second = _rows(on_message, _message())
    assert first[-1]["outcome"] == "fallback"
    assert second[-1]["outcome"] == "success"
    assert "reason" not in second[-1]


def test_audit_line_shows_the_fallback_reason(tmp_path, monkeypatch):
    from core import audit

    lines = []
    monkeypatch.setattr(audit, "audit_path", lambda: tmp_path / "audit.jsonl")
    monkeypatch.setattr("core.gui_bridge.log", lambda line, channel=None: lines.append(line))
    audit.activity("on_message", kind="listener", outcome="fallback", reason="empty-trace")
    assert any("outcome=fallback" in l and "reason=empty-trace" in l for l in lines)
