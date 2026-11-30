"""'Show me my context' runs the own-context dump every time. Mocks only.

Live 2026-11-30: on Grok (xAI) 'Show me my context' got an evasive reply
because the model did not call context_raw.
"""

from __future__ import annotations

import inspect
from unittest import mock

import pytest

from cogs.events import on_message as om
from core.guardrails import asks_for_memory, asks_to_see_memory


@pytest.mark.parametrize("text", [
    "show me my context",
    "Show me my context",
    "show me my memory",
    "<@123> show me my memory please",
    "can you show me the context?",
    "what's in my context",
    "what do you remember about me",
    "dump my memory",
])
def test_plain_requests_trigger_the_dump(text):
    assert asks_to_see_memory(text)
    assert asks_for_memory(text)  # the tool's own gate agrees


@pytest.mark.parametrize("text", [
    "my memory is terrible lately",
    "your context window is tiny lol",
    "show me a picture of a cat",
    "what do you think about this link",
    "I lost my memory card",
    "",
])
def test_other_messages_do_not(text):
    assert not asks_to_see_memory(text)


def test_auto_call_needs_the_tool_to_be_on():
    with mock.patch.object(om, "visible_names", return_value=["context_raw", "web_search"]):
        assert om._auto_memory_call("show me my context", False, True) == {"name": "context_raw", "arguments": {}}
        assert om._auto_memory_call("show me my memory", False, True) == {"name": "context_raw", "arguments": {}}
        assert om._auto_memory_call("hello there", False, True) is None
    with mock.patch.object(om, "visible_names", return_value=["web_search"]):
        assert om._auto_memory_call("show me my context", False, True) is None


def test_auto_call_fails_quietly():
    with mock.patch.object(om, "visible_names", side_effect=RuntimeError("x")):
        assert om._auto_memory_call("show me my context", False, True) is None


def test_main_path_runs_the_dump_before_any_model_call():
    src = inspect.getsource(om)
    auto = src.index("memory_call = None if auto_call else _auto_memory_call(")
    first_model = src.index("turn = await call_groq_turn(", auto)
    assert auto < first_model
    assert "turn = _AutoTurn(tool_calls=[memory_call])" in src


def test_dump_handler_reads_only_the_speaker(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from core import tools_context as tc

    seen = []

    async def fake_read(bot, user_id, name):
        seen.append(user_id)
        return None

    monkeypatch.setattr(tc, "read_raw_context", fake_read)
    ctx = SimpleNamespace(bot=None, message=SimpleNamespace(
        content="show me my context", author=SimpleNamespace(id=42, name="ana")))
    out = asyncio.run(tc.show_own_context(ctx, {"user_id": 7}))
    assert seen == [42]
    assert out.text == tc.UNREADABLE
