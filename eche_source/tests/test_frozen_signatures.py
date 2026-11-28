"""Pin build_prompt and call_groq_turn to the 16eca2b signatures."""

from __future__ import annotations

import inspect

from core.builder import build_prompt
from core.client import call_groq_turn

BUILD_PROMPT = (
    "(bot, guild, user_id, username, user_message, media_note: str = '', "
    "image_count: int = 0, server_id=None, channel_id=None)"
)
CALL_GROQ_TURN = (
    "(prompt: 'str', user_id: 'int | None' = None, "
    "max_completion_tokens: 'int | None' = None, tools: 'list | None' = None, "
    "extra_system: 'str | None' = None, images: 'list | None' = None, "
    "include_tool_note: 'bool' = True, concise: 'bool' = True, "
    "job: 'str | None' = None) -> 'ModelTurn'"
)


def test_build_prompt_signature():
    assert str(inspect.signature(build_prompt)) == BUILD_PROMPT


def test_call_groq_turn_signature():
    assert str(inspect.signature(call_groq_turn)) == CALL_GROQ_TURN
