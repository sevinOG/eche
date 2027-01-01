"""Regression tests for image vision under tight 4096-token budgets (live 2026-12-28).

On 084cf24 (PR #69), _fit_user_turn began shrinking the reserved reply budget
when text was starved, eliminating the accidental headroom that had previously
absorbed vision tokens in a 4096-token window. Because chat_messages() did not
count image_url parts in fixed_tokens, llama-server returned HTTP 400 context
overflow, and _images_rejected() ran before _overflow_retry(), stripping the
images and injecting IMAGES_DROPPED_NOTE so Eche replied that it could not see
images.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import io
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from cogs.events import on_message as om
from core import client
from core import ctx_budget as budget
from core import tools as T
from core import tools_asset
from core.client import ModelTurn

BOT_ID = 1486240665951142079


@contextmanager
def _precleared(images: list[dict]):
    tok = client.set_precleared_images(images)
    try:
        yield
    finally:
        client.reset_precleared_images(tok)


def _png_part(width: int, height: int) -> dict:
    img = Image.new("RGB", (width, height), color=(180, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


def _user_text(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(
                    str(p.get("text") or "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
    return ""


async def _identity_condense(prompt: str, **_kw) -> str:
    return prompt


def test_image_parts_tokens_estimates_real_dimensions_and_fallback():
    assert client.image_parts_tokens(None) == 0
    assert client.image_parts_tokens([]) == 0
    # 1024x1024 -> 32*32 patches = 1024 + 32 overhead = 1056
    assert client.image_parts_tokens([_png_part(1024, 1024)]) == 1056
    # 1024x576 -> 32*18 patches = 576 + 32 overhead = 608
    assert client.image_parts_tokens([_png_part(1024, 576)]) == 608
    # Small 128x128 uses minimum floor (256 + 32 = 288)
    assert client.image_parts_tokens([_png_part(128, 128)]) == 288
    # Undecodable stub falls back to default per image
    stub = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert client.image_parts_tokens([stub]) == client._DEFAULT_IMAGE_TOKENS


def test_chat_messages_reserves_image_tokens_under_4096_budget(monkeypatch):
    """Under a 4096-token budget with tools + long history + image, image_url stays
    attached and total estimated tokens (system + tools + image + text) fit inside 4096."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    img = _png_part(1024, 768)  # 32*24 + 32 = 800 tokens
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": "A sample tool description with parameters. " * 6,
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
        for i in range(12)
    ]
    old_history = "About this person:\n" + ("old background fact from earlier chat. " * 140)
    prompt = f"{old_history}\n\n=== MOST RECENT MESSAGE ===\nentirely:\nwhat is in this picture?"

    msgs_text_only = client.chat_messages(prompt, tools=tools, images=None, reply_tokens=1024)
    msgs_with_img = client.chat_messages(prompt, tools=tools, images=[img], reply_tokens=1024)

    assert client._messages_have_images(msgs_with_img)
    text_with_img = _user_text(msgs_with_img)
    text_without_img = _user_text(msgs_text_only)
    assert "what is in this picture?" in text_with_img
    # Budgeting the image must trim more history than the text-only turn
    assert len(text_with_img) < len(text_without_img)

    sys_tokens = budget.overhead_tokens(msgs_with_img[0]["content"])
    tool_tokens = client.tool_schema_tokens(tools)
    img_tokens = client.image_parts_tokens([img])
    user_tokens = budget.est_tokens(text_with_img)
    assert sys_tokens + tool_tokens + img_tokens + user_tokens <= 4096


def test_call_groq_turn_overflow_retries_condensed_keeping_images():
    """When llama-server returns HTTP 400 context overflow on an image turn,
    _overflow_retry shrinks text and keeps the image instead of dropping it."""
    budget.clear_state()
    ctx_tok = budget._ctx_override.set(4096)

    img = _png_part(1024, 768)
    prompt = (
        "About this person:\n"
        + ("background memory line. " * 320)
        + "\n\n=== MOST RECENT MESSAGE ===\nentirely:\nwhat color is the car?"
    )
    posted: list[dict] = []

    async def fake_post(url, payload, headers, timeout):
        posted.append(copy.deepcopy(payload))
        if len(posted) == 1:
            return {
                "error": (
                    "llama.cpp (local) HTTP 400: request (4512 tokens) "
                    "exceeds the available context size (4096 tokens)"
                )
            }
        return {
            "choices": [
                {"message": {"content": "It is a red car."}, "finish_reason": "stop"}
            ]
        }

    try:
        with _precleared([img]), \
             mock.patch.object(client, "_provider_backend", return_value="llamacpp"), \
             mock.patch.object(client, "_model", return_value="atomic_qwen4"), \
             mock.patch.object(client, "_api_url", return_value="http://127.0.0.1:59086/v1/chat/completions"), \
             mock.patch.object(client, "_needs_key", return_value=False), \
             mock.patch.object(client, "_ollama_post", side_effect=fake_post), \
             mock.patch.object(client, "condense_turn_prompt", side_effect=_identity_condense):
            turn = asyncio.run(
                client.call_groq_turn(
                    prompt,
                    user_id=186263638472916992,
                    max_completion_tokens=128,
                    images=[img],
                )
            )
    finally:
        budget._ctx_override.reset(ctx_tok)
    assert turn.reply == "It is a red car."
    assert len(posted) == 2
    assert client._messages_have_images(posted[0]["messages"])
    assert client._messages_have_images(posted[1]["messages"])
    assert client.IMAGES_DROPPED_NOTE not in _user_text(posted[1]["messages"])
    assert len(_user_text(posted[1]["messages"])) < len(_user_text(posted[0]["messages"]))


def test_call_groq_turn_text_only_model_still_flattens_images(monkeypatch):
    """A genuine non-vision 400 error (missing --mmproj) still flattens images
    and injects IMAGES_DROPPED_NOTE without wasting an overflow retry."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    img = _png_part(512, 512)
    posted: list[dict] = []

    async def fake_post(url, payload, headers, timeout):
        posted.append(copy.deepcopy(payload))
        if len(posted) == 1:
            return {
                "error": "llama.cpp (local) HTTP 400: image input is not supported; provide --mmproj"
            }
        return {
            "choices": [
                {"message": {"content": "I can't see images right now."}, "finish_reason": "stop"}
            ]
        }

    with _precleared([img]), \
         mock.patch.object(client, "_provider_backend", return_value="llamacpp"), \
         mock.patch.object(client, "_model", return_value="text_only_model"), \
         mock.patch.object(client, "_api_url", return_value="http://127.0.0.1:59086/v1/chat/completions"), \
         mock.patch.object(client, "_needs_key", return_value=False), \
         mock.patch.object(client, "_ollama_post", side_effect=fake_post):
        turn = asyncio.run(
            client.call_groq_turn(
                "=== MOST RECENT MESSAGE ===\nentirely:\nwhat is this?",
                user_id=186263638472916992,
                max_completion_tokens=128,
                images=[img],
            )
        )

    assert len(posted) == 2
    assert client._messages_have_images(posted[0]["messages"])
    assert not client._messages_have_images(posted[1]["messages"])
    assert client.IMAGES_DROPPED_NOTE in _user_text(posted[1]["messages"])
    assert "can't see" in turn.reply.lower()


def test_call_groq_turn_double_overflow_falls_back_to_flattened_text(monkeypatch):
    """If even the condensed overflow retry still overflows, send a smaller
    picture rather than dropping it or returning a raw error."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    img = _png_part(1024, 1024)
    posted: list[dict] = []

    async def fake_post(url, payload, headers, timeout):
        posted.append(copy.deepcopy(payload))
        if len(posted) <= 2:
            return {"error": "llama.cpp (local) HTTP 400: exceeds the available context size"}
        return {
            "choices": [
                {"message": {"content": "Couldn't fit the image."}, "finish_reason": "stop"}
            ]
        }

    with _precleared([img]), \
         mock.patch.object(client, "_provider_backend", return_value="llamacpp"), \
         mock.patch.object(client, "_model", return_value="atomic_qwen4"), \
         mock.patch.object(client, "_api_url", return_value="http://127.0.0.1:59086/v1/chat/completions"), \
         mock.patch.object(client, "_needs_key", return_value=False), \
         mock.patch.object(client, "_ollama_post", side_effect=fake_post), \
         mock.patch.object(client, "condense_turn_prompt", side_effect=_identity_condense):
        turn = asyncio.run(
            client.call_groq_turn(
                "=== MOST RECENT MESSAGE ===\nentirely:\ndescribe this",
                user_id=186263638472916992,
                max_completion_tokens=128,
                images=[img],
            )
        )

    assert len(posted) == 3
    assert client._messages_have_images(posted[0]["messages"])
    assert client._messages_have_images(posted[1]["messages"])
    # Since 2027-01-01 the third call sends a smaller copy of the picture
    # instead of dropping it (tests/test_vision_overflow_shrink.py).
    assert client._messages_have_images(posted[2]["messages"])
    assert client.IMAGES_DROPPED_NOTE not in _user_text(posted[2]["messages"])
    assert turn.reply == "Couldn't fit the image."


def test_on_message_no_tools_fallback_preserves_images(monkeypatch):
    """When a declined tool triggers the final no-tools fallback in on_message,
    attached images still reach call_groq_turn and the model request."""
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    img = _png_part(640, 480)
    text = "what is in this photo?"
    msg = SimpleNamespace(
        id=905,
        content=text,
        author=SimpleNamespace(
            id=186263638472916992,
            name="entirely",
            display_name="entirely",
            bot=False,
        ),
        guild=SimpleNamespace(id=9, name="Home"),
        channel=SimpleNamespace(id=2),
        reference=None,
        attachments=[],
        embeds=[],
        stickers=[],
        message_snapshots=[],
        mentions=[SimpleNamespace(id=BOT_ID)],
    )
    media = SimpleNamespace(
        text="",
        memory="",
        summary="",
        images=[img],
        reply_parts=[],
        reply_images=[],
        video_parts=[],
        message=msg,
    )
    bot = SimpleNamespace(user=SimpleNamespace(id=BOT_ID), get_cog=lambda _name: None)
    cog = om.OnMessage(bot)

    offered = [
        {"type": "function", "function": {"name": "asset", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "duckduckgo", "parameters": {"type": "object", "properties": {}}}},
    ]
    seen_calls: list[dict] = []
    sent: list[str] = []

    async def fake_turn(prompt, **kw):
        seen_calls.append(dict(kw))
        if len(seen_calls) == 1:
            return ModelTurn("", "", [{"name": "asset", "arguments": {"prompt": "photo", "kind": "image"}}])
        if len(seen_calls) == 2:
            return ModelTurn("", "", [{"name": "duckduckgo", "arguments": {"query": "photo"}}])
        msgs = client.chat_messages(
            prompt,
            tools=kw.get("tools"),
            include_tool_note=kw.get("include_tool_note", True),
            extra_system=kw.get("extra_system"),
            images=kw.get("images"),
            reply_tokens=128,
        )
        assert client._messages_have_images(msgs)
        return ModelTurn("That is a red square.", "", [])

    async def fake_send(_message, content):
        sent.append(content)

    def run_now(_key, coro_fn):
        asyncio.get_event_loop().create_task(coro_fn())

    patches = [
        mock.patch.object(om, "_send_reply", fake_send),
        mock.patch.object(om, "build_prompt", mock.AsyncMock(return_value="=== MOST RECENT MESSAGE ===\nentirely:\n" + text)),
        mock.patch.object(om, "author_is_owner", mock.AsyncMock(return_value=False)),
        mock.patch.object(om, "admin_tools_enabled", lambda: False),
        mock.patch.object(om, "specs_for", lambda **_kw: offered),
        mock.patch.object(om, "visible_names", lambda **_kw: {"asset", "duckduckgo"}),
        mock.patch.object(om, "remember_user", mock.AsyncMock()),
        mock.patch.object(om, "remember_bot", mock.AsyncMock()),
        mock.patch.object(cog, "_record_server_line", mock.AsyncMock()),
        mock.patch("core.turn_order.schedule_summary", side_effect=run_now),
        mock.patch.object(T, "default_tools_enabled", return_value=True),
        mock.patch.object(T, "tool_prompt_enabled", return_value=True),
        mock.patch.object(tools_asset, "run_asset", mock.AsyncMock(side_effect=AssertionError("declined"))),
        mock.patch.object(om, "call_groq_turn", side_effect=fake_turn),
    ]
    for p in patches:
        p.start()
    try:
        async def _go():
            await cog._answer_and_remember(msg, None, text, text, media)
            await asyncio.sleep(0)
            await asyncio.sleep(0)

        asyncio.run(_go())
    finally:
        for p in reversed(patches):
            p.stop()

    assert len(seen_calls) == 3
    for idx, call_kw in enumerate(seen_calls):
        assert call_kw.get("images") == [img], f"call {idx} lost images"
    assert seen_calls[2].get("tools") is None
    assert seen_calls[2].get("include_tool_note") is False
    assert sent == ["That is a red square."]
