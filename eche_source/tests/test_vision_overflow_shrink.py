"""Image turns that overflow the 4096-token context twice keep a smaller picture.

Live 2027-01-01 03:10 ET: a photo posted in #unc-chat was viewed
(chat-media kinds=image), llama-server refused it twice with
"request (4337 tokens) exceeds the available context size (4096 tokens)",
and the third call went out without the picture, so Eche answered that it
only got the filename. The condensed retry keeps the same picture, so when
the picture itself is what overflows, text condensing cannot help. Now the
pictures are shrunk and sent once more before they are ever dropped.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import io
from unittest import mock

from PIL import Image

from core import client
from core import ctx_budget as budget
from contextlib import contextmanager


@contextmanager
def _precleared(images):
    tok = client.set_precleared_images(images)
    try:
        yield
    finally:
        client.reset_precleared_images(tok)


def _png_part(width, height):
    img = Image.new("RGB", (width, height), color=(180, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


def _user_text(messages):
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


async def _identity_condense(prompt, **_kw):
    return prompt

OVERFLOW = {
    "error": (
        "llama.cpp (local) HTTP 400: request (4337 tokens) "
        "exceeds the available context size (4096 tokens)"
    )
}


def _image_urls(messages):
    urls = []
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = part.get("image_url")
                    urls.append(url.get("url") if isinstance(url, dict) else url)
    return urls


def _size(url: str):
    raw = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as img:
        return img.size


def _run(img, responses):
    posted: list[dict] = []

    async def fake_post(url, payload, headers, timeout):
        posted.append(copy.deepcopy(payload))
        idx = len(posted) - 1
        if idx < len(responses):
            return copy.deepcopy(responses[idx])
        return {"choices": [{"message": {"content": "A welder on a lift at night."}, "finish_reason": "stop"}]}

    budget.clear_state()
    with _precleared([img]), \
         mock.patch.object(client, "_provider_backend", return_value="llamacpp"), \
         mock.patch.object(client, "_model", return_value="atomic_qwen4"), \
         mock.patch.object(client, "_api_url", return_value="http://127.0.0.1:59086/v1/chat/completions"), \
         mock.patch.object(client, "_needs_key", return_value=False), \
         mock.patch.object(client, "_ollama_post", side_effect=fake_post), \
         mock.patch.object(client, "condense_turn_prompt", side_effect=_identity_condense):
        turn = asyncio.run(
            client.call_groq_turn(
                "=== MOST RECENT MESSAGE ===\nits crazy:\n(no text)",
                user_id=186263638472916992,
                max_completion_tokens=128,
                images=[img],
            )
        )
    return turn, posted


def test_double_overflow_retries_with_smaller_picture_instead_of_dropping_it(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    img = _png_part(1024, 768)
    turn, posted = _run(img, [OVERFLOW, OVERFLOW])
    assert len(posted) == 3
    assert client._messages_have_images(posted[2]["messages"])
    assert client.IMAGES_DROPPED_NOTE not in _user_text(posted[2]["messages"])
    before = _image_urls(posted[0]["messages"])
    after = _image_urls(posted[2]["messages"])
    assert len(before) == 1 and len(after) == 1
    assert _size(before[0]) == (1024, 768)
    w, h = _size(after[0])
    assert max(w, h) == client._OVERFLOW_SHRINK_EDGE
    assert abs(w / h - 1024 / 768) < 0.01
    assert turn.reply == "A welder on a lift at night."


def test_shrunk_picture_stays_cleared_for_this_turn(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    img = _png_part(1024, 1024)
    tok = client.set_precleared_images([img])
    try:
        smaller = client._shrink_parts_for_overflow([img])
        assert smaller is not None
        assert client._unchecked_images([{"role": "user", "content": smaller}]) == []
    finally:
        client.reset_precleared_images(tok)


def test_overflow_after_shrunk_retry_still_falls_back_to_text(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    img = _png_part(1024, 768)
    turn, posted = _run(img, [OVERFLOW, OVERFLOW, OVERFLOW])
    assert len(posted) == 4
    assert client._messages_have_images(posted[2]["messages"])
    assert not client._messages_have_images(posted[3]["messages"])
    assert client.IMAGES_DROPPED_NOTE in _user_text(posted[3]["messages"])


def test_small_picture_is_not_shrunk_and_old_fallback_stays(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    img = _png_part(400, 300)
    assert client._shrink_parts_for_overflow([img]) is None
    turn, posted = _run(img, [OVERFLOW, OVERFLOW])
    assert len(posted) == 3
    assert not client._messages_have_images(posted[2]["messages"])
    assert client.IMAGES_DROPPED_NOTE in _user_text(posted[2]["messages"])


def test_non_overflow_image_rejection_still_flattens(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    img = _png_part(1024, 768)
    turn, posted = _run(img, [{"error": "image input is not supported by this model"}])
    assert len(posted) == 2
    assert not client._messages_have_images(posted[1]["messages"])
