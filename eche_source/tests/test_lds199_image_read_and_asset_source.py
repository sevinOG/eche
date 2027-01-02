"""Regression tests for image reading under tight 4096-token budgets and asset source lookup.

Live 2027-01-02 00:24-00:25 ET (#unc-chat):
1. With owner/full tool schemas (~3,000-3,500 tokens) on a 4096-token window, a
   1024 px photo (~1,056 vision tokens) pushed fixed_tokens past the window,
   clipping a 4,353-char prompt down to 204 chars ("Attachment: FB_IMG_17988669000
   …[clipped]") right below "If you cannot see an image, say so."
2. source_from_reply() only checked the replied-to message, ignoring images
   attached directly to the user's own message (e.g. replying to Eche's text
   with a meme, or posting ?asset with an attached reference image) and
   forwarded message_snapshots.
"""
from __future__ import annotations

import asyncio
import base64
import io
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from core import asset_source as SRC
from core import client
from core import ctx_budget as budget

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 64
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@contextmanager
def _precleared(images: list[dict]):
    tok = client.set_precleared_images(images)
    try:
        yield
    finally:
        client.reset_precleared_images(tok)


def _img_part(width: int, height: int, color=(180, 40, 40)) -> dict:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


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


def _image_sizes(messages: list[dict]) -> list[tuple[int, int]]:
    sizes = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = part.get("image_url")
                    url_s = url.get("url") if isinstance(url, dict) else str(url or "")
                    raw = base64.b64decode(url_s.split(",", 1)[1])
                    with Image.open(io.BytesIO(raw)) as im:
                        sizes.append(im.size)
    return sizes


def _heavy_tools() -> list[dict]:
    """Simulate full owner + admin + waerhouse + asset + web_search tool schemas (~2,400 tokens)."""
    return [
        {
            "type": "function",
            "function": {
                "name": f"owner_tool_{i}",
                "description": (
                    "Detailed tool description covering usage, parameters, edge cases, "
                    "and channel behavior for the owner toolset. " * 3
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Primary input text or target."},
                        "mode": {"type": "string", "description": "Optional mode or filter."},
                    },
                },
            },
        }
        for i in range(13)
    ]


class _Attachment:
    def __init__(self, name, data, ctype, size=None, url=None, att_id=101):
        self.id = att_id
        self.filename = name
        self.content_type = ctype
        self.size = len(data) if size is None else size
        self.url = url or f"https://cdn.discordapp.com/attachments/1/2/{name}"
        self.read = mock.AsyncMock(return_value=data)


def test_proactive_image_shrink_prevents_204_char_clip_under_heavy_owner_tools(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    img = _img_part(1024, 1024)
    tools = _heavy_tools()
    history = "Recent chat:\n" + ("earlier message from the channel. " * 110)
    latest = (
        "=== MOST RECENT MESSAGE ===\n"
        "its crazy: (no text)\n\n"
        "If you cannot see an image, say so. Do not guess what is in it.\n"
        "Sent just now:\n"
        "Attachment: FB_IMG_17988669000.jpg (image/jpeg, 142 KB)\n"
        "url: https://cdn.discordapp.com/attachments/1/2/FB_IMG_17988669000.jpg"
    )
    prompt = f"{history}\n\n{latest}"

    with _precleared([img]):
        msgs = client.chat_messages(prompt, tools=tools, images=[img], reply_tokens=256)
        assert client._messages_have_images(msgs)
        # Precleared status must carry over to the proactively shrunk copy.
        assert client._unchecked_images(msgs) == []

    user_txt = _user_text(msgs)
    assert "FB_IMG_17988669000.jpg" in user_txt
    assert budget.CLIP_MARKER not in user_txt
    sizes = _image_sizes(msgs)
    assert len(sizes) == 1
    assert max(sizes[0]) <= 512

    sys_tok = budget.overhead_tokens(msgs[0]["content"])
    tool_tok = client.tool_schema_tokens(tools)
    fitted_parts = [p for p in msgs[1]["content"] if p.get("type") == "image_url"]
    img_tok = client.image_parts_tokens(fitted_parts)
    user_tok = budget.est_tokens(user_txt)
    assert sys_tok + tool_tok + img_tok + user_tok <= 4096


def test_proactive_image_shrink_handles_own_plus_replied_images(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    own_img = _img_part(1024, 1024, color=(20, 120, 220))
    reply_img = _img_part(1024, 768, color=(220, 120, 20))
    tools = _heavy_tools()
    prompt = (
        "The message they are replying to, from eche: Attachment came through clipped.\n\n"
        "=== MOST RECENT MESSAGE ===\n"
        "its crazy: (no text)\n"
        "Sent just now:\nAttachment: meme.jpg (image/jpeg, 98 KB)"
    )

    with _precleared([own_img, reply_img]):
        msgs = client.chat_messages(
            prompt, tools=tools, images=[own_img, reply_img], reply_tokens=256
        )
        assert client._unchecked_images(msgs) == []

    sizes = _image_sizes(msgs)
    assert len(sizes) == 2
    assert all(max(w, h) <= 512 for w, h in sizes)
    user_txt = _user_text(msgs)
    assert "meme.jpg" in user_txt


def test_roomy_budget_does_not_shrink_image(monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    budget.clear_state()

    img = _img_part(1024, 768)
    prompt = "=== MOST RECENT MESSAGE ===\nits crazy: what is this?"
    with _precleared([img]):
        msgs = client.chat_messages(prompt, tools=None, images=[img], reply_tokens=128)

    assert _image_sizes(msgs) == [(1024, 768)]


def test_asset_source_reads_own_message_attachment_without_reply():
    att = _Attachment("meme.jpg", JPEG_BYTES, "image/jpeg", att_id=777)
    msg = SimpleNamespace(
        id=600,
        content="?asset make this into a poster",
        attachments=[att],
        embeds=[],
        reference=None,
    )
    src = asyncio.run(SRC.source_from_reply(msg))
    assert src is not None
    assert (src.kind, src.mime, src.name, src.attachment_id) == ("image", "image/jpeg", "meme.jpg", 777)


def test_asset_source_reads_own_attachment_when_replying_to_text_message():
    replied = SimpleNamespace(id=500, content="Resend it", attachments=[], embeds=[])
    att = _Attachment("go_ahead.png", PNG_BYTES, "image/png", att_id=888)
    msg = SimpleNamespace(
        id=601,
        content="make this a sticker",
        attachments=[att],
        embeds=[],
        reference=SimpleNamespace(resolved=replied, message_id=500),
        channel=SimpleNamespace(id=2, fetch_message=mock.AsyncMock(return_value=replied)),
    )
    src = asyncio.run(SRC.source_from_reply(msg))
    assert src is not None
    assert (src.kind, src.mime, src.name, src.attachment_id) == ("image", "image/png", "go_ahead.png", 888)


def test_asset_source_prefers_own_attachment_over_replied_attachment():
    old_att = _Attachment("old.jpg", JPEG_BYTES, "image/jpeg", att_id=1)
    new_att = _Attachment("new.png", PNG_BYTES, "image/png", att_id=2)
    replied = SimpleNamespace(id=500, content="", attachments=[old_att], embeds=[])
    msg = SimpleNamespace(
        id=602,
        content="?asset edit this",
        attachments=[new_att],
        embeds=[],
        reference=SimpleNamespace(resolved=replied, message_id=500),
        channel=SimpleNamespace(id=2, fetch_message=mock.AsyncMock(return_value=replied)),
    )
    src = asyncio.run(SRC.source_from_reply(msg))
    assert src is not None
    assert src.name == "new.png"
    assert src.attachment_id == 2


def test_asset_source_reads_forwarded_snapshot_in_message_or_reply():
    att = _Attachment("fwd.jpg", JPEG_BYTES, "image/jpeg", att_id=333)
    snap = SimpleNamespace(attachments=[att], embeds=[])
    replied = SimpleNamespace(id=500, content="", attachments=[], embeds=[], message_snapshots=[snap])
    msg = SimpleNamespace(
        id=603,
        content="?asset colorize it",
        attachments=[],
        embeds=[],
        message_snapshots=[],
        reference=SimpleNamespace(resolved=replied, message_id=500),
        channel=SimpleNamespace(id=2, fetch_message=mock.AsyncMock(return_value=replied)),
    )
    src = asyncio.run(SRC.source_from_reply(msg))
    assert src is not None
    assert (src.kind, src.mime, src.name) == ("image", "image/jpeg", "fwd.jpg")
