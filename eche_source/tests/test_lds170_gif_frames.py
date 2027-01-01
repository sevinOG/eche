"""LDS-170: GIF pictures reach the chat model as JPEG, animated GIF/WebP/APNG
frames are packed into contact sheets, and watch_video reads GIF frames.

Live 2026-12-31 20:24 ET: an animated GIF meme was viewed (chat-media audit)
but the prompt overflowed the 4096-token context, and the reply said the
attachment came through as an empty slot.
"""
from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from core import chat_media, message_media, tools_watch
from core.client import image_parts_tokens


def _frames(n=8, size=(480, 640)):
    colours = ["red", "green", "blue", "white", "black", "yellow", "purple", "orange", "cyan", "gray"]
    return [Image.new("RGB", size, colours[i % len(colours)]) for i in range(n)]


def _save(frames, fmt, animated=True, **kw):
    buf = io.BytesIO()
    if animated:
        frames[0].save(buf, fmt, save_all=True, append_images=frames[1:], duration=250, loop=0, **kw)
    else:
        frames[0].save(buf, fmt, **kw)
    return buf.getvalue()


def _decode(part):
    url = part["image_url"]["url"]
    head, b64 = url.split(",", 1)
    return head, Image.open(io.BytesIO(base64.b64decode(b64)))


def test_small_still_gif_is_sent_as_jpeg():
    gif = _save(_frames(1), "GIF", animated=False)
    assert gif[:6] in (b"GIF87a", b"GIF89a")
    fitted = message_media._fit_images([{"data": gif, "mime": "image/gif"}])
    head, im = _decode(fitted[0])
    assert "image/jpeg" in head and im.format == "JPEG"
    blob, mime = chat_media.shrink(gif, "image/gif")
    assert mime == "image/jpeg" and blob[:2] == b"\xff\xd8"


def test_small_png_and_jpeg_are_unchanged():
    png = _save(_frames(1), "PNG", animated=False)
    assert message_media._shrink_image(png, "image/png", 1024) == (png, "image/png")
    buf = io.BytesIO()
    _frames(1)[0].save(buf, "JPEG")
    jpg = buf.getvalue()
    assert message_media._shrink_image(jpg, "image/jpeg", 1024) == (jpg, "image/jpeg")


def test_animated_gif_frames_are_packed_into_contact_sheets():
    gif = _save(_frames(8), "GIF")
    assert chat_media.is_animated(gif, "image/gif")
    frames, note = asyncio.run(chat_media.video_frames(gif, "image/gif"))
    assert frames and all(f["mime"] == "image/jpeg" for f in frames)
    assert len(frames) <= 2  # up to 6 frames in 2x2 sheets
    assert "contact sheet" in note and "GIF frames" in note
    parts = message_media._fit_frames(frames)
    assert image_parts_tokens(parts) < 1200
    # unpacked, the same frames cost far more
    raw = chat_media.pil_animation_frames(gif)
    loose = message_media._fit_frames([{"data": b, "mime": "image/jpeg"} for b in raw[:6]])
    assert image_parts_tokens(loose) > image_parts_tokens(parts)


def test_animated_webp_and_apng_frames():
    webp = _save(_frames(6, (200, 200)), "WEBP")
    apng = _save(_frames(6, (200, 200)), "PNG")
    assert chat_media.is_animated(webp, "image/webp")
    assert chat_media.is_animated(apng, "image/png")
    for data, mime in ((webp, "image/webp"), (apng, "image/png")):
        chat_media._frames_by_sha.clear()
        frames, note = asyncio.run(chat_media.video_frames(data, mime))
        assert frames, mime
        assert all(f["data"][:2] == b"\xff\xd8" for f in frames)


def test_watch_reads_animated_gif_frames():
    gif = _save(_frames(8), "GIF")
    assert tools_watch.animation_kind(gif) == "gif"
    frames, duration, has_audio = tools_watch.sample_frames(gif, "image/gif")
    assert len(frames) >= 3 and duration > 0 and not has_audio
    assert all(blob[:2] == b"\xff\xd8" for _t, blob in frames)
    times = [t for t, _b in frames]
    assert times == sorted(times)


def test_watch_reads_animated_webp_and_apng():
    for fmt, mime in (("WEBP", "image/webp"), ("PNG", "image/png")):
        data = _save(_frames(6, (200, 200)), fmt)
        frames, _d, _a = tools_watch.sample_frames(data, mime)
        assert len(frames) >= 3, fmt


def test_watch_frame_count_scales_with_gif_length():
    short = _save(_frames(4), "GIF")
    colours = _frames(10)
    buf = io.BytesIO()
    long_frames = [colours[i % 10] for i in range(120)]
    long_frames[0].save(buf, "GIF", save_all=True, append_images=long_frames[1:], duration=500, loop=0)
    long = buf.getvalue()
    fs, ds, _ = tools_watch.sample_frames(short, "image/gif")
    fl, dl, _ = tools_watch.sample_frames(long, "image/gif")
    assert dl > ds
    assert len(fl) >= len(fs)
    assert len(fl) == min(120, tools_watch.target_frame_count(dl)) or len(fl) <= tools_watch.MAX_FRAMES


def _att(name, ctype):
    return SimpleNamespace(filename=name, content_type=ctype, size=1000, url=f"https://cdn/{name}", id=1)


def test_gif_attachment_is_a_watch_clip_but_not_auto_watched():
    from core import watch_auto

    msg = SimpleNamespace(attachments=[_att("meme.gif", "image/gif")], embeds=[], message_snapshots=[])
    refs = tools_watch._video_refs(msg)
    assert [k for k, _ in refs] == ["gif"]
    assert watch_auto._clip_refs(msg) == []
    jpg = SimpleNamespace(attachments=[_att("meme.jpg", "image/jpeg")], embeds=[], message_snapshots=[])
    assert tools_watch._video_refs(jpg) == []


def test_gif_turn_is_not_declined_as_picture_only():
    msg = SimpleNamespace(
        attachments=[_att("meme.gif", "image/gif")], embeds=[], message_snapshots=[],
        content="@eche", reference=None, channel=None, id=5,
    )
    assert asyncio.run(tools_watch.picture_only_turn(msg, {})) is False
    jpg = SimpleNamespace(
        attachments=[_att("meme.jpg", "image/jpeg")], embeds=[], message_snapshots=[],
        content="@eche", reference=None, channel=None, id=6,
    )
    assert asyncio.run(tools_watch.picture_only_turn(jpg, {})) is True
