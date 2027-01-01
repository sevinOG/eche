# core/tools_watch.py
# watch_video: a timestamped look at one Discord video, on request.
#
# Ported from Waerhouse's watch_video (waerhouse/watch_video.py and the
# watch_video tool) for Eche as a Discord bot. Eche already shows the chat
# model 4-6 frames of one video in the message itself (core/chat_media). This
# tool is for "what happens in that video": it finds a video in this message,
# the message it replies to, or the last few messages in this channel, picks
# frames where the picture changes (ffmpeg scene score, topped up evenly) over
# the first ten minutes, and has the chat model describe them in order with
# timestamps. The description goes back to the chat model, which answers.
#
# Media safety: the frames are media Eche only VIEWS for a chat reply, so they
# take the same path as the video frames on a chat turn (core/chat_media,
# owner decision 2026-11-18): a safety audit row first (kinds, counts, short
# sha256 prefixes; never pixels, URLs or tokens), and nothing is sent if that
# row can't be written. The description itself still goes through the chat
# call's output check. Nothing here makes, edits or posts a picture or video.
#
# Seeing: the frames go to a local vision model through Ollama first
# (qwen3-vl:4b-instruct, the same default as Waerhouse's vision helper), and
# to the configured chat model only when that is missing or fails. Local
# first because it is free, does not touch the provider quota, and a small
# purpose-built VL model is steadier at "[m:ss] what is visible" than a chat
# model; the chat model stays as the fallback so a PC without the model still
# watches. Ollama is shared with Waerhouse: localhost only, one request,
# keep_alive 0 (the model leaves VRAM as soon as it answers, and an explicit
# unload follows a timeout), at most MAX_FRAMES small frames, a timeout.
# ECHE_WATCH_VISION_MODEL picks another tag ("off" skips local); ECHE_WATCH_VISION
# = local / chat pins one route.
#
# Hearing: core/watch_listen (faster-whisper on the CPU, optional). It runs
# at the same time as the vision call, after the audit row.
#
# Bounded: one watch at a time, ffmpeg timeouts, and a per-video cache so a
# follow-up question does not watch the clip again.

from __future__ import annotations

import asyncio
import io
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

_monotonic = time.monotonic
from collections import OrderedDict

from core.debuglog import dprint
from core.tools import ACCESS_ANYONE, Tool, ToolContext, ToolResult, register

TOOL_NAME = "watch_video"

# Adaptive frame sampling curve: short clips get dense coverage, longer clips
# progressively frame-skip up to MAX_FRAMES while keeping scene-change picks.
MAX_FRAMES = 64               # hard cap on total sampled frames
MIN_FRAMES = 3                # floor for very short clips (< 1.5 s)
SHORT_CLIP_SECONDS = 12.0     # clips up to 12 s are sampled densely at SHORT_CLIP_FPS
SHORT_CLIP_FPS = 2.0          # ~1 frame every 0.5 s for short clips (12 s -> 24 frames)
MEDIUM_CLIP_SECONDS = 60.0    # 12 s .. 60 s tapers at +1 frame per MEDIUM_CLIP_STEP_S
MEDIUM_CLIP_STEP_S = 2.0      # 60 s -> 48 frames
LONG_CLIP_STEP_S = 15.0       # > 60 s tapers at +1 frame per 15 s up to MAX_FRAMES (300 s -> 64)
MIN_FRAME_GAP_S = 0.4         # minimum spacing between frames on medium/long clips
MAX_SECONDS = 600.0           # longer clips are watched over their first ten minutes
FRAME_EDGE = 448              # longest side of an untiled frame
TILE_GRID = 2                 # 2x2 contact sheet (4 frames per image) when tiling
TILE_EDGE = 384               # longest side per tile inside a contact sheet (max 768 px sheet)
TILE_MIN_FRAMES = 4           # <= 4 frames stay individual images (no tiling needed)
MAX_SHEETS_PER_BATCH = 4      # at most 4 contact sheets (16 frames) per vision call
MAX_VISION_BATCHES = 6        # hard cap on vision batches per watch
BATCH_DESCRIBE_TOKENS = 350   # completion budget per batch vision call
BATCH_TOKEN_MARGIN = 256      # headroom reserved below chat_ctx() to prevent overflow
VISION_TIME_BUDGET_S = 150.0  # stop starting new vision batches past this elapsed time
EXTRACT_TIMEOUT_S = 60.0      # cap total ffmpeg frame-extraction time
SCENE_THRESHOLD = 0.3
SCENE_TIMEOUT_S = 45
FRAME_TIMEOUT_S = 15
PROBE_TIMEOUT_S = 20
DESCRIBE_TOKENS = 450
WATCH_TIMEOUT_S = 240         # frames + (local vision | chat fallback) alongside the transcript
LOCAL_VISION_MODEL = "qwen3-vl:4b-instruct"   # Waerhouse's DEFAULT_LOCAL_CHECK_MODEL / vision helper
LOCAL_VISION_TIMEOUT_S = 90                   # includes loading a 4B model onto the card
LOCAL_UNLOAD_TIMEOUT_S = 5
LOCAL_KEEP_ALIVE = 0                          # unload right after the answer: the card is shared
# 6 frames + the prompt came to 6331 tokens in Ollama 0.40 (server.log 2026-11-25 16:29 ET:
# "request (6331 tokens) exceeds the available context size (4096 tokens)" -> HTTP 400, so every
# watch fell back to the chat model). ~1k tokens a frame; 12k leaves room. 4B Q4 + 12k KV ≈ 5 GB.
LOCAL_NUM_CTX = 12288
OLLAMA_DEFAULT = "http://127.0.0.1:11434"
HISTORY_LOOKBACK = 15     # earlier messages in this channel searched for a video
RESULT_CHARS = 1500       # core.client.lookup_prompt keeps 1500 characters of notes

NATIVE_VIDEO_MAX_BYTES = 16 * 1024 * 1024
NATIVE_VIDEO_MAX_SECONDS = 120.0
NATIVE_AUDIO_MAX_BYTES = 10 * 1024 * 1024
NATIVE_AUDIO_MAX_SECONDS = 300.0
_NATIVE_VIDEO_MIMES = {"video/mp4", "video/webm", "video/quicktime"}
_NATIVE_AUDIO_MIMES = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3"}

NO_FFMPEG = "I can't watch videos here: ffmpeg isn't installed."
NO_VIDEO = (
    "I couldn't find a video or audio clip in this message, the message it replies to, "
    "or the last few messages here."
)
TOO_LARGE = "That clip is too large for me to open (25 MB limit)."
NOT_A_VIDEO = (
    "I found an attachment, but it isn't a video or audio file I can open "
    "(mp4, mov, webm, mkv, mp3, m4a, ogg/opus, wav, flac)."
)
NO_LISTEN = (
    "I can't listen to audio clips here: local speech-to-text (faster-whisper) isn't installed."
)
LISTEN_OFF = "Listening to audio clips is turned off here."
LISTEN_LOADING = "My speech-to-text model is still downloading. Ask again in a minute."
NO_SOUND = "I couldn't find any sound in that clip."
LISTEN_FAILED = "I couldn't transcribe that audio clip."
NO_DOWNLOAD = "I couldn't download that video."
NO_FRAMES = "I couldn't read any frames from that video."
CANT_SEE = (
    "I can't watch that video: the local vision model isn't available and the chat model can't see images."
)
BUSY = "I'm already watching a video. Ask again in a moment."
FAILED = "I couldn't watch that video: something went wrong while I was processing it."
TIMED_OUT = "I couldn't watch that video: it took too long to process."
NO_AUDIT = "I couldn't watch that video: my safety log couldn't be written, so I didn't open it."

_PTS = re.compile(r"pts_time:(\d+(?:\.\d+)?)")
_DURATION = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_STAMP_LINE = re.compile(r"\[\d+:\d{2}\]")

_lock = asyncio.Lock()
_CACHE_MAX = 32
_seen: "OrderedDict[str, str]" = OrderedDict()

_DESCRIPTION = (
    "Watch a video or listen to an audio clip (mp3, m4a, ogg/opus, Discord voice messages, wav, flac...) "
    "in this Discord chat: attached to this message, in the message it replies to, or posted in the "
    "last few messages. Checks the active chat model's native video and audio capabilities and supplies "
    "only what the model lacks: passes video/audio natively when supported (within size/length limits), "
    "otherwise samples frames for a timestamped description and/or transcribes the sound track. "
    "Use it when they ask what a video shows, what happens in it, or what is said in a video or audio clip. "
    "Not for pictures (jpg, png, webp, gif): pictures attached to the message or the message it replies to "
    "are already shown to you, so describe or react to them directly."
)


# --- frame picking (pure; ported from Waerhouse watch_video.py) ------------------------------

def stamp(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    return f"{seconds // 60}:{seconds % 60:02d}"


def even_times(duration: float, count: int) -> list[float]:
    """`count` timestamps at the middle of equal slices (never exactly the last frame)."""
    count = max(1, int(count))
    duration = max(0.0, float(duration))
    return [round((index + 0.5) * duration / count, 2) for index in range(count)]


def target_frame_count(duration: float, max_frames: int = MAX_FRAMES) -> int:
    """Adaptive frame count: dense on short clips, progressively sparser on longer clips."""
    cap = max(1, min(int(max_frames), MAX_FRAMES))
    dur = min(max(0.0, float(duration)), MAX_SECONDS)
    if dur <= 0:
        return 1
    short_frames = int(round(SHORT_CLIP_SECONDS * SHORT_CLIP_FPS))
    medium_frames = short_frames + int(round((MEDIUM_CLIP_SECONDS - SHORT_CLIP_SECONDS) / MEDIUM_CLIP_STEP_S))
    if dur <= SHORT_CLIP_SECONDS:
        want = int(round(dur * SHORT_CLIP_FPS))
    elif dur <= MEDIUM_CLIP_SECONDS:
        want = short_frames + int(round((dur - SHORT_CLIP_SECONDS) / MEDIUM_CLIP_STEP_S))
    else:
        want = medium_frames + int(round((dur - MEDIUM_CLIP_SECONDS) / LONG_CLIP_STEP_S))
    return max(min(MIN_FRAMES, cap), min(cap, want))


def pick_times(duration: float, scenes: list[float], max_frames: int = MAX_FRAMES) -> list[float]:
    """The first moment, scene changes (thinned to fit), topped up evenly to the duration target.

    Short clips get dense coverage; longer clips progressively frame-skip up to MAX_FRAMES."""
    target = target_frame_count(duration, max_frames=max_frames)
    dur = min(float(duration), MAX_SECONDS)
    if dur <= 0:
        return [0.0]
    min_gap = min(MIN_FRAME_GAP_S, dur / max(1.0, target * 1.5))
    if not scenes:
        return even_times(dur, target)
    chosen = [0.0] + [t for t in sorted(scenes) if min_gap < t < dur]
    if len(chosen) > target:
        step = (len(chosen) - 1) / (target - 1) if target > 1 else 1
        chosen = [chosen[int(round(i * step))] for i in range(target)]
    dedup: list[float] = []
    for t in sorted(chosen):
        if not dedup or t - dedup[-1] >= min_gap:
            dedup.append(t)
    if len(dedup) < target:
        for t in even_times(dur, target):
            if len(dedup) >= target:
                break
            if all(abs(t - c) >= min_gap for c in dedup):
                dedup.append(t)
    dedup.sort()
    return dedup[:target]


# --- ffmpeg ----------------------------------------------------------------------------------

_ffmpeg_seen: list = []  # [(monotonic time, path)]: looked up at most once a minute


def find_ffmpeg() -> str:
    import time

    now = _monotonic()
    if _ffmpeg_seen and now - _ffmpeg_seen[0][0] < 60:
        return _ffmpeg_seen[0][1]
    found = ""
    try:
        from core.paths import find_ffmpeg as _find

        found = _find() or ""
    except Exception:
        found = ""
    found = found or shutil.which("ffmpeg") or ""
    _ffmpeg_seen[:] = [(now, found)]
    return found


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(args, capture_output=True, timeout=timeout, check=False, **kwargs)


def probe(ffmpeg: str, path: str) -> tuple[float, bool, bool]:
    """(duration seconds, has_video, has_audio) from ffmpeg's stream summary. 0 s fails closed."""
    proc = _run([ffmpeg, "-hide_banner", "-i", path], PROBE_TIMEOUT_S)
    text = (proc.stderr or b"").decode("utf-8", "replace")
    duration = 0.0
    match = _DURATION.search(text)
    if match:
        duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
    has_video = bool(re.search(r"Stream #\S+.*Video:", text))
    has_audio = bool(re.search(r"Stream #\S+.*Audio:", text))
    return duration, has_video, has_audio


def scene_times(ffmpeg: str, path: str, duration: float) -> list[float]:
    """Timestamps where the picture changes a lot. [] when ffmpeg can't tell in time."""
    try:
        proc = _run(
            [ffmpeg, "-hide_banner", "-i", path, "-t", str(int(MAX_SECONDS)), "-vf",
             f"select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-an", "-f", "null", "-"],
            SCENE_TIMEOUT_S,
        )
    except Exception:
        return []
    text = (proc.stderr or b"").decode("utf-8", "replace")
    return [round(float(m.group(1)), 2) for m in _PTS.finditer(text) if float(m.group(1)) < duration]


def frame_at(ffmpeg: str, path: str, t: float) -> bytes:
    scale = f"scale='if(gt(iw,ih),{FRAME_EDGE},-2)':'if(gt(iw,ih),-2,{FRAME_EDGE})'"
    try:
        proc = _run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", path,
             "-frames:v", "1", "-vf", scale, "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-"],
            FRAME_TIMEOUT_S,
        )
    except Exception:
        return b""
    data = bytes(proc.stdout or b"")
    return data if data.startswith(b"\xff\xd8") else b""


def animation_kind(data: bytes) -> str:
    """'gif', 'webp' or 'apng' when the bytes are an animated image, else ''."""
    data = bytes(data or b"")
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif" if data.count(b"\x21\xf9\x04") > 1 else ""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp" if (b"ANIM" in data[:128] or b"ANMF" in data) else ""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        idat, actl = data.find(b"IDAT"), data.find(b"acTL")
        return "apng" if actl != -1 and (idat == -1 or actl < idat) else ""
    return ""


def image_kind(data: bytes) -> str:
    """'gif', 'webp' or 'png' for any GIF/WebP/PNG bytes (still or animated), else ''."""
    data = bytes(data or b"")
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return ""


def is_gif_like(item) -> bool:
    """A GIF / WebP / APNG attachment, which watch_video reads frame by frame."""
    from core.message_media import _content_type, _filename

    name = (_filename(item) or "").lower().split("?")[0]
    kind = (_content_type(item) or "").lower()
    if _is_video_attachment(item) or _is_audio_attachment(item):
        return False
    return kind in ("image/gif", "image/webp", "image/apng") or name.endswith((".gif", ".webp", ".apng"))


def sample_animation_frames(data: bytes) -> tuple[list[tuple[float, bytes]], float, bool]:
    """Frames of an animated GIF / WebP / APNG via Pillow (ffmpeg here can't read animated WebP).

    Same adaptive count as video (scales with the clip's length), picked evenly."""
    from PIL import Image

    frames_all: list[tuple[float, bytes]] = []
    clock = 0.0
    with Image.open(io.BytesIO(bytes(data))) as im:
        n = int(getattr(im, "n_frames", 1) or 1)
        for i in range(min(n, 2000)):
            im.seek(i)
            rgb = im.convert("RGB")
            rgb.thumbnail((FRAME_EDGE, FRAME_EDGE))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            frames_all.append((round(clock, 2), buf.getvalue()))
            clock += float(im.info.get("duration") or 100) / 1000.0
    if not frames_all:
        raise ValueError(NO_FRAMES)
    duration = max(clock, 0.01)
    want = min(len(frames_all), target_frame_count(duration))
    if want >= len(frames_all):
        picks = list(range(len(frames_all)))
    elif want <= 1:
        picks = [0]
    else:
        picks = sorted({round(k * (len(frames_all) - 1) / (want - 1)) for k in range(want)})
    return [frames_all[i] for i in picks], duration, False


def sample_frames(video: bytes, mime: str = "video/mp4") -> tuple[list[tuple[float, bytes]], float, bool]:
    """([(seconds, jpeg)], duration, has_audio). Raises ValueError with a user line."""
    if animation_kind(video) or image_kind(video):
        try:
            return sample_animation_frames(video)
        except ValueError:
            raise
        except Exception:
            pass
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValueError(NO_FFMPEG)
    suffix = ".webm" if "webm" in (mime or "") else ".mov" if "quicktime" in (mime or "") else ".mp4"
    folder = tempfile.mkdtemp(prefix="eche-watch-")
    try:
        path = os.path.join(folder, "clip" + suffix)
        with open(path, "wb") as fh:
            fh.write(bytes(video))
        duration, has_video, has_audio = probe(ffmpeg, path)
        if not has_video or duration <= 0:
            raise ValueError(NO_FRAMES)
        scenes = scene_times(ffmpeg, path, min(duration, MAX_SECONDS))
        frames: list[tuple[float, bytes]] = []
        extract_start = _monotonic()
        for t in pick_times(duration, scenes):
            if frames and (_monotonic() - extract_start) >= EXTRACT_TIMEOUT_S:
                break
            blob = frame_at(ffmpeg, path, t)
            if blob:
                frames.append((t, blob))
        if not frames:
            raise ValueError(NO_FRAMES)
        return frames, duration, has_audio
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# --- finding the video on Discord ------------------------------------------------------------
#
# The model's message_id is only a HINT. Live 2026-11-25 14:36/14:37 ET: the model copied the
# ATTACHMENT id out of the attachment url in the prompt (cdn.../attachments/<channel>/<attachment>/
# name) and passed it as message_id; fetch_message 404'd and the old code searched nothing else, so a
# video attached to the very message that asked was "not found". Now a hint is tried first (as a
# message in THIS channel, or as an attachment id on the messages searched), and the automatic search
# (this message, the replied-to message, recent history) always runs after it.

_SNOWFLAKE = re.compile(r"(?<!\d)(\d{15,22})(?!\d)")
# Discord phone uploads: .mov (video/quicktime), sometimes no content type at all.
_VIDEO_SUFFIXES = (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".3gp")


# Audio clips (Discord voice messages are voice-message.ogg, audio/ogg; Opus inside).
_AUDIO_SUFFIXES = (".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wav", ".flac", ".wma",
                   ".aif", ".aiff", ".amr", ".weba", ".mka")
_AUDIO_MIME_BY_SUFFIX = {
    ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".opus": "audio/ogg", ".wav": "audio/wav", ".flac": "audio/flac", ".wma": "audio/x-ms-wma",
    ".aif": "audio/aiff", ".aiff": "audio/aiff", ".amr": "audio/amr", ".weba": "audio/webm", ".mka": "audio/x-matroska",
}
_SUFFIX_BY_AUDIO_MIME = {
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/aac": ".aac",
    "audio/ogg": ".ogg", "audio/opus": ".ogg", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/flac": ".flac", "audio/x-flac": ".flac", "audio/webm": ".webm", "audio/aiff": ".aiff",
    "audio/x-aiff": ".aiff", "audio/amr": ".amr", "audio/x-ms-wma": ".wma", "audio/x-matroska": ".mka",
}


def _name_and_type(item) -> tuple[str, str]:
    from core.message_media import _content_type, _filename

    return (_filename(item) or "").lower().split("?")[0], (_content_type(item) or "").lower()


def _is_audio_attachment(item) -> bool:
    """audio/* (audio/webm included), or a missing/generic type with an audio file name."""
    name, kind = _name_and_type(item)
    if kind.startswith("audio/"):
        return True
    if kind.startswith("video/"):
        return False
    return name.endswith(_AUDIO_SUFFIXES)


def _is_video_attachment(item) -> bool:
    from core.message_media import _content_type, _filename, _is_video_item

    if _is_audio_attachment(item):
        return False
    if _is_video_item(item):
        return True
    name = (_filename(item) or "").lower().split("?")[0]
    if name.endswith(_VIDEO_SUFFIXES):
        return True
    kind = (_content_type(item) or "").lower()
    return kind in ("application/mp4", "application/x-matroska")


def _video_refs(message) -> list[tuple[str, object]]:
    """[("attachment", item) | ("audio", item) | ("embed", url)] for the clips on one message, in order.

    Forwarded messages carry their files on message_snapshots."""
    from core.message_media import _embed_media

    sources = [message] + list(getattr(message, "message_snapshots", None) or [])
    refs: list[tuple[str, object]] = []
    for source in sources:
        for item in list(getattr(source, "attachments", None) or []):
            if _is_video_attachment(item):
                refs.append(("attachment", item))
            elif _is_audio_attachment(item):
                refs.append(("audio", item))
            elif is_gif_like(item):
                refs.append(("gif", item))
        for embed in list(getattr(source, "embeds", None) or []):
            url, is_video = _embed_media(embed)
            if not is_video and str(getattr(embed, "type", "") or "") == "gifv":
                video = getattr(embed, "video", None)
                url = str(getattr(video, "proxy_url", "") or getattr(video, "url", "") or "").strip()
                is_video = bool(url)
            if url and is_video:
                refs.append(("embed", url))
    return [r for r in refs if r[0] != "gif"] + [r for r in refs if r[0] == "gif"]


def _other_files(message) -> int:
    sources = [message] + list(getattr(message, "message_snapshots", None) or [])
    return sum(
        1
        for source in sources
        for item in list(getattr(source, "attachments", None) or [])
        if not _is_video_attachment(item) and not _is_audio_attachment(item)
    )


def _picture_count(message) -> int:
    """Pictures (image attachments, image embeds, stickers) on one message, clips excluded."""
    from core.message_media import _content_type, _embed_media, _filename, _is_image_name

    if message is None:
        return 0
    sources = [message] + list(getattr(message, "message_snapshots", None) or [])
    count = 0
    for source in sources:
        for item in list(getattr(source, "attachments", None) or []):
            if _is_video_attachment(item) or _is_audio_attachment(item):
                continue
            if _is_image_name(_filename(item), _content_type(item)):
                count += 1
        for embed in list(getattr(source, "embeds", None) or []):
            url, is_video = _embed_media(embed)
            if url and not is_video and str(getattr(embed, "type", "") or "") != "gifv":
                count += 1
        count += len(list(getattr(source, "stickers", None) or []))
    return count


_NAMES_A_CLIP = re.compile(
    r"(?i)\b(?:videos?|vids?|clips?|audio|voice\s*(?:messages?|notes?|memos?|clips?)|"
    r"mp4|mov|webm|mkv|mp3|m4a|ogg|opus|wav|flac)\b"
)


async def picture_only_turn(message, arguments: dict | None = None) -> bool:
    """True when watch_video was called on a turn whose attachment is a picture, not a clip.

    Live 2026-12-31 13:21 ET: a bare @eche reply to a JPEG meme made the model call
    watch_video, which announced itself and then said the attachment was not a video.
    A picture on this message or the message it replies to is looked at directly by the
    chat model, so the call is declined before the usage line goes out. Not declined when
    a clip is on either message, when they name a video or audio clip (watch_video then
    looks back through recent messages), or when the call points at a specific message.
    """
    if message is None:
        return False
    if str((arguments or {}).get("message_id") or "").strip():
        return False
    if _NAMES_A_CLIP.search(str(getattr(message, "content", "") or "")):
        return False
    from core.message_media import _referenced

    try:
        replied = await _referenced(message)
    except Exception:
        replied = None
    turns = [message] + ([replied] if replied is not None else [])
    if any(_video_refs(m) for m in turns):
        return False
    return any(_picture_count(m) for m in turns)


_JUMP = re.compile(r"channels/(?:\d+|@me)/\d+/(\d{15,22})")
_ATTACHMENT_URL = re.compile(r"attachments/\d+/(\d{15,22})/")


def hint_ids(wanted: str) -> list[int]:
    """Ids in the model's message_id: the message of a jump link, the attachment of an attachment url,
    else every bare snowflake (at most four, so a junk hint costs at most four lookups)."""
    text = wanted or ""
    picked = _JUMP.findall(text) + _ATTACHMENT_URL.findall(text)
    if not picked:
        picked = _SNOWFLAKE.findall(text)
    return list(dict.fromkeys(int(m) for m in picked))[:4]


async def _auto_candidates(message):
    """("trigger"|"reply"|"history", message), best first."""
    yield "trigger", message
    from core.message_media import _referenced

    try:
        replied = await _referenced(message)
    except Exception:
        replied = None
    if replied is not None:
        yield "reply", replied
    history = getattr(getattr(message, "channel", None), "history", None)
    if history is None:
        return
    try:
        async for earlier in history(limit=HISTORY_LOOKBACK, before=message):
            yield "history", earlier
    except Exception as exc:
        dprint(f"[watch_video] history read failed: {type(exc).__name__}")


async def _hinted_messages(message, ids: list[int]):
    """Messages in THIS channel named by the hint (never another channel or server)."""
    fetch = getattr(getattr(message, "channel", None), "fetch_message", None)
    if fetch is None:
        return
    for msg_id in ids:
        if msg_id == getattr(message, "id", None):
            continue
        try:
            found = await fetch(msg_id)
        except Exception:
            found = None
        if found is not None:
            yield found


async def _download(kind: str, ref) -> tuple[bytes, str, str]:
    """(data, mime, reason). reason: "", "too_large" or "download"."""
    from core.chat_media import MAX_VIDEO_DOWNLOAD, fetch

    if kind in ("attachment", "audio", "gif"):
        size = int(getattr(ref, "size", 0) or 0)
        if size > MAX_VIDEO_DOWNLOAD:
            return b"", "", "too_large"
        from core.message_media import _content_type, _filename, _read_bytes

        data, err = await _read_bytes(ref)
        if err or not data:
            return b"", "", "download"
        if len(data) > MAX_VIDEO_DOWNLOAD:
            return b"", "", "too_large"
        mime = _content_type(ref) or ""
        if kind == "audio":
            if not mime.startswith("audio/"):
                name = (_filename(ref) or "").lower().split("?")[0]
                mime = next((m for suf, m in _AUDIO_MIME_BY_SUFFIX.items() if name.endswith(suf)), "audio/mpeg")
            return data, mime, ""
        if kind == "gif":
            # Keep the real type; sample_frames sniffs the bytes anyway.
            name = (_filename(ref) or "").lower()
            if not mime.startswith("image/"):
                mime = "image/gif" if name.endswith(".gif") else "image/webp" if name.endswith(".webp") else "image/png"
            return data, mime, ""
        if not mime.startswith("video/"):
            name = (_filename(ref) or "").lower()
            mime = "video/quicktime" if name.endswith(".mov") else "video/webm" if name.endswith(".webm") else "video/mp4"
        return data, mime, ""
    data, mime, err = await fetch(str(ref), MAX_VIDEO_DOWNLOAD)
    if err == "too-large":
        return b"", "", "too_large"
    if err or not data:
        return b"", "", "download"
    return data, mime or "video/mp4", ""


_REASON_LINES = {"too_large": TOO_LARGE, "download": NO_DOWNLOAD}


async def find_video(message, wanted: str = "", stats: dict | None = None) -> tuple[bytes, str, str, str]:
    """(data, mime, source, error line). source is attachment/embed for the log only.

    `stats` (optional) is filled with counts for the log: never urls, ids or text."""
    stats = stats if stats is not None else {}
    stats.update(hint="none", messages=0, videos=0, too_large=0, download=0, other_files=0, where="")
    ids = hint_ids(wanted)
    if ids:
        stats["hint"] = "unmatched"
    searched: set = set()

    async def search(candidate, where: str):
        key = getattr(candidate, "id", None)
        if key is not None and key in searched:
            return None
        if key is not None:
            searched.add(key)
        stats["messages"] += 1
        refs = _video_refs(candidate)
        stats["other_files"] += _other_files(candidate)
        if ids:
            if key in ids:
                stats["hint"] = "message"
            named = [r for r in refs if r[0] == "attachment" and getattr(r[1], "id", None) in ids]
            if named:
                stats["hint"] = "attachment"
                refs = named + [r for r in refs if r not in named]
        for kind, ref in refs:
            stats["videos"] += 1
            data, mime, reason = await _download(kind, ref)
            if data:
                stats["where"] = where
                return data, mime, kind
            stats[reason] = stats.get(reason, 0) + 1
        return None

    if ids:
        # An attachment id named by the hint on this message or its reply wins outright.
        async for where, candidate in _auto_candidates(message):
            if where == "history":
                break
            if any(getattr(item, "id", None) in ids for item in getattr(candidate, "attachments", None) or []):
                hit = await search(candidate, where)
                if hit:
                    return (*hit, "")
        async for candidate in _hinted_messages(message, ids):
            hit = await search(candidate, "hint")
            if hit:
                return (*hit, "")
    async for where, candidate in _auto_candidates(message):
        hit = await search(candidate, where)
        if hit:
            return (*hit, "")
    for reason in ("too_large", "download"):
        if stats.get(reason):
            return b"", "", "", _REASON_LINES[reason]
    return b"", "", "", NOT_A_VIDEO if stats["other_files"] else NO_VIDEO


def find_line(stats: dict) -> str:
    """One log line about the search. Counts and labels only."""
    keys = ("hint", "messages", "videos", "too_large", "download", "other_files", "where")
    return "find: " + " ".join(f"{k}={stats.get(k, '') or ('-' if k in ('where',) else stats.get(k, 0))}" for k in keys)


# --- describing ------------------------------------------------------------------------------

PROMPT = (
    "You are watching a video, given as {n} frames in order with their timestamps: {stamps}. "
    "Describe what happens over time: one short line per frame in the form "
    "\"[m:ss] what is visible or happening\", then one line starting \"Overall:\" summarising it. "
    "Say what you see, not what you guess. No preamble."
)

TILED_PROMPT = (
    "You are watching a video, given as {sheets} contact-sheet image(s) in order "
    "(read each grid left-to-right, top-to-bottom), covering {n} frames at timestamps: {stamps}. "
    "Describe what happens over time: concise lines in the form "
    "\"[m:ss] what is visible or happening\", then one line starting \"Overall:\" summarising it. "
    "Say what you see, not what you guess. No preamble."
)

BATCH_PROMPT = (
    "You are watching part {part} of {total} of a video, given as {images} image(s) in order"
    "{grid_note}, covering timestamps: {stamps}. "
    "Describe what happens in this part as concise timestamped lines in the form "
    "\"[m:ss] what is visible or happening\". "
    "Say what you see, not what you guess. No preamble."
)

COMBINE_PROMPT = (
    "Below are timestamped visual notes from {parts} sequential parts of one video{early_note}.\n"
    "Combine them into one clean, concise chronological timeline using \"[m:ss] ...\" lines "
    "(merge redundant moments, keep all key visual changes and actions), "
    "then end with one line starting \"Overall:\" summarising the whole clip. "
    "Keep the entire response under {max_chars} characters. No preamble.\n\n{notes}"
)


def _tile_chunk(chunk: list[tuple[float, bytes]]) -> list[tuple[list[float], bytes]]:
    """Tile 2..TILE_GRID*TILE_GRID JPEG frames into one contact sheet, or fall back untiled."""
    if len(chunk) <= 1:
        return [([t], blob) for t, blob in chunk]
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return [([t], blob) for t, blob in chunk]
    decoded: list[tuple[float, object]] = []
    try:
        for t, blob in chunk:
            with Image.open(io.BytesIO(blob)) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((TILE_EDGE, TILE_EDGE))
                decoded.append((t, rgb))
    except Exception:
        return [([t], blob) for t, blob in chunk]
    cols = min(TILE_GRID, len(decoded))
    rows = math.ceil(len(decoded) / cols)
    cell_w = max(im.width for _t, im in decoded)
    cell_h = max(im.height for _t, im in decoded)
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for idx, (t, im) in enumerate(decoded):
        r, c = divmod(idx, cols)
        x = c * cell_w + (cell_w - im.width) // 2
        y = r * cell_h + (cell_h - im.height) // 2
        canvas.paste(im, (x, y))
        label = f"[{stamp(t)}]"
        tx, ty = c * cell_w + 4, r * cell_h + 4
        draw.rectangle((tx - 2, ty - 1, tx + len(label) * 6 + 3, ty + 12), fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=82)
    return [([t for t, _b in chunk], buf.getvalue())]


def tile_frames(frames: list[tuple[float, bytes]]) -> list[tuple[list[float], bytes]]:
    """Pack frames into 2x2 contact sheets when there are more than TILE_MIN_FRAMES.

    Caller must have already written the safety audit row on every individual frame."""
    if len(frames) <= TILE_MIN_FRAMES:
        return [([t], blob) for t, blob in frames]
    per_sheet = max(1, TILE_GRID * TILE_GRID)
    sheets: list[tuple[list[float], bytes]] = []
    for i in range(0, len(frames), per_sheet):
        sheets.extend(_tile_chunk(frames[i : i + per_sheet]))
    return sheets


def _sheet_tokens(blob: bytes) -> int:
    from core.client import image_parts_tokens
    from core.message_media import image_part

    return image_parts_tokens([image_part(blob, "image/jpeg")])


def _batch_prompt(
    batch: list[tuple[list[float], bytes]],
    *,
    part: int,
    total: int,
) -> str:
    all_ts = [t for ts, _b in batch for t in ts]
    tiled = any(len(ts) > 1 for ts, _b in batch)
    stamps = ", ".join(f"{i}. [{stamp(t)}]" for i, t in enumerate(all_ts, 1))
    if total == 1:
        if tiled:
            return TILED_PROMPT.format(sheets=len(batch), n=len(all_ts), stamps=stamps)
        return PROMPT.format(n=len(all_ts), stamps=stamps)
    grid_note = " (each contact sheet reads left-to-right, top-to-bottom)" if tiled else ""
    return BATCH_PROMPT.format(
        part=part,
        total=total,
        images=len(batch),
        grid_note=grid_note,
        stamps=stamps,
    )


def _chat_watch_overhead() -> tuple[int, int]:
    """(chat_ctx, system_overhead_tokens) for a job='watch' call."""
    from core import client as C
    from core.ctx_budget import chat_ctx, overhead_tokens

    system_prompt = C._format_system_prompt(
        "", job=C._job_name("watch", True), tools=None, extra="", voice=None
    )
    return chat_ctx(), overhead_tokens(system_prompt)


def pack_batches(
    sheets: list[tuple[list[float], bytes]],
    *,
    ctx_tokens: int,
    system_tokens: int,
    reply_tokens: int,
    max_sheets_per_batch: int = MAX_SHEETS_PER_BATCH,
    max_batches: int = MAX_VISION_BATCHES,
    margin: int = BATCH_TOKEN_MARGIN,
) -> tuple[list[list[tuple[list[float], bytes]]], bool]:
    """Pack sheets into vision batches that each fit inside ctx_tokens.

    Uses core.client.image_parts_tokens and core.ctx_budget.est_tokens for exact accounting.
    Returns (batches, truncated)."""
    from core.ctx_budget import est_tokens

    if not sheets:
        return [], False
    costs = [_sheet_tokens(blob) for _ts, blob in sheets]
    avail = max(1, int(ctx_tokens) - int(system_tokens) - int(reply_tokens) - int(margin))
    batches: list[list[tuple[list[float], bytes]]] = []
    cur: list[tuple[list[float], bytes]] = []
    cur_img_tokens = 0
    for item, cost in zip(sheets, costs):
        candidate = cur + [item]
        prompt_tok = est_tokens(_batch_prompt(candidate, part=1, total=2))
        if cur and (
            len(cur) >= max_sheets_per_batch
            or (cur_img_tokens + cost + prompt_tok) > avail
        ):
            batches.append(cur)
            cur = [item]
            cur_img_tokens = cost
        else:
            cur = candidate
            cur_img_tokens += cost
    if cur:
        batches.append(cur)
    truncated = len(batches) > max_batches
    return batches[:max_batches], truncated


def render(duration: float, described: str, has_audio: bool, heard_line: str = "") -> str:
    """Length, what was seen, what was heard. The heard line is kept whole; the description is clipped."""
    head = [f"Video, {stamp(duration)} long."]
    if duration > MAX_SECONDS:
        head.append(f"Only the first {stamp(MAX_SECONDS)} was watched.")
    tail = heard_line or (
        "It has a sound track that was not transcribed." if has_audio else "It has no sound track."
    )
    room = RESULT_CHARS - len("\n".join(head)) - len(tail) - 2
    body = (described or "").strip()
    if len(body) > room:
        body = body[: max(0, room - 1)].rstrip() + "…"
    return "\n".join(head + [body, tail])


def vision_model() -> str:
    raw = (os.environ.get("ECHE_WATCH_VISION_MODEL") or "").strip()
    if raw.lower() in ("0", "off", "false", "no", "none"):
        return ""
    return raw[:100] or LOCAL_VISION_MODEL


def vision_order() -> list[str]:
    """Which models look at the frames, in order. Default: local, then the chat model."""
    raw = (os.environ.get("ECHE_WATCH_VISION") or "").strip().lower()
    if raw == "local":
        return ["local"]
    if raw == "chat":
        return ["chat"]
    return ["local", "chat"]


_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def ollama_base() -> str:
    """Eche's Ollama URL (OLLAMA_API_URL) reduced to scheme://host:port, only when it is this PC.

    Anything else falls back to the local default: frames never leave the machine on this route."""
    from urllib.parse import urlsplit

    raw = (os.environ.get("OLLAMA_API_URL") or "").strip()
    if raw:
        try:
            parts = urlsplit(raw)
            if parts.scheme in ("http", "https") and (parts.hostname or "").lower() in _LOOPBACK:
                from core.local_queue import ip_literal

                # An IP literal: aiohttp then never resolves (no executor thread for DNS).
                host = ip_literal(parts.hostname or "")
                host = host if ":" not in host else f"[{host}]"
                return f"{parts.scheme}://{host}:{parts.port or 11434}"
        except ValueError:
            pass
    return OLLAMA_DEFAULT


async def _ollama_chat(base: str, body: dict, timeout: float) -> tuple[int, object]:
    """POST {base}/api/chat. (status, parsed json | text)."""
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
        async with session.post(base + "/api/chat", json=body) as resp:
            if resp.status == 200:
                return resp.status, await resp.json(content_type=None)
            return resp.status, (await resp.text())[:300]


async def _unload_local(base: str, model: str) -> None:
    try:
        await _ollama_chat(base, {"model": model, "messages": [], "keep_alive": 0}, LOCAL_UNLOAD_TIMEOUT_S)
    except Exception:
        pass


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


async def describe_local(
    frames: list,
    prompt: str,
    *,
    max_tokens: int = DESCRIBE_TOKENS,
) -> tuple[str, str]:
    """(text, reason). reason is "" on success, else off / missing / unreachable / busy / timeout /
    http_N / error / no_stamps. Never raises."""
    import base64

    model = vision_model()
    if not model:
        return "", "off"
    base = ollama_base()
    msg_body: dict = {"role": "user", "content": prompt}
    if frames:
        msg_body["images"] = [base64.b64encode(blob).decode("ascii") for _t, blob in frames]
    body = {
        "model": model,
        "messages": [msg_body],
        "stream": False,
        "keep_alive": LOCAL_KEEP_ALIVE,
        "options": {"temperature": 0.2, "num_predict": max_tokens, "num_ctx": LOCAL_NUM_CTX},
    }
    from core import local_queue

    try:
        # Waits its turn behind other local model jobs (core/local_queue); the queue makes room on the card.
        status, data = await local_queue.run_local(
            base, model, lambda: _ollama_chat(base, body, LOCAL_VISION_TIMEOUT_S),
            label="watch", run_timeout=LOCAL_VISION_TIMEOUT_S + 5,
        )
    except local_queue.QueueBusy:
        return "", "busy"
    except (asyncio.TimeoutError, TimeoutError, local_queue.QueueTimeout):
        await _unload_local(base, model)
        return "", "timeout"
    except (ConnectionError, OSError):
        return "", "unreachable"
    except Exception as exc:
        name = type(exc).__name__
        return "", "unreachable" if "Connect" in name else "error"
    if status == 404 or (status != 200 and "not found" in str(data).lower()):
        return "", "missing"
    if status != 200:
        # A short, fixed reason for the log; never the response text itself.
        hint = "_context" if "context" in str(data).lower() else ""
        return "", f"http_{status}{hint}"
    message = (data or {}).get("message") if isinstance(data, dict) else None
    text = _THINK.sub("", str((message or {}).get("content") or "")).strip()
    if not _STAMP_LINE.search(text):
        return "", "no_stamps"
    return text, ""


async def _blocked(text: str) -> bool:
    """The chat output check, in its image-turn form (the strict one), for text no chat call checked."""
    from core import client as C

    token = C._request_images.set(True)
    try:
        return bool(await C._output_blocked(text))
    finally:
        C._request_images.reset(token)


async def describe_chat(
    frames: list,
    prompt: str,
    ids: dict,
    *,
    max_tokens: int = DESCRIBE_TOKENS,
) -> str:
    """The frames through the chat model. "" when it can't see them."""
    from core.client import call_groq_turn, reset_precleared_images, set_precleared_images
    from core.message_media import image_part

    parts = [image_part(blob, "image/jpeg") for _t, blob in frames]
    token = set_precleared_images(parts)
    try:
        turn = await call_groq_turn(
            prompt,
            user_id=ids.get("user_id"),
            max_completion_tokens=max_tokens,
            tools=None,
            include_tool_note=False,
            images=parts,
            job="watch",
        )
    finally:
        reset_precleared_images(token)
    if turn.quota:
        raise TimeoutError("rate limited")
    text = (turn.reply or "").strip()
    from core.blocklist import REFUSAL

    if text == REFUSAL:
        return REFUSAL
    # A model that couldn't see the frames answers without timestamps.
    return text if _STAMP_LINE.search(text) else ""


async def _combine_chat(prompt: str, ids: dict) -> str:
    """Text-only combine pass through the chat model."""
    from core.blocklist import REFUSAL
    from core.client import call_groq_turn

    turn = await call_groq_turn(
        prompt,
        user_id=ids.get("user_id"),
        max_completion_tokens=DESCRIBE_TOKENS,
        tools=None,
        include_tool_note=False,
        images=None,
        job="watch",
    )
    if turn.quota:
        return ""
    text = (turn.reply or "").strip()
    if text == REFUSAL:
        return REFUSAL
    return text if _STAMP_LINE.search(text) else ""


async def _combine_batches(
    batch_texts: list[str],
    *,
    route: str,
    ids: dict,
    stopped_early: bool,
    last_seen_ts: float,
    notes: list[str],
) -> str:
    """Combine multiple batch descriptions into one chronological timeline + summary."""
    from core.blocklist import REFUSAL

    if len(batch_texts) == 1:
        suffix = f"\n(Stopped early after [{stamp(last_seen_ts)}] due to time limit.)" if stopped_early else ""
        return batch_texts[0] + suffix

    early_note = (
        f" (stopped early after [{stamp(last_seen_ts)}] due to time limit; summarize only what was seen)"
        if stopped_early
        else ""
    )
    joined = "\n\n".join(
        f"Part {i}:\n{txt}" for i, txt in enumerate(batch_texts, 1)
    )
    prompt = COMBINE_PROMPT.format(
        parts=len(batch_texts),
        early_note=early_note,
        max_chars=RESULT_CHARS - 180,
        notes=joined,
    )
    combined = ""
    if route == "local":
        text, _reason = await describe_local([], prompt, max_tokens=DESCRIBE_TOKENS)
        if text:
            if await _blocked(text):
                notes.append("vision: local combine blocked")
                return REFUSAL
            combined = text
    if not combined:
        try:
            text = await _combine_chat(prompt, ids)
        except Exception:
            text = ""
        if text == REFUSAL:
            notes.append("vision: chat combine blocked")
            return REFUSAL
        combined = text
    if combined:
        return combined
    # Fallback: concatenate already-checked batch outputs directly.
    fallback = "\n".join(batch_texts)
    if stopped_early:
        fallback += f"\n(Stopped early after [{stamp(last_seen_ts)}] due to time limit.)"
    return fallback


async def describe(frames: list[tuple[float, bytes]], ids: dict, notes: list[str] | None = None) -> str:
    """The frames, described, by the first route in vision_order() that answers. "" when none can.

    The caller has already written the audit row on every individual frame.
    Tiles > TILE_MIN_FRAMES into 2x2 contact sheets and batches them to fit the active context window."""
    notes = notes if notes is not None else []
    from core.blocklist import REFUSAL

    sheets = tile_frames(frames)
    tiled = any(len(ts) > 1 for ts, _b in sheets)
    if tiled:
        notes.append(f"frames: {len(frames)} sheets={len(sheets)}")

    for route in vision_order():
        if route == "local":
            batches, truncated = pack_batches(
                sheets,
                ctx_tokens=LOCAL_NUM_CTX,
                system_tokens=200,
                reply_tokens=BATCH_DESCRIBE_TOKENS if len(sheets) > MAX_SHEETS_PER_BATCH else DESCRIBE_TOKENS,
            )
            if not batches:
                continue
            started = _monotonic()
            batch_texts: list[str] = []
            stopped_early = truncated
            last_seen_ts = 0.0
            first_reason = ""
            for idx, batch in enumerate(batches, 1):
                if idx > 1 and (_monotonic() - started) >= VISION_TIME_BUDGET_S:
                    stopped_early = True
                    notes.append(f"vision: early_stop batches={len(batch_texts)}/{len(batches)}")
                    break
                prompt = _batch_prompt(batch, part=idx, total=len(batches))
                tok_limit = DESCRIBE_TOKENS if len(batches) == 1 else BATCH_DESCRIBE_TOKENS
                text, reason = await describe_local(batch, prompt, max_tokens=tok_limit)
                if text:
                    if await _blocked(text):
                        notes.append("vision: local blocked")
                        return REFUSAL
                    batch_texts.append(text)
                    last_seen_ts = batch[-1][0][-1]
                else:
                    if idx == 1:
                        first_reason = reason
                        break
                    stopped_early = True
                    notes.append(f"vision: local partial {reason} batches={len(batch_texts)}/{len(batches)}")
                    break
            if batch_texts:
                notes.append(f"vision: local model={vision_model()}" + (f" batches={len(batch_texts)}" if len(batches) > 1 else ""))
                return await _combine_batches(
                    batch_texts,
                    route="local",
                    ids=ids,
                    stopped_early=stopped_early,
                    last_seen_ts=last_seen_ts,
                    notes=notes,
                )
            notes.append(f"vision: local {first_reason or 'error'}")
            dprint(f"[watch_video] local vision unavailable: {first_reason or 'error'}")
            continue

        # Chat route: pack batches strictly against the live chat_ctx() budget.
        ctx_tokens, sys_tokens = _chat_watch_overhead()
        reply_tok = DESCRIBE_TOKENS if len(sheets) <= MAX_SHEETS_PER_BATCH else BATCH_DESCRIBE_TOKENS
        batches, truncated = pack_batches(
            sheets,
            ctx_tokens=ctx_tokens,
            system_tokens=sys_tokens,
            reply_tokens=reply_tok,
        )
        if not batches:
            continue
        started = _monotonic()
        batch_texts = []
        stopped_early = truncated
        last_seen_ts = 0.0
        for idx, batch in enumerate(batches, 1):
            if idx > 1 and (_monotonic() - started) >= VISION_TIME_BUDGET_S:
                stopped_early = True
                notes.append(f"vision: early_stop batches={len(batch_texts)}/{len(batches)}")
                break
            prompt = _batch_prompt(batch, part=idx, total=len(batches))
            tok_limit = DESCRIBE_TOKENS if len(batches) == 1 else BATCH_DESCRIBE_TOKENS
            try:
                text = await describe_chat(batch, prompt, ids, max_tokens=tok_limit)
            except TimeoutError:
                if idx == 1:
                    raise
                stopped_early = True
                notes.append(f"vision: chat partial timeout batches={len(batch_texts)}/{len(batches)}")
                break
            if text == REFUSAL:
                notes.append("vision: chat")
                return REFUSAL
            if text:
                batch_texts.append(text)
                last_seen_ts = batch[-1][0][-1]
            else:
                if idx == 1:
                    break
                stopped_early = True
                notes.append(f"vision: chat partial batches={len(batch_texts)}/{len(batches)}")
                break
        if batch_texts:
            notes.append("vision: chat" + (f" batches={len(batch_texts)}" if len(batches) > 1 else ""))
            return await _combine_batches(
                batch_texts,
                route="chat",
                ids=ids,
                stopped_early=stopped_early,
                last_seen_ts=last_seen_ts,
                notes=notes,
            )
        notes.append("vision: chat cannot_see")
    return ""


async def hear(video: bytes, mime: str, has_audio: bool):
    """core.watch_listen.Heard for this clip, off the event loop. Never raises."""
    from core import watch_listen as L

    if not has_audio:
        return L.Heard(L.NO_AUDIO)
    suffix = ".webm" if "webm" in (mime or "") else ".mov" if "quicktime" in (mime or "") else ".mp4"
    try:
        return await asyncio.to_thread(L.transcribe, video, suffix)
    except Exception as exc:
        return L.Heard(L.FAILED, note=type(exc).__name__)


def video_part(data: bytes, mime: str = "video/mp4") -> dict:
    """OpenAI-compatible video_url data-URL content part for native-video models."""
    import base64

    clean = (mime or "video/mp4").split(";")[0].strip().lower()
    if clean not in _NATIVE_VIDEO_MIMES:
        clean = "video/mp4"
    encoded = base64.b64encode(bytes(data)).decode("ascii")
    return {"type": "video_url", "video_url": {"url": f"data:{clean};base64,{encoded}"}}


def audio_part(data: bytes, fmt: str = "wav") -> dict:
    """OpenAI-compatible input_audio content part for native-audio models."""
    import base64

    clean_fmt = (fmt or "wav").strip().lower()
    if clean_fmt not in ("wav", "mp3"):
        clean_fmt = "wav"
    encoded = base64.b64encode(bytes(data)).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": encoded, "format": clean_fmt}}


def extract_wav_bytes(data: bytes, suffix: str) -> bytes:
    """Extract the first audio track as 16 kHz mono WAV bytes, or b'' on failure."""
    from core import watch_listen as L

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return b""
    folder = tempfile.mkdtemp(prefix="eche-audio-")
    try:
        clip = os.path.join(folder, "clip" + suffix)
        wav = os.path.join(folder, "sound.wav")
        with open(clip, "wb") as handle:
            handle.write(bytes(data))
        if not L.extract_audio(ffmpeg, clip, wav):
            return b""
        with open(wav, "rb") as handle:
            return handle.read()
    except Exception:
        return b""
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _video_suffix(mime: str) -> str:
    return ".webm" if "webm" in (mime or "") else ".mov" if "quicktime" in (mime or "") else ".mp4"


def _can_native_video(video: bytes, mime: str, caps) -> tuple[bool, str]:
    if not getattr(caps, "video", False):
        return False, ""
    if len(video) > NATIVE_VIDEO_MAX_BYTES:
        return False, "too_large"
    clean = (mime or "video/mp4").split(";")[0].strip().lower()
    if clean and clean not in _NATIVE_VIDEO_MIMES:
        return False, "unsupported_mime"
    return True, ""


async def watch(
    video: bytes,
    mime: str,
    ids: dict,
    notes: list[str] | None = None,
    *,
    caps=None,
    media_out: list[dict] | None = None,
) -> str:
    from core import watch_listen as L
    from core.blocklist import REFUSAL
    from core.chat_media import record_viewed, sha256_hex
    from core.model_capabilities import detect_chat_capabilities

    notes = notes if notes is not None else []
    if caps is None:
        caps = detect_chat_capabilities()
    notes.append(f"caps: {caps.summary()} ({caps.source})")

    sha = sha256_hex(video)
    use_native_video, fallback_reason = _can_native_video(video, mime, caps)
    if fallback_reason:
        notes.append(f"video: fallback {fallback_reason}")

    # Native video path: skip frame extraction when the model takes video directly
    # and the clip fits within size/length limits.
    if use_native_video and media_out is not None:
        duration, has_video, has_audio = await asyncio.to_thread(
            probe_bytes, video, _video_suffix(mime)
        )
        if not has_video or duration <= 0:
            raise ValueError(NO_FRAMES)
        if duration <= NATIVE_VIDEO_MAX_SECONDS:
            # Audit row first, fail closed: nothing is attached or listened to without it.
            if not record_viewed(
                ids, source="watch", items=[{"data": video, "sha256": sha}], kinds=["video"]
            ):
                raise PermissionError("watch audit row could not be written")
            media_out.append(video_part(video, mime))
            notes.append("video: native")
            if not has_audio:
                line = "It has no sound track."
                notes.append("audio: no_audio")
            elif getattr(caps, "audio", False):
                line = "Audio is included in the attached video."
                notes.append("audio: native")
            else:
                heard = await hear(video, mime, has_audio)
                notes.append(L.log_line(heard))
                line = L.heard_line(heard, has_audio, stamp)
                if heard.state == L.HEARD and heard.segments and await _blocked(line):
                    media_out.clear()
                    notes.append("audio: blocked")
                    return REFUSAL
            return render(
                duration,
                "Video attached natively for direct viewing (frame sampling skipped).",
                has_audio,
                line,
            )
        notes.append("video: fallback too_long")

    # Frame-sampling path (image-only, text-only, or native-video fallback).
    if sha in _seen and not (getattr(caps, "audio", False) and media_out is not None):
        _seen.move_to_end(sha)
        notes.append("cache: hit")
        return _seen[sha]
    frames, duration, has_audio = await asyncio.to_thread(sample_frames, video, mime)
    # Audit row first, fail closed: nothing is looked at or listened to without it.
    items = [{"data": blob, "sha256": sha256_hex(blob)} for _t, blob in frames]
    if not record_viewed(ids, source="watch", items=items, kinds=["video"]):
        raise PermissionError("watch audit row could not be written")

    # If the model has native audio (without native video), try attaching WAV directly.
    native_audio_ok = False
    if (
        has_audio
        and getattr(caps, "audio", False)
        and media_out is not None
        and duration <= NATIVE_AUDIO_MAX_SECONDS
    ):
        described, wav = await asyncio.gather(
            describe(frames, ids, notes),
            asyncio.to_thread(extract_wav_bytes, video, _video_suffix(mime)),
        )
        if not described:
            return ""
        if described == REFUSAL:
            return REFUSAL
        if wav and len(wav) <= NATIVE_AUDIO_MAX_BYTES:
            media_out.append(audio_part(wav, "wav"))
            notes.append("audio: native")
            native_audio_ok = True
            return render(
                duration,
                described,
                has_audio,
                "Audio is attached natively for direct listening.",
            )
        notes.append("audio: fallback too_large" if wav else "audio: fallback extract")
        heard = await hear(video, mime, has_audio)
    else:
        # GPU (vision) and CPU (Whisper) work side by side.
        described, heard = await asyncio.gather(
            describe(frames, ids, notes), hear(video, mime, has_audio)
        )

    notes.append(L.log_line(heard))
    if not described:
        return ""
    if described == REFUSAL:
        return REFUSAL
    line = L.heard_line(heard, has_audio, stamp)
    text = render(duration, described, has_audio, line)
    if heard.state == L.HEARD and heard.segments and await _blocked(line):
        notes.append("audio: blocked")
        return REFUSAL
    if not native_audio_ok and heard.state not in (L.LOADING,):  # a later watch should get the transcript
        _seen[sha] = text
        while len(_seen) > _CACHE_MAX:
            _seen.popitem(last=False)
    return text


def probe_bytes(data: bytes, suffix: str) -> tuple[float, bool, bool]:
    """(duration, has_video, has_audio) of a clip held in memory."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValueError(NO_FFMPEG)
    folder = tempfile.mkdtemp(prefix="eche-listen-")
    try:
        path = os.path.join(folder, "clip" + suffix)
        with open(path, "wb") as handle:
            handle.write(data)
        return probe(ffmpeg, path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


async def listen_clip(
    data: bytes,
    mime: str,
    ids: dict,
    notes: list[str],
    *,
    caps=None,
    media_out: list[dict] | None = None,
) -> tuple[str, str]:
    """An audio clip: (text, status). status "" means text is the result for the model.

    Same caps (25 MB on download, the first ten minutes), the same audit row (kinds=audio) before
    anything is decoded for meaning, the same output check on the transcript. No frames, no vision."""
    from core import watch_listen as L
    from core.blocklist import REFUSAL
    from core.chat_media import record_viewed, sha256_hex
    from core.model_capabilities import detect_chat_capabilities

    if caps is None:
        caps = detect_chat_capabilities()
    notes.append(f"caps: {caps.summary()} ({caps.source})")

    sha = sha256_hex(data)
    if sha in _seen and not (getattr(caps, "audio", False) and media_out is not None):
        _seen.move_to_end(sha)
        notes.append("cache: hit")
        return _seen[sha], ""
    clean_mime = (mime or "").split(";")[0].strip().lower()
    suffix = _SUFFIX_BY_AUDIO_MIME.get(clean_mime, ".audio")
    duration, _has_video, has_audio = await asyncio.to_thread(probe_bytes, data, suffix)
    if not has_audio:
        notes.append("audio: no_audio")
        return NO_SOUND, "no_audio"
    if not record_viewed(ids, source="watch", items=[{"data": data, "sha256": sha}], kinds=["audio"]):
        raise PermissionError("watch audit row could not be written")

    # Native audio path: pass wav/mp3 directly (or convert to wav) and skip Whisper.
    if (
        getattr(caps, "audio", False)
        and media_out is not None
        and duration <= NATIVE_AUDIO_MAX_SECONDS
    ):
        native_fmt = _NATIVE_AUDIO_MIMES.get(clean_mime, "")
        native_bytes = data if (native_fmt and len(data) <= NATIVE_AUDIO_MAX_BYTES) else b""
        if not native_bytes:
            native_bytes = await asyncio.to_thread(extract_wav_bytes, data, suffix)
            native_fmt = "wav"
        if native_bytes and len(native_bytes) <= NATIVE_AUDIO_MAX_BYTES:
            media_out.append(audio_part(native_bytes, native_fmt))
            notes.append("audio: native")
            head = f"Audio clip, {stamp(duration)} long." if duration > 0 else "Audio clip."
            return f"{head}\nAudio is attached natively for direct listening.", ""
        notes.append("audio: fallback too_large" if native_bytes else "audio: fallback extract")

    heard = await asyncio.to_thread(L.transcribe, data, suffix)
    notes.append(L.log_line(heard))
    failures = {
        L.NOT_INSTALLED: (NO_LISTEN, "no_whisper"),
        L.OFF: (LISTEN_OFF, "listen_off"),
        L.LOADING: (LISTEN_LOADING, "loading"),
        L.NO_AUDIO: (NO_SOUND, "no_audio"),
    }
    if heard.state in failures:
        return failures[heard.state]
    if heard.state != L.HEARD:
        return LISTEN_FAILED, "transcribe"
    line = L.heard_line(heard, True, stamp)
    if heard.segments and await _blocked(line):
        notes.append("audio: blocked")
        return REFUSAL, "blocked"
    head = f"Audio clip, {stamp(duration)} long." if duration > 0 else "Audio clip."
    if duration > L.AUDIO_SECONDS:
        head += f" Only the first {stamp(L.AUDIO_SECONDS)} was transcribed."
    text = f"{head}\n{line}"[:RESULT_CHARS]
    _seen[sha] = text
    while len(_seen) > _CACHE_MAX:
        _seen.popitem(last=False)
    return text, ""


def _ids(message) -> dict:
    return dict(
        user_id=getattr(getattr(message, "author", None), "id", None),
        guild_id=getattr(getattr(message, "guild", None), "id", None),
        channel_id=getattr(getattr(message, "channel", None), "id", None),
    )


def _said(text: str, status: str, outcome: str = "refusal") -> ToolResult:
    return ToolResult(text=text, fence=False, status=status, outcome=outcome, detail=f"status: {status}")


async def watch_video(ctx: ToolContext, arguments: dict) -> ToolResult:
    message = getattr(ctx, "message", None)
    if message is None:
        return _said(NO_VIDEO, "no_message", "error")
    if not find_ffmpeg():
        return _said(NO_FFMPEG, "no_ffmpeg", "error")
    if _lock.locked():
        return _said(BUSY, "busy")
    wanted = str((arguments or {}).get("message_id") or "").strip()[:200]
    async with _lock:
        try:
            stats: dict = {}
            video, mime, source, error = await find_video(message, wanted, stats)
            found = find_line(stats)
            dprint(f"[watch_video] {found}")
            if error:
                status = {
                    NO_VIDEO: "not_found",
                    NOT_A_VIDEO: "unsupported",
                    TOO_LARGE: "too_large",
                    NO_DOWNLOAD: "download",
                }.get(error, "not_found")
                result = _said(error, status)
                result.detail = f"status: {status}\n{found}"
                return result
            import inspect

            notes: list[str] = []
            media_parts: list[dict] = []
            if source == "audio":
                lkw = {"media_out": media_parts} if "media_out" in inspect.signature(listen_clip).parameters else {}
                text, status = await asyncio.wait_for(
                    listen_clip(video, mime, _ids(message), notes, **lkw),
                    WATCH_TIMEOUT_S,
                )
                if status:
                    outcome = "refusal" if status in ("blocked", "no_audio") else "error"
                    result = _said(text, status, outcome)
                    result.detail = f"status: {status}\nsource: audio\n{found}\n" + "\n".join(notes)
                    return result
            else:
                wkw = {"media_out": media_parts} if "media_out" in inspect.signature(watch).parameters else {}
                text = await asyncio.wait_for(
                    watch(video, mime, _ids(message), notes, **wkw),
                    WATCH_TIMEOUT_S,
                )
        except ValueError as exc:
            line = str(exc) if str(exc) in (NO_FFMPEG, NO_FRAMES) else FAILED
            return _said(line, "frames", "error")
        except PermissionError:
            return _said(NO_AUDIT, "audit", "error")
        except (asyncio.TimeoutError, TimeoutError):
            return _said(TIMED_OUT, "timeout", "error")
        except Exception as exc:
            dprint(f"[watch_video] failed: {type(exc).__name__}")
            return _said(FAILED, "error", "error")
    from core.blocklist import REFUSAL

    if text == REFUSAL:
        result = _said(REFUSAL, "blocked")
        result.detail = "status: blocked\n" + "\n".join(notes)
        return result
    if not text:
        result = _said(CANT_SEE, "no_vision")
        result.detail = "status: no_vision\n" + "\n".join(notes)
        return result
    from core.chat_media import sha256_hex

    route = "\n".join(notes)
    detail = f"source: {source}\n{found}\n{route}\nsha256: {sha256_hex(video)[:16]}\n\n{text}"
    return ToolResult(text=text, for_model=True, fence=False, detail=detail, media_parts=media_parts)


def register_watch_tool() -> None:
    register(
        Tool(
            name=TOOL_NAME,
            description=_DESCRIPTION,
            handler=watch_video,
            parameters={
                "type": "object",
                "properties": {
                    "message_id": {
                        "type": "string",
                        "description": "Only when they point at a specific earlier message in this channel: "
                                       "its message link. Not an attachment url or id. Leave out when "
                                       "the video is on their message, the message they replied to, or "
                                       "is the newest one here.",
                    },
                },
                "required": [],
            },
            access=ACCESS_ANYONE,
            available=lambda: bool(find_ffmpeg()),
        )
    )


register_watch_tool()
