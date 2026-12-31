"""Discord voice-message input/output helpers (owner: Relay 1).

discord.py 2.7.1 can *read* voice messages (``MessageFlags.voice``,
``Attachment.duration`` / ``waveform`` / ``is_voice_message()``) but cannot
*send* them: ``File.to_dict()`` has no ``duration_secs`` or ``waveform``, and
``channel.send`` has no voice-message switch. Outbound clips therefore go
through discord.py's lower-level HTTP client:

1. ``POST /channels/{channel.id}/attachments`` to reserve an upload slot
2. ``PUT`` the OGG/Opus bytes to the returned ``upload_url``
3. ``POST /channels/{channel.id}/messages`` with flag ``1 << 13``,
   ``duration_secs``, and a base64 waveform

Decode and encode use ffmpeg (already required by Eche music/watch). PCM is
Discord-native s16le, 48 kHz, stereo, matching ``voice.CONTRACT``.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import shutil
import struct
import subprocess
from typing import Any

import aiohttp
from discord.http import Route

_log = logging.getLogger(__name__)

IS_VOICE_MESSAGE_FLAG = 1 << 13
PCM_SAMPLE_RATE = 48000
PCM_CHANNELS = 2
PCM_SAMPLE_WIDTH = 2
VOICE_FILENAME = "voice-message.ogg"
WAVEFORM_MAX_BYTES = 256
WAVEFORM_WINDOW_SECS = 0.1
FFMPEG_TIMEOUT_SECS = 60
UPLOAD_TIMEOUT_SECS = 60

_AUDIO_SUFFIXES = (
    ".ogg",
    ".opus",
    ".oga",
    ".mp3",
    ".m4a",
    ".wav",
    ".flac",
    ".aac",
    ".webm",
    ".weba",
)


class VoiceMessageError(Exception):
    """Raised when a voice message cannot be fetched, decoded, or encoded."""


def is_voice_message(message) -> bool:
    """True when *message* is a Discord voice message.

    Matches the ``IS_VOICE_MESSAGE`` flag (``1 << 13``) and/or an audio
    attachment that carries waveform and/or duration metadata.
    """
    if message is None:
        return False
    if _flag_is_voice(getattr(message, "flags", None)):
        return True
    for attachment in _attachments(message):
        if _attachment_is_voice(attachment):
            return True
    return False


async def fetch_voice_audio(message) -> tuple[bytes, int, int]:
    """Download the voice attachment and decode it to PCM.

    Returns ``(pcm_bytes, sample_rate, channels)`` as s16le 48 kHz stereo.
    Does not use Eche's watch tool or any media-watching helper.
    """
    attachment = _voice_attachment(message)
    if attachment is None:
        raise VoiceMessageError("message has no voice attachment")
    data = await _read_attachment(attachment)
    if not data:
        raise VoiceMessageError("voice attachment is empty")
    pcm = await asyncio.to_thread(decode_ogg_opus_to_pcm, data)
    if not pcm:
        raise VoiceMessageError("decoded voice audio is empty")
    return pcm, PCM_SAMPLE_RATE, PCM_CHANNELS


async def send_voice_reply(message, pcm: bytes, text_fallback: str) -> None:
    """Encode *pcm* as OGG/Opus and send it as a Discord voice-message reply.

    On any failure, send *text_fallback* as a normal text reply instead.
    """
    try:
        await _send_voice_reply(message, pcm)
    except Exception:
        _log.debug("voice message send failed; falling back to text", exc_info=True)
        await _send_text_fallback(message, text_fallback)


def pcm_duration_secs(
    pcm: bytes,
    sample_rate: int = PCM_SAMPLE_RATE,
    channels: int = PCM_CHANNELS,
) -> float:
    """Duration of interleaved s16le PCM in seconds."""
    if sample_rate <= 0 or channels <= 0:
        raise VoiceMessageError("invalid PCM format")
    frame_bytes = channels * PCM_SAMPLE_WIDTH
    if frame_bytes <= 0:
        raise VoiceMessageError("invalid PCM format")
    frames = len(pcm) // frame_bytes
    return frames / float(sample_rate)


def compute_waveform(
    pcm: bytes,
    sample_rate: int = PCM_SAMPLE_RATE,
    channels: int = PCM_CHANNELS,
    max_bytes: int = WAVEFORM_MAX_BYTES,
) -> bytes:
    """Amplitude samples for Discord's voice-message waveform.

    One unsigned byte per datapoint, sampled about every 100 ms, then
    downsampled so the result is at most *max_bytes* (Discord's 256 cap).
    """
    if max_bytes <= 0:
        return b""
    if sample_rate <= 0 or channels <= 0:
        raise VoiceMessageError("invalid PCM format")
    frame_bytes = channels * PCM_SAMPLE_WIDTH
    n_frames = len(pcm) // frame_bytes
    if n_frames <= 0:
        return b"\x00"

    window = max(1, int(sample_rate * WAVEFORM_WINDOW_SECS))
    peaks: list[int] = []
    for start in range(0, n_frames, window):
        end = min(n_frames, start + window)
        peak = 0
        for frame_i in range(start, end):
            offset = frame_i * frame_bytes
            for ch in range(channels):
                sample = struct.unpack_from("<h", pcm, offset + ch * PCM_SAMPLE_WIDTH)[0]
                amp = -sample if sample < 0 else sample
                if amp > peak:
                    peak = amp
        peaks.append(min(255, peak * 255 // 32767))

    if len(peaks) > max_bytes:
        peaks = _downsample(peaks, max_bytes)
    return bytes(peaks)


def encode_waveform_b64(waveform: bytes) -> str:
    """Base64-encode waveform bytes for the Discord attachment payload."""
    if len(waveform) > WAVEFORM_MAX_BYTES:
        waveform = waveform[:WAVEFORM_MAX_BYTES]
    return base64.b64encode(waveform).decode("ascii")


def decode_ogg_opus_to_pcm(data: bytes) -> bytes:
    """Decode compressed audio bytes to s16le 48 kHz stereo PCM via ffmpeg."""
    if not data:
        raise VoiceMessageError("no audio data to decode")
    ffmpeg = _ffmpeg_bin()
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(PCM_SAMPLE_RATE),
        "-ac",
        str(PCM_CHANNELS),
        "pipe:1",
    ]
    pcm = _run_ffmpeg(args, data)
    if not pcm:
        raise VoiceMessageError("ffmpeg produced no PCM")
    # Drop a trailing partial frame so callers always get whole samples.
    frame_bytes = PCM_CHANNELS * PCM_SAMPLE_WIDTH
    extra = len(pcm) % frame_bytes
    if extra:
        pcm = pcm[:-extra]
    return pcm


def encode_pcm_to_ogg_opus(pcm: bytes) -> bytes:
    """Encode s16le 48 kHz stereo PCM to OGG/Opus (Discord voice-message format)."""
    if not pcm:
        raise VoiceMessageError("no PCM to encode")
    frame_bytes = PCM_CHANNELS * PCM_SAMPLE_WIDTH
    extra = len(pcm) % frame_bytes
    if extra:
        pcm = pcm[:-extra]
    if not pcm:
        raise VoiceMessageError("PCM is shorter than one sample frame")
    ffmpeg = _ffmpeg_bin()
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(PCM_SAMPLE_RATE),
        "-ac",
        str(PCM_CHANNELS),
        "-i",
        "pipe:0",
        "-c:a",
        "libopus",
        "-b:a",
        "32k",
        "-ar",
        str(PCM_SAMPLE_RATE),
        "-ac",
        "1",
        "-application",
        "voip",
        "-f",
        "ogg",
        "pipe:1",
    ]
    encoded = _run_ffmpeg(args, pcm)
    if not encoded:
        raise VoiceMessageError("ffmpeg produced no OGG/Opus")
    return encoded


def _flag_is_voice(flags: Any) -> bool:
    if flags is None:
        return False
    voice = getattr(flags, "voice", None)
    if isinstance(voice, bool):
        return voice
    value = getattr(flags, "value", flags)
    try:
        return bool(int(value) & IS_VOICE_MESSAGE_FLAG)
    except (TypeError, ValueError):
        return False


def _attachments(message) -> list[Any]:
    attachments = getattr(message, "attachments", None) or []
    try:
        return list(attachments)
    except TypeError:
        return []


def _attachment_is_voice(attachment) -> bool:
    checker = getattr(attachment, "is_voice_message", None)
    if callable(checker):
        try:
            if checker():
                return True
        except Exception:
            pass
    has_duration = getattr(attachment, "duration", None) is not None
    has_waveform = _waveform_present(getattr(attachment, "waveform", None))
    if not (has_duration or has_waveform):
        return False
    if _looks_like_audio(attachment):
        return True
    # Waveform/duration with no type info still counts as a voice clip.
    # A known non-audio type (image, pdf, …) does not.
    content_type = getattr(attachment, "content_type", None)
    filename = getattr(attachment, "filename", None) or getattr(attachment, "title", None)
    return not content_type and not filename


def _waveform_present(waveform: Any) -> bool:
    if waveform is None:
        return False
    if isinstance(waveform, (bytes, bytearray, str)):
        return len(waveform) > 0
    return True


def _looks_like_audio(attachment) -> bool:
    content_type = (getattr(attachment, "content_type", None) or "").lower()
    if content_type.startswith("audio/"):
        return True
    filename = (
        getattr(attachment, "filename", None)
        or getattr(attachment, "title", None)
        or ""
    ).lower()
    return filename.endswith(_AUDIO_SUFFIXES)


def _voice_attachment(message):
    attachments = _attachments(message)
    for attachment in attachments:
        if _attachment_is_voice(attachment):
            return attachment
    if _flag_is_voice(getattr(message, "flags", None)) and attachments:
        return attachments[0]
    return None


async def _read_attachment(attachment) -> bytes:
    reader = getattr(attachment, "read", None)
    if not callable(reader):
        raise VoiceMessageError("voice attachment cannot be downloaded")
    data = reader()
    if asyncio.iscoroutine(data) or asyncio.isfuture(data):
        data = await data
    if not isinstance(data, (bytes, bytearray)):
        raise VoiceMessageError("voice attachment download did not return bytes")
    return bytes(data)


def _ffmpeg_bin() -> str:
    try:
        from core.paths import find_ffmpeg

        found = find_ffmpeg()
        if found:
            return found
    except Exception:
        pass
    for name in ("ffmpeg", "ffmpeg.exe"):
        found = shutil.which(name)
        if found:
            return found
    raise VoiceMessageError("ffmpeg was not found")


def _run_ffmpeg(args: list[str], stdin: bytes) -> bytes:
    try:
        proc = subprocess.run(
            args,
            input=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=FFMPEG_TIMEOUT_SECS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VoiceMessageError("ffmpeg was not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise VoiceMessageError("ffmpeg timed out") from exc
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip()
        raise VoiceMessageError(f"ffmpeg failed: {err or proc.returncode}")
    return proc.stdout or b""


def _downsample(values: list[int], max_bytes: int) -> list[int]:
    n = len(values)
    if n <= max_bytes:
        return values
    out: list[int] = []
    for i in range(max_bytes):
        start = i * n // max_bytes
        end = (i + 1) * n // max_bytes
        chunk = values[start:end] or [values[min(start, n - 1)]]
        out.append(max(chunk))
    return out


def _http_client(message):
    state = getattr(message, "_state", None)
    http = getattr(state, "http", None)
    if http is not None:
        return http
    channel = getattr(message, "channel", None)
    state = getattr(channel, "_state", None)
    http = getattr(state, "http", None)
    if http is None:
        raise VoiceMessageError("Discord HTTP client unavailable")
    return http


def _channel_id(message) -> int:
    channel = getattr(message, "channel", None)
    channel_id = getattr(channel, "id", None)
    if channel_id is None:
        channel_id = getattr(message, "channel_id", None)
    if channel_id is None:
        raise VoiceMessageError("message has no channel id")
    return int(channel_id)


async def _send_voice_reply(message, pcm: bytes) -> None:
    if not isinstance(pcm, (bytes, bytearray)) or not pcm:
        raise VoiceMessageError("PCM payload is empty")
    pcm_bytes = bytes(pcm)
    ogg = await asyncio.to_thread(encode_pcm_to_ogg_opus, pcm_bytes)
    duration = pcm_duration_secs(pcm_bytes)
    if duration <= 0:
        raise VoiceMessageError("PCM duration is zero")
    waveform = compute_waveform(pcm_bytes)
    waveform_b64 = encode_waveform_b64(waveform)

    http = _http_client(message)
    channel_id = _channel_id(message)
    upload = await http.request(
        Route("POST", "/channels/{channel_id}/attachments", channel_id=channel_id),
        json={
            "files": [
                {
                    "filename": VOICE_FILENAME,
                    "file_size": len(ogg),
                    "id": "0",
                }
            ]
        },
    )
    slot = _upload_slot(upload)
    await _put_upload(slot["upload_url"], ogg)

    payload: dict[str, Any] = {
        "flags": IS_VOICE_MESSAGE_FLAG,
        "attachments": [
            {
                "id": "0",
                "filename": VOICE_FILENAME,
                "uploaded_filename": slot["upload_filename"],
                "duration_secs": duration,
                "waveform": waveform_b64,
            }
        ],
    }
    message_id = getattr(message, "id", None)
    if message_id is not None:
        reference: dict[str, Any] = {
            "message_id": str(message_id),
            "channel_id": str(channel_id),
            "fail_if_not_exists": False,
        }
        guild_id = getattr(getattr(message, "guild", None), "id", None)
        if guild_id is not None:
            reference["guild_id"] = str(guild_id)
        payload["message_reference"] = reference

    await http.request(
        Route("POST", "/channels/{channel_id}/messages", channel_id=channel_id),
        json=payload,
    )


def _upload_slot(upload: Any) -> dict[str, str]:
    if not isinstance(upload, dict):
        raise VoiceMessageError("attachment upload reservation returned no data")
    attachments = upload.get("attachments") or []
    if not attachments or not isinstance(attachments[0], dict):
        raise VoiceMessageError("attachment upload reservation missing slot")
    slot = attachments[0]
    upload_url = slot.get("upload_url")
    upload_filename = slot.get("upload_filename")
    if not upload_url or not upload_filename:
        raise VoiceMessageError("attachment upload reservation incomplete")
    return {"upload_url": str(upload_url), "upload_filename": str(upload_filename)}


async def _put_upload(url: str, data: bytes) -> None:
    timeout = aiohttp.ClientTimeout(total=UPLOAD_TIMEOUT_SECS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.put(
            url,
            data=data,
            headers={"Content-Type": "audio/ogg"},
        ) as resp:
            if resp.status >= 400:
                raise VoiceMessageError(f"voice upload failed: HTTP {resp.status}")
            # Drain the body so the connection can be released cleanly.
            await resp.read()


async def _send_text_fallback(message, text_fallback: str) -> None:
    text = "" if text_fallback is None else str(text_fallback)
    reply = getattr(message, "reply", None)
    if callable(reply):
        await reply(text)
        return
    channel = getattr(message, "channel", None)
    send = getattr(channel, "send", None)
    if callable(send):
        await send(text)
        return
    raise VoiceMessageError("cannot send text fallback")
