# core/imagine.py
# Grok Imagine for ?asset and the asset tool.
# The host is fixed. A prompt cannot point this at another server.
# The API key is read when a request runs and is not written to the log.

from __future__ import annotations

import asyncio
import base64
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

API = "https://api.x.ai/v1"
IMAGE_MODEL = "grok-imagine-image-2.0"
VIDEO_MODEL = "grok-imagine-video-1.5-lite"
MAX_PROMPT = 2000
MAX_SECONDS = 8
DEFAULT_SECONDS = 6
MAX_BYTES = 8_000_000
VIDEO_WAIT_SECONDS = 8 * 60
_POLL_SECONDS = 5

_IMAGE_ASPECTS = (
    "19.5:9",
    "9:19.5",
    "16:9",
    "9:16",
    "21:9",
    "20:9",
    "9:20",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "2:1",
    "1:2",
    "5:2",
    "1:1",
)
_VIDEO_ASPECTS = (
    "16:9",
    "9:16",
    "21:9",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "5:2",
    "1:1",
)
_VIDEO_WORDS = ("video", "clip", "animation", "animate", "movie", "gif")
# clip and movie are kind words only when they lead the prompt.
# "a paper clip" and "a movie poster" stay pictures.
_VIDEO_BODY = ("video", "animation", "animate", "gif")
_IMAGE_WORDS = ("image", "picture", "photo", "drawing")
_AUDIO_WORDS = ("song", "audio", "sound", "voiceover", "music")
_SECONDS = re.compile(
    r"\b(\d{1,2})\s*(?:s|sec|secs|second|seconds)\b",
    re.IGNORECASE,
)

_IMAGE_MIME = {
    "image/jpeg": "asset.jpg",
    "image/jpg": "asset.jpg",
    "image/png": "asset.png",
    "image/webp": "asset.webp",
    "image/gif": "asset.gif",
}
_VIDEO_MIME = {
    "video/mp4": "asset.mp4",
    "video/webm": "asset.webm",
    "video/quicktime": "asset.mov",
    "video/mpeg": "asset.mpeg",
}
_SUFFIX_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
}


@dataclass
class AssetPlan:
    mode: str
    prompt: str
    seconds: int = DEFAULT_SECONDS
    aspect: str = ""
    # Edit source from a replied-to message (core.asset_source.AssetSource).
    source: object = field(default=None, repr=False)
    # The user's own message and the model's prompt before stripping, for
    # the prompt checks (chat tool only; blank for ?asset).
    user_text: str = field(default="", repr=False)
    model_prompt: str = field(default="", repr=False)


@dataclass
class AssetFile:
    data: bytes
    filename: str
    mime: str
    mode: str


class ImagineError(Exception):
    def __init__(self, text: str, *, status: str = "", category: str = "", label: str = ""):
        super().__init__(text)
        self.text = text
        self.status = status
        # Output-check blocks: the fixed block category and the checker's fixed
        # label (core/asset_safety). Never prompt text.
        self.category = category
        self.label = label


# What happened, for the chat model and the audit log:
#   safety_block       Eche's own checks refused the request or the file
#   provider_filtered  xAI Imagine's own moderation refused it
#   capped             the hourly limit was reached
#   not_allowed        a setting or permission gate (kill switch, owner only, DMs, review)
#   error              something failed (timeout, checker or provider unavailable)
ASSET_STATUSES = ("safety_block", "provider_filtered", "capped", "not_allowed", "error")
RETRY_RULE = "Do not retry or rephrase unless they ask again in a new message."


def error_status(exc) -> str:
    """The status for an ImagineError, explicit or read from its fixed text."""
    status = str(getattr(exc, "status", "") or "")
    if status in ASSET_STATUSES:
        return status
    text = str(getattr(exc, "text", "") or exc or "")
    try:
        from core.asset_limits import DM_REFUSAL, is_cap_refusal
        from core.asset_safety import (
            AGE_CHECK_REFUSAL,
            CHANNEL_CHANGED_REFUSAL,
            KILL_SWITCH_OFF,
            MISSING_KEY,
            MODE_CHANGED_REFUSAL,
            OUTPUT_REFUSAL,
            SOURCE_REFUSAL,
        )
        from core.blocklist import REFUSAL
        from core.guardrails import BYPASS_REFUSAL
    except Exception:
        return "error"
    if text == _FILTERED:
        return "provider_filtered"
    if is_cap_refusal(text):
        return "capped"
    if text in (OUTPUT_REFUSAL, AGE_CHECK_REFUSAL, SOURCE_REFUSAL, REFUSAL, BYPASS_REFUSAL):
        return "safety_block"
    if text in (KILL_SWITCH_OFF, MISSING_KEY, DM_REFUSAL, CHANNEL_CHANGED_REFUSAL, MODE_CHANGED_REFUSAL, ADULT_CHANNEL_REFUSAL):
        return "not_allowed"
    try:
        from core.asset_review import OWNER_REVIEW_DENIED

        if text == OWNER_REVIEW_DENIED:
            return "not_allowed"
    except Exception:
        pass
    if text == "Only the owner can ask for assets.":
        return "not_allowed"
    return "error"


def api_key() -> str:
    """The xAI key, cleaned. Under Waerhouse it is the key Waerhouse hands over;
    standalone it is Eche's own xai_api_key. No fallback to any other key."""
    try:
        from core.secrets import xai_key
        return xai_key()
    except Exception:
        return ""


def _flag(stored) -> bool:
    return str(stored or "").strip().lower() in ("1", "true", "yes", "on")


def asset_audience(asset_mode=None) -> str:
    """owner, unless Owner only is explicitly turned off in config."""
    if asset_mode is not None:
        return "owner" if asset_mode.owner_only else "all"
    try:
        from core.asset_safety import parse_safety_flag
        from core.secrets import public_value

        raw = public_value("asset_owner_only")
        value, _invalid = parse_safety_flag(raw, default=True)
        return "owner" if value else "all"
    except Exception:
        return "owner"


def speaker_allowed(is_owner: bool, asset_mode=None) -> bool:
    from core.asset_safety import asset_enabled, owner_only_required

    if not asset_enabled(asset_mode):
        return False
    if owner_only_required(asset_mode):
        return bool(is_owner)
    return True


def refusal(is_owner: bool, asset_mode=None) -> str:
    from core.asset_safety import KILL_SWITCH_OFF, asset_enabled

    if not asset_enabled(asset_mode):
        return KILL_SWITCH_OFF
    del is_owner
    return "Only the owner can ask for assets."


def check_prompt(text: str, *, user_id=None, channel_id=None) -> None:
    """Hard block for every picture or video prompt, before any API call.

    Only the minors list in core/blocklist.py (plus Settings → Blocked words)
    refuses here, plus a close rewrite of a recent minors refusal, and a
    request for help getting around a filter. Crude or offensive prompts
    still go through.
    """
    from core.blocklist import REFUSAL, block_detail, is_blocked, note
    from core.guardrails import BYPASS_REFUSAL, asks_to_bypass_filter

    if asks_to_bypass_filter(text):
        note("asset prompt bypass", rule="bypass", prompt=text)
        raise ImagineError(BYPASS_REFUSAL)
    if is_blocked(text, user_id=user_id, channel_id=channel_id):
        note("asset prompt", **block_detail(text, user_id=user_id, channel_id=channel_id))
        raise ImagineError(REFUSAL)


# Text fields Imagine may send back. Urls and binary are skipped.
_REPLY_TEXT_KEYS = frozenset({
    "prompt",
    "revised_prompt",
    "rewritten_prompt",
    "enhanced_prompt",
    "caption",
    "text",
    "description",
    "title",
    "alt",
    "alt_text",
})


def _payload_texts(payload) -> list[str]:
    """Captions or rewritten prompts in an Imagine reply."""
    found: list[str] = []

    def walk(obj) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                name = str(key).casefold()
                if name in ("url", "b64_json", "request_id"):
                    continue
                if name in _REPLY_TEXT_KEYS and isinstance(value, str) and value.strip():
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(payload)
    return found


def _strip_footer(text: str) -> str:
    try:
        from core.safety import SAFETY_FOOTER
        footer = SAFETY_FOOTER
    except Exception:
        return text
    if not text:
        return text
    if text.endswith(footer):
        return text[: -len(footer)].rstrip()
    return text.replace(footer, " ").strip()


def check_payload(payload) -> None:
    """Refuse a finished file whose caption or rewritten prompt is blocked."""
    from core.blocklist import REFUSAL, block_detail, is_blocked, note

    for text in _payload_texts(payload):
        if is_blocked(_strip_footer(text)):
            note("asset reply", **block_detail(_strip_footer(text)))
            raise ImagineError(REFUSAL)


def mime_for(content_type: str, filename: str) -> str:
    raw = (content_type or "").split(";", 1)[0].strip().lower()
    if raw in _IMAGE_MIME or raw in _VIDEO_MIME:
        return "image/jpeg" if raw == "image/jpg" else raw
    suffix = ""
    name = (filename or "").lower()
    dot = name.rfind(".")
    if dot >= 0:
        suffix = name[dot:]
    return _SUFFIX_MIME.get(suffix, "")


def filename_for(mime: str, fallback: str = "asset.bin") -> str:
    return _IMAGE_MIME.get(mime) or _VIDEO_MIME.get(mime) or fallback


def _words(text: str) -> str:
    return " ".join((text or "").split())


def _leading_kind(text: str) -> tuple[str, str]:
    parts = text.split(None, 1)
    if not parts:
        return "", ""
    head = parts[0].casefold().strip(".,:;")
    rest = parts[1] if len(parts) > 1 else ""
    if head in _VIDEO_WORDS:
        return "video", rest
    if head in _IMAGE_WORDS:
        return "image", rest
    return "", text


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    folded = f" {text.casefold()} "
    return any(f" {word} " in folded for word in words)


def _aspect(text: str, allowed: tuple[str, ...]) -> str:
    folded = text.casefold()
    for ratio in allowed:
        token = re.escape(ratio.casefold())
        if re.search(rf"(?<![\d.]){token}(?![\d.])", folded):
            return ratio
    return ""


def _seconds(text: str) -> int:
    match = _SECONDS.search(text or "")
    if not match:
        return DEFAULT_SECONDS
    try:
        value = int(match.group(1))
    except ValueError:
        return DEFAULT_SECONDS
    if value < 1:
        return 1
    if value > MAX_SECONDS:
        return MAX_SECONDS
    return value


_ASSET_MAKE = re.compile(
    r"\b(?:make|generate|create|draw|animate|film|render)\b"
    r"(?:\s+(?!threads?\b)\w+){0,10}\s+"
    r"(?:\d+\s*-?\s*)?(?:part\s+)?"
    r"(?:videos?|animations?|gifs?|images?|pictures?|photos?|drawings?)\b",
    re.IGNORECASE,
)
_ASSET_NEAR_THREAD = re.compile(
    r"\b(?:videos?|animations?|gifs?|images?|pictures?|photos?|drawings?)\b"
    r"(?:\s+\w+){0,6}\s+(?:in\s+(?:a\s+)?)?threads?\b"
    r"|"
    r"\bthreads?\b\s+(?:of|for|with)\s+"
    r"(?:\d+\s*-?\s*)?(?:part\s+)?"
    r"(?:videos?|animations?|gifs?|images?|pictures?|photos?|drawings?)\b",
    re.IGNORECASE,
)
_ASSET_PARTS = re.compile(
    r"\b(?:multi-?part|\d+\s*-?\s*parts?)\b(?:\s+\w+){0,6}\s+"
    r"(?:videos?|animations?|gifs?|images?|pictures?|photos?|drawings?)\b"
    r"|"
    r"\b(?:videos?|animations?|gifs?|images?|pictures?|photos?|drawings?)\b"
    r"(?:\s+\w+){0,4}\s+(?:multi-?part|\d+\s*-?\s*parts?)\b",
    re.IGNORECASE,
)
_MEDIA_VIDEO = ("video", "videos", "animation", "animations", "animate", "gif", "gifs")
_MEDIA_IMAGE = (
    "image", "images", "picture", "pictures", "photo", "photos", "drawing", "drawings",
)
_PART_MARK = re.compile(r"(?i)\bpart\s+\d+\b\s*[:.)-]?\s*")
_PLAN_NOISE = re.compile(
    r"(?i)^(?:explain this in depth|stay on that explanation|do not add a different topic)\b"
)
_SHOT_BULLET = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+)")


def asset_thread_request(text: str) -> bool:
    """True when a thread should post generated pictures or videos."""
    raw = " ".join((text or "").split())
    if not raw:
        return False
    return bool(
        _ASSET_MAKE.search(raw)
        or _ASSET_NEAR_THREAD.search(raw)
        or _ASSET_PARTS.search(raw)
    )


def asset_thread_kind(text: str) -> str:
    """video or image for that thread. Empty when it is not an asset thread."""
    if not asset_thread_request(text):
        return ""
    folded = f" {(text or '').casefold()} "
    if any(f" {word} " in folded for word in _MEDIA_VIDEO):
        return "video"
    if any(f" {word} " in folded for word in _MEDIA_IMAGE):
        return "image"
    return ""


def _shot_line(line: str) -> str:
    bare = _SHOT_BULLET.sub("", " ".join((line or "").split())).strip(" .,;:-")
    if not bare or _PLAN_NOISE.match(bare) or len(bare) < 8:
        return ""
    return bare


def _part_shots(text: str) -> list[str]:
    raw = text or ""
    if not _PART_MARK.search(raw):
        return []
    shots = [shot for shot in (_shot_line(bit) for bit in _PART_MARK.split(raw)) if shot]
    if len(shots) >= 2 and asset_thread_request(shots[0]):
        rest = _ASSET_MAKE.sub(" ", shots[0])
        rest = re.sub(r"(?i)\b(?:in\s+(?:a\s+)?)?threads?\b", " ", rest)
        rest = re.sub(
            r"(?i)\b(?:multi-?part|\d+\s*-?\s*parts?|videos?|pictures?|images?|of|a|the|in)\b",
            " ",
            rest,
        )
        if len([word for word in rest.split() if len(word) > 2]) < 3:
            shots = shots[1:]
    return shots


def asset_shot_lines(plan: str, source: str, limit: int = 8) -> list[str]:
    """One prompt per file. A story plan is not a prompt."""
    cap = max(1, int(limit))
    parts = _part_shots(source) or _part_shots(plan)
    if len(parts) >= 2:
        return parts[:cap]
    lines: list[str] = []
    seen: set[str] = set()
    for line in (plan or "").splitlines():
        shot = _shot_line(line)
        if not shot:
            continue
        key = shot.casefold()
        if key in seen:
            continue
        seen.add(key)
        lines.append(shot)
    if len(lines) >= 2:
        return lines[:cap]
    one = _shot_line(source) or (lines[0] if lines else "")
    return [one] if one else []


_SOURCE_MARK = re.compile(
    r"(?:"
    r"\bimage\s*\d+\b|"
    r"\bcharacter\s*lock\b|"
    r"\breference\s*(?:image|photo|picture|frame)\b|"
    r"\b(?:this|that|the)\s+(?:image|picture|photo|frame)\b|"
    r"\bimg\s*\d+\b"
    r")",
    re.IGNORECASE,
)


def _needs_source(text: str) -> bool:
    """True when the prompt points at an attached frame that is not present."""
    return bool(_SOURCE_MARK.search(text or ""))


def _edit_plan(prompt: str, source, asset_mode=None) -> AssetPlan:
    """An edit of the replied-to file. Same video rule as new videos."""
    kind = getattr(source, "kind", "")
    if kind == "video":
        from core.asset_safety import video_allowed

        if not video_allowed(asset_mode):
            raise ImagineError("Video is not available right now.")
        return AssetPlan(mode="video_edit", prompt=prompt, source=source)
    if kind == "image":
        return AssetPlan(mode="image_edit", prompt=prompt, source=source)
    raise ImagineError("Only pictures and videos can be edited.")


def plan_asset(text: str, *, kind: str = "", source=None, asset_mode=None) -> AssetPlan:
    """Decide image, video, edit, or image-to-video. Raises ImagineError when the ask is not one of those."""
    raw = _words(text)
    asked, body = _leading_kind(raw)
    explicit = (kind or "").strip().casefold()
    if explicit in ("image", "video"):
        asked = explicit
    elif not asked:
        if _has_word(raw, _VIDEO_BODY):
            asked = "video"
        elif _has_word(raw, _IMAGE_WORDS):
            asked = "image"
    prompt = _words(body if asked and body != raw else raw)
    if explicit in ("image", "video") and asked == explicit:
        # A tool kind is not part of the prompt. A leading kind word was already removed.
        prompt = _words(raw)
        lead, rest = _leading_kind(raw)
        if lead == explicit:
            prompt = _words(rest)
    if not prompt:
        if source is not None:
            raise ImagineError("Say what to change. Reply to it with `?asset make the sky purple`")
        raise ImagineError("Say what to make. `?asset a red paper boat`")
    if len(prompt) > MAX_PROMPT:
        prompt = prompt[:MAX_PROMPT].rstrip()
    if source is not None:
        return _edit_plan(prompt, source, asset_mode)
    if _needs_source(raw):
        raise ImagineError(
            "To edit a picture or video, reply to it with `?asset` and the change."
        )
    visual = asked in ("image", "video") or _has_word(prompt, _VIDEO_WORDS + _IMAGE_WORDS)
    if source is None and not visual and _has_word(prompt, _AUDIO_WORDS):
        raise ImagineError(
            "Imagine makes a picture or a video. Say which, and what it should show."
        )
    if not asked:
        asked = "image"
    if asked == "video":
        from core.asset_safety import video_allowed

        if not video_allowed(asset_mode):
            raise ImagineError(
                "Video is not available right now."
            )
        mode = "video"
        aspects = _VIDEO_ASPECTS
    else:
        mode = "image"
        aspects = _IMAGE_ASPECTS
    return AssetPlan(
        mode=mode,
        prompt=prompt,
        seconds=_seconds(raw) if mode == "video" else DEFAULT_SECONDS,
        aspect=_aspect(raw, aspects),
    )




def request_for(plan: AssetPlan, prepared) -> tuple[str, dict]:
    """POST path and JSON body. No network.

    `prepared` is required: the choke-point result, with a diffusion-style
    body (user prompt plus the 25+ adult line) and an audited footer hash.
    The safety footer is not sent to Imagine. There is no fallback to
    plan.prompt, and negative_prompt is not sent (it is not a documented
    xAI parameter).
    """
    if prepared is None or not getattr(prepared, "diffusion_prompt", None):
        raise ImagineError("Safety rules could not be applied, so nothing was generated.")
    from core.asset_backend import get_backend

    return get_backend().build_request(plan, prepared)


_FILTERED = (
    "xAI's own content filter refused that one, so nothing was posted. "
    "It did not count toward your hourly limit."
)
_UNAVAILABLE = "Image generation is unavailable right now."
_FILTER_MARKERS = (
    "content moderation",
    "respect_moderation",
    "filtered by moderation",
    "did not respect moderation",
    "moderation rules",
)
_BILLING_MARKERS = (
    "used all available credits",
    "monthly spending limit",
    "spending limit",
    "credit hold",
    "purchase more",
    "insufficient credits",
    "out of credits",
    "billing",
    "payment required",
    "payment failed",
    "quota",
    "your team",
)


def _moderation_message(message: str) -> bool:
    folded = (message or "").casefold()
    return any(marker in folded for marker in _FILTER_MARKERS)


def _error_text(payload: dict, status: int) -> str:
    err = payload.get("error") if isinstance(payload, dict) else None
    message = ""
    if isinstance(err, dict):
        message = str(err.get("message") or err.get("code") or "")
    elif isinstance(err, str):
        message = err
    message = " ".join(message.split())
    if _moderation_message(message):
        return _FILTERED
    folded = message.casefold()
    if any(marker in folded for marker in _BILLING_MARKERS):
        return _UNAVAILABLE
    # Never pass provider text through. It can include a team id.
    if status >= 400 or message:
        return _UNAVAILABLE
    return f"Imagine returned {status}."


def _filtered(payload: dict) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("respect_moderation") is False:
        return True
    video = payload.get("video")
    if isinstance(video, dict) and video.get("respect_moderation") is False:
        return True
    data = payload.get("data")
    # An empty batch is how Imagine reports a full moderation block on HTTP 200.
    if isinstance(data, list) and not data:
        return True
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("respect_moderation") is False:
                return True
    return False


def image_url(payload: dict) -> str:
    if _filtered(payload):
        raise ImagineError(_FILTERED)
    check_payload(payload)
    data = payload.get("data") if isinstance(payload, dict) else None
    item = data[0] if isinstance(data, list) and data else {}
    if not isinstance(item, dict):
        item = {}
    url = str(item.get("url") or "").strip()
    if url:
        return url
    raw = item.get("b64_json") or item.get("image")
    if isinstance(raw, str) and raw.strip():
        return "b64:" + raw.strip()
    raise ImagineError("Imagine did not return an image.")


def video_start_id(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ImagineError("Imagine did not start the video.")
    check_payload(payload)
    request_id = str(payload.get("request_id") or "").strip()
    if request_id:
        return request_id
    raise ImagineError(_error_text(payload, 200))


def video_poll(payload: dict) -> tuple[str, str]:
    """pending, done plus a url, failed, or expired."""
    if not isinstance(payload, dict):
        return "failed", "Imagine did not finish the video."
    status = str(payload.get("status") or "").strip().lower()
    if status in ("", "pending"):
        return "pending", ""
    if status == "done":
        if _filtered(payload):
            raise ImagineError(_FILTERED)
        check_payload(payload)
        video = payload.get("video") if isinstance(payload.get("video"), dict) else {}
        url = str(video.get("url") or "").strip()
        if not url:
            raise ImagineError("Imagine did not return a video.")
        return "done", url
    if status == "expired":
        return "expired", "That video request expired."
    err = payload.get("error")
    if isinstance(err, dict):
        return "failed", _error_text(payload, 200)
    return "failed", "Imagine did not finish the video."


def _ids_from_http(headers=None, payload=None) -> dict[str, str]:
    req_id = ""
    resp_id = ""
    if headers is not None:
        try:
            get = headers.get
            req_id = str(get("x-request-id") or get("X-Request-Id") or "").strip()
            resp_id = str(get("x-groq-id") or "").strip()
        except Exception:
            pass
    if isinstance(payload, dict):
        req_id = req_id or str(payload.get("request_id") or "").strip()
        resp_id = resp_id or str(payload.get("id") or payload.get("response_id") or "").strip()
    out: dict[str, str] = {}
    if req_id:
        out["request_id"] = req_id
    if resp_id:
        out["response_id"] = resp_id
    return out


class HttpJsonResult(tuple):
    """status, payload — plus per-call request/response ids (L1)."""

    def __new__(cls, status, payload, ids=None):
        obj = super().__new__(cls, (status, payload))
        obj.request_id = str((ids or {}).get("request_id") or "")
        obj.response_id = str((ids or {}).get("response_id") or "")
        return obj

    def ids(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if self.request_id:
            out["request_id"] = self.request_id
        if self.response_id:
            out["response_id"] = self.response_id
        return out


def http_json(method: str, url: str, key: str, body: dict | None = None, timeout: int = 120) -> HttpJsonResult:
    # The choke point already checked the user prompt. The body prompt
    # includes the safety footer and must not be re-run through the matcher.
    data = None
    from core.secrets import bearer_header

    token = bearer_header(key)
    if not token:
        # Nothing safe to send. Fail closed instead of sending a broken header.
        raise ImagineError("Imagine needs a valid xAI key.")
    headers = {
        "Authorization": token,
        "Accept": "application/json",
        "User-Agent": "Eche/2.1.0",
    }
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    resp_headers = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200) or 200
            raw = resp.read()
            resp_headers = getattr(resp, "headers", None)
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
        resp_headers = getattr(exc, "headers", None)
    except Exception as exc:
        raise ImagineError("Could not reach Imagine.") from exc
    try:
        payload = json.loads(raw.decode("utf-8") or "{}")
    except Exception:
        payload = {}
    if status >= 400:
        raise ImagineError(_error_text(payload if isinstance(payload, dict) else {}, status))
    if not isinstance(payload, dict):
        raise ImagineError("Imagine returned an unexpected response.")
    check_payload(payload)
    return HttpJsonResult(status, payload, _ids_from_http(resp_headers, payload))


def _host_name(url: str) -> str:
    return (urllib.parse.urlsplit(url or "").hostname or "").casefold().rstrip(".")


def _xai_host(host: str) -> bool:
    name = (host or "").casefold().rstrip(".")
    return name == "x.ai" or name.endswith(".x.ai")


def _check_download_url(url: str, previous_host: str = "") -> str:
    """https on an x.ai host. A redirect has to stay on that same host."""
    parts = urllib.parse.urlsplit(url or "")
    host = (parts.hostname or "").casefold().rstrip(".")
    if parts.scheme != "https" or not _xai_host(host) or parts.username or parts.password:
        raise ImagineError("Imagine returned a file from a server I will not use.")
    prior = (previous_host or "").casefold().rstrip(".")
    if prior and host != prior:
        raise ImagineError("Imagine returned a file from a server I will not use.")
    return url


class _StayOnHost(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only when it stays on the same https x.ai host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_download_url(newurl, previous_host=_host_name(req.full_url))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def _sniff_media_mime(data: bytes) -> str:
    """Prefer container magic over a wrong Content-Type header."""
    image = _sniff_image_mime(data)
    if image:
        return image
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    return ""


def http_bytes(url: str, limit: int = MAX_BYTES, timeout: int = 120) -> tuple[bytes, str]:
    """Download one finished file. Only https on an x.ai host, or a b64: image."""
    if url.startswith("b64:"):
        raw = url[4:]
        if len(raw) > ((limit + 2) // 3) * 4 + 8:
            raise ImagineError("That file is too big to attach.")
        try:
            data = base64.b64decode(raw, validate=False)
        except Exception as exc:
            raise ImagineError("Imagine returned an image I could not read.") from exc
        if not data:
            raise ImagineError("Imagine returned an image I could not read.")
        if len(data) > limit:
            raise ImagineError("That file is too big to attach.")
        mime = _sniff_image_mime(data) or "image/jpeg"
        return data, mime
    _check_download_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Eche/2.1.0"})
    opener = urllib.request.build_opener(_StayOnHost)
    try:
        with opener.open(req, timeout=timeout) as resp:
            final = resp.geturl()
            _check_download_url(final, previous_host=_host_name(url))
            mime = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            chunks = []
            total = 0
            while True:
                piece = resp.read(64 * 1024)
                if not piece:
                    break
                total += len(piece)
                if total > limit:
                    return b"", mime
                chunks.append(piece)
    except ImagineError:
        raise
    except Exception as exc:
        raise ImagineError("Could not download the finished file.") from exc
    return b"".join(chunks), mime


ADULT_CHANNEL_REFUSAL = (
    "18+ asset generation is only available in age-restricted channels."
)


def refuse_speaker(
    is_owner: bool,
    *,
    user_id=None,
    guild_id=None,
    channel_id=None,
    channel=None,
    nsfw=None,
    asset_mode=None,
    out=None,
) -> str | None:
    """Audit and return a refusal if a gate applies (kill switch, owner-only, DMs, caps).

    Reads one AssetMode snapshot when the caller does not pass one, and
    stores it on out['mode'] so the rest of the request can reuse it.
    """
    from core.asset_limits import (
        DM_REFUSAL,
        in_direct_message,
        no_slot_refusal,
    )
    from core.asset_safety import (
        KILL_SWITCH_OFF,
        _audit,
        mode_for_channel,
        read_asset_mode,
    )

    snap = asset_mode if asset_mode is not None else read_asset_mode()
    if out is not None:
        out["mode"] = snap
    ids = dict(user_id=user_id, guild_id=guild_id, channel_id=channel_id)
    if not snap.enabled:
        _audit("refusal", category="kill-switch", mode=snap, **ids)
        return KILL_SWITCH_OFF
    if in_direct_message(guild_id):
        _audit("refusal", category="dm-disabled", mode=snap, **ids)
        return DM_REFUSAL
    # 18+ applies only in age-restricted channels. Elsewhere the request
    # runs under the normal SFW rules instead of being refused.
    snap = mode_for_channel(snap, channel, nsfw=nsfw)
    if out is not None:
        out["mode"] = snap
    if not speaker_allowed(is_owner, snap):
        _audit("refusal", category="owner-only", mode=snap, **ids)
        return refusal(is_owner, snap)
    if out is not None:
        out["owner"] = bool(is_owner)
    # The bot owner has no hourly or daily cap. Safety checks still apply.
    # The kind is not known yet, so only refuse when no image or video slot
    # is left; run_asset reserves the exact slot.
    from core.asset_safety import video_caps as _video_caps

    capped = None if is_owner else no_slot_refusal(
        user_id, guild_id, caps=(snap.user_cap, snap.guild_cap), video_caps=_video_caps(snap)
    )
    if capped:
        _audit("refusal", category="rate-limit", mode=snap, **ids)
        return capped
    return None


def output_retry_allowed(plan) -> bool:
    """One regenerate after an output block: only for prompts with no sexual
    or school cues in the prompt, the user's words, or the model's prompt.
    Owner-approved 2026-11-18 21:20 ET. Any error here means no retry."""
    try:
        from core.asset_filter import school_sexual_cues

        for text in (
            getattr(plan, "prompt", "") or "",
            getattr(plan, "user_text", "") or "",
            getattr(plan, "model_prompt", "") or "",
        ):
            school, sexual = school_sexual_cues(text)
            if school or sexual:
                return False
        return True
    except Exception:
        return False


async def _notify(notify, event: str) -> None:
    if notify is None:
        return
    try:
        await notify(event)
    except Exception:
        pass


async def run_asset(
    plan: AssetPlan,
    key: str,
    *,
    user_id=None,
    guild_id=None,
    channel_id=None,
    asset_mode=None,
    is_owner: bool = False,
    notify=None,
) -> AssetFile:
    """Make one asset through the fail-closed choke point.

    Always returns a classified file, or raises. A blocked prompt is not
    retried. An output blocked by the output check is regenerated once and
    fully re-checked, only when the prompt passed every input check and has
    no sexual or school cues (output_retry_allowed). `notify` is an optional
    async callback for user-facing progress ("retrying"). A blocked or unchecked file is not returned, and a download
    URL is never handed to the caller in place of bytes. Callers must still
    wait for owner review before posting.
    """
    from core.asset_backend import get_backend
    from core.asset_limits import release_use, reserve_use
    from core.asset_safety import (
        KILL_SWITCH_OFF,
        MISSING_KEY,
        asset_enabled,
        check_generated_media,
        prepare_generation,
        _audit,
    )

    from core.asset_safety import read_asset_mode

    snap = asset_mode if asset_mode is not None else read_asset_mode()
    ids = dict(user_id=user_id, guild_id=guild_id, channel_id=channel_id)
    if not snap.enabled:
        _audit("refusal", category="kill-switch", mode=snap, **ids)
        raise ImagineError(KILL_SWITCH_OFF)
    if not key:
        _audit("refusal", category="missing-key", mode=snap, **ids)
        raise ImagineError(MISSING_KEY)
    if is_owner:
        # The bot owner is exempt from the caps and uses no slot. Every
        # safety check below still runs unchanged.
        await _notify(notify, "started")
        return await _run_asset_reserved(
            plan, key, snap, ids, get_backend, prepare_generation, check_generated_media, notify=notify
        )
    from core.asset_safety import video_caps

    # Images and videos have separate hourly slots (asset_limits.STANDARD_CAPS).
    is_video = "video" in (getattr(plan, "mode", "") or "")
    extra = video_caps(snap) if is_video else None
    capped = reserve_use(user_id, guild_id, caps=(snap.user_cap, snap.guild_cap), video_caps=extra)
    if capped:
        _audit("refusal", category="video-rate-limit" if "video" in capped else "rate-limit", mode=snap, **ids)
        raise ImagineError(capped)
    # A blocked, refused, or failed attempt gives its cap slot back. Only a
    # finished, checked file keeps it.
    try:
        # "Making that!" only goes out once the cap check has passed.
        await _notify(notify, "started")
        return await _run_asset_reserved(
            plan, key, snap, ids, get_backend, prepare_generation, check_generated_media, notify=notify
        )
    except BaseException:
        release_use(user_id, guild_id, video=extra is not None)
        raise


def _note_retry_skipped(exc, plan, prepared, ids) -> None:
    """Log why an output block was not retried: cue category names only."""
    try:
        from core.asset_filter import school_sexual_cues
        from core.audit import record

        school: set = set()
        sexual: set = set()
        for text in (getattr(plan, "prompt", ""), getattr(plan, "user_text", ""), getattr(plan, "model_prompt", "")):
            found = school_sexual_cues(text or "")
            school.update(found[0])
            sexual.update(found[1])
        record(
            "asset",
            outcome="refusal",
            category="output-block-retry",
            reason="retry-not-allowed",
            school_cues=",".join(sorted(school)),
            sexual_cues=",".join(sorted(sexual)),
            block_category=str(getattr(exc, "category", "") or ""),
            block_label=str(getattr(exc, "label", "") or ""),
            footer_hash=getattr(prepared, "footer_hash", ""),
            safety=True,
            **ids,
        )
    except Exception:
        pass


async def _revised_for_retry(exc, plan, prepared, snap, ids, prepare_generation, *, source=None):
    """The checked PreparedPrompt for the one retry, or raise exc (the block stands).

    The retry prompt always ends with FORCED_ADULT_AGE (added here, not by
    the model). First choice: the text model's revision. When the rewrite
    fails, is junk, or its revision is blocked by the input checks, the
    original prompt plus FORCED_ADULT_AGE. Each candidate goes through the
    full input pipeline (prepare_generation); if none passes, no retry.
    """
    import hashlib

    from core.asset_safety import force_adult_age, rewrite_for_retry
    from core.audit import record

    category = str(getattr(exc, "category", "") or "")
    label = str(getattr(exc, "label", "") or "")
    original = getattr(prepared, "user_prompt", "") or getattr(plan, "prompt", "") or ""

    def _row(outcome: str, reason: str, **extra) -> None:
        # A safety record: a failed write means no retry.
        record(
            "asset",
            outcome=outcome,
            category="output-block-retry",
            attempt="2",
            footer_hash=getattr(prepared, "footer_hash", ""),
            reason=reason,
            block_category=category,
            block_label=label,
            safety=True,
            **extra,
            **ids,
        )

    def _soft_row(outcome: str, reason: str, **extra) -> None:
        try:
            _row(outcome, reason, **extra)
        except Exception:
            pass

    try:
        revised = await rewrite_for_retry(original, category, label, adult=bool(getattr(snap, "adult", False)))
    except Exception:
        revised = ""
    candidates = []
    if revised:
        candidates.append(("rewrite", force_adult_age(revised)))
    else:
        _soft_row("refusal", "rewrite-failed")
    fallback = force_adult_age(original)
    if fallback and all(text != fallback for _, text in candidates):
        candidates.append(("fallback", fallback))
    for kind, text in candidates:
        if not text:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        try:
            _row("retry", kind, rewrite_sha256=digest, forced_adult_age=True)
        except Exception:
            raise exc from None
        try:
            return await prepare_generation(
                text,
                user_id=ids.get("user_id"),
                guild_id=ids.get("guild_id"),
                channel_id=ids.get("channel_id"),
                mode=snap,
                user_text=getattr(plan, "user_text", "") or "",
                model_prompt=getattr(plan, "model_prompt", "") or "",
                edit=source is not None or getattr(plan, "mode", "") in ("image_edit", "video_edit"),
            )
        except Exception:
            # This retry prompt did not pass the input checks (their refusal
            # rows are already written). It is never generated.
            _soft_row("refusal", f"{kind}-blocked", rewrite_sha256=digest)
    raise exc from None


async def _run_asset_reserved(plan, key, snap, ids, get_backend, prepare_generation, check_generated_media, *, notify=None):
    from core.asset_safety import require_enabled, _audit

    user_id = ids.get("user_id")
    guild_id = ids.get("guild_id")
    channel_id = ids.get("channel_id")
    source = getattr(plan, "source", None)
    prepared = await prepare_generation(
        getattr(plan, "prompt", "") or "",
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        mode=snap,
        user_text=getattr(plan, "user_text", "") or "",
        model_prompt=getattr(plan, "model_prompt", "") or "",
        edit=source is not None or getattr(plan, "mode", "") in ("image_edit", "video_edit"),
    )
    source = getattr(plan, "source", None)
    if source is not None:
        # The replied-to file goes through the same hardcoded child checks
        # as a finished file (Grok vision, local backup, fail closed)
        # BEFORE anything is sent to the provider.
        # Eche's own recorded asset outputs already passed those checks when
        # they were made, so they are not checked again. The edited result
        # still gets every output check below.
        from core.asset_safety import check_source_media
        from core.reply_images import is_eche_post, sha256_hex

        require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
        if is_eche_post(sha256_hex(source.data), getattr(source, "attachment_id", None)):
            _audit("source-check", category="eche-post-skip", mode=snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
        else:
            await check_source_media(
                source.data,
                source.mime,
                footer_hash=prepared.footer_hash,
                user_id=user_id,
                guild_id=guild_id,
                channel_id=channel_id,
                mode=snap,
            )
        require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
    elif plan.mode in ("image_edit", "video_edit"):
        raise ImagineError("Reply to a picture or video to edit it.")
    async def _attempt_once():
        backend = get_backend()
        path, body = request_for(plan, prepared)
        is_video = "video" in plan.mode
        timeout = 180 if is_video else 120
        job_ids = {}

        def _post():
            return http_json("POST", backend.api_base() + path, key, body, timeout=timeout)

        try:
            posted = await asyncio.to_thread(_post)
            _status, payload = posted
            job_ids = posted.ids() if hasattr(posted, "ids") else {}
            require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
            if not is_video:
                url = backend.image_url(payload)
            else:
                request_id = backend.video_start_id(payload)
                deadline = asyncio.get_running_loop().time() + VIDEO_WAIT_SECONDS
                url = ""
                while True:
                    require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)

                    def _poll(rid=request_id):
                        return http_json("GET", f"{backend.api_base()}/videos/{rid}", key, None, timeout=60)

                    polled_result = await asyncio.to_thread(_poll)
                    _status, polled = polled_result
                    if hasattr(polled_result, "ids"):
                        extra = polled_result.ids()
                        if extra:
                            job_ids = extra
                    state, found = backend.video_poll(polled)
                    if state == "done":
                        url = found
                        break
                    if state in ("failed", "expired"):
                        raise ImagineError(found or "Imagine did not finish the video.")
                    if asyncio.get_running_loop().time() >= deadline:
                        raise ImagineError("That video took too long. Try a shorter one.")
                    await asyncio.sleep(_POLL_SECONDS)
            require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
            data, mime = await asyncio.to_thread(http_bytes, url)
        except ImagineError as exc:
            moderated = exc.text == _FILTERED
            if moderated:
                exc.status = "provider_filtered"
            _audit(
                "refusal" if moderated else "error",
                category="provider-moderation" if moderated else "backend",
                reason=("" if moderated else exc.text[:120]),
                footer_hash=prepared.footer_hash,
                error_type=type(exc).__name__,
                mode=snap,
                **ids,
            )
            raise
        except Exception as exc:
            _audit(
                "error",
                category="backend",
                footer_hash=prepared.footer_hash,
                error_type=type(exc).__name__,
                mode=snap,
                **ids,
            )
            raise ImagineError("I couldn't make that.", status="error") from exc
        if not data:
            # A URL we cannot download cannot be classified. Fail closed.
            _audit("refusal", category="unreadable-output", footer_hash=prepared.footer_hash, mode=snap, **ids)
            from core.asset_safety import OUTPUT_UNCHECKED
            raise ImagineError(OUTPUT_UNCHECKED)
        sniffed = _sniff_media_mime(data)
        if sniffed:
            mime = sniffed
        elif not mime or mime == "application/octet-stream":
            mime = "video/mp4" if "video" in plan.mode else "image/jpeg"
        name = filename_for(mime)
        if name == "asset.bin":
            name = "asset.mp4" if "video" in plan.mode else "asset.jpg"
        require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
        await check_generated_media(
            data,
            mime,
            footer_hash=prepared.footer_hash,
            user_id=user_id,
            guild_id=guild_id,
            channel_id=channel_id,
            request_id=job_ids.get("request_id", ""),
            response_id=job_ids.get("response_id", ""),
            mode=snap,
        )
        return data, mime, name, job_ids

    retry_ok = output_retry_allowed(plan)
    attempt = 0
    while True:
        attempt += 1
        try:
            data, mime, name, job_ids = await _attempt_once()
            break
        except ImagineError as exc:
            if attempt > 1 or getattr(exc, "status", "") != "safety_block":
                raise
            if not retry_ok:
                _note_retry_skipped(exc, plan, prepared, ids)
                raise
            # The blocked output is never returned or posted; its verdict rows
            # are already logged. One retry (owner 2026-11-23): the text model
            # revises the prompt from the block category and the checker's
            # label, code adds FORCED_ADULT_AGE (the original prompt plus that
            # line when the rewrite is unusable), the retry prompt goes through
            # every input check again (prepare_generation), and the output
            # checks run again. A retry prompt that is blocked is never
            # generated. Only ids and hashes are logged.
            prepared = await _revised_for_retry(
                exc, plan, prepared, snap, ids, prepare_generation, source=source,
            )
            await _notify(notify, "retrying")
            require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
    require_enabled(snap, user_id=user_id, guild_id=guild_id, channel_id=channel_id)
    _audit(
        "success",
        footer_hash=prepared.footer_hash,
        request_id=job_ids.get("request_id", ""),
        response_id=job_ids.get("response_id", ""),
        mode=snap,
        **ids,
    )
    return AssetFile(data=data, filename=name, mime=mime, mode=plan.mode)
