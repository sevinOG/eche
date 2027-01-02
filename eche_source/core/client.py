# client.py
# Groq path uses the official `groq` SDK (AsyncGroq).
# OpenRouter uses the OpenAI-compatible REST path. Ollama uses its native
# /api/chat so the request can set a small context window.
# Reads provider settings at call time from env (ECHE_PROVIDER, GROQ_*, OLLAMA_*, OPENROUTER_*).

from __future__ import annotations

import os
import re
import json
import asyncio
import contextlib
import contextvars
from dataclasses import dataclass, field
import requests
import aiohttp
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

from core.personality import get_personality_prompt
from core.prompt_text import system_text, tool_catalog

load_dotenv()

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
OLLAMA_API_URL = "http://localhost:11434/v1/chat/completions"

# Recent request text (persona/cards/latest user) for the output check.
_output_context: contextvars.ContextVar[str] = contextvars.ContextVar(
    "eche_output_context", default=""
)
# True while the current request carries pictures. Text-only chat has no
# keyword filter (the safety footer is its guard); the image path keeps its
# checks on.
_request_images: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "eche_request_images", default=False
)
# Image parts (by data URL) that already passed the hardcoded image checks:
# replied-to pictures cleared by core/reply_images. They do not put the
# request on the image path, so the reply text gets no text filter.
_precleared_images: contextvars.ContextVar[frozenset] = contextvars.ContextVar(
    "eche_precleared_images", default=frozenset()
)


_MEDIA_PART_TYPES = ("image_url", "video_url", "input_audio")


def _part_url(part) -> str:
    if not isinstance(part, dict):
        return ""
    for key in ("image_url", "video_url"):
        url = part.get(key)
        if url is not None:
            if isinstance(url, dict):
                url = url.get("url")
            return str(url or "")
    audio = part.get("input_audio")
    if isinstance(audio, dict) and audio.get("data"):
        fmt = str(audio.get("format") or "wav")
        return f"input_audio:{fmt}:{str(audio.get('data'))[:64]}"
    return ""


def _messages_have_native_media(messages) -> bool:
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("video_url", "input_audio"):
                return True
    return False


def set_precleared_images(parts) -> contextvars.Token:
    """Mark image parts as already checked for this task's chat request."""
    urls = frozenset(u for u in (_part_url(p) for p in parts or []) if u)
    return _precleared_images.set(urls)


def reset_precleared_images(token) -> None:
    try:
        _precleared_images.reset(token)
    except Exception:
        _precleared_images.set(frozenset())


def _unchecked_images(prepared) -> list:
    """Image parts that still need the image path (all but pre-cleared ones)."""
    from core.classifier import extract_images

    cleared = _precleared_images.get(frozenset())
    return [p for p in extract_images(prepared) if not (cleared and _part_url(p) in cleared)]

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MODEL = "qwen/qwen3.8-27b"
DEFAULT_OLLAMA_MODEL = "llama3"
# Free router. A paid model id from openrouter.ai/models can replace it.
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_GEMINI_MODEL = "gemini-helium"
# A Discord turn fits here. The Modelfile window is much larger and slow to load.
# Settings → Provider & Model can move it (chat_ctx). Error-path fallback
# only; the live default is core.ollama_thinking.DEFAULT_NUM_CTX.
_OLLAMA_NUM_CTX = 4096
# Thinking tokens share the reply cap. Leave the answer room beside them.
# Settings → Provider & Model can move it (reasoning_budget).
_THINK_ROOM = 1024


def _ollama_num_ctx() -> int:
    try:
        from core.ollama_thinking import num_ctx
        return num_ctx()
    except Exception:
        return _OLLAMA_NUM_CTX


def _think_room() -> int:
    try:
        from core.ollama_thinking import think_budget
        return think_budget()
    except Exception:
        return _THINK_ROOM

# Legacy alias
API_URL = GROQ_API_URL

# Discord rejects a message at 2000 characters. Sends stay under this.
# Longer replies are split across messages by discord_chunks; nothing is dropped.
REPLY_MAX_CHARS = 1900
# One completion token can be several characters. Budgets use this so one
# Discord message stays under REPLY_MAX_CHARS; extra text continues in the next.
CHARS_PER_TOKEN = 6
# Channel reply: enough for a complete answer. A longer reply is split across
# Discord messages. 1024 tokens is about three or four messages.
CHAT_COMPLETION_TOKENS = 1024
# The old factory default. A saved 64 is treated as unset so existing
# installs pick up the new budget instead of cutting mid-sentence.
LEGACY_CHAT_COMPLETION_TOKENS = 64
# One thread post. Further posts are separate completions, each under the same cap.
THREAD_COMPLETION_TOKENS = max(16, REPLY_MAX_CHARS // CHARS_PER_TOKEN)
# Settings can move either budget. These are the edges of that control.
COMPLETION_TOKEN_MIN = 16
COMPLETION_TOKEN_MAX = 8192
_TOKEN_CACHE: dict = {}


def clamp_completion_tokens(raw, default: int) -> int:
    """A settings value inside the output-token range. Blank or junk stays at default."""
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return int(default)
    if value < COMPLETION_TOKEN_MIN:
        return COMPLETION_TOKEN_MIN
    if value > COMPLETION_TOKEN_MAX:
        return COMPLETION_TOKEN_MAX
    return value


def _completion_setting(key: str, env_name: str, default: int) -> int:
    """Saved output budget. The settings file wins over the env copied at launch."""
    path = ""
    stamp = None
    try:
        from core.paths import user_dir
        from core.secrets import settings_path

        path = settings_path(user_dir())
        stamp = os.path.getmtime(path) if os.path.isfile(path) else None
    except Exception:
        path = ""
        stamp = None
    env_raw = (os.environ.get(env_name) or "").strip()
    cache_key = (path, stamp, env_raw)
    cached = _TOKEN_CACHE.get(key)
    if cached is None or cached[0] != cache_key:
        raw = ""
        if path:
            try:
                from core.paths import user_dir
                from core.secrets import public_value

                raw = public_value(key, user_dir())
            except Exception:
                raw = ""
        if not raw:
            raw = env_raw
        value = default if not raw else clamp_completion_tokens(raw, default)
        _TOKEN_CACHE[key] = (cache_key, value)
        cached = _TOKEN_CACHE[key]
    return cached[1]


def channel_completion_tokens() -> int:
    """Tokens for one channel reply. Settings → Provider & Model, else 1024.

    A stored 64 (the old factory default) is treated as unset so existing
    installs no longer stop mid-sentence.
    """
    value = _completion_setting(
        "channel_completion_tokens",
        "ECHE_CHANNEL_TOKENS",
        CHAT_COMPLETION_TOKENS,
    )
    if value == LEGACY_CHAT_COMPLETION_TOKENS:
        return CHAT_COMPLETION_TOKENS
    return value


def thread_completion_tokens() -> int:
    """Tokens for one thread post. Settings → Provider & Model, else 316."""
    return _completion_setting(
        "thread_completion_tokens",
        "ECHE_THREAD_TOKENS",
        THREAD_COMPLETION_TOKENS,
    )


# Desktop chat is not a Discord message. It gets at least this many tokens,
# still never more than a quarter of the chat window.
LOCAL_COMPLETION_TOKENS = 512
LOCAL_CHAT_USER = "local"
TRACE_ONLY_NOTE = "(The model only returned a thinking trace, no reply.)"
_TRACE_SHOW_CHARS = 1500


def local_completion_tokens() -> int:
    """Tokens for one desktop chat reply. Not the Discord channel cap."""
    from core.ctx_budget import clamp_reply_tokens

    want = max(LOCAL_COMPLETION_TOKENS, thread_completion_tokens())
    return clamp_reply_tokens(want)


def _is_local_chat(user_id) -> bool:
    return str(user_id if user_id is not None else "").strip() == LOCAL_CHAT_USER


def _trace_only_reply(trace: str) -> str:
    """Desktop chat only: say the model only thought, and show that trace."""
    body = " ".join(str(trace or "").split())
    if len(body) > _TRACE_SHOW_CHARS:
        body = body[: _TRACE_SHOW_CHARS - 3].rstrip() + "..."
    return f"{TRACE_ONLY_NOTE} {body}".strip()


def tokens_for(char_budget: int) -> int:
    """Completion tokens that stay under char_budget at CHARS_PER_TOKEN."""
    return max(16, int(char_budget) // CHARS_PER_TOKEN)


def discord_chunks(text: str, limit: int | None = None) -> list[str]:
    """Split text into Discord messages.

    Each piece stays under the limit. Breaks prefer a paragraph, then a line,
    then the end of a sentence, then a space. Nothing is dropped.
    """
    if limit is None:
        limit = REPLY_MAX_CHARS
    rest = (text or "").strip()
    if not rest:
        return []
    if limit < 1:
        limit = REPLY_MAX_CHARS
    pieces: list[str] = []
    while rest:
        if len(rest) <= limit:
            pieces.append(rest)
            break
        window = rest[:limit]
        cut = 0
        for sep in ("\n\n", "\n", ". ", "! ", "? ", " "):
            idx = window.rfind(sep)
            if idx >= limit // 5:
                cut = idx + len(sep)
                break
        if cut <= 0:
            cut = limit
        piece = rest[:cut].strip()
        rest = rest[cut:].strip()
        if piece:
            pieces.append(piece)
    return pieces


_SENTENCE_END = re.compile(r"[.!?…]+(?:[\"')\]]+)?")
# Three dots, or the ellipsis character, are a trailing-off tail.
_ELLIPSIS_TAIL = re.compile(r"(?:\.{3,}|…+)(?:[\"')\]]+)?$")


def reply_was_cut(reason: str) -> bool:
    """True when the provider stopped because the token cap was hit."""
    return (reason or "").strip().lower() in {"length", "max_tokens"}


def _is_ellipsis_mark(token: str) -> bool:
    core = re.sub(r"[\"')\]]+$", "", token or "")
    if "…" in core:
        return True
    return bool(re.fullmatch(r"\.{3,}", core))


def complete_sentences(text: str) -> str:
    """Text through the last finished sentence. A cut tail is left off.

    A trailing ellipsis is not a finished ending. A reply the model chose
    to stop is not passed here, so a short line with no period stays.
    """
    body = (text or "").strip()
    if not body or not re.search(r"\w", body):
        return ""
    if _ELLIPSIS_TAIL.search(body):
        body = _ELLIPSIS_TAIL.sub("", body).rstrip()
        if not body or not re.search(r"\w", body):
            return ""
    if re.search(r"[.!?](?:[\"')\]]+)?$", body):
        return body
    last = None
    for match in _SENTENCE_END.finditer(body):
        if _is_ellipsis_mark(match.group(0)):
            continue
        last = match
    if last is None:
        return ""
    return body[: last.end()].strip()


def last_sentence(text: str) -> str:
    body = (text or "").strip()
    if not body:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", body)
    return (parts[-1] if parts else body).strip()


def tool_use_note(tools: list | None = None) -> str:
    """Channel tool slot. The date and the work stay on the user turn."""
    return tool_catalog(tools)


# Posted as the tool result when web search (core/tools_web_search) does not
# produce an answer. The second completion still answers the person. These
# lines are not a search.
LOOKUP_NO_KEY = "Web search is off — add a Gemini API key in Settings → Web search."
LOOKUP_BAD_KEY = "The Gemini key was rejected. Check it in Settings → Web search."
LOOKUP_NO_GROUNDING = (
    "This Gemini key can't use Google Search grounding. Switch the search provider to "
    "Grok in Settings → Web search."
)
LOOKUP_QUOTA = "Web search is out of quota for today."
LOOKUP_QUOTA_FREE_ZERO = (
    "Web search isn't available on this Gemini key's free tier (limit 0). Turn on "
    "billing for the key's Google Cloud project."
)
LOOKUP_QUOTA_FREE = (
    "Web search hit the Gemini free-tier limit for today. Turn on billing for the "
    "key's project to raise it."
)
LOOKUP_QUOTA_RATE = "Web search is busy (Gemini rate limit). Try again in a minute."
LOOKUP_MODEL = "The web search model isn't available right now."
LOOKUP_UNREACHABLE = "I couldn't reach Google search."
LOOKUP_REFUSED = "Google search didn't answer that one."
# Grok provider (core/search_grok): the xAI key is the picture-command key.
LOOKUP_NO_XAI_KEY = "Web search is off — add the xAI API key in Settings."
LOOKUP_XAI_BAD_KEY = "The xAI key was rejected. Check it in Settings."
LOOKUP_XAI_CREDITS = "Web search is off until the xAI account has credits."
LOOKUP_XAI_RATE = "Web search is busy (xAI rate limit). Try again in a minute."
LOOKUP_XAI_UNREACHABLE = "I couldn't reach Grok search."
LOOKUP_XAI_REFUSED = "Grok search didn't answer that one."
_LOOKUP_FAILED = (
    LOOKUP_NO_KEY,
    LOOKUP_BAD_KEY,
    LOOKUP_NO_GROUNDING,
    LOOKUP_QUOTA,
    LOOKUP_QUOTA_FREE_ZERO,
    LOOKUP_QUOTA_FREE,
    LOOKUP_QUOTA_RATE,
    LOOKUP_MODEL,
    LOOKUP_UNREACHABLE,
    LOOKUP_REFUSED,
    LOOKUP_NO_XAI_KEY,
    LOOKUP_XAI_BAD_KEY,
    LOOKUP_XAI_CREDITS,
    LOOKUP_XAI_RATE,
    LOOKUP_XAI_UNREACHABLE,
    LOOKUP_XAI_REFUSED,
    # Older lines that may still sit in memory.
    "This Gemini key can't use Google Search grounding. Turn on billing for the key's "
    "project, or pick a supported model in Settings → Web search.",
    "The web search model isn't available. Check the model in Settings → Web search.",
    "DuckDuckGo blocked that lookup.",
    "I couldn't reach DuckDuckGo.",
)


def lookup_failed(notes: str) -> bool:
    """True when the lookup produced a status line instead of notes."""
    return (notes or "").strip() in _LOOKUP_FAILED


def lookup_prompt(prompt: str, notes: str) -> str:
    """Same turn again, with the lookup notes appended. The reply is the chat answer."""
    source = (notes or "").strip() or "(no notes)"
    if len(source) > 1500:
        source = source[:1499].rstrip() + "…"
    base = (prompt or "").strip()
    if lookup_failed(source):
        return (
            f"{base}\n\n"
            f"Lookup notes:\n{source}\n\n"
            "The lookup did not go through. "
            "Answer the most recent message from what you already know. "
            "Say that the lookup did not go through. "
            "Do not invent search results, scores, dates, or news."
        )
    return (
        f"{base}\n\n"
        f"Lookup notes:\n{source}\n\n"
        "Send the finished answer to the most recent message from these notes. "
        "If the notes do not contain the answer, say you could not find it."
    )

# If reply contains these, treat as leaked CoT / instructions
_LEAK_MARKERS = (
    "Self-Correction",
    "I'll generate",
    "I will generate",
    "Maintain Eche's persona",
    "OUTPUT FORMAT",
    "RESPONSE RULES",
    "under 1000 chars",
    "Determine Eche's Response Strategy",
    "Refinement during thought",
    "<thoughts>",
    "</thoughts>",
)

_DEPRECATED_MODELS = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama-4-scout",
)


# ---------------------------------------------------------------------------
# Runtime config
# ---------------------------------------------------------------------------
def _provider_backend() -> str:
    raw = (
        os.getenv("ECHE_PROVIDER")
        or os.getenv("PROVIDER_BACKEND")
        or "cloud"
    ).strip().lower()
    if raw in ("ollama", "local", "localhost"):
        return "ollama"
    if raw in ("openrouter", "open-router"):
        return "openrouter"
    if raw in ("xai", "grok"):
        return "xai"
    if raw == "meta":
        return "meta"
    if raw in ("gemini", "google", "google-gemini"):
        return "gemini"
    if raw in ("llamacpp", "llama.cpp", "llama-cpp"):
        return "llamacpp"
    return "cloud"


def _provider_label() -> str:
    backend = _provider_backend()
    if backend == "ollama":
        return "Ollama (local)"
    if backend == "openrouter":
        return "OpenRouter"
    if backend == "xai":
        return "xAI"
    if backend == "meta":
        return "Meta"
    if backend == "gemini":
        return "Gemini"
    if backend == "llamacpp":
        return "llama.cpp (local)"
    return "Groq (cloud)"


def _api_url() -> str:
    backend = _provider_backend()
    if backend == "ollama":
        custom = (os.getenv("OLLAMA_API_URL") or "").strip()
        return custom or OLLAMA_API_URL
    if backend == "openrouter":
        custom = (os.getenv("OPENROUTER_API_URL") or "").strip()
        return custom or OPENROUTER_API_URL
    if backend == "xai":
        from core.providers.registry import base_for
        return base_for("xai").rstrip("/") + "/chat/completions"
    if backend == "meta":
        from core.providers.registry import base_for
        base = base_for("meta", os.getenv("META_API_URL") or "")
        return (base or "https://api.meta.ai/v1").rstrip("/") + "/chat/completions"
    if backend == "gemini":
        from core.providers.registry import base_for
        return base_for("gemini").rstrip("/") + "/chat/completions"
    if backend == "llamacpp":
        from core.providers.llamacpp import host_chat_url
        return host_chat_url()
    custom = (os.getenv("GROQ_API_URL") or "").strip()
    return custom or GROQ_API_URL


def _api_key() -> str:
    backend = _provider_backend()
    if backend == "openrouter":
        return (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if backend in ("xai", "meta", "gemini", "llamacpp"):
        from core.providers.registry import key_for
        return key_for(backend)
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if backend == "ollama":
        return key or "ollama"
    return key


def _needs_key(backend: str | None = None) -> bool:
    """True when this backend cannot chat without a key. llama.cpp and Ollama do not."""
    name = backend if backend is not None else _provider_backend()
    return name not in ("ollama", "llamacpp")


def _model_must_be_saved(backend: str | None = None) -> bool:
    name = backend if backend is not None else _provider_backend()
    return name in ("xai", "meta", "llamacpp")


def _no_model_text() -> str:
    return (
        f"No model is chosen for {_provider_label()}. "
        "Pick one in Settings -> Provider & Model."
    )


def _no_model_result(payload: dict | None) -> dict | None:
    if not _model_must_be_saved():
        return None
    model = str((payload or {}).get("model") or "").strip()
    if model:
        return None
    return {"error": _no_model_text()}


def _redact_secrets(text: str) -> str:
    raw = str(text or "")
    secrets: list[str] = []
    try:
        key = _api_key()
    except Exception:
        key = ""
    if key and key != "ollama":
        secrets.append(key)
    for env_name in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "META_API_KEY", "GEMINI_API_KEY", "ECHE_RUNTIME_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            secrets.append(val)
    for secret in secrets:
        if len(secret) >= 8 and secret in raw:
            raw = raw.replace(secret, "[redacted]")
    return raw


def _model_is_unset(raw: str) -> bool:
    low = (raw or "").strip().lower()
    if not low:
        return True
    if low in {d.lower() for d in _DEPRECATED_MODELS}:
        return True
    return any(d in low for d in _DEPRECATED_MODELS)


def _model() -> str:
    raw = (os.getenv("GROQ_MODEL") or "").strip()
    backend = _provider_backend()
    if backend == "ollama":
        fallback = DEFAULT_OLLAMA_MODEL
    elif backend == "openrouter":
        fallback = DEFAULT_OPENROUTER_MODEL
    elif backend == "gemini":
        fallback = DEFAULT_GEMINI_MODEL
    elif _model_must_be_saved(backend):
        # Blank means nothing is saved. Do not invent a Groq, OpenRouter, or Ollama id.
        fallback = ""
    else:
        fallback = DEFAULT_MODEL
    try:
        from core.media_scan import usable_chat_model
        raw = usable_chat_model(raw, "")
    except Exception:
        pass
    if _model_is_unset(raw):
        return fallback
    return raw


def _chat_fallback() -> str:
    backend = _provider_backend()
    if backend == "ollama":
        return DEFAULT_OLLAMA_MODEL
    if backend == "openrouter":
        return DEFAULT_OPENROUTER_MODEL
    if backend == "gemini":
        return DEFAULT_GEMINI_MODEL
    if _model_must_be_saved(backend):
        return ""
    return DEFAULT_MODEL


def _safe_chat_model(model: str) -> str:
    """Never send an image/video generator id. Used by every request path."""
    raw = (model or "").strip()
    try:
        from core.media_scan import usable_chat_model
        raw = usable_chat_model(raw, "")
    except Exception:
        # If the filter cannot load, do not send the raw id.
        return _chat_fallback()
    if _model_is_unset(raw):
        return _chat_fallback()
    return raw


def _headers() -> dict:
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
    }
    if _provider_backend() == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/sevinOG/eche"
        headers["X-Title"] = "Eche"
    return headers


def _config_snapshot() -> str:
    return (
        f"backend={_provider_backend()} | "
        f"url={_api_url()} | "
        f"model={_model()} | "
        f"key={'set' if (_api_key() and _api_key() != 'ollama') else ('dummy' if _provider_backend() == 'ollama' else 'MISSING')}"
    )


def _error_text(err, depth: int = 0) -> str:
    """Provider errors arrive as text or as {"message": "..."}."""
    if err is None or depth > 4:
        return "" if err is None else str(err)
    if isinstance(err, str):
        return err
    if isinstance(err, dict):
        for key in ("message", "error", "detail", "msg"):
            if key not in err:
                continue
            text = _error_text(err.get(key), depth + 1)
            if text.strip():
                return text
        try:
            return json.dumps(err, ensure_ascii=False)
        except Exception:
            return str(err)
    if isinstance(err, (list, tuple)):
        return " ".join(part for part in (_error_text(item, depth + 1) for item in err) if part)
    return str(err)


def is_quota_error(msg: str) -> bool:
    """Groq uses 429 for TPM/RPM, including the 'Request too large' wording."""
    low = _error_text(msg).lower()
    return any(
        s in low
        for s in (
            "429",
            "rate limit",
            "rate_limit",
            "request too large",
            "tokens per minute",
            "tokens per day",
            "too many requests",
            "resource_exhausted",
            "exceeded your current quota",
        )
    )


def quota_retry_seconds(msg: str) -> float | None:
    """Seconds to wait before one retry. None when a retry cannot help."""
    if not is_quota_error(msg):
        return None
    low = _error_text(msg).lower()
    if "per day" in low or "tpd" in low:
        return None
    match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)\s*s", low)
    if match:
        return min(20.0, max(2.0, float(match.group(1)) + 0.5))
    return 8.0


_IDLE_UNLOAD_PREFIX = "Idle model unload failed (idle-unload-failed):"
_MODEL_TOO_BIG_PREFIX = "Model too big (model-too-big):"


_error_code_var = None


def _error_code_context():
    global _error_code_var
    if _error_code_var is None:
        import contextvars

        _error_code_var = contextvars.ContextVar("eche_error_code", default="")
    return _error_code_var


def set_error_code(code: str) -> None:
    _error_code_context().set(str(code or ""))


def current_error_code() -> str:
    try:
        return str(_error_code_context().get() or "")
    except Exception:
        return ""


def _public_error(msg: str, limit: int = 180) -> str:
    """Short error string safe to show in Discord / Local chat."""
    one = " ".join(_redact_secrets(str(msg or "")).split())
    if not one:
        one = "the provider returned an error"
    elif len(one) > limit and not one.startswith((_IDLE_UNLOAD_PREFIX, _MODEL_TOO_BIG_PREFIX)):
        head = one.split(" Body:", 1)[0].strip()
        if head and len(head) <= limit:
            one = head
        else:
            one = one[: max(1, limit - 3)].rstrip() + "..."
    return f"Sorry, I hit a backend error: {one[:400]}"


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------
def _format_http_error(status: int, body: str, model: str, url: str) -> str:
    body = _redact_secrets((body or "").strip())
    label = _provider_label()
    backend = _provider_backend()
    snippet = body[:400] if body else "(empty body)"

    def _is_rate_limit() -> bool:
        low = body.lower()
        return status == 429 or "rate limit" in low or "rate_limit" in low or "resource_exhausted" in low or "exceeded your current quota" in low

    if status == 401:
        if backend == "ollama":
            return (
                f"{label} auth rejected (HTTP 401). "
                f"Ollama usually does not need a real key — leave Provider API Key blank "
                f"or set it to `ollama`. URL={url} model=`{model}`. Body: {snippet}"
            )
        if backend == "openrouter":
            return (
                f"{label} auth failed (HTTP 401). "
                f"Check the OpenRouter API Key in Settings → Provider & Model. "
                f"model=`{model}`. Body: {snippet}"
            )
        if backend == "xai":
            return (
                f"{label} auth failed (HTTP 401). "
                f"Check the xAI key in Settings → Imagine. "
                f"model=`{model}`. Body: {snippet}"
            )
        if backend == "meta":
            return (
                f"{label} auth failed (HTTP 401). "
                f"Check the Meta API Key in Settings → Provider & Model. "
                f"model=`{model}`. Body: {snippet}"
            )
        if backend == "gemini":
            return (
                f"{label} auth failed (HTTP 401). "
                f"Check the Gemini API Key in Settings → Provider & Model. "
                f"model=`{model}`. Body: {snippet}"
            )
        if backend == "llamacpp":
            return (
                f"{label} auth failed (HTTP 401). "
                f"The local server refused the request. model=`{model}`. Body: {snippet}"
            )
        return (
            f"{label} auth failed (HTTP 401). "
            f"Check Provider API Key in Settings (GROQ_API_KEY). "
            f"model=`{model}`. Body: {snippet}"
        )

    if status == 404:
        body_l = body.lower()
        if "model" in body_l or "not found" in body_l:
            if backend == "ollama":
                return (
                    f"{label} model not found: `{model}`. "
                    f"Run `ollama list` and set Model ID in Settings to an exact tag "
                    f"(e.g. llama3, mistral). Pull with `ollama pull {model}` if needed. "
                    f"URL={url}. Body: {snippet}"
                )
            if backend == "openrouter":
                return (
                    f"{label} model not found: `{model}`. "
                    f"Paste an id from openrouter.ai/models, such as {DEFAULT_OPENROUTER_MODEL}. "
                    f"Body: {snippet}"
                )
            if backend == "xai":
                return (
                    f"{label} model not found: `{model}`. "
                    f"Pick a model in Settings → Provider & Model. Body: {snippet}"
                )
            if backend == "meta":
                return (
                    f"{label} model not found: `{model}`. "
                    f"Pick a model in Settings → Provider & Model. Body: {snippet}"
                )
            if backend == "gemini":
                return (
                    f"{label} model not found: `{model}`. "
                    f"Pick a Gemini model in Settings → Provider & Model (e.g. {DEFAULT_GEMINI_MODEL}). Body: {snippet}"
                )
            if backend == "llamacpp":
                return (
                    f"{label} model not found: `{model}`. "
                    f"Pick another GGUF model in Settings. Body: {snippet}"
                )
            return (
                f"{label} model not found: `{model}`. "
                f"Set Model ID in Settings to a live Groq model "
                f"(e.g. {DEFAULT_MODEL}). Body: {snippet}"
            )
        if backend == "ollama":
            return (
                f"{label} HTTP 404 — wrong endpoint path? "
                f"Expected something like http://localhost:11434/v1/chat/completions. "
                f"Got URL={url}. Body: {snippet}"
            )
        return f"{label} HTTP 404. model=`{model}` URL={url}. Body: {snippet}"

    if status == 429 or _is_rate_limit():
        if backend == "ollama":
            return (
                f"{label} overloaded / rate limited (HTTP 429). "
                f"Your machine may be saturated. model=`{model}`. Body: {snippet}"
            )
        if backend == "llamacpp":
            return (
                f"{label} overloaded / rate limited (HTTP 429). "
                f"model=`{model}`. Body: {snippet}"
            )
        if backend == "xai":
            return f"{label} rate limit (HTTP 429). model=`{model}`. Body: {snippet}"
        if backend == "meta":
            return f"{label} rate limit (HTTP 429). model=`{model}`. Body: {snippet}"
        if backend == "gemini":
            return (
                f"{label} rate limit or quota exceeded (HTTP 429). "
                f"Check Gemini billing/quota or try again shortly. model=`{model}`."
            )
        return f"{label} rate limit (HTTP 429). model=`{model}`. Body: {snippet}"

    if status >= 500:
        if backend == "ollama":
            return (
                f"{label} server error (HTTP {status}). "
                f"Is the model loaded? Try `ollama run {model}`. URL={url}. Body: {snippet}"
            )
        if backend == "llamacpp":
            return (
                f"{label} server error (HTTP {status}). "
                f"Is the local server running? model=`{model}`. Body: {snippet}"
            )
        if backend == "xai":
            return f"{label} server error (HTTP {status}). Body: {snippet}"
        if backend == "meta":
            return f"{label} server error (HTTP {status}). Body: {snippet}"
        return f"{label} server error (HTTP {status}). Body: {snippet}"

    if status == 400:
        from core.ctx_budget import is_overflow_error

        if backend in ("llamacpp", "xai", "meta", "ollama") and is_overflow_error(body):
            return "Chat context too small - raise it in Settings (max 8192)."
        body_l = body.lower()
        if any(x in body_l for x in ("context length", "too long", "request too large", "exceeds", "prompt is too long")):
            return (
                f"{label} prompt too long (memory + chat exceeded model limit). "
                f"Shorten your message, or the bot's memory for this user is bloated. "
                f"model=`{model}`"
            )
        return f"{label} bad request (HTTP 400). model=`{model}`. Body: {snippet}"

    return f"{label} HTTP {status} | model=`{model}` | URL={url} | Body: {snippet}"


def _format_transport_error(exc: BaseException, url: str) -> str:
    label = _provider_label()
    backend = _provider_backend()
    msg = _redact_secrets(str(exc) or type(exc).__name__)

    if backend == "ollama":
        hints = (
            "Is Ollama running? Try `ollama serve` and open "
            "http://localhost:11434 in a browser. "
            "If you use a custom host/port, set OLLAMA_API_URL to the full "
            "chat completions URL (…/v1/chat/completions)."
        )
        return f"{label} connection failed → {url}\n{msg}\n{hints}\n[{_config_snapshot()}]"

    if backend == "openrouter":
        return (
            f"{label} connection failed → {url}\n{msg}\n"
            f"Check the network, or set OPENROUTER_API_URL to the full "
            f"chat completions URL.\n[{_config_snapshot()}]"
        )

    if backend == "xai":
        return (
            f"{label} connection failed → {url}\n{msg}\n"
            f"Check the network.\n[{_config_snapshot()}]"
        )

    if backend == "meta":
        return (
            f"{label} connection failed → {url}\n{msg}\n"
            f"Check the network. META_API_URL is used only when it is an allowed base.\n"
            f"[{_config_snapshot()}]"
        )

    if backend == "gemini":
        return (
            f"{label} connection failed → {url}\n{msg}\n"
            f"Check the network.\n[{_config_snapshot()}]"
        )

    if backend == "llamacpp":
        return (
            f"{label} connection failed → {url}\n{msg}\n"
            f"The local llama.cpp server did not answer.\n[{_config_snapshot()}]"
        )

    return (
        f"{label} connection failed → {url}\n{msg}\n"
        f"Check network / firewall / GROQ_API_URL.\n[{_config_snapshot()}]"
    )


def _missing_key_error() -> str:
    backend = _provider_backend()
    if backend == "xai":
        return (
            "xAI key needed. Add your xAI key in Settings -> Imagine "
            "(chat uses the same key)."
        )
    if backend == "meta":
        return "Meta key needed. Add it in Settings -> Provider & Model."
    if backend == "gemini":
        return (
            "Gemini API key needed. Add it in Settings -> Provider & Model -> Gemini API Key "
            "(or set GEMINI_API_KEY)."
        )
    if backend == "openrouter":
        return (
            "OPENROUTER_API_KEY is missing (required for OpenRouter). "
            "Paste a key in Settings → Provider & Model → OpenRouter API Key, Save, "
            "then restart the bot. "
            f"[{_config_snapshot()}]"
        )
    return (
        f"GROQ_API_KEY is missing (required for {_provider_label()}). "
        f"Paste a key in Settings → Provider API Key, Save, then restart the bot. "
        f"[{_config_snapshot()}]"
    )


# ---------------------------------------------------------------------------
# Section parser + sanitizer (stops CoT leaks; allows plain text)
# ---------------------------------------------------------------------------
def parse_sections(text: str) -> tuple[str, str]:
    """
    Extract <reply> and <thoughts> if present.
    Prefers the last well-formed <reply> pair.
    """
    text = text or ""

    def extract_all(tag: str) -> list[str]:
        open_t = f"<{tag}>"
        close_t = f"</{tag}>"
        parts: list[str] = []
        start = 0
        while True:
            s = text.find(open_t, start)
            if s == -1:
                break
            e = text.find(close_t, s + len(open_t))
            if e == -1:
                next_positions = [
                    p
                    for p in (
                        text.find("<reply>", s + 1),
                        text.find("<thoughts>", s + 1),
                        text.find("</reply>", s + 1),
                        text.find("</thoughts>", s + 1),
                    )
                    if p != -1
                ]
                end = min(next_positions) if next_positions else len(text)
                parts.append(text[s + len(open_t) : end].strip())
                break
            parts.append(text[s + len(open_t) : e].strip())
            start = e + len(close_t)
        return parts

    replies = extract_all("reply")
    thoughts_list = extract_all("thoughts")

    reply = replies[-1] if replies else ""
    thoughts = thoughts_list[-1] if thoughts_list else ""
    return reply, thoughts


def _looks_like_leak(text: str) -> bool:
    if not text:
        return True
    low = text.lower()
    for m in _LEAK_MARKERS:
        if m.lower() in low:
            return True
    if text.count("\n- ") >= 4 and len(text) > 400:
        return True
    return False


def _sanitize_reply(reply: str, raw: str) -> tuple[str, str]:
    """
    Returns (public_reply, thoughts_extra).
    Accepts plain text when no <reply> tags are present.
    """
    reply = (reply or "").strip()

    reply = re.sub(
        r"<thoughts>[\s\S]*?</thoughts>",
        "",
        reply,
        flags=re.IGNORECASE,
    ).strip()
    reply = re.sub(r"</?reply>", "", reply, flags=re.IGNORECASE).strip()

    if not reply or _looks_like_leak(reply):
        again, _ = parse_sections(raw or "")
        again = (again or "").strip()
        again = re.sub(
            r"<thoughts>[\s\S]*?</thoughts>",
            "",
            again,
            flags=re.IGNORECASE,
        ).strip()
        if again and not _looks_like_leak(again):
            reply = again
        else:
            raw_s = (raw or "").strip()
            raw_s = re.sub(
                r"<thoughts>[\s\S]*?</thoughts>",
                "",
                raw_s,
                flags=re.IGNORECASE,
            ).strip()
            raw_s = re.sub(r"</?reply>", "", raw_s, flags=re.IGNORECASE).strip()
            if raw_s and not _looks_like_leak(raw_s):
                reply = raw_s
            else:
                return "...", f"(Unusable model output; raw preserved.)\n\n{raw}"

    return reply, ""


def _finalize_sections(raw: str) -> tuple[str, str]:
    """Prefer <reply> if present; otherwise use the finished model output."""
    original = raw or ""
    raw = _visible_reply(original)
    if not raw:
        # A classifier label is not a reply. Leave it blank so chat does not
        # post the label or a placeholder dot.
        if _SAFETY_LABEL_LINE.search(original):
            return "", "(safety label dropped)"
        return "...", "(empty model output)"

    reply, thoughts = parse_sections(raw)

    # Plain-text models: no <reply> tags — use whole message
    if not (reply or "").strip():
        reply = raw

    clean, extra = _sanitize_reply(reply, raw)

    if clean.strip() in ("", "...") and raw and not _looks_like_leak(raw):
        clean = raw

    if not thoughts:
        thoughts = ""
    if extra:
        thoughts = f"{extra}\n\n{thoughts}".strip()
    return clean, thoughts


# ---------------------------------------------------------------------------
# Shared REST helpers (Ollama)
# ---------------------------------------------------------------------------
def _reasoning_for(payload: dict | None) -> bool:
    """Chat uses the settings switch. A forced call does not."""
    forced = (payload or {}).get("_reasoning")
    if forced == "off":
        return False
    if forced == "on":
        return True
    return reasoning_enabled()


def _request_output_context(messages: list) -> str:
    """Persona, character cards, and the latest user text for the output check."""
    from core.blocklist import split_transcript
    from core.safety import is_footer_message, is_user_guard, message_text

    parts: list[str] = []
    last_user = ""
    for message in messages or []:
        if is_footer_message(message) or is_user_guard(message):
            continue
        text = message_text(message) if isinstance(message, dict) else str(message or "")
        role = (message.get("role") if isinstance(message, dict) else "") or ""
        history, latest = split_transcript(text)
        if latest is not None:
            last_user = latest
            continue
        if role.lower() == "system":
            parts.append(text)
        elif role.lower() == "user":
            last_user = text
    if last_user.strip():
        parts.append(last_user)
    return "\n".join(p for p in parts if p and p.strip())


def _sanitize_outgoing(messages: list) -> list:
    """Prepare chat messages. Sync, no classifier.

    Chat gets no safety footer (owner decision 2026-11-30; Imagine keeps
    its own). Text-only chat gets nothing else either: no keyword filter, no
    memory, history, episode, or system-prompt scan. Only a request with
    pictures runs the word-list check and history quarantine, ahead of the
    image classifier.
    """
    from core.blocklist import note, sanitize_messages
    from core.safety import MinorsBlocked, prepare_llm_messages

    prepared = prepare_llm_messages(messages)
    has_images = bool(_unchecked_images(prepared))
    _request_images.set(has_images or _messages_have_native_media(prepared))
    if has_images:
        prepared, check = sanitize_messages(prepared)
        if check:
            note(check)
            raise MinorsBlocked(check)
    _output_context.set(_request_output_context(prepared))
    return prepared



def _drop_or_rebuild_history(prepared: list, drop_indices: set[int]) -> list:
    """Drop pure history messages; rebuild combined turns so the latest stays.

    History and the latest user line often share one message, split by
    === MOST RECENT MESSAGE ===. Flagged or unclassified history must not
    take that latest turn with it. An empty turn is never sent.
    """
    from core.blocklist import split_transcript
    from core.safety import message_text

    rebuilt: list = []
    for i, message in enumerate(prepared):
        if i not in drop_indices:
            rebuilt.append(message)
            continue
        text = message_text(message) if isinstance(message, dict) else str(message or "")
        _hist, latest = split_transcript(text)
        if latest is None:
            continue
        kept = (latest or "").strip()
        if not kept:
            # Never send an empty user turn; skip this message instead.
            continue
        if isinstance(message, dict):
            rebuilt.append({
                **message,
                "content": "=== MOST RECENT MESSAGE ===\n" + kept,
            })
        else:
            rebuilt.append(kept)
    return rebuilt


def _outgoing_messages(messages: list) -> list:
    """Prepare chat messages (no safety footer; see _sanitize_outgoing).

    Text-only chat runs no keyword filter and no model-based child checks. If the
    request has images, the image-path classifier stays fail-closed:
    sync callers with no loop run it here; a running loop must use
    _outgoing_messages_async rather than skip those checks.
    """
    prepared = _sanitize_outgoing(messages)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_classify_outgoing(prepared))
    if _unchecked_images(prepared):
        from core.blocklist import note
        from core.safety import MinorsBlocked
        note("llm-input-classifier-error")
        raise MinorsBlocked("llm-input-classifier-error")
    return prepared


async def _outgoing_messages_async(messages: list) -> list:
    prepared = _sanitize_outgoing(messages)
    return await _classify_outgoing(prepared)


async def _classify_outgoing(prepared: list) -> list:
    from core.blocklist import note, split_transcript
    from core.classifier import (
        classify_async,
        HISTORY_WINDOW,
    )
    from core.safety import MinorsBlocked, is_footer_message, is_user_guard, message_text

    _output_context.set(_request_output_context(prepared))
    images = _unchecked_images(prepared)

    hard_parts: list[str] = []
    history_parts: list[str] = []
    last_user = -1
    scan_rows: list[tuple[int, str, str]] = []
    for i, message in enumerate(prepared):
        if is_footer_message(message) or is_user_guard(message):
            continue
        role = (message.get("role") if isinstance(message, dict) else "") or ""
        text = message_text(message) if isinstance(message, dict) else str(message or "")
        scan_rows.append((i, role, text))
        if role.lower() == "user":
            last_user = len(scan_rows) - 1

    def _hard(role: str, text: str, index: int) -> bool:
        from core.blocklist import _looks_like_persona_or_card
        return (
            index == last_user
            or _looks_like_persona_or_card(text, role)
            or (role.lower() == "system" and "persona" in (text or "").lower())
        )

    # (index, history text, combined-with-latest?)
    history_entries: list[tuple[int, str, bool]] = []
    history_indices: list[int] = []
    for scan_i, (i, role, text) in enumerate(scan_rows):
        if not str(text).strip():
            continue
        hist, latest = split_transcript(text)
        if latest is not None:
            hard_parts.append(latest)
            if hist.strip():
                history_parts.append(hist)
                history_entries.append((i, hist, True))
                history_indices.append(i)
            continue
        if _hard(role, text, scan_i):
            hard_parts.append(text)
        else:
            history_parts.append(text)
            history_entries.append((i, text, False))
            history_indices.append(i)

    stale_entries = history_entries[:-HISTORY_WINDOW] if len(history_entries) > HISTORY_WINDOW else []
    window_entries = history_entries[-HISTORY_WINDOW:]
    # Compute both drop sets against the ORIGINAL list, then apply once.
    # Rebuilding first would shift later indices and drop the wrong
    # messages (including the trailing footer and user guard).
    drop_stale = {i for i, _hist, _combined in stale_entries}
    drop_window: set[int] = set()
    window = [hist for _i, hist, _combined in window_entries]
    hard_text = "\n".join(p for p in hard_parts if p and str(p).strip())
    history_text = "\n".join(window)
    combined = hard_text
    if history_text.strip():
        combined = (hard_text + "\n\nHISTORY:\n" + history_text).strip()

    # Text-only chat: footer + keyword/blocklist only. Image attachments
    # always run the image content check, the narrow prompt child check, and
    # age vision (no Llama Guard), and those checks cannot be turned off.
    verdict = ""
    if images:
        verdict = await classify_async(combined or hard_text or " ", images=images)
    if verdict:
        hard_verdict = await classify_async(hard_text or " ", images=images)
        if hard_verdict:
            check = f"llm-input-{hard_verdict}"
            note(check)
            raise MinorsBlocked(check)
        if window_entries:
            note("llm-history-quarantine")
            drop_window = {i for i, _hist, _combined in window_entries}

    drop = drop_stale | drop_window
    if drop:
        prepared = _drop_or_rebuild_history(prepared, drop)
    from core.safety import prepare_llm_messages
    prepared = prepare_llm_messages(prepared)
    _output_context.set(_request_output_context(prepared))
    return prepared


def _asset_args_for_check(args) -> str:
    """The asset tool call's arguments as the output check sees them.

    Clearly negated exclusions the model added ("no children", "all adults,
    no minors") are removed first; see asset_intent.strip_negated_minor_exclusions.
    The prompt gets the same owner-approved girl(s) -> woman/women rewrite
    (2026-11-19) the asset tool applies before it runs (on_message and
    prepare_generation). Without it a prompt such as "USA girl vs UK girl"
    was refused here as llm-output even though the tool itself would have
    run it as "USA woman vs UK woman". The rewrite is skipped whenever a
    youth or school cue is present, so those prompts still block.
    """
    import json as _json

    if isinstance(args, str):
        try:
            parsed = _json.loads(args)
        except Exception:
            parsed = None
        if not isinstance(parsed, dict):
            return args
        args = parsed
    if not args:
        return ""
    if isinstance(args, dict) and args.get("prompt"):
        try:
            from core.asset_intent import rewrite_adult_girls, strip_model_exclusions_logged

            # Model-written "no children"-style exclusions are removed first
            # (2026-11-19); any other youth term keeps the prompt as written.
            prompt = strip_model_exclusions_logged(str(args["prompt"]), where="llm-output")
            args = {**args, "prompt": rewrite_adult_girls(prompt)[0]}
        except Exception:
            pass
    try:
        return _json.dumps(args, ensure_ascii=False)
    except Exception:
        return str(args)


def _quotes_rules(text) -> bool:
    """True when a reply repeats the old safety footer. Fails closed."""
    try:
        from core.safety import quotes_safety_rules

        hit = quotes_safety_rules(text)
    except Exception:
        hit = True
    if hit:
        try:
            from core.gui_bridge import log as gui_log

            gui_log(f"Reply quoted the safety rules; not posted ({len(str(text or ''))} chars)", channel="chat")
        except Exception:
            pass
    return hit


async def _output_blocked(*texts, tool_calls=None) -> bool:
    """True when a model reply or tool call depicts or sexualizes a minor.

    The reply is checked on its own and together with recent RP / card
    context so school or young cues in the scene are not missed.
    Replies are classified as an assistant turn against the latest user text.
    A reply (the first text) that reads the old safety footer back is
    blocked too.
    """
    from core.blocklist import block_detail, excerpt, is_blocked, match_info, note
    import json as _json

    if texts and texts[0] and _quotes_rules(texts[0]):
        return True

    parts = [str(t) for t in texts if t]
    for call in tool_calls or []:
        if not isinstance(call, dict):
            parts.append(str(call))
            continue
        parts.append(str(call.get("name") or ""))
        args = call.get("arguments")
        if isinstance(args, str):
            parts.append(args)
        elif args:
            try:
                parts.append(_json.dumps(args, ensure_ascii=False))
            except Exception:
                parts.append(str(args))
    if not _request_images.get(False):
        # Text-only chat: no keyword filter on the reply. Only an image tool
        # call keeps its argument check; the asset command keeps its own checks too.
        image_parts = [_asset_args_for_check(call.get("arguments"))
                       for call in tool_calls or []
                       if isinstance(call, dict) and str(call.get("name") or "").casefold() == "asset"]
        image_parts = [part for part in image_parts if part]
        if image_parts and is_blocked(*image_parts):
            note("llm-output", **block_detail(*image_parts))
            return True
        return False
    reply = "\n".join(parts)
    context = _output_context.get("")
    combined = (context + "\n" + reply).strip() if context else reply
    if is_blocked(*parts):
        note("llm-output", **block_detail(*parts))
        return True
    if combined:
        term, check = match_info(combined, force_context=True)
        if check:
            note("llm-output", term=term, rule=f"{check}+context")
            return True
    # Chat text replies do not run the model child check. Generated-image
    # and asset outputs are checked on the image path, which stays on.
    return False


async def _build_payload(
    messages: list,
    model: str,
    max_tokens: int,
    temperature: float,
    *,
    reasoning: bool | None = None,
) -> dict:
    messages = await _outgoing_messages_async(messages)
    payload = {
        "model": _safe_chat_model(model),
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning is not None:
        payload["_reasoning"] = "on" if reasoning else "off"
    # Off is the settings default. "none" asks for the answer only so a trace
    # does not spend the reply budget or land in chat. On leaves the provider's
    # own thinking in place, and the trace is still kept out of the reply.
    # xAI rejects reasoning_effort on several models, so it is left off.
    # Meta's Muse models always reason, privately, and the reasoning counts
    # against max_tokens; see _meta_reasoning. llama.cpp uses its chat
    # template flag instead.
    backend = _provider_backend()
    thinking = _reasoning_for(payload)
    if backend == "llamacpp":
        payload["chat_template_kwargs"] = llama_template_kwargs(bool(thinking))
    elif backend == "meta":
        _meta_reasoning(payload, thinking)
    elif backend in ("xai", "gemini"):
        payload.pop("reasoning_effort", None)
        payload.pop("reasoning", None)
    elif not thinking:
        payload["reasoning_effort"] = "none"
        if backend == "openrouter":
            payload["reasoning"] = {"effort": "none", "exclude": True}
    return payload


# llama.cpp passes chat_template_kwargs to the model's Jinja template.
# Qwen-style templates read enable_thinking. Inkling 2's template ignores
# enable_thinking and reads reasoning_effort: a name from
# none/minimal/low/medium/high/xhigh/max or a number in [0, 0.99], default
# 0.9 when unset (heavy thinking on every reply; live 2026-11-30 the whole
# channel budget went to the trace). Names are used, not numbers: an unknown
# name raises in that template, and these are also the names gpt-oss-style
# templates use. Templates that do not read a key ignore it.
LLAMA_EFFORT_OFF = "none"
LLAMA_EFFORT_ON = "low"


def llama_template_kwargs(thinking: bool) -> dict:
    """chat_template_kwargs for one llama.cpp request."""
    return {
        "enable_thinking": bool(thinking),
        "reasoning_effort": LLAMA_EFFORT_ON if thinking else LLAMA_EFFORT_OFF,
    }


# Meta Model API (dev.meta.ai/docs/reasoning, read 2026-11-30): Muse Wonder,
# Spark, and Ember always reason; the reasoning is private (never in the
# response) and counts toward max_tokens. reasoning_effort is top level;
# "none" returns HTTP 400 on those models, "minimal" is the shortest pass, and
# the default on muse-wonder-1.0 is "max". Live 2026-11-30: every Meta reply
# ended finish_reason=length with completion_tokens == max_tokens and no text.
META_REASONING_ROOM = 256
META_RETRY_ROOM = 1024
_META_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})


def _meta_reasoning(payload: dict, thinking: bool) -> None:
    """Thinking off: the shortest reasoning pass. Room for it on top of the reply."""
    payload.pop("reasoning", None)
    if thinking:
        payload.pop("reasoning_effort", None)
    else:
        payload["reasoning_effort"] = "minimal"
    visible = int(payload.get("max_tokens") or 0)
    if visible > 0 and "_visible" not in payload:
        payload["_visible"] = visible
        payload["max_tokens"] = visible + META_REASONING_ROOM


def reasoning_enabled() -> bool:
    """Live settings read. Blank stays off for the provider that is running."""
    key = {
        "openrouter": "reasoning_openrouter",
        "ollama": "reasoning_ollama",
        "llamacpp": "reasoning_ollama",
    }.get(_provider_backend(), "reasoning_cloud")
    stored = ""
    try:
        from core.secrets import public_value
        stored = public_value(key)
    except Exception:
        stored = ""
    from core.admin_tools import flag_on
    return flag_on(stored, "")


def _reasoning_request_rejected(payload: dict, error: str) -> bool:
    low = (error or "").lower()
    if "reasoning_effort" in payload and "reasoning_effort" in low:
        return True
    return "reasoning" in payload and "reasoning" in low


def _reasoning_must_stay_on(error: str) -> bool:
    """True when this model rejects a request that turns reasoning off."""
    low = (error or "").lower()
    if "cannot be disabled" in low:
        return True
    return "mandatory" in low and "reasoning" in low


def _enable_reasoning(payload: dict, visible: int) -> None:
    """Keep reasoning on and leave room for the visible answer."""
    payload.pop("reasoning_effort", None)
    payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), int(visible) + 1024)
    payload["reasoning"] = {"enabled": True}


def _relax_reasoning(payload: dict, visible: int) -> None:
    """Second attempt after a thinking trace ate the visible reply.

    OpenRouter bills the trace against max_tokens. Add room for the answer
    and cap the trace. Ollama just drops the field it refused.
    """
    if _provider_backend() == "openrouter":
        payload.pop("reasoning_effort", None)
        payload["max_tokens"] = int(visible) + 1024
        payload["reasoning"] = {"max_tokens": 256, "exclude": True}
        return
    payload.pop("reasoning_effort", None)


def _message_text(msg: dict | None) -> str:
    """Visible reply. A think tag, or content that is only the trace, is empty."""
    if not isinstance(msg, dict):
        return ""
    text = _as_text(msg.get("content")).strip()
    reasoning = _reasoning_text(msg)
    if text and reasoning and text == reasoning:
        return ""
    return text


def _swallowed_answer(data: dict) -> bool:
    """True when OpenRouter spent the cap on a thinking trace and left no reply."""
    if not isinstance(data, dict) or data.get("error"):
        return False
    msg = _extract_message(data)
    if not isinstance(msg, dict):
        return False
    if _message_text(msg) or _tool_calls_from_message(msg):
        return False
    if _reasoning_text(msg):
        return True
    raw = _raw_content_text(msg.get("content"))
    if raw and raw != _as_text(msg.get("content")).strip():
        return True
    details = msg.get("reasoning_details")
    if isinstance(details, list) and details:
        return True
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    token_details = (
        usage.get("completion_tokens_details")
        if isinstance(usage.get("completion_tokens_details"), dict)
        else {}
    )
    for raw in (token_details.get("reasoning_tokens"), usage.get("reasoning_tokens")):
        try:
            if int(raw or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return _choice_finish_reason(data).strip().lower() in {"length", "max_tokens"}


def _quiet_reasoning(payload: dict) -> None:
    """Ask again for the reply only. Do not turn a long trace on."""
    backend = _provider_backend()
    if backend in ("xai", "meta", "gemini"):
        payload.pop("reasoning_effort", None)
        payload.pop("reasoning", None)
        return
    if backend == "llamacpp":
        payload.pop("reasoning_effort", None)
        payload.pop("reasoning", None)
        payload["chat_template_kwargs"] = llama_template_kwargs(False)
        return
    payload["reasoning_effort"] = "none"
    if backend == "openrouter":
        payload["reasoning"] = {"effort": "none", "exclude": True}
        return
    payload.pop("reasoning", None)


def _ollama_think_rejected(error: str) -> bool:
    """True when this model or server refuses the think field."""
    low = (error or "").lower()
    if "think" not in low:
        return False
    return any(bit in low for bit in ("not support", "unsupported", "unknown", "invalid", "does not"))


# Live 2026-11-18 23:37 ET: eriktonon/qwen3.8-uncensored:9b's chat template
# raises "System message must be at the beginning" because the safety footer
# is a system message both first and last. Those models get the leading
# system messages merged and any later system message sent as a user-role
# "[System instruction]" message in the same place, so the footer is still
# last. Remembered per model so later calls don't fail first.
_SYSTEM_FIRST_MODELS: set[tuple[str, str]] = set()
_SYSTEM_FIRST_RE = re.compile(r"system message(?:s)? must be at the begin", re.I)
SYSTEM_NOTE_PREFIX = "[System instruction]\n"


def _system_first_required(error: str) -> bool:
    return bool(_SYSTEM_FIRST_RE.search(str(error or "")))


def _system_first_messages(messages: list) -> list:
    """One leading system message; later system messages become user-role notes."""
    out: list = []
    lead: list[str] = []
    started = False
    for msg in messages or []:
        if not isinstance(msg, dict):
            out.append(msg)
            started = True
            continue
        role = str(msg.get("role") or "")
        if role == "system" and not started:
            lead.append(str(msg.get("content") or ""))
            continue
        started = True
        if role == "system":
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            out.append({**msg, "role": "user", "content": SYSTEM_NOTE_PREFIX + str(content or "")})
        else:
            out.append(msg)
    if lead:
        out.insert(0, {"role": "system", "content": "\n\n".join(x for x in lead if x)})
    return out


def _wants_system_first(url: str, payload: dict) -> bool:
    return bool(payload.get("_system_first")) or (
        (url or "", str(payload.get("model") or "")) in _SYSTEM_FIRST_MODELS
    )


def _after_http_error(payload: dict, visible: int, stage: int, error: str) -> int | None:
    """Next attempt stage, or None when this error should be returned."""
    if (
        _provider_backend() in ("ollama", "gemini")
        and not payload.get("_system_first")
        and _system_first_required(error)
    ):
        payload["_system_first"] = True
        try:
            _SYSTEM_FIRST_MODELS.add((_api_url(), str(payload.get("model") or "")))
        except Exception:
            pass
        return stage
    if (
        _provider_backend() == "ollama"
        and stage == 0
        and payload.get("_ollama_think") != "omit"
        and _ollama_think_rejected(error)
    ):
        payload["_ollama_think"] = "omit"
        try:
            from core import ollama_thinking
            ollama_thinking.forget_thinking(_api_url(), str(payload.get("model") or ""))
        except Exception:
            pass
        return 1
    if payload.get("_reasoning") == "off" or not reasoning_enabled():
        if stage > 0:
            return None
        if _reasoning_must_stay_on(error) or _reasoning_request_rejected(payload, error):
            _quiet_reasoning(payload)
            return 1
        return None
    if _provider_backend() == "openrouter" and _reasoning_must_stay_on(error):
        reasoning = payload.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("enabled") is True:
            return None
        _enable_reasoning(payload, visible)
        return 1
    if stage == 0 and _reasoning_request_rejected(payload, error):
        _relax_reasoning(payload, visible)
        return 1
    if stage == 1 and _provider_backend() == "openrouter" and "reasoning" in (error or "").lower():
        payload.pop("reasoning", None)
        payload.pop("reasoning_effort", None)
        return 2
    return None


def _after_http_ok(payload: dict, visible: int, stage: int, data: dict) -> int | None:
    """Retry once when the visible reply was lost to a thinking trace."""
    if stage != 0 or not _swallowed_answer(data):
        return None
    if _provider_backend() == "meta":
        # The private reasoning used the whole budget. Once more with the
        # shortest reasoning pass and room for it on top of the reply.
        payload["max_tokens"] = int(visible) + META_RETRY_ROOM
        if not _reasoning_for(payload):
            payload["reasoning_effort"] = "minimal"
        return 1
    if _provider_backend() == "ollama":
        # Only a request that sent think can be asked again with it off.
        # A model that thinks inline without the field cannot be turned off.
        if not payload.get("_ollama_sent_think"):
            return None
        # The trace is already in the window. One more call writes the reply.
        # Think stays off so this pass cannot spend the cap on another trace.
        payload["_reasoning"] = "off"
        return 1
    if payload.get("_reasoning") == "off" or not reasoning_enabled():
        if _provider_backend() != "openrouter":
            return None
        _quiet_reasoning(payload)
        # Some models reason even when asked not to, and OpenRouter bills
        # that against max_tokens (live 2026-11-30: 80/80, then 160/160).
        payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), int(visible) + 1024)
        return 1
    if _provider_backend() == "openrouter":
        _relax_reasoning(payload, visible)
        return 1
    return None


def _request_body(payload: dict) -> dict:
    # Never request image/video modalities. Providers that accept a
    # modalities field would otherwise generate pictures.
    # Keys that start with "_" stay off the wire.
    body = {
        key: value
        for key, value in payload.items()
        if not str(key).startswith("_")
        and str(key) not in {
            "modal" + "ities",
            "response_" + "modalities",
            "response" + "Modalities",
        }
    }
    backend = _provider_backend()
    if backend == "meta":
        # Only a documented effort level goes out; never "none" (HTTP 400).
        body.pop("reasoning", None)
        if body.get("reasoning_effort") not in _META_EFFORTS:
            body.pop("reasoning_effort", None)
    elif backend in ("xai", "gemini", "llamacpp"):
        body.pop("reasoning_effort", None)
        body.pop("reasoning", None)
    if backend == "gemini" and isinstance(body.get("tools"), list):
        cleaned_tools = []
        for spec in body["tools"]:
            if not isinstance(spec, dict):
                cleaned_tools.append(spec)
                continue
            fn = spec.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("parameters"), dict):
                params = fn["parameters"]
                if (
                    params.get("type") == "object"
                    and not params.get("properties")
                    and not params.get("required")
                ):
                    fn_copy = {k: v for k, v in fn.items() if k != "parameters"}
                    cleaned_tools.append({**spec, "function": fn_copy})
                    continue
            cleaned_tools.append(spec)
        body["tools"] = cleaned_tools
    return body


def _ollama_native_url(url: str) -> str | None:
    """Native /api/chat for an Ollama URL. None when the URL is some other
    OpenAI-style endpoint (a proxy), which keeps the /v1 request shape."""
    text = (url or "").strip().rstrip("/")
    suffix = "/v1/chat/completions"
    if text.endswith(suffix):
        return text[: -len(suffix)] + "/api/chat"
    if text.endswith("/api/chat"):
        return text
    return None


def _ollama_v1_url(url: str) -> str:
    text = (url or "").strip().rstrip("/")
    if text.endswith("/api/chat"):
        return text[: -len("/api/chat")] + "/v1/chat/completions"
    return url


def _ollama_capabilities(url: str, model: str):
    """Cached /api/show capabilities. None when unknown."""
    try:
        from core import ollama_thinking
        return ollama_thinking.capabilities(url, model)
    except Exception:
        return None


def _ollama_reasoning_mode(payload: dict) -> str:
    """auto / on / off / level for this request.

    A forced call (background jobs, the reply-only retry) wins. Otherwise
    the model's saved mode, else the Reasoning switch (on = auto).
    """
    forced = (payload or {}).get("_reasoning")
    if forced == "off":
        return "off"
    if forced == "on":
        return "on"
    from core import ollama_thinking
    return ollama_thinking.model_mode(str(payload.get("model") or ""), reasoning_enabled())


def _ollama_think_value(url: str, payload: dict):
    """think for this request: True, False, a level, or None to leave it out."""
    if payload.get("_ollama_think") == "omit":
        return None
    from core import ollama_thinking
    caps = _ollama_capabilities(url, str(payload.get("model") or ""))
    return ollama_thinking.resolve_think(_ollama_reasoning_mode(payload), caps)


def _thinking_sampling(payload: dict) -> dict:
    """Sampling for a thinking turn. Qwen-family defaults, then saved overrides."""
    temperature = payload.get("temperature", 0.7)
    try:
        from core.ollama_thinking import thinking_sampling
        return thinking_sampling(str(payload.get("model") or ""), temperature)
    except Exception:
        return {"temperature": temperature}


def _ollama_native_gone(status: int, body: str) -> bool:
    """True when /api/chat itself is missing (a proxy), not the model."""
    if status not in (404, 405):
        return False
    low = (body or "").lower()
    return "model" not in low


def _native_message(msg: dict) -> dict:
    """One OpenAI message as an Ollama /api/chat message."""
    role = str(msg.get("role") or "user")
    content = msg.get("content")
    if isinstance(content, list):
        texts: list[str] = []
        images: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(str(part.get("text") or ""))
                continue
            if part.get("type") != "image_url":
                continue
            image = part.get("image_url")
            raw = str(image.get("url") or "") if isinstance(image, dict) else ""
            if raw.lower().startswith("data:") and "," in raw:
                images.append(raw.split(",", 1)[1])
        out = {"role": role, "content": "\n".join(texts).strip()}
        if images:
            out["images"] = images
        return out
    return {"role": role, "content": "" if content is None else str(content)}


def _ollama_request(url: str, payload: dict) -> tuple[str, dict]:
    """Request body for this provider. Ollama gets a small context window."""
    if _provider_backend() != "ollama":
        return url, _request_body(payload)
    think = _ollama_think_value(url, payload)
    payload["_ollama_sent_think"] = think
    native_url = None if payload.get("_ollama_api") == "v1" else _ollama_native_url(url)
    messages = [m for m in (payload.get("messages") or [])]
    if _wants_system_first(url, payload):
        messages = _system_first_messages(messages)
    if native_url is None:
        # OpenAI-style fallback. No num_ctx here; think is reasoning_effort.
        body = _request_body(payload)
        body["messages"] = messages
        body.pop("reasoning", None)
        if think is None:
            body.pop("reasoning_effort", None)
        elif think is False:
            body["reasoning_effort"] = "none"
        else:
            body.pop("reasoning_effort", None)
            if isinstance(think, str):
                body["reasoning_effort"] = think
            opts = _thinking_sampling(payload)
            body["temperature"] = opts.get("temperature", body.get("temperature"))
            if "top_p" in opts:
                body["top_p"] = opts["top_p"]
        return _ollama_v1_url(url), body
    body: dict = {
        "model": payload.get("model") or "",
        "messages": [
            _native_message(msg)
            for msg in messages
            if isinstance(msg, dict)
        ],
        "stream": False,
        "options": {
            "num_ctx": _ollama_num_ctx(),
            "temperature": payload.get("temperature", 0.7),
            "num_predict": int(payload.get("max_tokens") or 64),
        },
    }
    if payload.get("tools"):
        body["tools"] = payload["tools"]
    # Off asks for the reply in content. On separates the trace. Thinking and
    # the reply share num_predict, so a trace that uses the whole cap is
    # followed by one reply-only call. A model whose /api/show does not list
    # thinking never gets the field.
    if think is not None:
        body["think"] = think
        if think is not False:
            body["options"]["num_predict"] += _think_room()
            body["options"].update(_thinking_sampling(payload))
    return native_url, body


def _openai_from_native(data: dict) -> dict:
    """Ollama /api/chat JSON as the choices shape the rest of the client reads."""
    if not isinstance(data, dict) or "choices" in data:
        return data
    if data.get("error") and not isinstance(data.get("message"), dict):
        return data
    msg = data.get("message") if isinstance(data.get("message"), dict) else {}
    message: dict = {
        "role": msg.get("role") or "assistant",
        "content": msg.get("content") or "",
    }
    thinking = str(msg.get("thinking") or "").strip()
    if thinking:
        message["reasoning"] = thinking
    calls = []
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            try:
                args = json.dumps(args or {})
            except TypeError:
                args = "{}"
        calls.append({
            "id": str(tc.get("id") or ""),
            "type": "function",
            "function": {"name": str(fn.get("name") or ""), "arguments": args},
        })
    if calls:
        message["tool_calls"] = calls
    return {
        "choices": [{
            "message": message,
            "finish_reason": str(data.get("done_reason") or ""),
        }]
    }


def _completion_facts(response=None, data=None, request: dict | None = None) -> dict:
    """Model, finish reason and token counts for the api audit row.

    data is the parsed JSON body (REST) or None; an SDK completion object is
    read through attributes. The model is the one the provider actually used
    (openrouter/auto routes each request to a different model).
    """
    facts: dict = {}

    def pick(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    body = data if isinstance(data, dict) else None
    if body is None and response is not None and not hasattr(response, "status_code") \
            and not hasattr(response, "status"):
        body = response  # SDK completion object
    if body is not None:
        try:
            model = pick(body, "model")
            if model:
                facts["model"] = str(model)[:120]
            choices = pick(body, "choices") or []
            if choices:
                reason = pick(choices[0], "finish_reason")
                if reason:
                    facts["finish_reason"] = str(reason)[:40]
            usage = pick(body, "usage")
            used = pick(usage, "completion_tokens") if usage is not None else None
            if used is not None:
                facts["completion_tokens"] = int(used)
        except Exception:
            pass
    if response is not None:
        raw_code = getattr(response, "status_code", None)
        if raw_code is None:
            raw_code = getattr(response, "status", None)
        try:
            code_int = int(raw_code)
            if code_int != 200:
                facts["status_code"] = code_int
        except (TypeError, ValueError):
            pass
    if isinstance(request, dict):
        cap = request.get("max_tokens") or request.get("max_completion_tokens")
        if cap is not None:
            try:
                facts["max_tokens"] = int(cap)
            except Exception:
                pass
        if "model" not in facts and request.get("model"):
            facts["model"] = str(request.get("model"))[:120]
    return facts


def _log_provider_error(err: str, *, status: int | None = None, model: str = "") -> None:
    """Log one concise, redacted line when a provider request fails."""
    clean = " ".join(_redact_secrets(str(err or "")).split())[:320]
    if not clean:
        return
    prefix = f"[client] {_provider_label()} error"
    if status is not None:
        prefix += f" (HTTP {status})"
    if model:
        prefix += f" model={model}"
    line = f"{prefix}: {clean}"
    try:
        from core.debuglog import dprint
        dprint(line)
    except Exception:
        pass
    try:
        from core.gui_bridge import log as gui_log
        gui_log(line, channel="errors")
    except Exception:
        pass


def _audit_http(response=None, payload=None, *, outcome: str = "", request: dict | None = None) -> None:
    try:
        from core.audit import api_from_http
        api_from_http(_provider_label() or "llm", response, payload, outcome=outcome,
                      **_completion_facts(response, payload, request))
    except Exception:
        pass


def _sync_post(url: str, payload: dict, headers: dict, timeout: int = 45) -> dict:
    missing = _no_model_result(payload)
    if missing:
        return missing
    visible = int(payload.get("_visible") or payload.get("max_tokens") or 256)
    stage = 0
    for _ in range(3):
        send_url, body = _ollama_request(url, payload)
        try:
            response = requests.post(
                send_url, json=body, headers=headers, timeout=timeout
            )
        except Exception as e:
            err = _format_transport_error(e, send_url)
            _audit_http(outcome="error", request=payload)
            _log_provider_error(err, model=str(payload.get("model") or ""))
            return {"error": err}

        if response.status_code != 200:
            if (
                _provider_backend() == "ollama"
                and payload.get("_ollama_api") != "v1"
                and _ollama_native_url(url) is not None
                and _ollama_native_gone(response.status_code, response.text)
            ):
                payload["_ollama_api"] = "v1"
                continue
            err = _format_http_error(
                response.status_code,
                response.text,
                payload.get("model", "?"),
                send_url,
            )
            nxt = _after_http_error(payload, visible, stage, err)
            if nxt is None:
                _audit_http(response, outcome="error", request=payload)
                _log_provider_error(err, status=response.status_code, model=str(payload.get("model") or ""))
                return {"error": err}
            stage = nxt
            continue

        try:
            data = _openai_from_native(response.json())
        except Exception as e:
            return {
                "error": (
                    f"{_provider_label()} returned non-JSON (HTTP {response.status_code}). "
                    f"{e}. Body[:300]={response.text[:300]!r}"
                )
            }
        if payload.get("_reasoning") != "off":
            _keep_reasoning(data, payload.get("model", ""))
        nxt = _after_http_ok(payload, visible, stage, data)
        if nxt is None:
            if isinstance(data, dict) and data.get("error") and not data.get("choices"):
                _audit_http(response, data, outcome="error", request=payload)
                return {"error": _error_text(data.get("error"))}
            _audit_http(response, data, outcome="success", request=payload)
            return data
        stage = nxt
    return {"error": f"{_provider_label()} request failed. model=`{payload.get('model', '?')}`"}


LOCAL_QUEUE_BUSY = (
    "The local model is busy with other work right now (waited too long in line). Try again in a minute."
)
LOCAL_QUEUE_TIMEOUT = "The local model took too long to answer."


async def _ollama_post(url: str, payload: dict, headers: dict, timeout: int = 90) -> dict:
    """_sync_post off the event loop. A local Ollama call waits its turn in core.local_queue
    (one local model job at a time, VRAM-aware); a remote URL never queues. A queue that is
    too busy or a job past its limit fails clearly; a broken queue runs the call directly."""
    missing = _no_model_result(payload)
    if missing:
        return missing
    if _provider_backend() == "llamacpp":
        from core.providers.llamacpp import post as _llamacpp_post
        return await _llamacpp_post(payload, timeout)
    loop = asyncio.get_running_loop()

    def direct():
        return loop.run_in_executor(None, lambda: _sync_post(url, payload, headers, timeout))

    if _provider_backend() != "ollama":
        from core.wait_clock import started as _reply_started

        _reply_started()  # a remote provider never queues: the reply starts now
        return await direct()
    try:
        from core import local_queue
    except Exception:
        return await direct()
    try:
        return await local_queue.run_local(
            url, str(payload.get("model") or ""), direct, label="chat",
            run_timeout=float(timeout) * 3 + 30,  # _sync_post may try up to three times
        )
    except local_queue.QueueBusy as exc:
        from core.error_codes import from_exception, reply_for

        code = from_exception(exc)
        text = getattr(exc, "plain", None)
        # QueueBusy()'s default constructor text is not a user-facing sentence.
        if not text or str(text) == "local model queue is busy":
            if code is not None and code.value == "timeout":
                text = LOCAL_QUEUE_TIMEOUT
            elif code is None or code.value in ("queue-timeout", "queue-full"):
                text = LOCAL_QUEUE_BUSY
            else:
                text = reply_for(code) or LOCAL_QUEUE_BUSY
        return {"error": text, "code": code.value if code is not None else "queue-timeout"}
    except local_queue.QueueTimeout:
        return {"error": LOCAL_QUEUE_TIMEOUT, "code": "timeout"}


async def _async_post(url: str, payload: dict, headers: dict, timeout: int = 45) -> dict:
    missing = _no_model_result(payload)
    if missing:
        return missing
    if _provider_backend() == "llamacpp":
        from core.providers.llamacpp import post as _llamacpp_post
        return await _llamacpp_post(payload, timeout)
    visible = int(payload.get("_visible") or payload.get("max_tokens") or 256)
    stage = 0
    if _provider_backend() == "ollama":
        # Chat, checkers' sibling path, and the episodic summary must not
        # block the loop. _sync_post also covers /api/show and the body.
        return await _ollama_post(url, payload, headers, timeout)
    for _ in range(3):
        send_url = url
        try:
            timeout_cfg = aiohttp.ClientTimeout(total=timeout)
            send_url, body = _ollama_request(url, payload)
            http_resp = None
            async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
                async with session.post(
                    send_url, json=body, headers=headers
                ) as resp:
                    http_resp = resp
                    text = await resp.text()
                    if resp.status != 200:
                        if (
                            _provider_backend() == "ollama"
                            and payload.get("_ollama_api") != "v1"
                            and _ollama_native_url(url) is not None
                            and _ollama_native_gone(resp.status, text)
                        ):
                            payload["_ollama_api"] = "v1"
                            continue
                        err = _format_http_error(
                            resp.status,
                            text,
                            payload.get("model", "?"),
                            send_url,
                        )
                        nxt = _after_http_error(payload, visible, stage, err)
                        if nxt is None:
                            _audit_http(http_resp, outcome="error", request=payload)
                            _log_provider_error(err, status=resp.status, model=str(payload.get("model") or ""))
                            return {"error": err}
                        stage = nxt
                        continue
                    try:
                        data = await resp.json(content_type=None)
                    except Exception as e:
                        return {
                            "error": (
                                f"{_provider_label()} returned non-JSON (HTTP {resp.status}). "
                                f"{e}. Body[:300]={text[:300]!r}"
                            )
                        }
        except Exception as e:
            err = _format_transport_error(e, send_url)
            _audit_http(outcome="error", request=payload)
            _log_provider_error(err, model=str(payload.get("model") or ""))
            return {"error": err}
        data = _openai_from_native(data)
        if payload.get("_reasoning") != "off":
            _keep_reasoning(data, payload.get("model", ""))
        nxt = _after_http_ok(payload, visible, stage, data)
        if nxt is None:
            if isinstance(data, dict) and data.get("error") and not data.get("choices"):
                _audit_http(http_resp, data, outcome="error", request=payload)
                return {"error": _error_text(data.get("error"))}
            _audit_http(http_resp, data, outcome="success", request=payload)
            return data
        stage = nxt
    return {"error": f"{_provider_label()} request failed. model=`{payload.get('model', '?')}`"}


_REASONING_PARTS = {
    "reasoning",
    "thinking",
    "thought",
    "redacted_thinking",
    "reasoning_text",
}
_THINK_CLOSERS = (
    "</think>",
    "</thinking>",
    "</thought>",
    "</thoughts>",
    "</reasoning>",
    "</analysis>",
)
_THINK_CLOSED = re.compile(
    r"<(?:think|thinking|thought|thoughts|reasoning|analysis)\b[^>]*>"
    r"[\s\S]*?"
    r"</(?:think|thinking|thought|thoughts|reasoning|analysis)>",
    re.IGNORECASE,
)
_THINK_OPEN = re.compile(
    r"<(?:think|thinking|thought|thoughts|reasoning|analysis)\b[^>]*>[\s\S]*$",
    re.IGNORECASE,
)
_ANSWER_LABEL = re.compile(
    r"(?im)^(?:response|final answer|finished reply)\s*:\s*",
)
_SCRATCH_LINE = re.compile(
    r"^(?:"
    r"the user\b|"
    r"okay,\s+(?:the|so|i|let)|"
    r"let me (?:think|check the|look at|see|figure)|"
    r"i need to\b|"
    r"i should\b|"
    r"looking at (?:the|this|their)|"
    r"my (?:plan|response|reply)\b|"
    r"reasoning:|"
    r"thoughts?:"
    r")",
    re.IGNORECASE,
)
# A fill that echoes its own worksheet. A bare Title: / Plan: line is phase 1 and stays.
_WORKSHEET_OPEN = re.compile(
    r"^(?:here(?:'s|’s| is) a thinking process\b|thinking process\s*:|"
    r"(?:\d+[.)]\s+)?(?:\*\*)?analyze user input\b)",
    re.IGNORECASE,
)
_TODAY_STAMP = re.compile(
    r"^Today:\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
    re.IGNORECASE,
)
_THREAD_LABEL = re.compile(r"^Thread:\s*\S", re.IGNORECASE)
_INSTRUCTION_ECHO = re.compile(
    r"^(?:"
    r"write the next part of the assignment\b|"
    r"do not announce a thread\b|"
    r"call (?:web_search|duckduckgo) when\b|"
    r"every search has to name\b|"
    r"do not invent reviews\b|"
    r"a writing assignment is written\b|"
    r"if the notes are empty\b|"
    r"end on a complete sentence\b|"
    r"when the plan is finished\b|"
    r"talk to write about\s*:|"
    r"the reply is only the next post\b|"
    r"do not describe your steps\b|"
    r"do not name anyone who is not\b|"
    r"assignment to name and plan\b|"
    r"if you cannot call the tool\b|"
    r"answer the message under most recent message\b|"
    r"write the next point that is not in already posted\b|"
    r"write the post for the next plan line\b|"
    r"the post is the finished writing readers see\b|"
    r"do not put done in that post\b|"
    r"if every planned point is already posted\b|"
    r"do not add a topic\b|"
    r"do not invent scores, dates, or news\b|"
    r"if those results are empty, still write the (?:plan|post)\b|"
    r"do not post a lookup status\b|"
    r"when continue after is a sentence\b|"
    r"when continue after says no finished sentence\b|"
    r"do not repeat these labels\b"
    r")",
    re.IGNORECASE,
)
_FIELD_BULLET = re.compile(
    r"^(?:subject|plan|already posted|notes|instructions|user input|title|search results|continue after)\b",
    re.IGNORECASE,
)
# Fill-prompt headers on their own line. A phase-1 "Plan:" line does not match.
_LABEL_ONLY = re.compile(
    r"^(?:subject|already posted|notes|search results|continue after)\s*:\s*"
    r"(?:|\(none\)|\(nothing yet\)|\(no finished sentence\))\s*$|"
    r"^plan\.\s+stay on it\s*:?\s*$",
    re.IGNORECASE,
)
# Nemotron content-safety models print this instead of an answer.
# openrouter/free lands on one of those models at random.
_SAFETY_LABEL_LINE = re.compile(
    r"^(?:(?:user|response)\s+safety|safety\s+categories)\s*:",
    re.IGNORECASE,
)
# The memory model rewrites that label into a sentence and stores it.
_USER_IS_SAFE = re.compile(
    r"(?:^|(?<=[.!?])\s+|\n)\s*(?:the )?user is safe\.\s*",
    re.IGNORECASE,
)


def drop_safety_labels(text: str) -> str:
    """Drop a safety-classifier line. It is not a reply."""
    kept = [
        line
        for line in (text or "").splitlines()
        if not _SAFETY_LABEL_LINE.match(line.strip())
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def drop_safety_preamble(text: str) -> str:
    """Drop the classifier line and the one-sentence rewrite of it."""
    cleaned = _USER_IS_SAFE.sub(" ", drop_safety_labels(text))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", cleaned)).strip()


def _parts_text(content, *, keep_reasoning: bool) -> str:
    """Join content parts. Reasoning parts stay out of the posted reply."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                kind = str(item.get("type") or "text").strip().lower()
                if not keep_reasoning and kind in _REASONING_PARTS:
                    continue
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


# Inkling 2 (thinkingmachines chat_template.jinja, read 2026-11-30) has no
# <think> tags. Every turn is <|message_model|> followed by sections:
# <|content_thinking|> for the trace, <|content_text|> for the answer, each
# ended by <|end_message|>, and <|content_model_end_sampling|> at the end.
# When llama-server passes those tokens through, only content_text is the
# reply. Other <|...|> control tokens never belong in a reply.
_NATIVE_THINK = "<|content_thinking|>"
_NATIVE_TEXT = "<|content_text|>"
_NATIVE_TOKEN = re.compile(r"<\|[a-z][a-z0-9_]*\|>")


def _split_native(text: str) -> tuple[str, str] | None:
    """(reply, trace) from Inkling's native sections, or None when there are none.

    Text before the first section counts as trace when a thinking section
    follows. A thinking section that never closes (the budget ran out) is
    all trace, so the reply is empty.
    """
    raw = str(text or "")
    if _NATIVE_THINK not in raw and _NATIVE_TEXT not in raw:
        return None
    reply_bits: list[str] = []
    trace_bits: list[str] = []
    mode = "lead"
    pos = 0
    lead = ""
    for match in _NATIVE_TOKEN.finditer(raw):
        chunk = raw[pos:match.start()]
        pos = match.end()
        if mode == "text":
            reply_bits.append(chunk)
        elif mode == "think":
            trace_bits.append(chunk)
        elif mode == "lead":
            lead += chunk
        token = match.group(0)
        if token == _NATIVE_THINK:
            mode = "think"
        elif token == _NATIVE_TEXT:
            mode = "text"
        else:
            # <|end_message|>, <|message_model|>, <|content_model_end_sampling|>, ...
            mode = "none"
    tail = raw[pos:]
    if mode == "text":
        reply_bits.append(tail)
    elif mode in ("think", "lead"):
        trace_bits.append(tail)
    if lead.strip():
        if _NATIVE_THINK in raw:
            trace_bits.insert(0, lead)
        else:
            reply_bits.insert(0, lead)
    reply = "\n".join(bit.strip() for bit in reply_bits if bit.strip())
    trace = "\n".join(bit.strip() for bit in trace_bits if bit.strip())
    return reply, trace


def _native_trace(text: str) -> str:
    split = _split_native(text)
    return split[1] if split else ""


def _strip_think(text: str) -> str:
    """Drop think tags. Text after the last closer is the reply.

    Inkling's native sections are split first: only <|content_text|> stays.
    """
    if not text:
        return ""
    native = _split_native(text)
    if native is not None:
        text = native[0]
    if "<|" in text:
        text = _NATIVE_TOKEN.sub("", text)
    if not text:
        return ""
    lower = text.lower()
    cut = -1
    closer_len = 0
    for closer in _THINK_CLOSERS:
        idx = lower.rfind(closer)
        if idx > cut:
            cut = idx
            closer_len = len(closer)
    if cut != -1:
        text = text[cut + closer_len :]
    text = _THINK_CLOSED.sub("", text)
    text = _THINK_OPEN.sub("", text)
    return text.strip()


def _as_text(content) -> str:
    """Model content as text. OpenRouter may return a list of parts."""
    return _strip_think(_parts_text(content, keep_reasoning=False))


def _raw_content_text(content) -> str:
    """Content before think-stripping, so a typed tool call can still be read."""
    return _parts_text(content, keep_reasoning=True).strip()


def _content_reasoning(content) -> str:
    """Reasoning parts OpenRouter puts beside the reply text."""
    if not isinstance(content, list):
        return ""
    bits: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "").strip().lower()
        if kind not in _REASONING_PARTS:
            continue
        text = _strip_think(
            _parts_text(item.get("text") or item.get("content"), keep_reasoning=True)
        ).strip()
        if text and text not in bits:
            bits.append(text)
    return "\n".join(bits).strip()


def _reasoning_text(msg: dict | None) -> str:
    if not isinstance(msg, dict):
        return ""
    chunks: list[str] = []
    for key in ("reasoning", "reasoning_content"):
        text = _strip_think(_parts_text(msg.get(key), keep_reasoning=True)).strip()
        if text and text not in chunks:
            chunks.append(text)
    extra = _content_reasoning(msg.get("content"))
    if extra and extra not in chunks:
        chunks.append(extra)
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, str) and item.strip() and item.strip() not in chunks:
                chunks.append(item.strip())
            elif isinstance(item, dict):
                bit = item.get("text") or item.get("summary") or item.get("content")
                text = _strip_think(_parts_text(bit, keep_reasoning=True)).strip()
                if text and text not in chunks:
                    chunks.append(text)
    return "\n".join(chunks).strip()


_THINK_BODY = re.compile(
    r"<(?:think|thinking|thought|thoughts|reasoning|analysis)\b[^>]*>"
    r"([\s\S]*?)"
    r"</(?:think|thinking|thought|thoughts|reasoning|analysis)>",
    re.IGNORECASE,
)


def _trace_text(msg: dict | None) -> str:
    """Reasoning fields plus any think block written into the reply."""
    chunks: list[str] = []
    reasoned = _reasoning_text(msg)
    if reasoned:
        chunks.append(reasoned)
    raw_bits: list[str] = []
    if isinstance(msg, dict):
        raw_bits.append(_raw_content_text(msg.get("content")))
        for key in ("reasoning", "reasoning_content"):
            raw_bits.append(_parts_text(msg.get(key), keep_reasoning=True))
    for raw in raw_bits:
        native = _native_trace(raw or "")
        if native and native not in chunks:
            chunks.append(native)
        closed = False
        for inner in _THINK_BODY.findall(raw or ""):
            bit = inner.strip()
            if bit and bit not in chunks:
                chunks.append(bit)
                closed = True
        if closed:
            continue
        match = _THINK_UNCLOSED.search(raw or "")
        if not match:
            continue
        bit = match.group(1).strip()
        if bit and bit not in chunks:
            chunks.append(bit)
    return "\n\n".join(chunks).strip()


_THINK_UNCLOSED = re.compile(
    r"<(?:think|thinking|thought|thoughts|reasoning|analysis)\b[^>]*>([\s\S]*)$",
    re.IGNORECASE,
)


def _keep_reasoning(data: dict, model: str) -> None:
    """Hand a separate trace to the reasoning window. The reply stays in chat."""
    if not isinstance(data, dict) or data.get("error"):
        return
    msg = _extract_message(data)
    text = _trace_text(msg)
    if not text:
        return
    if len(text) > 8000:
        text = text[:7999].rstrip() + "…"
    try:
        from core.gui_bridge import reasoning
        reasoning(_provider_label(), str(model or ""), text)
    except Exception:
        pass


# Reasoning written as plain prose, outside any think tag. A Discord reply
# talks to people ("you"), not about "the user", and does not plan itself.
_PROSE_TALKS_ABOUT_USER = re.compile(
    r"\b(?:the|this) user(?:'s)?\s+(?:asks?|asked|is asking|says?|said|wants?|wanted|seems|"
    r"mentioned|is (?:saying|referring|talking|trying)|just|posted|sent|shared|replied)\b",
    re.IGNORECASE,
)
# One of these alone marks a planning transcript (live 2026-11-30 Inkling:
# 'Keep it short... Draft: "..." Hmm, that's decent', 'The message "the" is
# ambiguous. Maybe they want...').
_PROSE_STRONG = tuple(re.compile(p, re.IGNORECASE) for p in (
    # A labelled draft of the reply: Draft: "..." / Draft 2: ... / Final reply:
    r"(?:^|[\s.!?])(?:draft(?:\s*\d+)?|final (?:reply|answer|response)|possible (?:reply|response)|"
    r"option \d+|attempt \d+)\s*:\s*[\"\u201c'*]",
    r"(?:^|[.!?]\s+)draft(?:\s*\d+)?\s*:",
    # Commentary on its own draft.
    r"\bhmm,?\s+(?:that'?s|this is|that is) (?:decent|good|fine|okay|ok|better|too long|"
    r"too short|close)\b",
    # Reading the incoming message as a task.
    r"\bthe (?:message|request|question|input) [\"\u201c'][^\"\u201d']{0,80}[\"\u201d'] "
    r"(?:is|seems|could be|might be) (?:ambiguous|unclear|vague|short|a (?:greeting|question|typo))\b",
    r"\b(?:maybe|perhaps|probably) the user (?:wants?|means?|is asking)\b",
    r"\bso I should\b",
    r"\b(?:I|we) (?:need|have) to (?:respond|reply|answer) (?:as|in character|with|briefly)\b",
))
_PROSE_PLANNING = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bI should (?:describe|respond|reply|answer|say|keep|mention|acknowledge|point out|probably|"
    r"stay|be|make|ask|note|explain)\b",
    r"\bI need to (?:describe|respond|reply|answer|figure|check|make sure|keep|stay)\b",
    r"\blet me (?:think|describe|figure|check|craft|draft|consider)\b",
    r"\bmy (?:reply|response|answer) (?:should|will|needs)\b",
    r"\bI'?ll (?:respond|reply|describe|answer|go with|keep it)\b",
    r"\b(?:stay|staying|keep|keeping) in character\b",
    r"\bEche(?:'s)? (?:persona|personality|should|would)\b",
    r"\b(?:so|okay|ok|alright),? (?:the|they|so) (?:user|image|message|request)\b",
    r"(?:^|[.!?]\s+)keep it (?:short|brief|casual|simple|light|punchy|snappy)\b",
    r"(?:^|[.!?]\s+)hmm,",
    r"\b(?:the )?(?:reply|response|answer) should be\b",
    r"\blet'?s (?:go with|write|respond|reply|keep it|craft|try)\b",
    r"(?:^|[.!?]\s+)alternatively,",
    r"\bthey (?:might|may|could) (?:want|mean|be asking)\b",
    r"\b(?:maybe|perhaps|probably) (?:they|he|she) (?:want|wants|mean|means|are asking|is asking)\b",
    r"\bis (?:ambiguous|unclear)\b",
))


def reasoning_prose(text: str) -> bool:
    """True when a reply is the model's own reasoning written as prose.

    Live 2026-11-30 14:09 ET Inkling posted "So the image is the result of
    that edit. The user asks what it's supposed to be. I should describe
    it. ..." after an empty think block; 15:29/15:35 ET it posted 'Keep it
    short... Draft: "..." Hmm, that's decent' and 'The message "the" is
    ambiguous. Maybe they want...'. One talk-about-the-user phrase or one
    strong planning marker, or two weaker planning phrases, mark it; a
    normal reply has none of these.
    """
    body = " ".join(str(text or "").split())
    if not body:
        return False
    if _PROSE_TALKS_ABOUT_USER.search(body):
        return True
    if any(pattern.search(body) for pattern in _PROSE_STRONG):
        return True
    return sum(1 for pattern in _PROSE_PLANNING if pattern.search(body)) >= 2


def planning_prose(text: str) -> bool:
    """Planning or draft text that must not be stored in memory.

    Memory facts are written about "the user", so the talk-about-the-user
    rule is left out here; the strong markers, or two weaker planning
    phrases, still mark it.
    """
    body = " ".join(str(text or "").split())
    if not body:
        return False
    if any(pattern.search(body) for pattern in _PROSE_STRONG if pattern.pattern != r"\bso I should\b"):
        return True
    return sum(1 for pattern in _PROSE_PLANNING if pattern.search(body)) >= 2


def _without_scratchpad(text: str) -> str:
    """Drop a leading planning paragraph when a later paragraph is the reply."""
    raw = (text or "").strip()
    if not raw:
        return ""
    parts = [part.strip() for part in re.split(r"\n\s*\n", raw) if part.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        if len(parts[0]) > 80 and _SCRATCH_LINE.match(parts[0]):
            return ""
        return raw
    if all(_SCRATCH_LINE.match(part) for part in parts):
        return ""
    kept = list(parts)
    while len(kept) > 1 and _SCRATCH_LINE.match(kept[0]):
        kept.pop(0)
    return "\n\n".join(kept).strip()


def _bare_prompt_line(line: str) -> str:
    """Drop a bullet, a number, and surrounding emphasis from one echoed line."""
    text = (line or "").strip()
    text = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", text)
    return text.strip("*_` ").strip()


def _worksheet_continue(line: str) -> bool:
    """Lines that belong to a thinking-process block, not the post."""
    if not line.strip():
        return True
    if not re.match(r"^(?:[-*+]|\d+[.)])\s+", line.strip()):
        return False
    bare = _bare_prompt_line(line)
    if not bare:
        return True
    if _INSTRUCTION_ECHO.match(bare) or _FIELD_BULLET.match(bare):
        return True
    if _WORKSHEET_OPEN.match(bare):
        return True
    return False


def _subject_echo_cut(lines: list[str]) -> int | None:
    """Index of a Today: weekday line that is the thread-subject template."""
    for index, line in enumerate(lines):
        if not _TODAY_STAMP.match(line.strip()):
            continue
        for nxt in lines[index + 1 : index + 4]:
            stripped = nxt.strip()
            if not stripped:
                continue
            if _THREAD_LABEL.match(stripped):
                return index
            break
    return None


def _drop_worksheet(text: str) -> str:
    """Drop an echoed fill worksheet. Phase 1 Title: and Plan: lines stay."""
    raw = (text or "").strip()
    if not raw:
        return ""
    lines = raw.splitlines()
    cut = _subject_echo_cut(lines)
    if cut is not None:
        lines = lines[:cut]
    kept: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if _WORKSHEET_OPEN.match(stripped) or _WORKSHEET_OPEN.match(_bare_prompt_line(stripped)):
            index += 1
            while index < len(lines) and _worksheet_continue(lines[index]):
                index += 1
            continue
        bare = _bare_prompt_line(stripped)
        if stripped and (_INSTRUCTION_ECHO.match(bare) or _LABEL_ONLY.match(bare)):
            index += 1
            continue
        kept.append(lines[index])
        index += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _visible_reply(text: str) -> str:
    """The finished reply. Think tags, a scratchpad, and an echoed worksheet stay out."""
    text = _strip_think(text or "")
    match = None
    for match in _ANSWER_LABEL.finditer(text):
        pass
    if match is not None:
        tail = text[match.end() :].strip()
        if tail:
            text = tail
    return drop_safety_labels(_drop_worksheet(_without_scratchpad(text)))


def _extract_content(data: dict) -> str | None:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if content is None:
        return None
    return _as_text(content)


def _choice_finish_reason(data: dict) -> str:
    try:
        return str(data["choices"][0].get("finish_reason") or "")
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def _extract_message(data: dict) -> dict | None:
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(msg, dict):
        return None
    # Ignore provider image-generation payloads (OpenRouter message.images).
    if "images" in msg:
        msg = {key: value for key, value in msg.items() if key != "images"}
    return msg


def _parse_tool_arguments(arguments) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            loaded = json.loads(arguments)
        except Exception:
            return {}
        return loaded if isinstance(loaded, dict) else {}
    return {}


def _tool_calls_from_message(msg) -> list[dict]:
    """OpenAI-style tool_calls from a Groq SDK message or a REST message dict."""
    if isinstance(msg, dict):
        raw_calls = msg.get("tool_calls")
    else:
        raw_calls = getattr(msg, "tool_calls", None)
    out: list[dict] = []
    for tc in raw_calls or []:
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            name = fn.get("name") if isinstance(fn, dict) else None
            arguments = fn.get("arguments") if isinstance(fn, dict) else None
        else:
            fn = getattr(tc, "function", None)
            name = getattr(fn, "name", None) if fn is not None else None
            arguments = getattr(fn, "arguments", None) if fn is not None else None
        if not name:
            continue
        out.append({"name": str(name), "arguments": _parse_tool_arguments(arguments)})
    return out


def _tools_unsupported(err: str) -> bool:
    """True when the provider rejected the tools parameter, not the prompt."""
    low = _error_text(err).lower()
    if "tool" not in low and "function" not in low:
        return False
    return any(
        marker in low
        for marker in (
            "not support",
            "unsupported",
            "unknown parameter",
            "unrecognized",
            "extra fields",
            "invalid",
            "does not",
            "wasn't",
            "was not",
        )
    )


def _relax_request(kwargs: dict, err: str) -> bool:
    """Drop one unsupported option so the same chat can be retried."""
    changed = False
    low = _error_text(err).lower()
    if "reasoning_effort" in kwargs and (
        "reasoning_effort" in low or _reasoning_must_stay_on(low)
    ):
        kwargs.pop("reasoning_effort", None)
        changed = True
    if "reasoning_format" in kwargs and "reasoning_format" in low:
        kwargs.pop("reasoning_format", None)
        changed = True
    # A rejection of this flag is not a rejection of tools themselves.
    if "parallel_tool_calls" in kwargs and "parallel_tool_calls" in low:
        kwargs.pop("parallel_tool_calls", None)
        changed = True
        low = low.replace("parallel_tool_calls", "")
    if "tools" in kwargs and _tools_unsupported(low):
        kwargs.pop("tools", None)
        kwargs.pop("tool_choice", None)
        kwargs.pop("parallel_tool_calls", None)
        changed = True
    return changed


def _messages_have_images(messages) -> bool:
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in _MEDIA_PART_TYPES:
                return True
    return False


def _images_rejected(err: str) -> bool:
    """Drop pictures and retry the same turn as text.

    A text model answers 400 when the user message contains a picture.
    Ollama also answers 400 when the picture's vision tokens overflow the
    loaded context (often 4096). That body is rewritten into the
    "prompt too long" line before this check runs, so the status is gone.
    """
    low = _error_text(err).lower()
    if any(s in low for s in ("429", "rate limit", "rate_limit", "tokens per", "request too large")):
        return False
    if any(s in low for s in ("image", "vision", "multimodal", "image_url", "video_url", "input_audio", "unsupported content")):
        return True
    if any(
        s in low
        for s in (
            "prompt too long",
            "exceeded model limit",
            "exceeds the available context",
            "exceed_context_size",
            "available context size",
        )
    ):
        return True
    return "400" in low or "bad request" in low


def _flatten_image_messages(messages) -> bool:
    """Turn image parts back into the text transcript. Returns True if any changed."""
    if not isinstance(messages, list):
        return False
    changed = False
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        texts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        had_image = any(
            isinstance(part, dict) and part.get("type") in _MEDIA_PART_TYPES for part in content
        )
        if had_image:
            texts.append(IMAGES_DROPPED_NOTE)
        messages[index] = {**msg, "content": "\n".join(texts).strip()}
        changed = True
    return changed


# Sent in place of pictures/video frames the chat model can't take, so it
# says it can't see them instead of guessing (seen 2026-11-18 with a
# text-only Ollama chat model).
IMAGES_DROPPED_NOTE = (
    "[A picture or video was attached, but the current chat model can't see "
    "images, so it wasn't shown to you. Say you can't see it; don't guess, "
    "don't search the web for it, and don't make a new picture or video.]"
)


def _ollama_lacks_vision(url: str, model: str) -> bool:
    """True only when Ollama reports this model's capabilities without vision."""
    if _provider_backend() != "ollama":
        return False
    caps = _ollama_capabilities(url, model)
    return caps is not None and len(caps) > 0 and "vision" not in caps


def _attach_images(messages: list, images: list) -> list:
    if not images:
        return messages
    attached = False
    out = []
    for msg in messages:
        if (
            not attached
            and isinstance(msg, dict)
            and msg.get("role") == "user"
            and isinstance(msg.get("content"), str)
        ):
            out.append(
                {
                    **msg,
                    "content": [
                        {"type": "text", "text": msg["content"]},
                        *images,
                    ],
                }
            )
            attached = True
        else:
            out.append(msg)
    return out


# ---------------------------------------------------------------------------
# Format system prompt (plain text — no required thoughts tags)
# ---------------------------------------------------------------------------
def _job_name(job: str | None, concise: bool) -> str:
    """A missing job is a channel turn. Local chat passes plain itself."""
    del concise
    picked = (job or "").strip()
    return picked or "channel"


def _format_system_prompt(
    memory_block: str = "",
    *,
    job: str = "channel",
    tool_note: str = "",
    extra: str = "",
    voice: str | None = None,
    tools: list | None = None,
) -> str:
    """One system message. The user turn is the work, so memory is not repeated here."""
    del memory_block, tool_note
    spoken = get_personality_prompt() if voice is None else voice
    return system_text(
        job=(job or "channel").strip() or "channel",
        tools=tools,
        voice=spoken or "",
        admin=extra or "",
        room=REPLY_MAX_CHARS,
    )


def tool_schema_tokens(tools: list | None) -> int:
    """Estimated tokens for the tool JSON sent in payload["tools"].

    The server renders those schemas into the prompt, so they take room in
    the window the same as the system text. Not counting them let a prompt
    that "fit" overflow a 4096 window with a 400.
    """
    if not tools:
        return 0
    from core.ctx_budget import est_tokens

    try:
        text = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        text = str(tools)
    return est_tokens(text)


_VISION_PATCH_PX = 32
_MIN_IMAGE_TOKENS = 256
_DEFAULT_IMAGE_TOKENS = 512
_IMAGE_OVERHEAD_TOKENS = 32


_DEFAULT_VIDEO_TOKENS = 1536
_DEFAULT_AUDIO_TOKENS = 512


def _single_image_tokens(part) -> int:
    """Estimated vision/media tokens for one OpenAI-style media content part."""
    import base64
    import io
    import math

    if isinstance(part, dict):
        ptype = part.get("type")
        if ptype == "video_url":
            return _DEFAULT_VIDEO_TOKENS
        if ptype == "input_audio":
            return _DEFAULT_AUDIO_TOKENS
    url = part.get("image_url") if isinstance(part, dict) else None
    if isinstance(url, dict):
        url = url.get("url")
    url_s = str(url or "")
    if url_s.startswith("data:") and "," in url_s:
        try:
            raw = base64.b64decode(url_s.split(",", 1)[1])
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as img:
                w, h = img.size
            if w > 0 and h > 0:
                patches = math.ceil(w / _VISION_PATCH_PX) * math.ceil(h / _VISION_PATCH_PX)
                return max(_MIN_IMAGE_TOKENS, patches) + _IMAGE_OVERHEAD_TOKENS
        except Exception:
            pass
    return _DEFAULT_IMAGE_TOKENS


_OVERFLOW_SHRINK_EDGE = 512


def _shrink_parts_for_overflow(images: list | None, edge: int = _OVERFLOW_SHRINK_EDGE):
    """Smaller copies of attached pictures, for one more try after a context overflow.

    Returns a new list, or None when nothing could be made smaller. Video and
    audio parts are kept as they are. A smaller copy of a picture that was
    already cleared for this turn stays cleared (same pixels, fewer of them).
    """
    import base64
    import io

    if not images:
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    out = []
    changed = False
    derived: list[str] = []
    cleared = _precleared_images.get(frozenset())
    for part in images:
        url = part.get("image_url") if isinstance(part, dict) else None
        if isinstance(url, dict):
            url = url.get("url")
        url_s = str(url or "")
        if not (isinstance(part, dict) and part.get("type") == "image_url" and url_s.startswith("data:") and "," in url_s):
            out.append(part)
            continue
        try:
            raw = base64.b64decode(url_s.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as opened:
                opened.seek(0)
                w, h = opened.size
                if max(w, h) <= edge or w < 1 or h < 1:
                    out.append(part)
                    continue
                scale = edge / float(max(w, h))
                rgb = opened.convert("RGB")
                rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85, optimize=True)
            new_url = "data:image/jpeg;base64," + base64.standard_b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            out.append(part)
            continue
        new_part = {**part, "image_url": {**(part.get("image_url") if isinstance(part.get("image_url"), dict) else {}), "url": new_url}}
        out.append(new_part)
        changed = True
        if cleared and url_s in cleared:
            derived.append(new_url)
    if not changed:
        return None
    if derived:
        _precleared_images.set(frozenset(set(cleared) | set(derived)))
    return out


def image_parts_tokens(images: list | None) -> int:
    """Estimated vision tokens for attached image_url parts.

    Vision models (e.g. Qwen-VL / llama.cpp --mmproj) encode each image into
    hundreds of tokens inside the same context window. Not counting them let
    a 4096-token budget fill up with text and overflow on image turns
    (live 2026-12-28).
    """
    if not images:
        return 0
    return sum(_single_image_tokens(part) for part in images)


def turn_room_tokens(
    *,
    tools: list | None = None,
    extra_system: str | None = None,
    include_tool_note: bool = True,
    concise: bool = True,
    job: str | None = None,
    reply_tokens: int | None = None,
    images: list | None = None,
) -> int:
    """Tokens left for the user turn, the same way chat_messages counts them."""
    from core.ctx_budget import current_budget, overhead_tokens

    system_prompt = _format_system_prompt(
        "",
        job=_job_name(job, concise),
        tools=tools if tools and include_tool_note else None,
        extra=extra_system or "",
        voice=None,
    )
    fixed = (
        overhead_tokens(system_prompt)
        + tool_schema_tokens(tools)
        + image_parts_tokens(images)
    )
    return current_budget(fixed_tokens=fixed, reply_tokens=reply_tokens).available_tokens


async def condense_turn_prompt(prompt: str, **room_args) -> str:
    """The prompt, with memory sections condensed when it does not fit. Never raises."""
    from core.ctx_budget import est_tokens

    try:
        room = turn_room_tokens(**room_args)
        if est_tokens(prompt) <= room:
            return prompt
        from core.ctx_condense import condense_to_fit

        return await condense_to_fit(prompt, available_tokens=room)
    except Exception as exc:
        from core.debuglog import dprint

        dprint(f"[ctx] condense skipped: {type(exc).__name__}")
        return prompt


_PROACTIVE_IMAGE_EDGES = (768, 512, 384, 256)


def _fit_images_to_budget(
    images: list,
    *,
    fixed_text_tokens: int,
    prompt: str,
    reply_tokens: int | None = None,
) -> list:
    """Shrink attached pictures proactively when they would starve the user turn.

    Live 2027-01-02 00:24 ET: with owner/full tool schemas (~3,000-3,500 tokens)
    on a 4096-token window, a 1024 px photo (~1,056 vision tokens) pushed
    fixed_tokens past the window, clipping the 4,353-char prompt down to 204
    chars ("Attachment: FB_IMG_17988669000 …[clipped]"). Downscaling the picture
    before fit_user_turn keeps both the picture and the user message intact.
    """
    if not images:
        return []
    from core.ctx_budget import (
        DEFAULT_REPLY_TOKENS,
        MARGIN,
        _MIN_PROMPT_TOKENS,
        chat_ctx,
        est_tokens,
    )

    ctx = chat_ctx()
    min_reply = DEFAULT_REPLY_TOKENS
    if reply_tokens is not None:
        try:
            min_reply = max(0, min(int(reply_tokens), DEFAULT_REPLY_TOKENS))
        except (TypeError, ValueError):
            min_reply = DEFAULT_REPLY_TOKENS
    need_prompt = min(est_tokens(prompt), _MIN_PROMPT_TOKENS) if prompt else 0
    limit = ctx - MARGIN
    current = list(images)
    img_tok = image_parts_tokens(current)
    if fixed_text_tokens + img_tok + need_prompt + min_reply <= limit:
        return current
    for edge in _PROACTIVE_IMAGE_EDGES:
        shrunk = _shrink_parts_for_overflow(current, edge=edge)
        if shrunk is None:
            continue
        new_tok = image_parts_tokens(shrunk)
        # Keep a smaller copy when it lowers the estimated vision budget, or
        # when the request would still overflow the window outright.
        if new_tok < img_tok or (fixed_text_tokens + img_tok + min_reply >= limit):
            current = shrunk
            img_tok = new_tok
            if fixed_text_tokens + img_tok + need_prompt + min_reply <= limit:
                break
        else:
            break
    return current


def chat_messages(
    prompt: str,
    *,
    memory_block: str = "",
    tools: list | None = None,
    extra_system: str | None = None,
    include_tool_note: bool = True,
    concise: bool = True,
    job: str | None = None,
    images: list | None = None,
    voice: str | None = None,
    reply_tokens: int | None = None,
) -> list:
    """System message first, then the user turn. Pictures stay on the user turn."""
    chosen = _job_name(job, concise)
    system_prompt = _format_system_prompt(
        memory_block,
        job=chosen,
        tools=tools if tools and include_tool_note else None,
        extra=extra_system or "",
        voice=voice,
    )
    from core.ctx_budget import bind_fixed, fit_user_turn, overhead_tokens, reset_fixed

    text_fixed = overhead_tokens(system_prompt) + tool_schema_tokens(tools)
    fitted_images = _fit_images_to_budget(
        list(images or []),
        fixed_text_tokens=text_fixed,
        prompt=prompt,
        reply_tokens=reply_tokens,
    )
    fixed = text_fixed + image_parts_tokens(fitted_images)
    token = bind_fixed(fixed)
    try:
        user = fit_user_turn(prompt, reply_tokens=reply_tokens)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user},
        ]
        return _attach_images(messages, fitted_images)
    finally:
        reset_fixed(token)


# ---------------------------------------------------------------------------
# Groq SDK helper (cloud path only)
# ---------------------------------------------------------------------------
async def _groq_sdk_call(
    messages: list,
    *,
    model: str,
    max_completion_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    reasoning_effort: str | None = "none",
    reasoning_format: str | None = None,
    stream: bool = False,
    tools: list | None = None,
) -> str | dict:
    """
    On success, returns {"content", "finish_reason"} and, when tools were
    sent, "tool_calls". A stream returns the joined text. Failure is
    {"error": "..."}. reasoning_effort defaults to "none" so native
    chain-of-thought stays out of the reply.
    """
    messages = await _outgoing_messages_async(messages)
    try:
        from groq import AsyncGroq
    except ImportError:
        return {
            "error": (
                "The `groq` package is not installed. "
                "Run: pip install groq   (and add it to requirements.txt)"
            )
        }

    api_key = _api_key()
    if not api_key:
        return {"error": _missing_key_error()}

    client = AsyncGroq(api_key=api_key)

    kwargs: dict = {
        "model": _safe_chat_model(model),
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_completion_tokens,
        "top_p": top_p,
        "stream": stream,
        "stop": None,
    }
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if reasoning_format:
        kwargs["reasoning_format"] = reasoning_format
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
        kwargs["parallel_tool_calls"] = False

    async def _create(kw: dict) -> str | dict:
        completion = await client.chat.completions.create(**kw)
        try:
            _audit_http(completion, getattr(completion, "id", None), outcome="success", request=kw)
        except Exception:
            pass
        if kw.get("stream"):
            parts: list[str] = []
            async for chunk in completion:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    parts.append(delta)
            text = "".join(parts)
            from core.blocklist import REFUSAL
            return REFUSAL if await _output_blocked(text) else text
        choice = completion.choices[0]
        msg = choice.message
        content = getattr(msg, "content", None) or ""
        if not isinstance(content, str):
            content = str(content or "")
        reasoned = getattr(msg, "reasoning", None) or ""
        if not isinstance(reasoned, str):
            reasoned = str(reasoned or "")
        out = {
            "content": content,
            "reasoning": reasoned.strip(),
            "finish_reason": getattr(choice, "finish_reason", None) or "",
        }
        if kw.get("tools"):
            out["tool_calls"] = _tool_calls_from_message(msg)
        from core.blocklist import REFUSAL
        if await _output_blocked(out.get("content"), tool_calls=out.get("tool_calls")):
            out["content"] = REFUSAL
            out["tool_calls"] = []
        return out

    try:
        return await _create(kwargs)
    except Exception as e:
        err = str(e) or type(e).__name__
        # Drop reasoning_effort, pictures, or tools if this model rejects
        # them, then keep the existing single quota retry.
        if _messages_have_images(kwargs.get("messages")) and _images_rejected(err):
            if _flatten_image_messages(kwargs.get("messages")):
                try:
                    return await _create(kwargs)
                except Exception as e_image:
                    err = str(e_image) or type(e_image).__name__
        for _ in range(2):
            if not _relax_request(kwargs, err):
                break
            try:
                return await _create(kwargs)
            except Exception as e2:
                err = str(e2) or type(e2).__name__
        wait = quota_retry_seconds(err)
        if wait is not None:
            await asyncio.sleep(wait)
            try:
                return await _create(kwargs)
            except Exception as e3:
                err = str(e3) or type(e3).__name__
        return {
            "error": (
                f"Groq SDK error: {err}\n"
                f"model=`{model}` | [{_config_snapshot()}]"
            )
        }


# ---------------------------------------------------------------------------
# MAIN MODEL CALL — Discord + local chat
# ---------------------------------------------------------------------------
@dataclass
class ModelTurn:
    """One chat completion. tool_calls is empty on a normal reply."""

    reply: str
    thoughts: str
    tool_calls: list = field(default_factory=list)
    quota: bool = False
    # True when the provider stopped on the token cap. The reply may end mid-sentence.
    cut: bool = False
    error_code: str = ""


def _quota_turn() -> ModelTurn:
    return ModelTurn("sorry, i'm being rate limited, check back later", "", [], True)


def _error_turn(error_msg: str, error_code: str = "") -> ModelTurn:
    turn = ModelTurn(
        _public_error(error_msg),
        f"({_provider_label()} error: {error_msg})",
        [],
        False,
    )
    turn.error_code = str(error_code or "")
    if turn.error_code:
        set_error_code(turn.error_code)
    return turn


async def call_groq_turn(
    prompt: str,
    user_id: int | None = None,
    max_completion_tokens: int | None = None,
    tools: list | None = None,
    extra_system: str | None = None,
    images: list | None = None,
    include_tool_note: bool = True,
    concise: bool = True,
    job: str | None = None,
) -> ModelTurn:
    """Chat completion for Discord; see ``_call_groq_turn``.

    Marks this as the reply request, so a clock reaction on the user's
    message (core.wait_clock) goes away once the request reaches the model.
    """
    from core.wait_clock import reply_call

    with reply_call():
        return await _call_groq_turn(
            prompt, user_id, max_completion_tokens, tools, extra_system, images,
            include_tool_note, concise, job,
        )


async def _call_groq_turn(
    prompt: str,
    user_id: int | None = None,
    max_completion_tokens: int | None = None,
    tools: list | None = None,
    extra_system: str | None = None,
    images: list | None = None,
    include_tool_note: bool = True,
    concise: bool = True,
    job: str | None = None,
) -> ModelTurn:
    """
    Chat completion for Discord. `tools` is an OpenAI-style tool list.
    A quota miss returns no tool calls, so the caller does not run tools
    or start another request on that turn.
    """
    from core.blocklist import REFUSAL
    from core.safety import MinorsBlocked

    local_chat = _is_local_chat(user_id)
    if max_completion_tokens is None:
        if local_chat:
            max_completion_tokens = local_completion_tokens()
        else:
            max_completion_tokens = channel_completion_tokens()
    else:
        max_completion_tokens = clamp_completion_tokens(
            max_completion_tokens, CHAT_COMPLETION_TOKENS
        )
    from core.ctx_budget import clamp_reply_tokens

    max_completion_tokens = clamp_reply_tokens(max_completion_tokens)
    visible_tokens = max_completion_tokens
    max_completion_tokens = _first_call_tokens(
        max_completion_tokens, local_chat=local_chat, backend=_provider_backend(), model=_model(),
    )
    # Memory larger than the window is condensed after this reply
    # (core.turn_order), not on the way in. fit_user_turn still clips
    # if this turn cannot fit.
    # user_id stays so callers do not change. The pins are already on the user turn.
    messages = chat_messages(
        prompt,
        memory_block="",
        tools=tools,
        extra_system=extra_system,
        include_tool_note=include_tool_note,
        concise=concise,
        job=job,
        images=images,
        reply_tokens=max_completion_tokens,
    )

    model = _model()
    backend = _provider_backend()
    raw = ""
    original = ""
    calls: list = []
    reason = ""
    msg = None

    if backend == "cloud":
        effort = "none"
        parsed = None
        budget = max_completion_tokens
        if reasoning_enabled():
            # Parsed keeps the trace out of the reply text. The extra room
            # is for that trace, so the short reply can still finish.
            effort = None
            parsed = "parsed"
            budget = max_completion_tokens + _think_room()
        from core.wait_clock import started as _reply_started

        _reply_started()
        try:
            result = await _groq_sdk_call(
                messages,
                model=model,
                max_completion_tokens=budget,
                temperature=0.6,
                top_p=0.95,
                reasoning_effort=effort,
                reasoning_format=parsed,
                stream=False,
                tools=tools or None,
            )
        except MinorsBlocked:
            return ModelTurn(REFUSAL, "", [], False)

        if isinstance(result, dict) and "error" in result:
            error_msg = result["error"]
            if is_quota_error(error_msg):
                return _quota_turn()
            return _error_turn(error_msg, result.get("code") or "")

        if isinstance(result, str):
            msg = {"role": "assistant", "content": result}
            calls = []
            reason = ""
        else:
            msg = {
                "role": "assistant",
                "content": result.get("content") or "",
                "reasoning": result.get("reasoning") or "",
            }
            calls = list(result.get("tool_calls") or [])
            reason = str(result.get("finish_reason") or "")
        _keep_reasoning({"choices": [{"message": msg}]}, model)
        original = _raw_content_text(msg.get("content"))
        raw = _message_text(msg)
        if not original.strip():
            original = raw
    else:
        if _needs_key(backend) and not _api_key():
            err = _missing_key_error()
            return ModelTurn(_public_error(err), f"({err})", [], False)
        if _model_must_be_saved(backend) and not (model or "").strip():
            err = _no_model_text()
            return ModelTurn(_public_error(err), f"({err})", [], False)

        url = _api_url()
        try:
            payload = await _build_payload(
                messages, model, max_tokens=max_completion_tokens, temperature=0.7
            )
        except MinorsBlocked:
            return ModelTurn(REFUSAL, "", [], False)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if backend in CLOUD_REPLY_BACKENDS and max_completion_tokens > visible_tokens:
            payload["_visible"] = visible_tokens
            if backend == "openrouter" and _reasoning_for(payload) and "reasoning" not in payload:
                # Discord never shows the trace: keep it short and out of the reply.
                payload["reasoning"] = {"effort": "low", "exclude": True}
        if backend == "llamacpp" and not _reasoning_for(payload) and _thinks_anyway(model):
            # A model that always thinks: let it think in its own tags, with
            # room for the trace, and keep the trace out of the reply. The
            # empty-think prefill made Inkling reason in plain prose after
            # the closed block, and that prose was posted (live 2026-11-30
            # 14:09 ET: "So the image is ... The user asks ... I should
            # describe it."). Summarizer JSON keeps the prefill: its grammar
            # allows no prose.
            _think_in_tags(payload)
        if _messages_have_images(payload.get("messages")) and _ollama_lacks_vision(
            url, str(payload.get("model") or "")
        ):
            _flatten_image_messages(payload.get("messages"))
        data = await _ollama_post(url, payload, _headers(), 90)

        if isinstance(data, dict) and "error" in data and _is_overflow_reply(data["error"]):
            # The estimate was short (tokens are guessed from characters, or
            # vision patches took more room than estimated). Ask once more as
            # if the window were a quarter smaller while keeping attached
            # images, before ever dropping images. The server and Settings
            # stay as they are.
            retry = await _overflow_retry(
                prompt, model, url, max_completion_tokens,
                tools=tools, extra_system=extra_system, images=images,
                include_tool_note=include_tool_note, concise=concise, job=job,
            )
            if retry is not None:
                payload, data = retry

        if (
            isinstance(data, dict)
            and "error" in data
            and images
            and _is_overflow_reply(data["error"])
            and _messages_have_images(payload.get("messages"))
        ):
            # Condensing text was not enough: the pictures themselves take the
            # room (live 2027-01-01 03:10 ET: 4337 tokens twice, then the
            # pictures were dropped and Eche said it only got the filename).
            # Send smaller copies of the pictures before ever dropping them.
            smaller_images = _shrink_parts_for_overflow(images)
            if smaller_images is not None:
                retry = await _overflow_retry(
                    prompt, model, url, max_completion_tokens,
                    tools=tools, extra_system=extra_system, images=smaller_images,
                    include_tool_note=include_tool_note, concise=concise, job=job,
                )
                if retry is not None:
                    payload, data = retry

        if (
            isinstance(data, dict)
            and "error" in data
            and _messages_have_images(payload.get("messages"))
            and _images_rejected(data["error"])
            and _flatten_image_messages(payload.get("messages"))
        ):
            data = await _ollama_post(url, payload, _headers(), 90)

        if isinstance(data, dict) and "error" in data and tools and _tools_unsupported(data["error"]):
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            data = await _ollama_post(url, payload, _headers(), 90)

        if isinstance(data, dict) and "error" in data:
            error_msg = _error_text(data["error"])
            if is_quota_error(error_msg):
                return _quota_turn()
            return _error_turn(error_msg, data.get("code") or "")

        reason = _choice_finish_reason(data)
        msg = _extract_message(data)
        calls = _tool_calls_from_message(msg) if msg and payload.get("tools") else []
        if msg is None and not calls:
            error_msg = (
                f"{_provider_label()} bad response shape — no choices[0].message.content. "
                f"keys={list(data.keys()) if isinstance(data, dict) else type(data)} "
                f"| [{_config_snapshot()}]"
            )
            return _error_turn(error_msg)
        original = _raw_content_text(msg.get("content")) if msg else ""
        raw = _message_text(msg) if msg else ""
        if msg and not original.strip():
            original = raw

        if (
            backend == "llamacpp"
            and msg is not None
            and not calls
            and not (raw or "").strip()
            and _trace_text(msg)
            and (not local_chat or not reasoning_enabled())
        ):
            # The reply is only a trace: the thinking spent the whole budget
            # (live 2026-11-30: every Discord reply stopped at n_gen=80 with no
            # text, even on short prompts). Ask once more with thinking off and
            # a bigger budget. Discord never shows a trace, so the channel
            # retries even when thinking is on in Settings, and gets extra room
            # because its own cap is tiny.
            if not _reasoning_for(payload) or payload.get("_prefilled"):
                _note_thinks_anyway(model)  # thinking was asked off and it thought anyway
            retry = await _trace_only_retry(
                prompt, model, url, visible_tokens,
                tools=tools, extra_system=extra_system, images=images,
                include_tool_note=include_tool_note, concise=concise, job=job,
                flatten=bool(images) and not _messages_have_images(payload.get("messages")),
                room=0 if local_chat else CHANNEL_TRACE_RETRY_ROOM,
            )
            if not local_chat:
                _note_channel_trace_retry(visible_tokens, retry)
            if retry is not None:
                retry_msg, retry_reason = retry
                retry_raw = _message_text(retry_msg)
                if retry_raw.strip() and not local_chat and reasoning_prose(_visible_reply(retry_raw)):
                    # The retry still reads like planning: never posted. An
                    # empty reply makes Discord use the fallback line.
                    _note_retry_prose(retry_raw)
                    retry_msg = {**retry_msg, "content": "", "reasoning_content": retry_raw}
                    retry_raw = ""
                if retry_raw.strip() or _trace_text(retry_msg):
                    msg = retry_msg
                    reason = retry_reason
                    raw = retry_raw
                    original = _raw_content_text(msg.get("content")) or retry_raw

    if not calls and (original or "").strip():
        # Model typed the call instead of using the tool API. Read it from
        # the raw text, before think tags are taken out of the reply.
        try:
            from core.tools import calls_from_model_text, registered_names
            calls = calls_from_model_text(original, registered_names())
        except Exception:
            calls = []

    if not (raw or "").strip() and _trace_text(msg):
        # The trace belongs in the reasoning window. A dot is not the reply,
        # and a second generation would only think again. Discord stays
        # silent; desktop chat says so and shows the trace.
        reply, thoughts = "", ""
        if local_chat and not calls:
            reply = _trace_only_reply(_trace_text(msg))
        reason = ""
    else:
        reply, thoughts = _finalize_sections(raw)
    quota = reply.strip().lower().startswith("sorry, i'm being rate limited")
    if quota:
        calls = []
    cut = reply_was_cut(reason) and not calls and not quota
    # A longer generation (thinking headroom, or a reply over the channel
    # target) is posted in full and split across Discord messages. It is
    # not trimmed to the visible cap or ended with an ellipsis.
    if reply.strip() and _quotes_rules(reply):
        # The model read the old safety footer back. Never posted: an empty
        # reply makes the caller use its fallback line.
        reply, cut = "", False
    if await _output_blocked(reply, thoughts, tool_calls=calls):
        return ModelTurn(REFUSAL, "", [], False)
    return ModelTurn(reply, thoughts, calls, quota, cut)


OVERFLOW_RETRY_SHARE = 0.75


def _is_overflow_reply(error) -> bool:
    from core.ctx_budget import is_overflow_error

    text = _error_text(error) if not isinstance(error, str) else error
    low = (text or "").lower()
    return (
        is_overflow_error(text)
        or "chat context too small" in low
        or "prompt too long" in low
        or "exceeded model limit" in low
    )


async def _overflow_retry(
    prompt: str,
    model: str,
    url: str,
    visible: int,
    *,
    tools=None,
    extra_system=None,
    images=None,
    include_tool_note: bool = True,
    concise: bool = True,
    job=None,
):
    """One more call after a context overflow, budgeted for 75% of the window.

    Returns (payload, data), or None when it could not be built.
    """
    from core import ctx_budget
    from core.safety import MinorsBlocked

    window = ctx_budget.chat_ctx()
    token = ctx_budget._ctx_override.set(max(ctx_budget.CTX_MIN // 2, int(window * OVERFLOW_RETRY_SHARE)))
    try:
        reply = ctx_budget.clamp_reply_tokens(visible)
        smaller = await condense_turn_prompt(
            prompt, tools=tools, extra_system=extra_system, include_tool_note=include_tool_note,
            concise=concise, job=job, reply_tokens=reply, images=images,
        )
        messages = chat_messages(
            smaller, memory_block="", tools=tools, extra_system=extra_system,
            include_tool_note=include_tool_note, concise=concise, job=job, images=images,
            reply_tokens=reply,
        )
        try:
            payload = await _build_payload(messages, model, max_tokens=reply, temperature=0.7)
        except MinorsBlocked:
            return None
    finally:
        ctx_budget._ctx_override.reset(token)
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"Prompt was too big for the {window}-token context; condensed and asked again", channel="chat")
    except Exception:
        pass
    try:
        data = await _ollama_post(url, payload, _headers(), 90)
    except Exception:
        return None
    return payload, data


# llama.cpp models whose chat template ignores enable_thinking=false (live
# 2026-11-30: Inkling-2-Mini and the Qwen3.8 27B GGUF thought for the whole
# 80-, 592- and 616-token budgets with thinking off). Learned per alias on
# the first trace-only reply; after that every thinking-off call to that
# alias closes the think block up front instead of wasting a call.
_THINKS_ANYWAY: set[str] = set()
NO_THINK_PREFILL = "<think>\n\n</think>\n\n"


# These templates thought for the whole channel cap with thinking off
# (live 2026-11-30). Seeded so the first turn after a start does not
# spend a wasted trace-only call to learn that.
_KNOWN_THINKS_ANYWAY = (
    "inkling-2-mini",
    "qwen3.8-27b",
    "qwen3.8-uncensored-27b",
)


def _thinks_anyway(model: str) -> bool:
    key = str(model or "").strip().lower()
    if key in _THINKS_ANYWAY:
        return True
    return any(token in key for token in _KNOWN_THINKS_ANYWAY)


def _note_thinks_anyway(model: str) -> None:
    key = str(model or "").strip().lower()
    if key and key not in _THINKS_ANYWAY:
        _THINKS_ANYWAY.add(key)
        try:
            from core.gui_bridge import log as gui_log

            gui_log(f"{model} keeps thinking with thinking off; chat now lets it think in its tags "
                    "(trace kept out of replies) and memory JSON starts after an empty think block",
                    channel="chat")
        except Exception:
            pass


def _think_in_tags(payload: dict) -> None:
    """llama.cpp: thinking on for this call, so the server parses the trace out."""
    payload["chat_template_kwargs"] = llama_template_kwargs(True)
    payload["_reasoning"] = "on"
    payload["_always_thinks"] = True


def _raw_no_trace(payload: dict, json_mode: bool) -> None:
    """A summarizer call to a model that thinks anyway.

    JSON mode: the server grammar allows only JSON, so the closed empty think
    block stays (Qwen needs it to skip its trace). Prose: think in the
    model's own tags with the thinking budget on top, since an empty <think>
    block made Inkling write its planning as prose.
    """
    if json_mode and payload.get("response_format"):
        _prefill_no_think(payload)
        return
    _think_in_tags(payload)
    payload["max_tokens"] = int(payload.get("max_tokens") or 0) + _think_room()


def _prefill_no_think(payload: dict) -> None:
    """llama.cpp: end the prompt with a closed, empty think block.

    The model continues after </think>, so the whole budget goes to the
    visible reply even when its template ignores enable_thinking. llama.cpp
    refuses an assistant prefill while thinking is on, so thinking is off.
    """
    messages = list(payload.get("messages") or [])
    if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant" \
            and messages[-1].get("content") == NO_THINK_PREFILL:
        return
    messages.append({"role": "assistant", "content": NO_THINK_PREFILL})
    payload["messages"] = messages
    payload["chat_template_kwargs"] = llama_template_kwargs(False)
    payload["_prefilled"] = True


# Cloud backends whose models may reason and bill the reasoning against
# max_tokens. The visible target stays the channel cap (prompt and trim);
# the API gets headroom so a short reasoning pass cannot eat the reply.
CLOUD_REPLY_BACKENDS = frozenset({"cloud", "openrouter", "xai", "meta", "gemini"})
CLOUD_REPLY_HEADROOM = 512


def _first_call_tokens(visible: int, *, local_chat: bool, backend: str, model: str = "") -> int:
    """API max_tokens for one reply whose visible target is `visible`.

    Discord on llama.cpp with thinking on in Settings: room for the trace
    too; an 80-token cap is all trace. Cloud backends: headroom for reasoning
    (live 2026-11-30: OpenRouter models stopped at 80/80 and 160/160 with no
    text). Desktop chat already has a big budget. Still never more than a
    quarter of the window, and never less than the visible target.
    """
    visible = int(visible)
    if local_chat:
        return visible
    from core.ctx_budget import clamp_reply_tokens

    if backend in CLOUD_REPLY_BACKENDS:
        want = max(visible * 4, visible + CLOUD_REPLY_HEADROOM)
        if backend == "meta":
            # _meta_reasoning adds META_REASONING_ROOM on top when it builds the payload.
            want -= META_REASONING_ROOM
        return max(visible, clamp_reply_tokens(want))
    if backend != "llamacpp":
        return visible
    # Every llama.cpp reply gets room for a trace, not only once a model was
    # caught thinking: the first Inkling reply after a start spent the whole
    # 64/80-token channel cap on its trace (live 2026-11-30). The visible
    # reply is posted in full, split across Discord messages if needed.
    return max(visible, clamp_reply_tokens(visible + _think_room()))


def fit_channel_length(text: str, visible: int) -> str:
    """Long output trimmed to about `visible` tokens, at a finished sentence when
    there is one, else at a whole word with an ellipsis. Short text is unchanged.

    Not used on posted Discord replies: those are sent in full and split
    across messages instead.
    """
    from core.ctx_budget import chars_for_tokens, est_tokens

    body = (text or "").strip()
    if not body or est_tokens(body) <= int(visible):
        return text
    head = body[: max(1, chars_for_tokens(int(visible)))]
    finished = complete_sentences(head)
    if finished and len(finished) >= len(head) // 3:
        return finished
    return trim_cut_text(head) or finished


# Extra tokens for the Discord channel retry after a trace-only reply.
CHANNEL_TRACE_RETRY_ROOM = 512


def _note_retry_prose(text: str) -> None:
    """One GUI line when a trace-only retry still came back as planning prose."""
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"Retry still read like the model's planning ({len(text or '')} chars); "
                "posting the fallback line instead", channel="chat")
    except Exception:
        pass


def _note_channel_trace_retry(visible: int, retry) -> None:
    """One GUI line so a channel trace-only reply and its retry show in the log."""
    from core.ctx_budget import clamp_reply_tokens

    if retry is None:
        outcome = "failed"
    elif _message_text(retry[0]).strip():
        outcome = "got a reply"
    else:
        outcome = "still only a trace"
    try:
        from core.gui_bridge import log as gui_log

        gui_log(
            f"Channel reply was only a thinking trace at {int(visible)} tokens; retried with "
            f"thinking in its tags and up to "
            f"{clamp_reply_tokens(max(int(visible) + CHANNEL_TRACE_RETRY_ROOM, int(visible) + _think_room()))} "
            f"tokens: {outcome}",
            channel="chat",
        )
    except Exception:
        pass


async def _trace_only_retry(
    prompt: str,
    model: str,
    url: str,
    visible: int,
    *,
    tools=None,
    extra_system=None,
    images=None,
    include_tool_note: bool = True,
    concise: bool = True,
    job=None,
    flatten: bool = False,
    room: int = 0,
):
    """One more llama.cpp call after a trace-only reply, with real room.

    Thinking stays on, in the model's own tags, with the thinking budget on
    top of the reply, so the server (or _strip_think) keeps the trace out.
    The old retry closed an empty <think> block instead; Inkling has no
    <think> tags and wrote its planning as plain prose after it, and that
    prose was posted (live 2026-11-30 15:29 and 15:35 ET). ``room`` adds
    tokens on top. Still never more than a quarter of the window.
    Returns (message, finish_reason), or None when the call failed.
    """
    from core.ctx_budget import clamp_reply_tokens
    from core.safety import MinorsBlocked

    bigger = clamp_reply_tokens(
        max(
            int(visible) * 2,
            int(visible) + 256,
            int(visible) + max(0, int(room)),
            int(visible) + _think_room(),
        )
    )
    messages = chat_messages(
        prompt,
        memory_block="",
        tools=tools,
        extra_system=extra_system,
        include_tool_note=include_tool_note,
        concise=concise,
        job=job,
        images=images,
        reply_tokens=bigger,
    )
    try:
        payload = await _build_payload(
            messages, model, max_tokens=bigger, temperature=0.7, reasoning=False
        )
    except MinorsBlocked:
        return None
    if _provider_backend() == "llamacpp":
        _think_in_tags(payload)
    else:
        _quiet_reasoning(payload)
    if flatten:
        _flatten_image_messages(payload.get("messages"))
    try:
        data = await _ollama_post(url, payload, _headers(), 90)
    except Exception:
        return None
    if not isinstance(data, dict) or "error" in data:
        return None
    msg = _extract_message(data)
    if not isinstance(msg, dict):
        return None
    return msg, _choice_finish_reason(data)


async def settle_cut_reply(
    turn: ModelTurn,
    prompt: str,
    user_id: int | None = None,
    *,
    max_completion_tokens: int | None = None,
    images: list | None = None,
    job: str | None = None,
) -> ModelTurn:
    """Keep a cut reply intact. Nothing is dropped or ended with an ellipsis.

    One retry with a larger budget when the token cap stopped the model. The
    retry is used only when it has at least as much text as the original.
    Otherwise the original cut text is posted as written, and a reply longer
    than Discord allows is split across messages.
    """
    if max_completion_tokens is None:
        max_completion_tokens = channel_completion_tokens()
    if turn.quota or turn.tool_calls or not turn.cut:
        return turn
    original = turn.reply or ""
    repair_prompt = (
        f"{prompt}\n\n"
        "The reply was cut off. Write the complete answer. "
        "Do not truncate it or end it with an ellipsis."
    )
    try:
        repaired = await call_groq_turn(
            repair_prompt,
            user_id=user_id,
            max_completion_tokens=repair_tokens(max_completion_tokens),
            tools=None,
            images=images,
            include_tool_note=False,
            job=job,
        )
    except Exception:
        return turn
    if repaired.quota:
        return repaired
    new = (repaired.reply or "").strip()
    if not new:
        return turn
    if len(new) >= len(original.strip()):
        return repaired
    return turn


REPAIR_MIN_TOKENS = 160
REPAIR_ROOM = 1024


def repair_tokens(cap: int | None) -> int:
    """Cap for the one repair call: the reply cap plus room for reasoning.

    Twice an 80-token cap was still all reasoning on OpenRouter (live
    2026-11-30). The repaired text is posted in full, not fitted back down.
    """
    try:
        base = int(cap or 0)
    except Exception:
        base = 0
    return max(REPAIR_MIN_TOKENS, max(base, 0) + REPAIR_ROOM)


_TRIM_TAIL = " ,;:-\u2013\u2014([{\"'"


def trim_cut_text(text: str) -> str:
    """A cut reply up to its last whole word, plus an ellipsis. Blank stays blank.

    Not used on posted Discord replies: those keep the cut text as written.
    """
    body = " ".join(str(text or "").split())
    if not body or not re.search(r"\w", body):
        return ""
    words = body.split(" ")
    if len(words) > 1:
        # The last word may be cut mid-word; drop it.
        body = " ".join(words[:-1])
    body = body.rstrip(_TRIM_TAIL).rstrip(".\u2026")
    if not body or not re.search(r"\w", body):
        return ""
    return body + "\u2026"


async def call_groq(
    prompt: str,
    user_id: int | None = None,
    max_completion_tokens: int | None = None,
    job: str = "plain",
):
    """
    Main chat call. Works for both Groq (SDK) and Ollama (REST).
    Returns: (reply_text, detail_text)
    Public Discord / Local should use reply_text.
    Local chat stays `plain` so it is not told to open a Discord thread.
    """
    turn = await call_groq_turn(
        prompt,
        user_id=user_id,
        max_completion_tokens=max_completion_tokens,
        job=job,
    )
    return turn.reply, turn.thoughts


# ---------------------------------------------------------------------------
# SIMPLE CALL — heckles only
# ---------------------------------------------------------------------------
async def call_groq_simple(prompt: str, max_chars: int = 2000):
    """
    Simple call for heckles.
    Returns ONLY the model's text — no thoughts, no tags, no tuples.
    On failure returns ("error", message).
    """
    from core.blocklist import REFUSAL
    from core.safety import MinorsBlocked

    from core.ctx_budget import clamp_reply_tokens, fit_user_turn, overhead_tokens

    max_tokens = clamp_reply_tokens(tokens_for(max_chars))
    prompt = fit_user_turn(
        prompt, fixed_tokens=overhead_tokens(""), reply_tokens=max_tokens
    )
    model = _model()
    backend = _provider_backend()

    messages = [{"role": "user", "content": prompt}]

    if backend == "cloud":
        try:
            result = await _groq_sdk_call(
                messages,
                model=model,
                max_completion_tokens=max_tokens,
                temperature=0.9,
                top_p=0.95,
                reasoning_effort="none",
                stream=False,
            )
        except MinorsBlocked:
            return REFUSAL
        if isinstance(result, dict) and "error" in result:
            return ("error", result["error"])
        text = result.get("content") if isinstance(result, dict) else result
        text = _visible_reply(text or "")
        if "<reply>" in text.lower():
            r, _ = parse_sections(text)
            text = r or text
        return REFUSAL if await _output_blocked(text) else text

    if _needs_key(backend) and not _api_key():
        return ("error", _missing_key_error())
    if _model_must_be_saved(backend) and not (model or "").strip():
        return ("error", _no_model_text())

    url = _api_url()
    try:
        payload = await _build_payload(
            messages, model, max_tokens=max_tokens, temperature=0.9, reasoning=False
        )
    except MinorsBlocked:
        return REFUSAL
    data = await _async_post(url, payload, _headers(), timeout=90)

    if "error" in data:
        return ("error", data["error"])

    msg = _extract_message(data)
    if msg is None:
        return (
            "error",
            f"{_provider_label()} bad response shape (no content). [{_config_snapshot()}]",
        )
    text = _visible_reply(_message_text(msg))
    return REFUSAL if await _output_blocked(text) else text


# ---------------------------------------------------------------------------
# RAW TEXT CALL — summarizer, LawManager, tools
# ---------------------------------------------------------------------------
# Why the last call_groq_raw stopped ("stop", "length", ...) in this task, for
# the summarizers' failure log. Never the reply text.
_raw_finish: contextvars.ContextVar[str] = contextvars.ContextVar("eche_raw_finish", default="")


def last_raw_finish() -> str:
    return _raw_finish.get()


def _json_mode_rejected(error) -> bool:
    low = _error_text(error).lower() if not isinstance(error, str) else error.lower()
    return any(word in low for word in ("response_format", "grammar", "json_schema", "json schema"))


_json_request: contextvars.ContextVar[bool] = contextvars.ContextVar("eche_json_request", default=False)


@contextlib.contextmanager
def json_reply():
    """call_groq_raw inside this block asks for one JSON object (see call_groq_json)."""
    token = _json_request.set(True)
    try:
        yield
    finally:
        _json_request.reset(token)


async def call_groq_json(
    prompt: str,
    model: str | None = None,
    max_completion_tokens: int = 1024,
    temperature: float | None = None,
) -> str:
    """call_groq_raw for a reply that must be one JSON object (summarizers).

    max_tokens is the caller's, already sized to the window (not the chat
    reply quarter), and llama.cpp is asked for response_format json_object so
    the model cannot write prose or a trace before the JSON.
    """
    with json_reply():
        return await call_groq_raw(prompt, model, max_completion_tokens, temperature)


async def call_groq_raw(
    prompt: str,
    model: str | None = None,
    max_completion_tokens: int = 512,
    temperature: float | None = None,
) -> str:
    """
    Sends a prompt and returns ONLY the model's text.
    Optional model= overrides the chat model (memory summarizer).
    temperature defaults to 0.4; the memory summarizer asks for 0.2.
    Called through call_groq_json, the reply is asked for as JSON.
    """
    json_mode = _json_request.get()
    temp = 0.4 if temperature is None else float(temperature)
    from core.blocklist import REFUSAL
    from core.ctx_budget import clamp_reply_tokens, fit_user_turn, overhead_tokens
    from core.safety import MinorsBlocked

    _raw_finish.set("")
    if not json_mode:
        max_completion_tokens = clamp_reply_tokens(max_completion_tokens)
    prompt = fit_user_turn(
        prompt, fixed_tokens=overhead_tokens(""), reply_tokens=max_completion_tokens
    )
    use_model = (model or "").strip() or _model()
    backend = _provider_backend()
    messages = [{"role": "user", "content": prompt}]

    if backend == "cloud":
        # Thinking models spend this budget on a trace and the summary comes
        # back empty. The SDK default asks for the answer only. A model that
        # rejects that retries without it. OpenRouter uses the REST path
        # below and does not send reasoning_effort.
        try:
            result = await _groq_sdk_call(
                messages,
                model=use_model,
                max_completion_tokens=max_completion_tokens,
                temperature=temp,
                top_p=0.95,
                stream=False,
            )
        except MinorsBlocked:
            return REFUSAL
        if isinstance(result, dict) and "error" in result:
            return f"ERROR: {result['error']}"
        if isinstance(result, dict):
            text = drop_safety_preamble(_strip_think(result.get("content") or ""))
        else:
            text = drop_safety_preamble(_strip_think(result or ""))
        return REFUSAL if await _output_blocked(text) else text

    if _needs_key(backend) and not _api_key():
        return f"ERROR: {_missing_key_error()}"
    if _model_must_be_saved(backend) and not (use_model or "").strip():
        return f"ERROR: {_no_model_text()}"

    url = _api_url()
    try:
        payload = await _build_payload(
            messages,
            use_model,
            max_tokens=max_completion_tokens,
            temperature=temp,
            reasoning=False,
        )
    except MinorsBlocked:
        return REFUSAL
    llama = backend == "llamacpp"
    if llama and json_mode:
        # A grammar from the server: JSON from the first token, no prose or trace.
        payload["response_format"] = {"type": "json_object"}
    if llama and _thinks_anyway(use_model):
        _raw_no_trace(payload, json_mode)
    data = await _async_post(url, payload, _headers(), timeout=90)
    if isinstance(data, dict) and "error" in data and payload.get("response_format") \
            and _json_mode_rejected(data["error"]):
        # An older server without JSON mode: ask once more without it.
        payload.pop("response_format", None)
        data = await _async_post(url, payload, _headers(), timeout=90)

    if "error" in data:
        return f"ERROR: {data['error']}"
    _raw_finish.set(str(_choice_finish_reason(data) or ""))

    msg = _extract_message(data)
    if msg is None:
        return (
            f"ERROR: {_provider_label()} bad response shape (no content). "
            f"[{_config_snapshot()}]"
        )
    text = drop_safety_preamble(_strip_think(_message_text(msg)))
    if llama and not text.strip() and _trace_text(msg) and not payload.get("_prefilled") \
            and not payload.get("_retried_trace"):
        # A first call can still be all trace, even when the model was
        # already known to think anyway (live: the memory summarizer got
        # 616 tokens of trace and no JSON). Once more with the thinking
        # budget on top, starting after a closed think block.
        _note_thinks_anyway(use_model)
        payload["_retried_trace"] = True
        _raw_no_trace(payload, json_mode)
        data = await _async_post(url, payload, _headers(), timeout=90)
        if "error" in data:
            return f"ERROR: {data['error']}"
        msg = _extract_message(data)
        _raw_finish.set(str(_choice_finish_reason(data) or ""))
        text = drop_safety_preamble(_strip_think(_message_text(msg))) if msg is not None else ""
    # Still empty: the caller retries the fold later instead of storing a trace.
    return REFUSAL if await _output_blocked(text) else text
