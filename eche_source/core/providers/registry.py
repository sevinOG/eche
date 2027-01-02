# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Cloud and local chat slots. Pure: no Qt, no core.runtime, no network of its own.

fetch_models talks only through the session the caller passes in. The model
cache stores ids and a UTC timestamp. It never stores a key.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

# Substrings that mark a non-chat model id. Matched case-insensitively.
_NON_CHAT = (
    "whisper",
    "tts",
    "guard",
    "embed",
    "moderation",
    "image",
    "imagine",
    "video",
)

_KEY_REFUSED = "The key was refused. Check it and try again."
_LIST_FAILED = "The model list could not be fetched. Try again."
_UNKNOWN = "Unknown provider."

_LOCK = threading.Lock()


@dataclass(frozen=True)
class Slot:
    id: str
    label: str
    base: str
    alternates: tuple[str, ...] = ()
    family: str = "openai"
    backend: str = ""
    needs_key: bool = False
    key_label: str = ""


# TODO(verify): Meta's public base could not be checked offline.
_META_BASE = "https://api.meta.ai/v1"
_META_ALT = "https://api.llama.com/compat/v1"
_XAI_BASE = "https://api.x.ai/v1"
_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"

SLOTS: tuple[Slot, ...] = (
    Slot(
        "xai",
        "xAI",
        _XAI_BASE,
        family="openai",
        backend="xai",
        needs_key=True,
        key_label="Imagine xAI key",
    ),
    Slot(
        "meta",
        "Meta",
        _META_BASE,  # TODO(verify)
        alternates=(_META_ALT,),
        family="openai",
        backend="meta",
        needs_key=True,
        key_label="META_API_KEY",
    ),
    Slot(
        "groq",
        "Groq",
        "https://api.groq.com/openai/v1",
        family="groq_sdk",
        backend="cloud",
        needs_key=True,
        key_label="GROQ_API_KEY",
    ),
    Slot(
        "openrouter",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        family="openai",
        backend="openrouter",
        needs_key=True,
        key_label="OPENROUTER_API_KEY",
    ),
    Slot(
        "gemini",
        "Gemini",
        _GEMINI_BASE,
        family="openai",
        backend="gemini",
        needs_key=True,
        key_label="GEMINI_API_KEY",
    ),
    Slot(
        "llamacpp",
        "llama.cpp",
        "",
        family="openai",
        backend="llamacpp",
        needs_key=False,
        key_label="",
    ),
    Slot(
        "ollama",
        "Ollama",
        "",
        family="ollama",
        backend="ollama",
        needs_key=False,
        key_label="",
    ),
)

SLOT_ORDER: tuple[str, ...] = tuple(slot.id for slot in SLOTS)
_BY_ID: dict[str, Slot] = {slot.id: slot for slot in SLOTS}
_BY_BACKEND: dict[str, Slot] = {slot.backend: slot for slot in SLOTS}


def _norm(url: str) -> str:
    return (url or "").strip().rstrip("/")


def slot_for_backend(backend: str) -> Slot | None:
    name = (backend or "").strip().lower()
    if name == "groq":
        name = "cloud"
    elif name in ("google", "google-gemini"):
        name = "gemini"
    return _BY_BACKEND.get(name)


def backend_for_slot(slot_id: str) -> str:
    slot = _BY_ID.get((slot_id or "").strip().lower())
    return slot.backend if slot else ""


def is_openai_rest(backend: str) -> bool:
    slot = slot_for_backend(backend)
    return bool(slot and slot.family == "openai")


def _resolve(slot) -> Slot | None:
    if isinstance(slot, Slot):
        return _BY_ID.get(slot.id)
    return _BY_ID.get(str(slot or "").strip().lower())


def base_for(kind: str, requested: str = "") -> str:
    """Slot base, or an allowed alternate. Anything else is ignored.

    An unknown kind returns requested with one trailing slash removed.
    """
    slot = _resolve(kind)
    if slot is None:
        return _norm(requested)
    allowed = {_norm(slot.base)}
    for alt in slot.alternates:
        allowed.add(_norm(alt))
    want = _norm(requested)
    if want and want in allowed:
        return want
    return _norm(slot.base)


def is_chat_id(model_id: str) -> bool:
    text = (model_id or "").strip().lower()
    if not text:
        return False
    return not any(part in text for part in _NON_CHAT)


def key_for(slot_id: str) -> str:
    """Key for this slot, read now. Never cached and never logged.

    xAI reuses the Imagine key (config xai_api_key). A blank or unreadable key is "".
    """
    name = (slot_id or "").strip().lower()
    if name in ("groq", "cloud"):
        return (os.environ.get("GROQ_API_KEY") or "").strip()
    if name == "openrouter":
        return (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if name == "meta":
        return (os.environ.get("META_API_KEY") or "").strip()
    if name == "xai":
        try:
            from core.secrets import xai_key

            return xai_key()
        except Exception:
            return ""
    if name in ("gemini", "google", "google-gemini"):
        env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if env_key:
            return env_key
        try:
            from core.secrets import load_all

            return str(load_all().get("gemini_api_key") or "").strip()
        except Exception:
            return ""
    return ""


def _on_event_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _status_of(response) -> int | None:
    raw = getattr(response, "status_code", None)
    if raw is None:
        raw = getattr(response, "status", None)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _audit_fetch(slot_id: str, outcome: str, status: int | None) -> None:
    """One api row: slot, outcome, status code. No URL, key, or model id."""
    try:
        from core.audit import api

        extra: dict = {"slot": slot_id}
        if status is not None:
            extra["status_code"] = int(status)
        api("models", outcome=outcome, **extra)
        return
    except Exception:
        pass
    try:
        from core.debuglog import dprint

        dprint(f"[models] slot={slot_id} outcome={outcome}")
    except Exception:
        pass


def fetch_models(slot, key: str, session, *, base_url: str = "") -> list[str]:
    """GET {base}/models. Chat ids only, sorted, de-duplicated.

    401/403 raises PermissionError. Any other failure raises RuntimeError.
    Neither message contains the key, the URL, or the response body.
    base_url is used only when it is the slot base or an allowed alternate.
    """
    found = _resolve(slot)
    if found is None or not found.base:
        raise ValueError(_UNKNOWN)
    if _on_event_loop_thread():
        raise RuntimeError(_LIST_FAILED)
    base = base_for(found.id, base_url) if base_url else _norm(found.base)
    if not base:
        raise ValueError(_UNKNOWN)
    url = base + "/models"
    # A GET has no body and no Content-Type. Exactly "Bearer <key>", cleaned.
    from core.secrets import bearer_header

    headers = {"Accept": "application/json"}
    token = bearer_header(key)
    if token:
        headers["Authorization"] = token
    status: int | None = None
    try:
        response = session.get(url, headers=headers, timeout=15, allow_redirects=False)
        status = _status_of(response)
        if status in (401, 403):
            _audit_fetch(found.id, "error", status)
            raise PermissionError(_KEY_REFUSED)
        if status != 200:
            _audit_fetch(found.id, "error", status)
            raise RuntimeError(_LIST_FAILED)
        payload = response.json()
    except (PermissionError, RuntimeError):
        raise
    except Exception:
        _audit_fetch(found.id, "error", status)
        raise RuntimeError(_LIST_FAILED) from None
    if not isinstance(payload, dict):
        _audit_fetch(found.id, "error", status)
        raise RuntimeError(_LIST_FAILED)
    rows = payload.get("data")
    if not isinstance(rows, list):
        _audit_fetch(found.id, "error", status)
        raise RuntimeError(_LIST_FAILED)
    seen: set[str] = set()
    ids: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        model_id = str(row.get("id") or "").strip()
        if found.id == "gemini" and model_id.startswith("models/"):
            model_id = model_id[len("models/"):]
        if not is_chat_id(model_id) or model_id in seen:
            continue
        seen.add(model_id)
        ids.append(model_id)
    ids.sort()
    _audit_fetch(found.id, "success", status)
    return ids


def cache_path() -> str:
    from core.paths import user_dir

    return os.path.join(user_dir(), "config", "model_cache.json")


def _empty_view() -> dict:
    return {"models": [], "fetched_at": "", "error": "", "key_set": False}


def _read_cache() -> dict:
    path = cache_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _slot_view(data: dict, slot_id: str) -> dict:
    row = data.get(slot_id)
    if not isinstance(row, dict):
        return _empty_view()
    models = row.get("models")
    if not isinstance(models, list):
        models = []
    clean = [str(item) for item in models if isinstance(item, str)]
    fetched = row.get("fetched_at")
    return {
        "models": clean,
        "fetched_at": str(fetched) if isinstance(fetched, str) else "",
        "error": "",
        "key_set": False,
    }


def _write_cache(data: dict) -> None:
    """Atomically replace the cache. A failure leaves the previous file in place."""
    path = cache_path()
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="model_cache.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def _store_models(slot_id: str, models: list[str]) -> str:
    stamp = datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _LOCK:
        data = _read_cache()
        # Keep only the public shape. A key must not land in this file.
        data[slot_id] = {"fetched_at": stamp, "models": list(models)}
        _write_cache(data)
    return stamp


def _cached(slot_id: str) -> dict:
    with _LOCK:
        return _slot_view(_read_cache(), slot_id)


def models_for(slot, key: str, session, *, refresh: bool = False, base_url: str = "") -> dict:
    """Cached model ids. No key and no refresh both return the cache.

    A failed refresh keeps the cached ids and adds a plain error.
    A good refresh replaces that slot's entry. Other slots are left alone.
    """
    found = _resolve(slot)
    if found is None:
        raise ValueError(_UNKNOWN)
    token = (key or "").strip()
    view = _cached(found.id)
    view["key_set"] = bool(token)
    if found.id in ("llamacpp", "ollama"):
        # Local slots have no /models. Callers use the GGUF folder or /api/tags.
        return view
    if not token or not refresh:
        return view
    if _on_event_loop_thread():
        raise RuntimeError(_LIST_FAILED)
    try:
        models = fetch_models(found, token, session, base_url=base_url)
    except (PermissionError, RuntimeError, ValueError) as exc:
        message = str(exc).strip() or _LIST_FAILED
        view["error"] = message
        return view
    except Exception:
        view["error"] = _LIST_FAILED
        return view
    try:
        stamp = _store_models(found.id, models)
    except Exception:
        # The previous file is unchanged. Keep that list and surface a plain error.
        view["error"] = _LIST_FAILED
        return view
    return {"models": models, "fetched_at": stamp, "error": "", "key_set": True}
