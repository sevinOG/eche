# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""llama.cpp chat slot.

Host-owned servers (ECHE_RUNTIME_URL, loopback only) are posted to directly.
A managed server is used only when B2 and C are installed, and only through
core.local_queue.run_local. This module never starts a server itself and
never calls prepare, residency, or a locked manager method.

ECHE_RUNTIME_KEY is optional. When the host sets it, the chat POST and the
/props probe send it as a bearer token. It is not logged.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import sys
import threading
import time
from urllib.parse import urlsplit

_NOT_INSTALLED = "The built-in llama.cpp runtime is not installed in this build."
_LOOPBACK = "ECHE_RUNTIME_URL must be a loopback address."
_QUEUE_OFF = (
    "ECHE_LOCAL_QUEUE is off, and the built-in llama.cpp runtime needs the "
    "local queue to share the GPU safely. Turn it back on."
)
_NO_MODEL = (
    "No model is chosen for llama.cpp (local). "
    "Pick one in Settings -> Provider & Model."
)
_CANNOT_SIZE = "Cannot size the model; it was not loaded."
_TOO_LARGE = "The local server response was too large."
_CONN = "llama.cpp (local) connection failed."
_BODY_CAP = 2 * 1024 * 1024
_PROPS_TTL = 60.0
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

_HOST_SEM = None
_HOST_SEM_LOOP = None
_PROPS = {"url": "", "at": 0.0, "n_ctx": None}
_PROPS_LOCK = threading.Lock()
_TEMPLATE_EFFORT_MODE: dict[str, str] = {}
_TEMPLATE_EFFORT_LOCK = threading.Lock()
_TEMPLATE_EFFORT_CAP = 64


def clear_template_effort_cache() -> None:
    with _TEMPLATE_EFFORT_LOCK:
        _TEMPLATE_EFFORT_MODE.clear()


def _scrub(text: str) -> str:
    raw = str(text or "")
    secret = (os.environ.get("ECHE_RUNTIME_KEY") or "").strip()
    if secret and len(secret) >= 8 and secret in raw:
        raw = raw.replace(secret, "[redacted]")
    return raw


def _fallback_chat_ctx() -> int:
    # Replaced by B2's core.runtime.config.chat_ctx when that module is present.
    try:
        text = str(__import__("core.secrets", fromlist=["public_value"]).public_value("chat_ctx") or "").strip()
        return min(8192, max(2048, int(text))) if text else 4096
    except Exception:
        return 4096


def _base_ctx() -> int:
    try:
        from core.runtime.config import chat_ctx

        return int(chat_ctx())
    except Exception:
        return _fallback_chat_ctx()


def _mod(name: str):
    """Import ``name`` even when a prior import left it off its package."""
    import importlib

    parent, _, child = name.rpartition(".")
    if parent:
        try:
            importlib.import_module(parent)
        except Exception:
            pass
    module = importlib.import_module(name)
    package = sys.modules.get(parent) if parent else None
    if package is not None and getattr(package, child, None) is not module:
        try:
            setattr(package, child, module)
        except Exception:
            pass
    return module


def _runtime_parts() -> tuple[bool, str]:
    """True when B2's runtime modules and C's engine= queue argument exist."""
    try:
        chat_client = _mod("core.runtime.chat_client")
        config = _mod("core.runtime.config")
        gguf = _mod("core.runtime.gguf")
        manager = _mod("core.runtime.manager")
        server = _mod("core.runtime.server")
        swap = _mod("core.runtime.swap")
    except Exception:
        return False, _NOT_INSTALLED
    needed = (
        (config, "chat_ctx"),
        (config, "find_server_exe"),
        (gguf, "discover"),
        (gguf, "GgufEntry"),
        (chat_client, "ChatHandle"),
        (chat_client, "assert_loopback"),
        (server, "loopback_session"),
        (swap, "chat_footprint"),
        (manager, "get_manager"),
    )
    for module, name in needed:
        if not hasattr(module, name):
            return False, _NOT_INSTALLED
    try:
        local_queue = _mod("core.local_queue")

        params = inspect.signature(local_queue.run_local).parameters
    except Exception:
        return False, _NOT_INSTALLED
    if "engine" not in params:
        return False, _NOT_INSTALLED
    return True, ""


def _queue_enabled() -> bool:
    try:
        local_queue = _mod("core.local_queue")

        return bool(local_queue.enabled())
    except Exception:
        return False


def _host_raw() -> str:
    return (os.environ.get("ECHE_RUNTIME_URL") or "").strip()


def _host_name(url: str) -> str:
    try:
        host = urlsplit(url).hostname or ""
    except Exception:
        return ""
    return host.strip().lower().strip("[]")


def _loopback(url: str) -> bool:
    text = (url or "").strip()
    if not text.lower().startswith(("http://", "https://")):
        return False
    return _host_name(text) in _LOOPBACK_HOSTS


def _completions_url(url: str) -> str:
    text = url.strip().rstrip("/")
    if text.endswith("/v1/chat/completions"):
        return text
    if text.endswith("/v1"):
        return text + "/chat/completions"
    return text + "/v1/chat/completions"


def _props_url(url: str) -> str:
    text = url.strip().rstrip("/")
    if text.endswith("/v1/chat/completions"):
        text = text[: -len("/v1/chat/completions")]
    elif text.endswith("/v1"):
        text = text[: -len("/v1")]
    return text + "/props"


def host_chat_url() -> str:
    """Loopback chat URL, or "" when the host did not set a usable one."""
    raw = _host_raw()
    if not raw or not _loopback(raw):
        return ""
    return _completions_url(raw)


def _open_session():
    import requests

    session = requests.Session()
    session.trust_env = False
    session.proxies = {"http": None, "https": None}
    return session


def _auth_headers() -> dict:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    key = (os.environ.get("ECHE_RUNTIME_KEY") or "").strip()
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


# Effort names Inkling 2's template accepts (an unknown name raises there).
_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})



# The Qwen4 chat template (atomic_qwen4) accepts only these effort names and
# raises "Jinja Exception: Unexpected reasoning effort none" for "none".
_QWEN_EFFORTS = ("xhigh", "high", "low", "off")
# Names that mean "do not think".
_OFF_WORDS = frozenset({"", "none", "off", "false", "0", "no", "null"})
# Effort names llama.cpp probes, plus "off".
_KNOWN_EFFORTS = _EFFORTS | {"off"}


def _fit_template_effort(kwargs: dict, levels=None) -> None:
    """Rewrite chat_template_kwargs["reasoning_effort"] so the template accepts it.

    ``levels`` is the template's reasoning_effort_levels from GET /props, or
    None when unknown.

    Reasoning off ("none", blank, "off"):
    - template lists "none" (Inkling): send "none".
    - otherwise: send "off" (Qwen4 accepts it when enable_thinking is false
      or absent). If that template rejects "off", the retry sends "none".
    Reasoning on: keep a name the template lists; otherwise use "low" when
    that is listed or the levels are unknown, else "high" or the first listed
    level that is not an off word.
    """
    if not isinstance(kwargs, dict):
        return
    known = None
    if isinstance(levels, (list, tuple, set, frozenset)):
        known = {str(x).strip().lower() for x in levels if str(x).strip()}
        if not known:
            known = None
    thinking = kwargs.get("enable_thinking")
    has_effort = "reasoning_effort" in kwargs
    raw = kwargs.get("reasoning_effort")
    effort = raw.strip().lower() if isinstance(raw, str) else ("" if raw is None else str(raw).strip().lower())

    if thinking is False or (has_effort and effort in _OFF_WORDS):
        if thinking is True and effort in _OFF_WORDS:
            # enable_thinking=true with effort off is a conflict on Qwen4.
            kwargs["reasoning_effort"] = _on_effort("low", known)
            return
        if known is not None and "none" in known:
            # Inkling: "none" is its off switch, and a missing effort means heavy thinking.
            kwargs["reasoning_effort"] = "none"
            return
        if known is None and thinking is False and not has_effort:
            # Only enable_thinking=false was asked for; leave it alone.
            return
        # Qwen4 rejects "none". "off" is valid with enable_thinking false or absent.
        kwargs["reasoning_effort"] = "off"
        return

    if not has_effort:
        return
    if effort not in _KNOWN_EFFORTS or (known is not None and effort not in known):
        kwargs["reasoning_effort"] = _on_effort(effort, known)
    elif effort != raw:
        kwargs["reasoning_effort"] = effort


def _on_effort(wanted: str, known) -> str:
    if known is None:
        return wanted if wanted in _QWEN_EFFORTS and wanted != "off" else "low"
    if wanted in known and wanted not in _OFF_WORDS:
        return wanted
    for name in ("low", "high", "medium", "xhigh"):
        if name in known:
            return name
    for name in sorted(known):
        if name not in _OFF_WORDS:
            return name
    return "low"


_LEVELS: dict[str, tuple[float, list | None]] = {}
_LEVELS_LOCK = threading.Lock()
_LEVELS_TTL = 300.0


def clear_template_levels_cache() -> None:
    with _LEVELS_LOCK:
        _LEVELS.clear()


def _template_levels(session, url: str, headers: dict):
    """reasoning_effort_levels of the loaded template from GET /props, or None.

    Cached per server URL. Never raises: unknown levels fall back to "off".
    """
    getter = getattr(session, "get", None)
    if getter is None:
        return None
    try:
        props = _props_url(url)
    except Exception:
        return None
    now = time.monotonic()
    with _LEVELS_LOCK:
        hit = _LEVELS.get(props)
        if hit is not None and (now - hit[0]) < _LEVELS_TTL:
            return hit[1]
    levels = None
    try:
        response = getter(props, headers=headers, timeout=2, allow_redirects=False)
        if int(getattr(response, "status_code", 0) or 0) == 200:
            data = response.json()
            caps = data.get("chat_template_caps") if isinstance(data, dict) else None
            if isinstance(caps, dict) and isinstance(caps.get("reasoning_effort_levels"), list):
                levels = [str(x) for x in caps["reasoning_effort_levels"]]
    except Exception:
        levels = None
    with _LEVELS_LOCK:
        if len(_LEVELS) >= 32:
            _LEVELS.clear()
        _LEVELS[props] = (now, levels)
    return levels


def _wire_body(payload: dict, *, model: str = "", levels=None) -> dict:
    body = {
        key: value
        for key, value in (payload or {}).items()
        if not str(key).startswith("_")
    }
    effort = body.pop("reasoning_effort", None)
    body.pop("reasoning", None)
    # llama-server ignores a top-level reasoning_effort; the template reads it
    # from chat_template_kwargs (Inkling 2 defaults to 0.9 without it). A
    # caller's explicit chat_template_kwargs value wins.
    kwargs = body.get("chat_template_kwargs")
    kwargs = dict(kwargs) if isinstance(kwargs, dict) else {}
    if "reasoning_effort" not in kwargs and isinstance(effort, str) and effort.strip().lower() in _EFFORTS:
        kwargs["reasoning_effort"] = effort.strip().lower()
    _fit_template_effort(kwargs, levels)
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    if isinstance(body.get("messages"), list):
        # Strict templates (Qwen) raise on a system message that is not first.
        from core.providers.template_roles import normalize

        body["messages"] = normalize(body["messages"])
    if model:
        body["model"] = model
    return body


def _read_capped(response) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    reader = getattr(response, "iter_content", None)
    if reader is None:
        raw = getattr(response, "content", b"") or b""
        if isinstance(raw, str):
            raw = raw.encode("utf-8", errors="replace")
        return raw[:_BODY_CAP], len(raw) > _BODY_CAP
    for chunk in reader(65536):
        if not chunk:
            continue
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8", errors="replace")
        total += len(chunk)
        if total > _BODY_CAP:
            return b"".join(chunks), True
        chunks.append(chunk)
    return b"".join(chunks), False


_ERROR_BODY_CHARS = 120


def _extract_error_message(body) -> str:
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body[:4096]).decode("utf-8", errors="replace")
    text = str(body or "")[:4096]
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error", parsed)
        if isinstance(err, dict):
            err = err.get("message") or err.get("msg") or err.get("detail") or ""
        if isinstance(err, str) and err.strip():
            text = err
    return text


def _error_detail(body, secrets=()) -> str:
    """One short line from an error body. Keys are removed and the length is capped."""
    text = _extract_error_message(body)
    text = _scrub(text)
    for secret in secrets or ():
        secret = str(secret or "")
        if len(secret) >= 8:
            text = text.replace(secret, "[redacted]")
    # Never a traceback, only its last line.
    if "Traceback (most recent call last)" in text:
        lines = [line for line in text.splitlines() if line.strip()]
        text = lines[-1] if lines else ""
    elif "While executing " in text or "Jinja Exception:" in text:
        err_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("Error:")]
        if err_lines:
            text = err_lines[-1]
    text = " ".join(text.split())
    if len(text) > _ERROR_BODY_CHARS:
        text = text[: _ERROR_BODY_CHARS - 3].rstrip() + "..."
    return text


def _template_effort_rejected(status: int, error_text: str, wire: dict) -> bool:
    if status not in (400, 500):
        return False
    kwargs = wire.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or "reasoning_effort" not in kwargs:
        return False
    low = (error_text or "").lower()
    mentions_effort = (
        "reasoning effort" in low
        or "reasoning_effort" in low
        or "conflicting thinking" in low
    )
    if not mentions_effort:
        return False
    return any(
        marker in low
        for marker in (
            "jinja",
            "raise_exception",
            "unexpected reasoning",
            "supported efforts",
            "conflicting thinking",
            "invalid reasoning",
        )
    )


def _choose_template_effort_mode(wire: dict, error_text: str) -> str | None:
    kwargs = wire.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or "reasoning_effort" not in kwargs:
        return None
    # When enable_thinking is already present (e.g. Qwen4), dropping
    # reasoning_effort lets enable_thinking control thinking cleanly without
    # conflicting with templates that reject "none" or disagree on effort names.
    sent = str(kwargs.get("reasoning_effort") or "").strip().lower()
    if sent == "off" and "unknown reasoning_effort" in (error_text or "").lower():
        # Inkling rejects "off" and ignores enable_thinking; "none" is its off switch.
        return "none"
    if "enable_thinking" in kwargs:
        return "drop"
    if sent == "none" and re.search(r"\boff\b", (error_text or "").lower()):
        return "off"
    if sent == "off":
        # A template that rejects "off" (Inkling) takes "none" as its off switch.
        return "none"
    return "drop"


def _apply_template_effort_mode(wire: dict, mode: str) -> dict:
    kwargs = wire.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or "reasoning_effort" not in kwargs:
        return wire
    adapted = dict(wire)
    new_kwargs = dict(kwargs)
    if mode == "off" and str(new_kwargs.get("reasoning_effort") or "").strip().lower() == "none":
        new_kwargs["reasoning_effort"] = "off"
    elif mode == "none":
        new_kwargs["reasoning_effort"] = "none"
    elif mode == "drop":
        new_kwargs.pop("reasoning_effort", None)
    if new_kwargs:
        adapted["chat_template_kwargs"] = new_kwargs
    else:
        adapted.pop("chat_template_kwargs", None)
    return adapted


def _post_chat_sync(
    session,
    url: str,
    payload: dict,
    *,
    model: str = "",
    headers: dict,
    timeout: float,
    secrets=(),
) -> dict:
    wire = _wire_body(payload, model=model, levels=_template_levels(session, url, headers))
    cache_key = f"{url}|{model or wire.get('model') or ''}"
    with _TEMPLATE_EFFORT_LOCK:
        cached_mode = _TEMPLATE_EFFORT_MODE.get(cache_key)
    if cached_mode:
        wire = _apply_template_effort_mode(wire, cached_mode)
    try:
        response = session.post(
            url,
            json=wire,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
    except Exception:
        return {"error": _CONN}
    try:
        status_i = int(getattr(response, "status_code", None))
    except (TypeError, ValueError):
        return {"error": _CONN}
    if status_i == 200:
        return _json_body(response, secrets)
    raw_err = _error_body(response)
    err_text = _extract_error_message(raw_err)
    if _template_effort_rejected(status_i, err_text, wire):
        mode = _choose_template_effort_mode(wire, err_text)
        if mode:
            adapted = _apply_template_effort_mode(wire, mode)
            if adapted != wire:
                with _TEMPLATE_EFFORT_LOCK:
                    if len(_TEMPLATE_EFFORT_MODE) >= _TEMPLATE_EFFORT_CAP:
                        _TEMPLATE_EFFORT_MODE.clear()
                    _TEMPLATE_EFFORT_MODE[cache_key] = mode
                try:
                    retry_resp = session.post(
                        url,
                        json=adapted,
                        headers=headers,
                        timeout=timeout,
                        allow_redirects=False,
                        stream=True,
                    )
                except Exception:
                    return {"error": _CONN}
                return _json_body(retry_resp, secrets)
    return _status_error(status_i, raw_err, secrets)


def _status_error(status: int, body=None, secrets=()) -> dict:
    detail = _error_detail(body, secrets) if body else ""
    if detail:
        return {"error": f"llama.cpp (local) HTTP {int(status)}: {detail}"}
    return {"error": f"llama.cpp (local) HTTP {int(status)}."}


def _error_body(response) -> bytes:
    try:
        raw, _too_big = _read_capped(response)
        return raw[:4096]
    except Exception:
        try:
            return str(getattr(response, "text", "") or "").encode("utf-8", errors="replace")[:4096]
        except Exception:
            return b""


def _json_body(response, secrets=()) -> dict:
    try:
        status = getattr(response, "status_code", None)
        try:
            status_i = int(status)
        except (TypeError, ValueError):
            return {"error": _CONN}
        if status_i != 200:
            return _status_error(status_i, _error_body(response), secrets)
        parsed = None
        reader = getattr(response, "json", None)
        if reader is not None and getattr(response, "iter_content", None) is None:
            parsed = reader()
        if not isinstance(parsed, dict):
            raw, too_big = _read_capped(response)
            if too_big:
                return {"error": _TOO_LARGE}
            if raw:
                parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict):
            return parsed
        return _status_error(status_i)
    except Exception:
        return {"error": _CONN}


def _host_post_sync(url: str, payload: dict, timeout: float) -> dict:
    chat = _completions_url(url)
    _refresh_props(url)
    session = _open_session()
    return _post_chat_sync(
        session,
        chat,
        payload,
        headers=_auth_headers(),
        timeout=timeout,
    )


def _n_ctx_of(data) -> int | None:
    if not isinstance(data, dict):
        return None
    raw = data.get("n_ctx")
    if raw is None and isinstance(data.get("default_generation_settings"), dict):
        raw = data["default_generation_settings"].get("n_ctx")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _refresh_props(url: str) -> None:
    """GET /props on a worker thread. Cached for 60s. Never called on the loop."""
    if _on_loop_thread():
        return
    props = _props_url(url)
    now = time.monotonic()
    with _PROPS_LOCK:
        if _PROPS["url"] == props and (now - float(_PROPS["at"] or 0)) < _PROPS_TTL:
            return
    if threading.current_thread() is threading.main_thread():
        box: dict = {}

        def _run() -> None:
            box["value"] = _props_get(props)

        worker = threading.Thread(target=_run, name="eche-llamacpp-props")
        worker.start()
        worker.join(timeout=3)
        value = box.get("value")
    else:
        value = _props_get(props)
    if value is None:
        return
    with _PROPS_LOCK:
        _PROPS["url"] = props
        _PROPS["at"] = time.monotonic()
        _PROPS["n_ctx"] = value


def _props_get(props_url: str) -> int | None:
    session = _open_session()
    try:
        response = session.get(
            props_url,
            headers=_auth_headers(),
            timeout=2,
            allow_redirects=False,
        )
    except Exception:
        return None
    status = getattr(response, "status_code", None)
    try:
        if int(status) != 200:
            return None
    except (TypeError, ValueError):
        return None
    try:
        data = response.json()
    except Exception:
        return None
    return _n_ctx_of(data)


def _on_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _cached_n_ctx(url: str) -> int | None:
    props = _props_url(url)
    with _PROPS_LOCK:
        if _PROPS["url"] != props:
            return None
        if (time.monotonic() - float(_PROPS["at"] or 0)) >= _PROPS_TTL:
            return None
        value = _PROPS["n_ctx"]
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def effective_ctx() -> int:
    """chat_ctx, lowered when a host server reports a smaller n_ctx."""
    base = _base_ctx()
    raw = _host_raw()
    if not raw or not _loopback(raw):
        return base
    if not _on_loop_thread():
        _refresh_props(raw)
    probed = _cached_n_ctx(raw)
    if probed is not None and probed < base:
        return probed
    return base


def _host_semaphore() -> asyncio.Semaphore:
    global _HOST_SEM, _HOST_SEM_LOOP
    loop = asyncio.get_running_loop()
    if _HOST_SEM is None or _HOST_SEM_LOOP is not loop:
        _HOST_SEM = asyncio.Semaphore(1)
        _HOST_SEM_LOOP = loop
    return _HOST_SEM


def list_models() -> list[str]:
    """GGUF aliases. Empty when the runtime is not installed."""
    try:
        from core.runtime.gguf import discover
    except Exception:
        return []
    try:
        rows = discover() or []
    except Exception:
        return []
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        alias = str(getattr(row, "alias", "") or "").strip()
        if not alias or alias in seen:
            continue
        seen.add(alias)
        names.append(alias)
    names.sort()
    return names


def status() -> tuple[bool, str]:
    raw = _host_raw()
    if raw:
        if not _loopback(raw):
            return False, _LOOPBACK
        return True, ""
    return _runtime_parts()


def _post_managed(server, payload: dict, timeout: float) -> dict:
    from core.runtime.chat_client import assert_loopback
    from core.runtime.server import loopback_session

    alias = str(getattr(server, "alias", "") or payload.get("model") or "")
    port = int(getattr(server, "port"))
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    assert_loopback(url)
    headers = {
        "Authorization": "Bearer " + str(getattr(server, "api_key", "") or ""),
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    session = loopback_session()
    return _post_chat_sync(
        session,
        url,
        payload,
        model=alias,
        headers=headers,
        timeout=timeout,
        secrets=(getattr(server, "api_key", "") or "",),
    )


def _queue_error(exc: BaseException) -> dict:
    from core.client import LOCAL_QUEUE_BUSY, LOCAL_QUEUE_TIMEOUT
    from core.error_codes import from_exception, reply_for

    name = type(exc).__name__
    code = from_exception(exc)
    code_s = code.value if code is not None else ""
    if name == "QueueTimeout":
        return {"error": LOCAL_QUEUE_TIMEOUT, "code": "timeout"}
    plain = getattr(exc, "plain", None)
    text = str(plain).strip() if plain else ""
    if name in ("GpuBusy", "ResidencyUnknown", "RuntimeLoadFailed", "IdleUnloadFailed",
                "QueueBusy", "CancelledByUser"):
        return {"error": _scrub(text or reply_for(code_s) or LOCAL_QUEUE_BUSY), "code": code_s or "no-room"}
    return {"error": LOCAL_QUEUE_BUSY, "code": code_s or "queue-timeout"}


def _alias() -> str:
    try:
        from core.secrets import public_value

        return str(public_value("llamacpp_model") or "").strip()
    except Exception:
        return ""


async def _managed(payload: dict, timeout: float) -> dict:
    ready, reason = _runtime_parts()
    if not ready:
        return {"error": reason}
    # C runs a managed job with no server and no lock when the queue is off.
    if not _queue_enabled():
        return {"error": _QUEUE_OFF}
    alias = _alias()
    if not alias:
        return {"error": _NO_MODEL}
    chat_client = _mod("core.runtime.chat_client")
    config = _mod("core.runtime.config")
    gguf = _mod("core.runtime.gguf")
    manager_mod = _mod("core.runtime.manager")
    swap = _mod("core.runtime.swap")
    local_queue = _mod("core.local_queue")

    try:
        rows = list(gguf.discover() or [])
    except Exception:
        rows = []
    match = next((row for row in rows if str(getattr(row, "alias", "") or "") == alias), None)
    if match is None:
        return {"error": f"The model file for {alias} was not found. Pick another."}
    try:
        exe = config.find_server_exe()
    except Exception as exc:
        text = _scrub(str(exc).strip()) or "llama-server was not found"
        if text.rstrip(".").lower() == "llama-server not found":
            text = "llama-server was not found. Press Refresh in Settings to install it"
        return {"error": text}
    try:
        footprint = swap.chat_footprint(
            getattr(match, "path", ""),
            getattr(match, "mmproj", "") or "",
            ctx=effective_ctx(),
            exe=exe,
        )
    except Exception:
        footprint = None
    if footprint is None:
        return {"error": _CANNOT_SIZE}
    try:
        footprint_i = int(footprint)
    except (TypeError, ValueError):
        return {"error": _CANNOT_SIZE}
    offload_plan = None
    effective_bytes = footprint_i
    try:
        residency_mod = _mod("core.runtime.residency")
        offload_mod = _mod("core.runtime.offload")
        budget = residency_mod.GpuBudget.from_env()
        room = max(0, int(budget.total_bytes) - int(budget.reserve_bytes))
        if footprint_i > room:
            plan = offload_mod.plan_chat_offload(
                getattr(match, "path", ""),
                getattr(match, "mmproj", "") or "",
                ctx=effective_ctx(),
                exe=exe,
                budget=budget,
            )
            if plan is not None and plan.partial:
                offload_plan = plan
                effective_bytes = int(plan.gpu_bytes)
            elif plan is not None and plan.method == "impossible":
                offload_plan = plan
    except Exception:
        offload_plan = None
    manager = manager_mod.get_manager()
    handle = chat_client.ChatHandle(
        manager,
        alias,
        str(exe),
        str(getattr(match, "path", "") or ""),
        mmproj=str(getattr(match, "mmproj", "") or ""),
        nbytes=effective_bytes,
        offload=offload_plan,
    )

    async def _job():
        server = manager.live(alias)
        if server is None:
            return {"error": _CANNOT_SIZE}
        return await asyncio.to_thread(_post_managed, server, payload, float(timeout))

    try:
        result = await local_queue.run_local(
            "",
            alias,
            _job,
            label="chat",
            run_timeout=float(timeout) * 3 + 30,
            engine="llamacpp",
            footprint_bytes=effective_bytes,
            resident_key=alias,
            chat=handle,
        )
    except Exception as exc:
        return _queue_error(exc)
    if isinstance(result, dict):
        return result
    return {"error": _CANNOT_SIZE}


async def post(payload, timeout) -> dict:
    """OpenAI-style JSON, or {"error": plain text}."""
    raw = _host_raw()
    if raw:
        if not _loopback(raw):
            return {"error": _LOOPBACK}
        sem = _host_semaphore()
        async with sem:
            return await asyncio.to_thread(_host_post_sync, raw, dict(payload or {}), float(timeout))
    return await _managed(dict(payload or {}), float(timeout))
