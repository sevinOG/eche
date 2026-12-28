"""Loopback HTTP client for the Waerhouse <-> Eche Channel Bridge (Contract v1).

Waerhouse's launcher (waerhouse_eche_launcher.py) calls configure(base_url, token)
in memory after deriving the scoped bearer token from the stdin relay key.
Standalone Eche never calls configure() and is_configured() stays False.

Hard invariants:
- Never read URLs or tokens from os.environ directly.
- Accept only loopback http://127.0.0.1:<port> URLs and 64-lowercase-hex tokens.
- Never follow HTTP redirects and never trust proxy env vars (trust_env = False).
- Never log or include bearer tokens, auth headers, or raw secrets in errors.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from urllib.parse import quote

import requests

_LOOPBACK_URL_RE = re.compile(r"^http://127\.0\.0\.1:([1-9][0-9]{0,4})$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CONNECT_TIMEOUT = 2.0
READ_TIMEOUT = 10.0
INITIAL_POLL_DELAY = 0.5
POLL_INTERVAL = 1.0
DEFAULT_WAIT_SECONDS = 90
MIN_WAIT_SECONDS = 5
MAX_WAIT_SECONDS = 180

_LOCK = threading.Lock()
_CONFIG: dict[str, str] = {"base_url": "", "token": ""}


class BridgeError(Exception):
    """Typed error raised by Waerhouse bridge HTTP calls.

    Never carries bearer tokens, auth headers, or secrets.
    """

    def __init__(
        self,
        code: str,
        detail: str,
        status_code: int = 0,
        *,
        retry_after_s: int | float | None = None,
    ) -> None:
        self.code = str(code or "error")
        self.detail = str(detail or "Waerhouse bridge error.")
        self.status_code = int(status_code or 0)
        self.retry_after_s = retry_after_s
        super().__init__(f"{self.code}: {self.detail}")


def _valid_base_url(base_url: str) -> str:
    if not isinstance(base_url, str):
        return ""
    cleaned = base_url.strip().rstrip("/")
    match = _LOOPBACK_URL_RE.fullmatch(cleaned)
    if not match:
        return ""
    port = int(match.group(1))
    if not (1 <= port <= 65535):
        return ""
    return cleaned


def _valid_token(token: str) -> str:
    if not isinstance(token, str):
        return ""
    cleaned = token.strip()
    if not _HEX64_RE.fullmatch(cleaned):
        return ""
    return cleaned


def configure(base_url: str, token: str) -> bool:
    """Configure the bridge client in memory. Fail closed on bad input."""
    valid_url = _valid_base_url(base_url)
    valid_tok = _valid_token(token)
    with _LOCK:
        if not valid_url or not valid_tok:
            _CONFIG["base_url"] = ""
            _CONFIG["token"] = ""
            return False
        _CONFIG["base_url"] = valid_url
        _CONFIG["token"] = valid_tok
        return True


def is_configured() -> bool:
    """True only when configured with a valid loopback URL and scoped bearer token."""
    with _LOCK:
        return bool(_CONFIG["base_url"] and _CONFIG["token"])


def reset_for_tests() -> None:
    """Clear in-memory bridge configuration. Tests only."""
    with _LOCK:
        _CONFIG["base_url"] = ""
        _CONFIG["token"] = ""


def _snapshot() -> tuple[str, str]:
    with _LOCK:
        base_url = _CONFIG["base_url"]
        token = _CONFIG["token"]
    if not base_url or not token:
        raise BridgeError("not_configured", "Waerhouse bridge is not configured.", 0)
    return base_url, token


def _request_json(
    method: str,
    path: str,
    *,
    params: dict | None = None,
    json_body: dict | None = None,
    timeout: tuple[float, float] = (CONNECT_TIMEOUT, READ_TIMEOUT),
) -> dict:
    base_url, token = _snapshot()
    url = f"{base_url}{path}"
    session = requests.Session()
    session.trust_env = False
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    try:
        resp = session.request(
            method=method,
            url=url,
            params=params,
            json=json_body,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.Timeout:
        raise BridgeError("timeout", "Waerhouse bridge request timed out.", 0) from None
    except requests.RequestException:
        raise BridgeError("unreachable", "Could not reach Waerhouse bridge.", 0) from None
    finally:
        try:
            session.close()
        except Exception:
            pass

    if 300 <= resp.status_code < 400:
        raise BridgeError(
            "redirect_blocked",
            "Waerhouse bridge returned an unexpected redirect.",
            resp.status_code,
        )

    payload: dict | None = None
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            payload = parsed
    except Exception:
        payload = None

    if resp.status_code >= 400:
        code = str((payload or {}).get("error") or "http_error")
        detail = str(
            (payload or {}).get("detail")
            or f"Waerhouse bridge returned HTTP {resp.status_code}."
        )
        retry_after = (payload or {}).get("retry_after_s")
        if retry_after is not None and not isinstance(retry_after, (int, float)):
            retry_after = None
        raise BridgeError(code, detail, resp.status_code, retry_after_s=retry_after)

    if payload is None:
        raise BridgeError(
            "invalid_response",
            "Waerhouse bridge returned invalid JSON.",
            resp.status_code,
        )
    return payload


async def list_rooms() -> dict:
    """GET /api/v1/eche-bridge/rooms."""
    return await asyncio.to_thread(_request_json, "GET", "/api/v1/eche-bridge/rooms")


async def send_message(
    room_id: str,
    text: str,
    *,
    run: bool = True,
    client_request_id: str = "",
    discord_channel_id: str = "",
    discord_message_id: str = "",
) -> dict:
    """POST /api/v1/eche-bridge/rooms/{room_id}/messages."""
    rid = quote(str(room_id or "").strip(), safe="")
    if not rid:
        raise BridgeError("bad_request", "Missing room_id.", 400)
    body: dict[str, object] = {
        "text": str(text or ""),
        "run": bool(run),
    }
    if client_request_id:
        body["client_request_id"] = str(client_request_id)[:64]
    if discord_channel_id:
        body["discord_channel_id"] = str(discord_channel_id)
    if discord_message_id:
        body["discord_message_id"] = str(discord_message_id)
    return await asyncio.to_thread(
        _request_json,
        "POST",
        f"/api/v1/eche-bridge/rooms/{rid}/messages",
        json_body=body,
    )


async def get_run(run_id: str, *, after: str = "") -> dict:
    """GET /api/v1/eche-bridge/runs/{run_id}."""
    rid = quote(str(run_id or "").strip(), safe="")
    if not rid:
        raise BridgeError("bad_request", "Missing run_id.", 400)
    params = {"after": str(after)} if after else None
    return await asyncio.to_thread(
        _request_json,
        "GET",
        f"/api/v1/eche-bridge/runs/{rid}",
        params=params,
    )


async def poll_run(
    run_id: str,
    *,
    after: str = "",
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
) -> dict:
    """Poll GET /api/v1/eche-bridge/runs/{run_id} until finished or wait_seconds elapses."""
    try:
        wait_s = float(wait_seconds)
    except (TypeError, ValueError):
        wait_s = float(DEFAULT_WAIT_SECONDS)
    wait_s = max(0.05, min(wait_s, float(MAX_WAIT_SECONDS)))

    deadline = time.monotonic() + wait_s
    init_delay = max(0.0, float(INITIAL_POLL_DELAY))
    interval = max(0.01, float(POLL_INTERVAL))

    remaining = deadline - time.monotonic()
    if init_delay > 0 and remaining > 0:
        await asyncio.sleep(min(init_delay, remaining))

    while True:
        data = await get_run(run_id, after=after)
        status = str(data.get("status") or "")
        if bool(data.get("finished")) or status in ("completed", "cancelled", "superseded"):
            return {**data, "timed_out": False}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {**data, "timed_out": True}
        await asyncio.sleep(min(interval, remaining))


async def read_messages(
    room_id: str,
    *,
    after: str = "",
    limit: int = 25,
) -> dict:
    """GET /api/v1/eche-bridge/rooms/{room_id}/messages."""
    rid = quote(str(room_id or "").strip(), safe="")
    if not rid:
        raise BridgeError("bad_request", "Missing room_id.", 400)
    try:
        lim = int(limit)
    except (TypeError, ValueError):
        lim = 25
    lim = max(1, min(lim, 50))
    params: dict[str, object] = {"limit": lim}
    if after:
        params["after"] = str(after)
    return await asyncio.to_thread(
        _request_json,
        "GET",
        f"/api/v1/eche-bridge/rooms/{rid}/messages",
        params=params,
    )


async def sync_discord_catalog(guilds: list[dict]) -> dict:
    """PUT /api/v1/eche-bridge/discord/catalog."""
    return await asyncio.to_thread(
        _request_json,
        "PUT",
        "/api/v1/eche-bridge/discord/catalog",
        json_body={"guilds": list(guilds or [])},
    )


async def poll_discord_outbox() -> dict:
    """GET /api/v1/eche-bridge/discord/outbox."""
    return await asyncio.to_thread(
        _request_json,
        "GET",
        "/api/v1/eche-bridge/discord/outbox",
    )


async def ack_discord_outbox(
    item_id: str,
    *,
    status: str,
    detail: str = "",
    discord_message_id: str = "",
) -> dict:
    """POST /api/v1/eche-bridge/discord/outbox/{item_id}/ack."""
    iid = quote(str(item_id or "").strip(), safe="")
    if not iid:
        raise BridgeError("bad_request", "Missing outbox item_id.", 400)
    return await asyncio.to_thread(
        _request_json,
        "POST",
        f"/api/v1/eche-bridge/discord/outbox/{iid}/ack",
        json_body={
            "status": str(status or "failed"),
            "detail": str(detail or ""),
            "discord_message_id": str(discord_message_id or ""),
        },
    )
