"""Mock Waerhouse <-> Eche Bridge HTTP server (Contract v1).

Used by the Eche team to develop and test Package B/C in parallel without
importing Waerhouse. Implements every endpoint, auth rule, error code,
idempotency check, and rate limit from CONTRACT.md.

Usage in pytest:
    from mock_waerhouse_bridge import MockWaerhouseBridge, derive_bridge_token

    with MockWaerhouseBridge() as srv:
        # srv.base_url -> "http://127.0.0.1:<port>"
        # srv.bridge_token -> 64-char hex bearer token
        ...

Standalone self-test:
    python3 /workspace/wh_eche_bridge/mock_waerhouse_bridge.py --self-test
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

BRIDGE_KEY_DOMAIN = b"waerhouse-eche-bridge-v1"
MAX_TEXT_CHARS = 4000
PER_ROOM_LIMIT = 6
GLOBAL_LIMIT = 15
RATE_WINDOW_S = 60.0
IDEMPOTENCY_TTL_S = 120.0


def derive_bridge_token(relay_key: str) -> str:
    return hmac.new(
        str(relay_key).encode("ascii"),
        BRIDGE_KEY_DOMAIN,
        hashlib.sha256,
    ).hexdigest()


def _default_state() -> dict:
    return {
        "agent": {"id": "a1b2c3d4e5f6", "name": "Eche", "enabled": True},
        "hero_room_id": "r_hero_000001",
        "rooms": [
            {
                "id": "r11122233344",
                "name": "Dev Chat",
                "kind": "group",
                "default_reply": "all",
                "is_eche_dm": False,
                "members": [
                    {"id": "a1b2c3d4e5f6", "name": "Eche", "enabled": True, "is_self": True},
                    {"id": "b99988877766", "name": "Researcher", "enabled": True, "is_self": False},
                    {"id": "c55544433322", "name": "Coder", "enabled": True, "is_self": False},
                ],
            },
            {
                "id": "r22233344455",
                "name": "Design Lab",
                "kind": "group",
                "default_reply": "collab",
                "is_eche_dm": False,
                "members": [
                    {"id": "a1b2c3d4e5f6", "name": "Eche", "enabled": True, "is_self": True},
                    {"id": "d44455566677", "name": "Designer", "enabled": True, "is_self": False},
                ],
            },
            {
                "id": "r33344455566",
                "name": "Eche",
                "kind": "dm",
                "default_reply": "first",
                "is_eche_dm": True,
                "members": [
                    {"id": "a1b2c3d4e5f6", "name": "Eche", "enabled": True, "is_self": True},
                ],
            },
        ],
        "messages": {
            "r11122233344": [],
            "r22233344455": [],
            "r33344455566": [],
        },
        "runs": {},
    }


class MockWaerhouseBridge:
    """In-process loopback HTTP server implementing /api/v1/eche-bridge/*."""

    def __init__(
        self,
        *,
        relay_key: str | None = None,
        reply_delay_s: float = 0.05,
        reply_generator=None,
        onboarded: bool = True,
        state: dict | None = None,
    ):
        self.relay_key = relay_key or secrets.token_hex(32)
        self.bridge_token = derive_bridge_token(self.relay_key)
        self.reply_delay_s = float(reply_delay_s)
        self.reply_generator = reply_generator or self._default_replies
        self.onboarded = onboarded
        self.state = state if state is not None else _default_state()
        self._lock = threading.Lock()
        self._seq = 0
        self._room_hits: dict[str, list[float]] = {}
        self._global_hits: list[float] = []
        self._idempotency: dict[tuple[str, str], tuple[float, int, dict]] = {}
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}{self._seq:08d}"

    @staticmethod
    def _now_iso() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    @staticmethod
    def _default_replies(room: dict, text: str) -> list[tuple[dict, str]]:
        others = [m for m in room.get("members") or [] if not m.get("is_self") and m.get("enabled", True)]
        if not others:
            return []
        out = []
        for member in others:
            out.append((member, f"Ack from {member['name']}: received '{text[:80]}'"))
        return out

    def start(self, port: int = 0) -> str:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send(self, code: int, payload: dict) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _error(self, code: int, error: str, detail: str, **extra) -> None:
                body = {"error": error, "detail": detail}
                body.update(extra)
                self._send(code, body)

            def _guard(self, path: str) -> bool:
                if self.client_address[0] not in {"127.0.0.1", "::1"}:
                    self._error(403, "forbidden", "loopback only")
                    return False
                header = self.headers.get("Authorization") or ""
                token = header[7:].strip() if header.lower().startswith("bearer ") else ""
                if not token or not hmac.compare_digest(token, bridge.bridge_token):
                    self._error(401, "unauthorized", "invalid bridge token")
                    return False
                if not path.startswith("/api/v1/eche-bridge/"):
                    self._error(403, "forbidden", "bridge token is scoped to /api/v1/eche-bridge/")
                    return False
                if not bridge.onboarded:
                    self._error(409, "onboarding_required", "profile not onboarded")
                    return False
                agent = bridge.state.get("agent")
                if not agent or not agent.get("enabled", True):
                    self._error(409, "no_eche_agent", "No enabled Eche agent is configured in Waerhouse.")
                    return False
                return True

            def _body(self) -> dict | None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                if not raw:
                    return {}
                try:
                    data = json.loads(raw.decode("utf-8"))
                except ValueError:
                    return None
                return data if isinstance(data, dict) else None

            def do_GET(self):
                parts = urlsplit(self.path)
                path = parts.path.rstrip("/") or "/"
                query = parse_qs(parts.query)
                if not self._guard(path):
                    return
                if path == "/api/v1/eche-bridge/rooms":
                    with bridge._lock:
                        agent = bridge.state["agent"]
                        rooms = sorted(
                            bridge.state["rooms"],
                            key=lambda r: (bool(r.get("is_eche_dm")), str(r.get("name") or "").lower(), str(r.get("id") or "")),
                        )
                    self._send(200, {"agent": {"id": agent["id"], "name": agent["name"]}, "rooms": rooms})
                    return
                if path.startswith("/api/v1/eche-bridge/runs/"):
                    run_id = path.split("/")[5]
                    after = (query.get("after") or [""])[0]
                    with bridge._lock:
                        run = bridge.state["runs"].get(run_id)
                        if run is None:
                            self._error(404, "not_found", "unknown run")
                            return
                        msgs = [
                            m for m in bridge.state["messages"].get(run["room_id"], [])
                            if m.get("run_id") == run_id and m.get("kind") in {"chat", "error"}
                        ]
                        if after:
                            idx = next((i for i, m in enumerate(msgs) if m["id"] == after), None)
                            if idx is not None:
                                msgs = msgs[idx + 1:]
                        payload = {
                            "run_id": run["id"],
                            "room_id": run["room_id"],
                            "status": run["status"],
                            "hop": run["hop"],
                            "cancelled": run["status"] == "cancelled",
                            "superseded": run["status"] == "superseded",
                            "finished": run["status"] != "running",
                            "messages": msgs,
                        }
                    self._send(200, payload)
                    return
                if path.startswith("/api/v1/eche-bridge/rooms/") and path.endswith("/messages"):
                    room_id = path.split("/")[5]
                    after = (query.get("after") or [""])[0]
                    try:
                        limit = max(1, min(50, int((query.get("limit") or ["25"])[0])))
                    except ValueError:
                        limit = 25
                    with bridge._lock:
                        if room_id == bridge.state.get("hero_room_id"):
                            self._error(403, "forbidden", "room not eligible")
                            return
                        room = next((r for r in bridge.state["rooms"] if r["id"] == room_id), None)
                        if room is None:
                            self._error(403, "forbidden", "room not eligible")
                            return
                        rows = [
                            m for m in bridge.state["messages"].get(room_id, [])
                            if m.get("kind") in {"chat", "error"}
                        ]
                        if after:
                            idx = next((i for i, m in enumerate(rows) if m["id"] == after), None)
                            rows = rows[idx + 1:idx + 1 + limit] if idx is not None else rows[-limit:]
                        else:
                            rows = rows[-limit:]
                    self._send(200, {"room": {"id": room["id"], "name": room["name"]}, "messages": rows})
                    return
                self._error(404, "not_found", "unknown endpoint")

            def do_POST(self):
                parts = urlsplit(self.path)
                path = parts.path.rstrip("/") or "/"
                if not self._guard(path):
                    return
                if not (path.startswith("/api/v1/eche-bridge/rooms/") and path.endswith("/messages")):
                    self._error(404, "not_found", "unknown endpoint")
                    return
                room_id = path.split("/")[5]
                body = self._body()
                if body is None:
                    self._error(400, "bad_request", "malformed json")
                    return
                text = str(body.get("text") or "").strip()
                if not text:
                    self._error(400, "bad_request", "text is required")
                    return
                if len(text) > MAX_TEXT_CHARS:
                    self._error(413, "payload_too_large", f"text exceeds {MAX_TEXT_CHARS} chars")
                    return
                req_id = str(body.get("client_request_id") or "").strip()
                want_run = body.get("run", True) is not False

                with bridge._lock:
                    if room_id == bridge.state.get("hero_room_id"):
                        self._error(403, "forbidden", "Hero DM is not eligible")
                        return
                    room = next((r for r in bridge.state["rooms"] if r["id"] == room_id), None)
                    if room is None:
                        self._error(403, "forbidden", "room not eligible")
                        return
                    now = time.monotonic()
                    if req_id:
                        cached = bridge._idempotency.get((room_id, req_id))
                        if cached and (now - cached[0]) < IDEMPOTENCY_TTL_S:
                            self._send(cached[1], cached[2])
                            return
                    # Rate limits
                    bridge._global_hits = [t for t in bridge._global_hits if now - t < RATE_WINDOW_S]
                    room_hits = [t for t in bridge._room_hits.get(room_id, []) if now - t < RATE_WINDOW_S]
                    bridge._room_hits[room_id] = room_hits
                    if len(room_hits) >= PER_ROOM_LIMIT or len(bridge._global_hits) >= GLOBAL_LIMIT:
                        self._error(429, "rate_limited", "Too many Waerhouse sends; wait a moment.", retry_after_s=5)
                        return
                    bridge._global_hits.append(now)
                    room_hits.append(now)

                    agent = bridge.state["agent"]
                    msg_id = bridge._next_id("m")
                    msg = {
                        "id": msg_id,
                        "room_id": room_id,
                        "role": "agent",
                        "speaker_id": agent["id"],
                        "speaker_name": agent["name"],
                        "text": text,
                        "kind": "chat",
                        "run_id": "",
                        "ts": bridge._now_iso(),
                    }
                    bridge.state["messages"].setdefault(room_id, []).append(msg)

                    others = [m for m in room["members"] if not m.get("is_self") and m.get("enabled", True)]
                    run_id = ""
                    if not want_run:
                        status, http_code = "posted", 200
                    elif not others:
                        status, http_code = "posted_no_other_members", 200
                    else:
                        run_id = bridge._next_id("run")
                        bridge.state["runs"][run_id] = {
                            "id": run_id,
                            "room_id": room_id,
                            "status": "running",
                            "hop": 0,
                        }
                        status, http_code = "run_started", 202
                        threading.Thread(
                            target=bridge._finish_run,
                            args=(run_id, room, text),
                            daemon=True,
                        ).start()

                    resp = {
                        "status": status,
                        "room": {"id": room["id"], "name": room["name"]},
                        "agent": {"id": agent["id"], "name": agent["name"]},
                        "message": msg,
                        "run_id": run_id,
                        "after_message_id": msg_id,
                    }
                    if req_id:
                        bridge._idempotency[(room_id, req_id)] = (now, http_code, resp)
                self._send(http_code, resp)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def _finish_run(self, run_id: str, room: dict, text: str) -> None:
        if self.reply_delay_s > 0:
            time.sleep(self.reply_delay_s)
        replies = self.reply_generator(room, text)
        with self._lock:
            run = self.state["runs"].get(run_id)
            if run is None or run["status"] != "running":
                return
            for member, reply_text in replies:
                self.state["messages"].setdefault(room["id"], []).append({
                    "id": self._next_id("m"),
                    "room_id": room["id"],
                    "role": "agent",
                    "speaker_id": member["id"],
                    "speaker_name": member["name"],
                    "text": reply_text,
                    "kind": "chat",
                    "run_id": run_id,
                    "ts": self._now_iso(),
                })
            run["hop"] = 1
            run["status"] = "completed"

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("MockWaerhouseBridge not started")
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self) -> "MockWaerhouseBridge":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def _self_test() -> int:
    import urllib.error
    import urllib.request

    def req(url: str, *, method: str = "GET", token: str = "", body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        r = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    with MockWaerhouseBridge(reply_delay_s=0.05) as srv:
        # 1. Raw relay key rejected
        code, _ = req(f"{srv.base_url}/api/v1/eche-bridge/rooms", token=srv.relay_key)
        assert code == 401, f"expected 401, got {code}"
        # 2. Scope enforced
        code, _ = req(f"{srv.base_url}/api/v1/settings", token=srv.bridge_token)
        assert code == 403, f"expected 403, got {code}"
        # 3. List rooms
        code, data = req(f"{srv.base_url}/api/v1/eche-bridge/rooms", token=srv.bridge_token)
        assert code == 200 and len(data["rooms"]) == 3
        assert data["rooms"][-1]["is_eche_dm"] is True
        # 4. Hero DM forbidden
        code, _ = req(
            f"{srv.base_url}/api/v1/eche-bridge/rooms/r_hero_000001/messages",
            method="POST", token=srv.bridge_token, body={"text": "hi"},
        )
        assert code == 403
        # 5. Send + poll + idempotency
        code, sent = req(
            f"{srv.base_url}/api/v1/eche-bridge/rooms/r11122233344/messages",
            method="POST", token=srv.bridge_token,
            body={"text": "check status", "client_request_id": "req-1"},
        )
        assert code == 202 and sent["status"] == "run_started" and sent["run_id"]
        code2, sent2 = req(
            f"{srv.base_url}/api/v1/eche-bridge/rooms/r11122233344/messages",
            method="POST", token=srv.bridge_token,
            body={"text": "check status", "client_request_id": "req-1"},
        )
        assert code2 == 202 and sent2["run_id"] == sent["run_id"]
        time.sleep(0.15)
        code, run = req(f"{srv.base_url}/api/v1/eche-bridge/runs/{sent['run_id']}", token=srv.bridge_token)
        assert code == 200 and run["status"] == "completed" and len(run["messages"]) == 2
        # 6. Sole-member DM
        code, dm = req(
            f"{srv.base_url}/api/v1/eche-bridge/rooms/r33344455566/messages",
            method="POST", token=srv.bridge_token, body={"text": "note to self"},
        )
        assert code == 200 and dm["status"] == "posted_no_other_members"
        # 7. Read messages
        code, hist = req(
            f"{srv.base_url}/api/v1/eche-bridge/rooms/r11122233344/messages?after={sent['after_message_id']}",
            token=srv.bridge_token,
        )
        assert code == 200 and len(hist["messages"]) == 2
    print("mock_waerhouse_bridge self-test PASSED")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(_self_test())
    srv = MockWaerhouseBridge()
    url = srv.start(port=0)
    print(f"MockWaerhouseBridge listening on {url}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.stop()
