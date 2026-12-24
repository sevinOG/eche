# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Chat completions against a llama-server this process started.

Load and evict go through ``mutate`` / ``amutate`` and ``fits_view``. The CHAT
lock is held only while a completion is in flight, never while the model is warm.
This module does not edit the queue or the Discord client.
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit

from core.debuglog import dprint
from core.runtime.lockguard import hold_chat, read_other_residents
from core.runtime.residency import GpuBudget, amutate, mutate
from core.runtime.server import Launch, ServerManager

_HOST = "127.0.0.1"


class ChatError(RuntimeError):
    """A chat load or call failed. This is not a checker decision."""


class ChatServerElsewhere(ChatError):
    """Eche already runs one chat llama-server (here or in its other process)."""

    code = "chat-server-elsewhere"


class ChatHandle:
    """One chat alias on a shared ``ServerManager``."""

    def __init__(self, manager: ServerManager, alias: str, exe: str, model: str, *, mmproj: str = "", nbytes: int = 0, http_post=None, timeout_s: float = 60.0, offload=None):
        self.manager = manager
        self.alias = str(alias)
        self.exe = str(exe)
        self.model = str(model)
        self.mmproj = str(mmproj or "")
        self.nbytes = int(nbytes or 0)
        self.http_post = http_post
        self.timeout_s = float(timeout_s)
        self.offload = offload

    def prepare(self):
        """Load on this thread. Refuses the event-loop thread."""
        if _on_loop_thread():
            raise ChatError("prepare must run off the event loop")
        with mutate():
            server = self._prepare_locked(float(self.manager.clock()) + 60.0)
            self.manager.publish_locked()
            return server

    async def aprepare(self):
        """Load on the loop. The resident write hops to a worker."""
        async with amutate():
            server = self._prepare_locked(float(self.manager.clock()) + 60.0)
            await self.manager.apublish_locked()
            return server

    def complete(self, messages, timeout_s: float | None = None):
        """Stop an idle checker, then hold CHAT only around the HTTP call."""
        timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        with mutate():
            self.manager.stop_idle_checker_locked()
        server = self.manager.live(self.alias)
        if server is None:
            raise ChatError("chat server is not running")
        with hold_chat(self.alias, timeout):
            with mutate():
                self.manager.add_call_locked(self.alias)
                self.manager.publish_locked()
            try:
                return post_chat(
                    server,
                    messages,
                    timeout_s=timeout,
                    http_post=self.http_post,
                )
            finally:
                with mutate():
                    self.manager.end_call_locked(self.alias)
                    self.manager.publish_locked()

    async def complete_queued(self, messages, timeout_s: float | None = None):
        """HTTP only. The queue already holds CHAT and the in-flight count.

        No lock and no residency gate. Raises ``ChatError`` when the server
        is not live. The post runs off the loop, the same way ``post_chat`` does.
        """
        import asyncio

        timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        server = self.manager.live(self.alias)
        if server is None:
            raise ChatError("chat server is not running")
        return await asyncio.to_thread(
            post_chat,
            server,
            messages,
            timeout_s=timeout,
            http_post=self.http_post,
        )

    def _stale_ctx(self, server) -> bool:
        """True for an idle chat server whose -c is not the saved chat context."""
        have = int(getattr(server, "ctx", 0) or 0)
        if have <= 0 or getattr(server, "kind", "chat") != "chat":
            return False
        if int(getattr(server, "calls", 0) or 0) > 0 or getattr(server, "loading", False):
            return False  # in use: the budget is capped at its -c instead
        try:
            return have != _wanted_ctx()
        except Exception:
            return False

    def _prepare_locked(self, deadline: float, *, stop_idle_checker: bool = True):
        """Caller holds the residency gate. Does not take it again and does not publish.

        ``stop_idle_checker`` defaults to today's behaviour. The queue passes
        False when the plan says the idle checker stays.
        """
        existing = self.manager.live(self.alias)
        if existing is not None and not self._stale_ctx(existing):
            return existing
        if existing is not None:
            # Settings changed the chat context since this server started. The
            # budget follows Settings, so an idle server is stopped first and
            # started again with the new -c. Never a second server.
            dprint(f"[runtime] chat ctx changed: restarting alias={self.alias}")
            self.manager.stop_locked(self.alias, "ctx-changed")
        if stop_idle_checker:
            self.manager.stop_idle_checker_locked()
        view = read_other_residents()
        if view is None or view.unknown:
            raise ChatError("resident view unknown")
        own = [int(row.nbytes) for row in self.manager.resident_rows() if row.alias != self.alias]
        budget = GpuBudget.from_env()
        if not budget.fits_view(self.nbytes, own, view) and not _phantom_eche_claim(budget, self.nbytes, own, view):
            raise ChatError("does not fit")
        from core.runtime.config import validate_server_path

        try:
            exe = str(validate_server_path(self.exe))
        except (ValueError, OSError) as exc:
            raise ChatError("llama-server not found") from exc
        plan = self.offload if getattr(self.offload, "partial", False) else None
        launch = Launch(
            alias=self.alias,
            kind="chat",
            exe=exe,
            model=self.model,
            mmproj=self.mmproj,
            nbytes=self.nbytes,
            deadline=float(deadline),
            ngl=int(plan.ngl) if plan is not None else None,
            extra_args=tuple(plan.extra_args) if plan is not None else (),
            offload_summary=plan.describe(self.alias) if plan is not None else "",
        )
        server, status = self.manager.launch_locked(launch)
        if status == "busy":
            raise ChatServerElsewhere("chat-server-elsewhere")
        if status != "ok" or server is None:
            if server is not None:
                self.manager.stop_locked(self.alias, "chat-start")
            raise ChatError("llama-server failed to start")
        dprint(f"[runtime] chat-ready alias={self.alias} port={server.port}")
        return server


def _phantom_eche_claim(budget, needed, own, view) -> bool:
    """True when the only thing in the way is another Eche process's claim and no other app holds memory.

    Same rule as ``LocalQueue._phantom_room``: the queue already decided the
    load may go ahead, so this second fit check must not refuse it. A live
    second chat server in another Eche process is still refused by
    ``launch_locked`` (``chat-server-elsewhere``).
    """
    try:
        from core import gpu_share
        from core.runtime.residency import ResidentView

        if view is None or view.unknown or not view.models:
            return False
        holders = gpu_share.read_holders()
        if holders.unknown or holders.rows:
            return False
        return bool(budget.fits_view(needed, own, ResidentView(False, ())))
    except Exception:
        return False


def _wanted_ctx() -> int:
    from core.runtime.config import chat_ctx

    return int(chat_ctx())


def post_chat(server, messages, *, timeout_s: float = 60.0, http_post=None):
    """``POST /v1/chat/completions`` on loopback with the bearer token.

    The body turns thinking off. Message text is not logged.
    """
    url = f"http://{_HOST}:{int(server.port)}/v1/chat/completions"
    host = urlsplit(url).hostname
    if host != _HOST:
        raise ChatError("refusing non-loopback url")
    payload = {
        "model": server.alias,
        "messages": list(messages or []),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Authorization": f"Bearer {server.api_key}",
        "Content-Type": "application/json",
    }
    sender = http_post or _default_post
    try:
        return sender(url, headers, payload, float(timeout_s))
    except ChatError:
        raise
    except Exception as exc:
        raise ChatError("chat request failed") from None


def assert_loopback(url: str) -> str:
    """Return ``url`` when its host is ``127.0.0.1``. Otherwise raise ``ChatError``."""
    host = urlsplit(str(url or "")).hostname
    if host != _HOST:
        raise ChatError("refusing non-loopback url")
    return str(url)


_BODY_CAP = 2 * 1024 * 1024


def _default_post(url, headers, payload, timeout):
    """POST on loopback and return the JSON object. The body is capped at 2 MiB.

    A non-200 becomes ``ChatError`` with the status only. The response text is
    not copied into the message, the log, or the key.
    """
    from core.runtime.server import loopback_session

    assert_loopback(url)
    session = loopback_session()
    try:
        response = session.post(
            url,
            headers=headers,
            data=json.dumps(payload),
            timeout=timeout,
            allow_redirects=False,
            proxies={"http": None, "https": None},
        )
        try:
            status = int(getattr(response, "status_code", 0) or 0)
            if status != 200:
                raise ChatError(f"chat server returned {status}")
            raw = _read_capped(response, _BODY_CAP)
            try:
                parsed = json.loads(raw)
            except (UnicodeError, json.JSONDecodeError):
                raise ChatError("chat reply not json") from None
            if not isinstance(parsed, dict):
                raise ChatError("chat reply not json")
            return parsed
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    finally:
        session.close()


def _read_capped(response, limit: int) -> bytes:
    iterator = getattr(response, "iter_content", None)
    if callable(iterator):
        chunks = []
        total = 0
        for chunk in iterator(65536):
            if not chunk:
                continue
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "replace")
            total += len(chunk)
            if total > limit:
                raise ChatError("chat reply too large")
            chunks.append(bytes(chunk))
        return b"".join(chunks)
    raw = getattr(response, "content", b"") or b""
    if isinstance(raw, str):
        raw = raw.encode("utf-8", "replace")
    if len(raw) > limit:
        raise ChatError("chat reply too large")
    return bytes(raw)


def _on_loop_thread() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
