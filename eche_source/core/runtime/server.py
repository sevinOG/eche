# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""One loopback llama-server per model alias. This process stops only what it started.

Importing this module does not spawn a process, open a log, or register atexit.
The first ``ServerManager`` registers the atexit hook.
"""

from __future__ import annotations

import atexit
import codecs
import os
import re
import secrets
import subprocess
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from core.debuglog import dprint

_HOST = "127.0.0.1"
_FORBIDDEN_PORTS = (11434, 8090)
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_OFFLOAD_LINE = re.compile(r"(?i)offloaded\s+(\d+)\s*/\s*(\d+)\s+layers(?:\s+to\s+gpu)?")
_CPU_NOTICE = re.compile(
    r"(?i)(assigned to cpu|offload(?:ed|ing)? to cpu|not offloaded|could not offload|cpu offload)"
)
# A CPU vision projector is a degraded checker run. These are tolerant of the
# b12628 wording the reviewer could not pin down, and they stay off the normal
# "CPU_Mapped" / "CPU buffer size" / "CLIP using Vulkan0 backend" lines.
_CPU_PROJECTOR = re.compile(
    r"(?i)("
    r"\busing cpu backend\b"
    r"|fall(?:ing)?\s*back to cpu"
    r"|\bclip\b[^\n]*\bcpu\b"
    r"|\b(?:mmproj|projector|mtmd)\b[^\n]*\bcpu\b"
    r")"
)
_BIND_RACE = re.compile(r"(?i)(address already in use|eaddrinuse)")
_MANAGERS: "weakref.WeakSet[ServerManager]" = weakref.WeakSet()
_KILL_WAIT_S = 30.0
_KILL_SETTLE_S = 0.5
_ATEXIT = False

# b12628 load_tensors lines. Full offload is N/N with N > 0 and no CPU-offload notice.
# Accepted samples (the summary line is required; the repeating-layer line is not enough):
#   load_tensors: offloading 36 repeating layers to GPU
#   load_tensors: offloading output layer to GPU
#   load_tensors: offloaded 37/37 layers to GPU
#   llama_model_load: offloaded 37/37 layers to GPU
#   llm_load_tensors: offloaded 37/37 layers to GPU


@dataclass(frozen=True)
class OffloadInfo:
    """What the startup log said about GPU offload. ``full`` is the only pass."""

    full: bool
    pairs: tuple[tuple[int, int], ...] = ()
    cpu_notice: bool = False
    decided: bool = False


@dataclass
class Launch:
    """One start. ``kind`` is ``checker`` or ``chat``. The checker never retries FA/KV."""

    alias: str
    kind: str
    exe: str
    model: str
    mmproj: str = ""
    nbytes: int = 0
    deadline: float = 0.0
    before_popen: object = None
    ngl: int | None = None
    extra_args: tuple[str, ...] = ()
    offload_summary: str = ""


def parse_offload(text: str) -> OffloadInfo:
    """Fail closed. Missing, partial, or a CPU-offload notice is not ``full``.

    ``CPU_Mapped`` and ``CPU buffer size`` are normal on a full GPU load and
    are not treated as a CPU-offload notice.
    """
    body = text or ""
    pairs = tuple((int(n), int(m)) for n, m in _OFFLOAD_LINE.findall(body))
    cpu = bool(_CPU_NOTICE.search(body) or _CPU_PROJECTOR.search(body))
    if not pairs:
        return OffloadInfo(False, pairs, cpu, False)
    good = any(n == m and n > 0 for n, m in pairs)
    bad = any(n != m or n <= 0 or m <= 0 for n, m in pairs)
    return OffloadInfo(bool(good and not bad and not cpu), pairs, cpu, True)


def scrub(text: str, secrets_set) -> str:
    """Replace every live API key with ``***``."""
    out = str(text or "")
    for secret in list(secrets_set or ()):
        if secret:
            out = out.replace(str(secret), "***")
    return out


class ManagedServer:
    """A llama-server this process started. ``repr`` hides the API key."""

    def __init__(self, alias: str, kind: str, port: int, api_key: str, proc, nbytes: int, since: float):
        self.alias = str(alias)
        self.kind = str(kind)
        self.host = _HOST
        self.port = int(port)
        self.api_key = str(api_key)
        self.proc = proc
        self.nbytes = int(nbytes or 0)
        self.since = float(since)
        self.calls = 0
        self.loading = True
        self.stopped = False
        self.argv_redacted: list[str] = []
        self.ctx = 0  # the -c it was started with; 0 when unknown
        self.offload = OffloadInfo(False)
        self.offload_summary = ""
        self.eof = threading.Event()
        self._chunks: list[str] = []
        self._mu = threading.Lock()

    def output(self) -> str:
        with self._mu:
            return "".join(self._chunks)

    def add_output(self, text: str) -> None:
        if not text:
            return
        with self._mu:
            self._chunks.append(text)

    def __repr__(self) -> str:
        return (
            f"ManagedServer(alias={self.alias!r}, host={self.host!r}, port={self.port!r}, "
            f"api_key='***', kind={self.kind!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


class _NoGuard:
    """Test fakes: no job object, no records, no orphan scan."""

    def on_spawn(self, proc, *, alias, kind, port, exe) -> None:
        return None

    def on_exit(self, proc) -> None:
        return None

    def reap(self) -> list:
        return []

    def foreign_chat(self) -> list:
        return []


class ProcessGuard:
    """Ties real llama-server children to this bot. See ``core.runtime.proc_guard``.

    Only a real ``subprocess.Popen`` is attached or recorded.
    """

    def __init__(self, job=None, root=None):
        self._job = job
        self._root = root

    def _job_obj(self):
        if self._job is None:
            from core.runtime.proc_guard import default_job

            self._job = default_job()
        return self._job

    def on_spawn(self, proc, *, alias, kind, port, exe) -> None:
        if not isinstance(proc, subprocess.Popen):
            return
        from core.runtime import proc_guard

        try:
            if not self._job_obj().attach(proc) and os.name == "nt":
                dprint("[runtime] llama-server not in a kill-on-close job; the record still covers it")
        except Exception:
            pass
        try:
            proc_guard.write_record(proc, alias=alias, kind=kind, port=port, exe=exe, root=self._root)
        except Exception:
            dprint("[runtime] llama-server record write failed")

    def on_exit(self, proc) -> None:
        if not isinstance(proc, subprocess.Popen):
            return
        from core.runtime import proc_guard

        proc_guard.forget_record(proc.pid, root=self._root)

    def reap(self) -> list:
        from core.runtime import proc_guard

        try:
            return proc_guard.reap_orphans(self._root)
        except Exception:
            dprint("[runtime] orphan scan failed")
            return []

    def foreign_chat(self) -> list:
        """Chat llama-servers another live Eche process (GUI or bot) started."""
        from core.runtime import proc_guard

        try:
            return proc_guard.live_foreign(self._root, kind="chat")
        except Exception:
            dprint("[runtime] chat server scan failed")
            return []


class ServerManager:
    """Starts and stops llama-server children. Methods named ``*_locked`` do not take the gate."""

    def __init__(self, *, popen=None, http_get=None, clock=None, sleep=None, bind_port=None, log_path=None, guard=None):
        if guard is None:
            guard = ProcessGuard() if popen is None else _NoGuard()
        self.guard = guard
        self.popen = popen or subprocess.Popen
        self.http_get = http_get or _default_http_get
        self.clock = clock or _monotonic
        self.sleep = sleep or _short_sleep
        self.bind_port = bind_port or ephemeral_port
        self.log_path = Path(log_path) if log_path is not None else None
        self.audit: list[dict] = []
        self._audit_cap = 200
        self._servers: dict[str, ManagedServer] = {}
        self._secrets: set[str] = set()
        self._mu = threading.Lock()
        _remember(self)

    def live(self, alias: str) -> ManagedServer | None:
        server = self._servers.get(alias)
        if server is None:
            # Aliases are unique ignoring case (core.runtime.gguf.discover).
            want = str(alias or "").strip().lower()
            for key, cand in self._servers.items():
                if str(key).strip().lower() == want:
                    server = cand
                    break
        if server is None or server.stopped:
            return None
        proc = server.proc
        if proc is not None and proc.poll() is not None:
            return None
        return server

    def get(self, alias: str) -> ManagedServer | None:
        return self._servers.get(alias)

    def live_chat_ctx(self) -> int | None:
        """Smallest -c of a running chat server here, or None. Never blocks."""
        sizes = []
        for alias in list(self._servers):
            server = self.live(alias)
            if server is not None and server.kind == "chat" and int(server.ctx or 0) > 0:
                sizes.append(int(server.ctx))
        return min(sizes) if sizes else None

    def resident_rows(self):
        """In-memory rows for servers this process has not stopped."""
        from core.runtime.residency import Resident

        rows = []
        for server in self._servers.values():
            if server.stopped:
                continue
            proc = server.proc
            try:
                exited = proc is not None and proc.poll() is not None
            except Exception:
                exited = False
            if exited:
                # The process died on its own. It holds no VRAM, so it is not a
                # resident. Left unmarked, a dead server with a stale call count
                # stayed "in flight" forever and blocked every later load.
                server.stopped = True
                server.loading = False
                server.calls = 0
                continue
            rows.append(Resident(
                alias=server.alias,
                nbytes=server.nbytes,
                since=server.since,
                started_here=True,
                in_flight=server.calls > 0,
                loading=bool(server.loading),
                kind=server.kind,
            ))
        return rows

    def publish_locked(self) -> None:
        """Write our resident file from this thread. Refuses the event-loop thread."""
        if _on_loop_thread():
            raise RuntimeError("resident publish on the event loop")
        from core.runtime.lockguard import write_own_resident

        write_own_resident(self.resident_rows())

    async def apublish_locked(self) -> None:
        """Hop the atomic write off the loop. Caller already holds ``amutate``."""
        import asyncio

        from core.runtime.lockguard import write_own_resident

        rows = self.resident_rows()
        await asyncio.to_thread(write_own_resident, rows)

    def launch_locked(self, launch: Launch) -> tuple[ManagedServer | None, str]:
        """Spawn or reuse ``launch.alias``. Caller holds the residency gate.

        Returns ``(server, status)`` with status ``ok``, ``exit``, ``timeout``,
        ``bad``, or ``busy``. A bind race retries the port once. A chat start that
        dies with FA/KV flags retries once with ``-fa auto`` and f16 KV. The
        checker never takes that retry.

        There is never more than one chat llama-server per install: another
        idle chat server of this process is stopped first, and ``busy`` comes
        back (nothing spawned) when one is still answering here or another live
        Eche process (the GUI's desktop chat or the bot) already has one.
        """
        existing = self.live(launch.alias)
        if existing is not None:
            return existing, "ok"
        # A server left by an earlier bot of this install (killed before atexit
        # ran) still holds VRAM. Stop it before a second copy is started.
        self.guard.reap()
        if launch.kind == "chat" and not self._one_chat_server(launch.alias):
            return None, "busy"
        flag_retry = False
        bind_retry = False
        fa_mode = "on"
        last: tuple[ManagedServer | None, str] = (None, "exit")
        while True:
            if self.clock() >= float(launch.deadline):
                return last[0], "timeout"
            try:
                argv, key, port = self._argv(launch, fa_mode)
            except ValueError:
                return None, "exit"
            server = self._spawn(launch, argv, key, port)
            if server is None:
                return None, "exit"
            self._servers[launch.alias] = server
            self._publish_loading()
            self._absorb(server)
            status = self._wait_health(server, float(launch.deadline))
            server.offload = parse_offload(server.output())
            server.loading = False
            text = server.output()
            if status == "exit" and not bind_retry and (_BIND_RACE.search(text) or getattr(server.proc, "bind_failed", False)):
                bind_retry = True
                self._shutdown(server.proc)
                server.stopped = True
                self._note(event="llama-server-bind-retry", alias=launch.alias, port=port)
                last = (server, "exit")
                continue
            if (
                status == "exit"
                and launch.kind == "chat"
                and not flag_retry
                and _uses_fa(argv)
            ):
                flag_retry = True
                fa_mode = "auto"
                self._shutdown(server.proc)
                server.stopped = True
                self._note(event="llama-server-retry", alias=launch.alias, port=port)
                dprint(f"[runtime] llama-server-retry alias={launch.alias}")
                last = (server, "exit")
                continue
            note = dict(event="llama-server-start", alias=launch.alias, port=port, status=status, kind=launch.kind)
            if launch.offload_summary:
                note["offload"] = launch.offload_summary
            self._note(**note)
            if status != "ok":
                self._load_failed(launch, status, text)
            if status == "ok":
                self._share_loaded()
            return server, status

    def _load_failed(self, launch, status: str, text: str) -> None:
        """A start that did not load says why, in the debug log and the Eche feed, not only as a retry."""
        reason = exit_reason(text) or ("exited while loading" if status == "exit" else status)
        self._note(event="llama-server-load-failed", alias=launch.alias, status=status, reason=reason)
        dprint(f"[runtime] llama-server {launch.kind} {launch.alias} did not load ({status}): {reason}")
        try:
            from core.gui_bridge import log as gui_log

            gui_log(f"llama-server {launch.kind} did not load ({status}): {reason}", channel="gpu")
        except Exception:
            pass

    def _one_chat_server(self, alias: str) -> bool:
        """False when a chat server must not be started now. Logs why."""
        for other in list(self._servers.values()):
            if other.kind != "chat" or other.alias == alias or self.live(other.alias) is None:
                continue
            if other.loading or other.calls > 0:
                self._note(event="llama-server-busy", alias=alias, reason="chat-in-use")
                dprint(f"[runtime] not starting {alias}: chat server {other.alias} is still answering")
                return False
            self.stop_locked(other.alias, "replaced-by-" + str(alias))
        try:
            foreign = list(self.guard.foreign_chat() or [])
        except Exception:
            foreign = []
        if foreign:
            owner = foreign[0].get("owner_pid")
            self._note(event="llama-server-busy", alias=alias, reason="chat-in-other-process")
            print(
                f"[runtime] Not starting a second chat llama-server: Eche process {owner} "
                f"already has one (pid {foreign[0].get('pid')}).",
                flush=True,
            )
            return False
        return True

    def probe_health(self, server: ManagedServer, timeout: float = 1.0) -> str:
        """One ``GET /health``. ``ok`` only on 200. Never raises."""
        try:
            if server.proc is not None and server.proc.poll() is not None:
                return "exit"
            code = self._health_code(server, timeout)
        except Exception:
            return "error"
        if code == 200:
            return "ok"
        if code is None:
            return "error"
        return "bad"

    def stop_locked(self, alias: str, reason: str) -> bool:
        """Stop one server this process started. Idempotent. Does not take the gate."""
        server = self._servers.get(str(alias))
        if server is None or server.stopped:
            return False
        self._shutdown(server.proc)
        server.stopped = True
        server.loading = False
        server.calls = 0
        self._note(event="llama-server-stop", alias=server.alias, port=server.port, reason=str(reason or ""))
        # The start marker alone made a stopped server look like it was never shut down.
        self._write_log(
            f"--- llama-server stop kind={server.kind} alias={server.alias} port={server.port} "
            f"reason={str(reason or '')} ---\n"
        )
        return True

    def stop_idle_checker_locked(self) -> bool:
        """Stop an idle checker. A loading or in-flight checker is left alone."""
        for server in list(self._servers.values()):
            if server.kind != "checker" or server.stopped:
                continue
            if server.loading or server.calls > 0:
                return False
            return self.stop_locked(server.alias, "preempt-idle")
        return False

    def add_call_locked(self, alias: str) -> None:
        server = self._servers.get(alias)
        if server is not None and not server.stopped:
            server.calls += 1
        _share_activity()

    def end_call_locked(self, alias: str) -> None:
        server = self._servers.get(alias)
        if server is not None and server.calls > 0:
            server.calls -= 1
        _share_activity()

    # -- GPU sharing with another app (core.gpu_share) ---------------------------------------------

    def share_inflight(self) -> int:
        """Calls running or loading here, plus GPU-lock jobs in this process. Never blocks on the gate."""
        busy = 0
        for alias in list(self._servers):
            server = self.live(alias)
            if server is not None and (server.loading or server.calls > 0):
                busy += 1
        try:
            from core.gpu_lock import inflight_count

            busy += int(inflight_count())
        except Exception:
            pass
        return busy

    def share_resident(self) -> bool:
        return any(self.live(alias) is not None for alias in list(self._servers))

    def yield_idle(self, reason: str) -> bool:
        """Stop every idle server this process started, so another app can load. True when one stopped.

        Takes the gate. Re-checks inside it: a loading server, a call in
        flight, or any GPU-lock job here means nothing is stopped.
        """
        from core.runtime.residency import mutate

        if self.share_inflight() > 0:
            return False
        stopped = False
        with mutate():
            if self.share_inflight() > 0:
                return False
            for alias in list(self._servers):
                if self.live(alias) is not None:
                    stopped = self.stop_locked(alias, reason) or stopped
            if stopped:
                try:
                    self.publish_locked()
                except Exception:
                    dprint("[runtime] resident publish failed")
        return stopped

    def _publish_loading(self) -> None:
        """A loading server already takes VRAM: list it now so another app sees it before /health."""
        if _on_loop_thread():
            return
        try:
            self.publish_locked()
        except Exception:
            dprint("[runtime] resident publish failed")

    def _share_loaded(self) -> None:
        try:
            from core import gpu_share

            gpu_share.note_loaded()
            if self.popen is subprocess.Popen:  # a real server: tests with fakes start no thread
                gpu_share.ensure_watcher(
                    release=self.yield_idle,
                    inflight=self.share_inflight,
                    resident=self.share_resident,
                    publish=self._share_publish,
                )
        except Exception:
            dprint("[runtime] gpu-share watcher failed to start")

    def _share_publish(self) -> None:
        from core.runtime.residency import mutate

        with mutate():
            self.publish_locked()

    def stop_all(self, reason: str) -> None:
        """Public stop of every server we started. Takes the gate exactly once."""
        from core.runtime.residency import mutate

        try:
            with mutate():
                for alias in list(self._servers):
                    self.stop_locked(alias, reason)
                try:
                    self.publish_locked()
                except Exception:
                    dprint("[runtime] resident publish failed")
        except Exception:
            for server in list(self._servers.values()):
                if not server.stopped:
                    self._shutdown(server.proc)
                    server.stopped = True

    def diagnostics(self) -> dict:
        """Status for tests and logs. The API key is always ``***``."""
        rows = []
        for server in self._servers.values():
            rows.append({
                "alias": server.alias,
                "host": _HOST,
                "port": server.port,
                "kind": server.kind,
                "loading": server.loading,
                "inflight": server.calls,
                "stopped": server.stopped,
                "api_key": "***",
                "argv": list(server.argv_redacted),
                "ctx": int(server.ctx or 0),
            })
        return {"servers": rows, "audit": [dict(item) for item in self.audit]}

    def __repr__(self) -> str:
        names = [server.alias for server in self._servers.values()]
        return f"ServerManager(servers={names!r})"

    def __str__(self) -> str:
        return self.__repr__()

    def _argv(self, launch: Launch, fa_mode: str) -> tuple[list[str], str, int]:
        from core.runtime.config import RuntimeConfig, chat_ctx, mmap_off_args, probe_flags, validate_server_path

        exe = str(validate_server_path(launch.exe))
        port = self._port()
        key = secrets.token_urlsafe(24)
        ctx = 4096 if launch.kind == "checker" else int(chat_ctx())
        flags = probe_flags(exe)
        cfg = RuntimeConfig.load()
        ngl = int(launch.ngl) if (launch.kind == "chat" and launch.ngl is not None) else int(cfg.ngl)
        extra = tuple(str(a) for a in (launch.extra_args or ())) if launch.kind == "chat" else ()
        argv = [
            exe,
            "-m", str(launch.model),
            "--alias", str(launch.alias),
            "--host", _HOST,
            "--port", str(port),
            "--api-key", key,
            "-ngl", str(ngl),
            "-c", str(ctx),
            "--parallel", str(int(cfg.parallel)),
        ]
        if launch.mmproj:
            argv[3:3] = ["--mmproj", str(launch.mmproj)]
        if extra:
            argv.extend(extra)
        if launch.kind == "checker" or (_no_mmap(cfg) and ngl >= 99 and not extra):
            argv.extend(mmap_off_args(flags))
        if launch.kind != "checker":
            self._chat_flags(argv, flags, fa_mode)
        if flags.jinja:
            argv.append("--jinja")
        if flags.no_webui:
            argv.append("--no-webui")
        if flags.reasoning:
            argv.extend(["--reasoning", "off"])
        if launch.kind != "checker" and getattr(flags, "no_reasoning_preserve", False):
            # Reasoning off does not stop a template that preserves traces by
            # default; that trace then spends the whole reply budget.
            argv.append("--no-reasoning-preserve")
        if "--no-kv-offload" in argv or "--no-mmproj-offload" in argv:
            raise ValueError("refusing a degraded offload flag")
        if _HOST != "127.0.0.1" or "--host" not in argv:
            raise ValueError("refusing a non-loopback host")
        return argv, key, port

    def _chat_flags(self, argv: list[str], flags, fa_mode: str) -> None:
        kv = "q8_0" if fa_mode == "on" and flags.fa else "f16"
        if fa_mode == "auto":
            kv = "f16"
        if flags.fa:
            argv.extend(["-fa", "auto" if fa_mode == "auto" else "on"])
        if flags.ctk:
            argv.extend(["-ctk", kv])
        if flags.ctv:
            argv.extend(["-ctv", kv])

    def _port(self) -> int:
        for _attempt in range(2):
            port = int(self.bind_port())
            if port not in _FORBIDDEN_PORTS and port > 0:
                return port
        raise ValueError("ephemeral port unavailable")

    def _spawn(self, launch: Launch, argv: list[str], key: str, port: int) -> ManagedServer | None:
        hook = getattr(launch, "before_popen", None)
        if hook is not None:
            hook()
        self._secrets.add(key)
        redacted = _redact_argv(argv, key)
        server = ManagedServer(
            alias=launch.alias,
            kind=launch.kind,
            port=port,
            api_key=key,
            proc=None,
            nbytes=launch.nbytes,
            since=float(self.clock()),
        )
        server.argv_redacted = redacted
        server.ctx = _argv_ctx(argv)
        server.offload_summary = str(getattr(launch, "offload_summary", "") or "")
        dprint("[runtime] argv " + " ".join(redacted))
        kwargs = _popen_kwargs()
        try:
            proc = self.popen(list(argv), **kwargs)
        except Exception:
            dprint(f"[runtime] llama-server-spawn-failed alias={launch.alias}")
            return None
        server.proc = proc
        try:
            self.guard.on_spawn(proc, alias=launch.alias, kind=launch.kind, port=port, exe=argv[0])
        except Exception:
            dprint("[runtime] llama-server guard failed")
        return server

    def _absorb(self, server: ManagedServer) -> None:
        # One marker per start so a swapped server's lines are easy to find.
        self._write_log(
            f"--- llama-server start kind={server.kind} alias={server.alias} port={server.port}"
            + (f" ctx={server.ctx}" if server.ctx else "")
            + " ---\n"
        )
        if server.kind == "chat":
            try:
                from core.gui_bridge import log as gui_log

                gui_log(f"llama-server chat started with a {server.ctx or '?'}-token context", channel="gpu")
                if server.offload_summary:
                    dprint(f"[runtime] {server.offload_summary}")
                    gui_log(server.offload_summary, channel="gpu")
            except Exception:
                pass
        stream = getattr(server.proc, "stdout", None)
        if stream is None:
            server.eof.set()
            return
        if getattr(stream, "preloaded", False):
            self._read_stream(server, stream)
            server.eof.set()
            return
        thread = threading.Thread(
            target=self._read_thread,
            args=(server, stream),
            name="eche-llama-log",
            daemon=True,
        )
        thread.start()
        server.eof.wait(0.05)

    def _read_thread(self, server: ManagedServer, stream) -> None:
        try:
            self._read_stream(server, stream)
        finally:
            server.eof.set()

    def _read_stream(self, server: ManagedServer, stream) -> None:
        """Scrub complete lines so a key split across reads never reaches the log.

        Bytes are decoded with an incremental UTF-8 decoder. A line that has
        not ended yet stays in memory, including a key cut on a 4096-byte
        boundary, and is scrubbed before it is written. The remainder is
        scrubbed at EOF.
        """
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        # A buffered pipe's read(4096) waits for 4096 bytes or EOF, so a quiet
        # server's lines only reached the log when it exited. read1 returns
        # what is there now.
        reader = getattr(stream, "read1", None) or stream.read
        pending = ""
        while True:
            try:
                chunk = reader(4096)
            except Exception:
                break
            if not chunk:
                break
            if isinstance(chunk, str):
                pending += chunk
            else:
                pending += decoder.decode(chunk, False)
            pending = self._emit_lines(server, pending)
        pending += decoder.decode(b"", True)
        if pending:
            self._emit_text(server, pending)

    def _emit_lines(self, server: ManagedServer, pending: str) -> str:
        while True:
            cut = pending.find("\n")
            if cut < 0:
                return pending
            self._emit_text(server, pending[: cut + 1])
            pending = pending[cut + 1 :]

    def _emit_text(self, server: ManagedServer, text: str) -> None:
        cleaned = scrub(text, self._secrets)
        server.add_output(cleaned)
        self._write_log(cleaned)

    def _wait_health(self, server: ManagedServer, deadline: float) -> str:
        """Poll until 200, a hard failure, process exit, or the deadline.

        llama-server answers 503 ``Loading model`` until the weights are ready.
        Connection errors and 503 stay in this loop. Any other status is ``bad``
        on the first sight of it.
        """
        while True:
            proc = server.proc
            if proc is not None and proc.poll() is not None:
                return "exit"
            now = float(self.clock())
            if now >= deadline:
                return "timeout"
            try:
                code = self._health_code(server, min(1.0, max(0.01, deadline - now)))
            except Exception:
                self.sleep(0.01)
                continue
            if code == 200:
                return "ok"
            if code == 503:
                proc = server.proc
                if proc is not None and proc.poll() is not None:
                    return "exit"
                self.sleep(0.01)
                continue
            return "bad"

    def _health_code(self, server: ManagedServer, timeout: float):
        url = f"http://{_HOST}:{int(server.port)}/health"
        host = urlsplit(url).hostname
        if host != _HOST:
            raise RuntimeError("refusing non-loopback host")
        headers = {"Authorization": f"Bearer {server.api_key}"}
        return int(self.http_get(url, headers, timeout))

    def _write_log(self, text: str) -> None:
        cleaned = scrub(text, self._secrets)
        if not cleaned:
            return
        path = self._log_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(cleaned)
        except OSError:
            dprint("[runtime] llama-server log write failed")

    def _log_path(self) -> Path:
        if self.log_path is not None:
            return self.log_path
        from core.paths import user_dir

        return Path(user_dir()) / "logs" / "llama-server.log"

    def _note(self, **fields) -> None:
        clean = {}
        for key, value in fields.items():
            clean[str(key)] = scrub(str(value), self._secrets)
        self.audit.append(clean)
        extra = len(self.audit) - int(self._audit_cap)
        if extra > 0:
            del self.audit[:extra]

    def _shutdown(self, proc) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                self._exited(proc)
                return
        except Exception:
            return
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=0.05)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=_KILL_SETTLE_S)
            except Exception:
                # A server unmapping ~20 GB can take a moment to exit. Wait for
                # that off this thread (it may be the event loop) and drop the
                # record only once the process is really gone.
                self._reap_later(proc)
                return
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            self._reap_later(proc)
            return
        self._exited(proc)

    def _reap_later(self, proc) -> None:
        def _wait() -> None:
            try:
                proc.wait(timeout=_KILL_WAIT_S)
            except Exception:
                dprint("[runtime] llama-server did not exit after kill")
                return
            self._exited(proc)

        try:
            threading.Thread(target=_wait, name="eche-llama-reap", daemon=True).start()
        except Exception:
            pass

    def _exited(self, proc) -> None:
        try:
            self.guard.on_exit(proc)
        except Exception:
            pass


def _no_mmap(cfg) -> bool:
    """Read a fully offloaded chat model instead of mapping it. Opt-in: ``ECHE_LLAMA_MMAP=off``.

    Mapping stays the default: it is what every build supports, and the
    mapped pages are file cache Windows can drop. The checker always reads.
    """
    if (os.environ.get("ECHE_LLAMA_MMAP") or "").strip().lower() not in ("0", "off", "false", "no"):
        return False
    try:
        return int(cfg.ngl) >= 99
    except (TypeError, ValueError):
        return False


_EXIT_REASON = re.compile(r"^(?:error|terminate|fatal|failed)\b[^\n]*|invalid argument[^\n]*", re.I | re.M)


def exit_reason(text: str) -> str:
    """The last error-looking line a server printed before it exited, or ''."""
    found = _EXIT_REASON.findall(str(text or ""))
    return found[-1].strip()[:200] if found else ""


def _share_activity() -> None:
    try:
        from core import gpu_share

        gpu_share.note_activity()
    except Exception:
        pass


def ephemeral_port() -> int:
    """Bind ``127.0.0.1:0``, read the port, and close. One retry lives with the caller."""
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((_HOST, 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _argv_ctx(argv) -> int:
    try:
        return int(argv[list(argv).index("-c") + 1])
    except (ValueError, IndexError, TypeError):
        return 0


def _redact_argv(argv, key: str) -> list[str]:
    redacted = []
    skip = False
    for item in argv:
        if skip:
            redacted.append("***")
            skip = False
            continue
        if item == "--api-key":
            redacted.append(item)
            skip = True
            continue
        text = scrub(str(item), [key])
        redacted.append(text)
    return redacted


def _uses_fa(argv) -> bool:
    return any(item in {"-fa", "-ctk", "-ctv"} for item in argv)


def _popen_kwargs() -> dict:
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "creationflags": _CREATE_NO_WINDOW,
    }
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        kwargs["startupinfo"] = startup
    return kwargs


def loopback_session():
    """A requests session that does not consult ``HTTP_PROXY`` or the environment.

    Health and chat carry the per-launch bearer. A proxy would see that header
    even when the URL is ``127.0.0.1``.
    """
    import requests

    session = requests.Session()
    session.trust_env = False
    session.proxies = {"http": None, "https": None}
    return session


def _default_http_get(url, headers, timeout):
    host = urlsplit(url).hostname
    if host != _HOST:
        raise RuntimeError("refusing non-loopback host")
    session = loopback_session()
    try:
        response = session.get(
            url,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
            proxies={"http": None, "https": None},
        )
        try:
            return int(response.status_code)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    finally:
        session.close()


def _monotonic() -> float:
    import time

    return time.monotonic()


def _short_sleep(seconds: float) -> None:
    import time

    time.sleep(0.01 if seconds > 0 else 0)


def _on_loop_thread() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _remember(manager: ServerManager) -> None:
    global _ATEXIT
    _MANAGERS.add(manager)
    if not _ATEXIT:
        atexit.register(_stop_ours)
        _ATEXIT = True


def _stop_ours() -> None:
    """atexit: stop servers this process started. Foreign servers are not in the set."""
    for manager in list(_MANAGERS):
        try:
            manager.stop_all("atexit")
        except Exception:
            dprint("[runtime] atexit stop failed")


def reset_for_tests() -> None:
    """Drop managers so a later test does not stop another test's fakes at process exit."""
    for manager in list(_MANAGERS):
        for server in list(manager._servers.values()):
            server.stopped = True
        _MANAGERS.discard(manager)
