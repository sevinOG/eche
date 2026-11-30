# Written for Eche. No Waerhouse imports.
"""Keep llama-server children tied to the Eche bot that started them.

Live 2026-11-30: the GUI stops the bot with ``Popen.terminate()``. On Windows
that is ``TerminateProcess``, so ``atexit`` never runs and every llama-server
the bot started kept running (about 23 GB each). The next bot did not see
them (its resident file replaces the old one) and started a second full copy
of the same model, which then fell back to RAM/CPU.

Three layers, each enough on its own:

1. ``KillOnCloseJob`` (Windows): every llama-server is put in a job object
   with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``. The bot holds the only handle,
   so the kernel kills the servers when the bot dies, however it dies.
2. A small record per server under ``<user_dir>/runtime/llama-servers``: pid,
   process start time, owner pid and owner start time, exe, alias, kind,
   port. No API key. A new bot stops a server whose owner is gone before it
   starts its own (``reap_orphans``).
3. ``llama_children`` / ``stop_processes`` for the GUI: Stop snapshots the
   bot's llama-server children and stops any that outlive the bot.

Only processes named ``llama-server`` whose start time still matches the
record are ever stopped, so a reused pid is never touched. A server whose
owning bot is still alive is left alone.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

_RECORD_DIR = ("runtime", "llama-servers")
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


def _say(line: str) -> None:
    try:
        print(line, flush=True)
    except Exception:
        pass


def is_llama_name(name: str | None) -> bool:
    base = os.path.basename(str(name or "")).lower()
    return base.startswith("llama-server")


# ------------------------------------------------------------------ job object


class KillOnCloseJob:
    """One job object per process. ``attach`` is a no-op off Windows."""

    def __init__(self, kernel32=None, *, is_windows: bool | None = None):
        self._kernel = kernel32
        self._windows = (os.name == "nt") if is_windows is None else bool(is_windows)
        self._handle = None
        self._failed = False
        self._mu = threading.Lock()

    def _k(self):
        if self._kernel is None:
            import ctypes

            self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        return self._kernel

    def _ensure(self):
        if self._handle is not None or self._failed:
            return self._handle
        import ctypes
        from ctypes import wintypes

        class _Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _Io(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _Basic),
                ("IoInfo", _Io),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel = self._k()
        _declare(kernel)
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            self._failed = True
            return None
        info = _Extended()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            try:
                kernel.CloseHandle(handle)
            except Exception:
                pass
            self._failed = True
            return None
        # Never closed on purpose: closing it is what kills the servers.
        self._handle = handle
        return handle

    def attach(self, proc) -> bool:
        if not self._windows:
            return False
        handle = getattr(proc, "_handle", None)
        if handle is None:
            return False
        with self._mu:
            try:
                job = self._ensure()
                if job is None:
                    return False
                return bool(self._k().AssignProcessToJobObject(job, int(handle)))
            except Exception:
                self._failed = True
                return False


def _declare(kernel) -> None:
    """Full prototypes. Without them ctypes passes and returns 32-bit ints, which
    truncates a 64-bit HANDLE. A test double that refuses attributes is fine."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
    except Exception:
        pass


_job: KillOnCloseJob | None = None
_job_mu = threading.Lock()


def default_job() -> KillOnCloseJob:
    global _job
    with _job_mu:
        if _job is None:
            _job = KillOnCloseJob()
        return _job


# ------------------------------------------------------------------ records


def record_dir(root: str | os.PathLike | None = None) -> Path:
    if root is None:
        from core.paths import user_dir

        root = user_dir()
    return Path(root).joinpath(*_RECORD_DIR)


def _create_time(pid: int, psutil_mod=None):
    ps = psutil_mod or _psutil()
    if ps is None:
        return None
    try:
        return float(ps.Process(int(pid)).create_time())
    except Exception:
        return None


def _psutil():
    try:
        import psutil

        return psutil
    except Exception:
        return None


def write_record(proc, *, alias: str, kind: str, port: int, exe: str, root=None, psutil_mod=None) -> Path | None:
    """One small JSON file per server. Never holds the API key."""
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return None
    me = os.getpid()
    data = {
        "pid": pid,
        "create_time": _create_time(pid, psutil_mod),
        "owner_pid": me,
        "owner_create_time": _create_time(me, psutil_mod),
        "exe": str(exe or ""),
        "alias": str(alias or ""),
        "kind": str(kind or ""),
        "port": int(port or 0),
    }
    folder = record_dir(root)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{pid}.json"
        tmp = folder / f"{pid}.json.{me}.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
        return path
    except OSError:
        return None


def forget_record(pid, root=None) -> None:
    try:
        (record_dir(root) / f"{int(pid)}.json").unlink()
    except (OSError, TypeError, ValueError):
        pass


def read_records(root=None) -> list[dict]:
    folder = record_dir(root)
    out = []
    try:
        names = sorted(folder.glob("*.json"))
    except OSError:
        return out
    for path in names:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("pid"), int):
            data["_path"] = str(path)
            out.append(data)
    return out


def _same_start(recorded, actual) -> bool:
    if recorded is None or actual is None:
        return False
    try:
        return abs(float(recorded) - float(actual)) < 1.0
    except (TypeError, ValueError):
        return False


def _owner_alive(rec: dict, ps) -> bool:
    owner = rec.get("owner_pid")
    if not isinstance(owner, int) or owner <= 0:
        return False
    try:
        proc = ps.Process(owner)
        if not proc.is_running():
            return False
        recorded = rec.get("owner_create_time")
        if recorded is None:
            return True
        return _same_start(recorded, proc.create_time())
    except Exception:
        return False


def reap_orphans(root=None, *, psutil_mod=None, log=_say, wait_s: float = 5.0) -> list[int]:
    """Stop recorded llama-servers whose Eche bot is gone. Returns the pids stopped.

    A record whose server already exited, or whose pid now belongs to another
    program, is dropped without touching anything. A server whose owner is
    still alive (this bot or another live one) is left alone.
    """
    ps = psutil_mod or _psutil()
    if ps is None:
        return []
    stopped: list[int] = []
    for rec in read_records(root):
        pid = int(rec["pid"])
        path = rec.get("_path")
        try:
            proc = ps.Process(pid)
            running = proc.is_running()
            name = proc.name()
            started = proc.create_time()
        except Exception:
            running = False
            proc = None
            name = ""
            started = None
        if not running or not is_llama_name(name) or not _same_start(rec.get("create_time"), started):
            _unlink(path)
            continue
        if _owner_alive(rec, ps):
            # This bot, the GUI, or another live Eche process. Not an orphan.
            continue
        if _stop_one(proc, wait_s):
            stopped.append(pid)
            log(
                f"[runtime] stopped an orphaned llama-server pid={pid} alias={rec.get('alias', '')} "
                f"port={rec.get('port', '')} (the Eche bot that started it, pid {rec.get('owner_pid')}, has exited)"
            )
            _unlink(path)
        else:
            log(f"[runtime] could not stop orphaned llama-server pid={pid}")
    return stopped


def live_foreign(root=None, *, kind: str | None = None, psutil_mod=None) -> list[dict]:
    """Recorded llama-servers that are running and belong to another live Eche process.

    "Another" means a different owner pid (or the same pid with a different
    start time). Used so the GUI's desktop chat and the bot never load the same
    chat model twice. Nothing is stopped here.
    """
    ps = psutil_mod or _psutil()
    if ps is None:
        return []
    me = os.getpid()
    my_start = _create_time(me, ps)
    out = []
    for rec in read_records(root):
        if kind is not None and str(rec.get("kind") or "") != kind:
            continue
        if rec.get("owner_pid") == me and _same_start(rec.get("owner_create_time"), my_start):
            continue
        try:
            proc = ps.Process(int(rec["pid"]))
            if not proc.is_running() or not is_llama_name(proc.name()):
                continue
            if not _same_start(rec.get("create_time"), proc.create_time()):
                continue
        except Exception:
            continue
        if not _owner_alive(rec, ps):
            continue
        out.append(rec)
    return out


def _unlink(path) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _stop_one(proc, wait_s: float) -> bool:
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=max(0.1, float(wait_s) / 2))
        return True
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=max(0.1, float(wait_s) / 2))
        return True
    except Exception:
        try:
            return not proc.is_running()
        except Exception:
            return False


# ------------------------------------------------------------------ GUI helpers


def llama_children(pid, *, psutil_mod=None) -> list:
    """llama-server processes under ``pid`` (any depth). Snapshot before stopping the bot."""
    ps = psutil_mod or _psutil()
    if ps is None or not pid:
        return []
    try:
        kids = ps.Process(int(pid)).children(recursive=True)
    except Exception:
        return []
    out = []
    for child in kids:
        try:
            if is_llama_name(child.name()):
                out.append(child)
        except Exception:
            continue
    return out


def stop_processes(procs, *, wait_s: float = 5.0, log=_say) -> list[int]:
    """Stop processes from ``llama_children`` that are still running. psutil checks pid reuse."""
    stopped = []
    for proc in procs or []:
        try:
            if not proc.is_running():
                continue
        except Exception:
            continue
        pid = getattr(proc, "pid", None)
        if _stop_one(proc, wait_s):
            stopped.append(pid)
            log(f"[INFO] Stopped llama-server PID {pid} left behind by the bot.")
        else:
            log(f"[WARN] Could not stop llama-server PID {pid}.")
    return stopped


# ------------------------------------------------------------------ updater helper


def _under(path: str, folder: str) -> bool:
    p = os.path.normcase(os.path.abspath(path))
    f = os.path.normcase(os.path.abspath(folder)).rstrip("\\/")
    return p == f or p.startswith(f + os.sep) or p.startswith(f + "/")


def holders_of(folder: str, *, psutil_mod=None) -> list[tuple[object, str]]:
    """Processes with an exe or a mapped file (DLL) under ``folder``. (proc, name)."""
    ps = psutil_mod or _psutil()
    if ps is None:
        return []
    me = os.getpid()
    out = []
    for proc in ps.process_iter():
        try:
            if proc.pid == me:
                continue
            name = proc.name()
            hit = False
            try:
                exe = proc.exe()
            except Exception:
                exe = ""
            if exe and _under(exe, folder):
                hit = True
            if not hit and is_llama_name(name):
                # Only llama-server is checked for mapped DLLs: scanning every
                # process is slow and mostly access-denied. Any other holder is
                # caught by the rename in BUILD.bat, which refuses instead of
                # leaving half an install.
                try:
                    maps = proc.memory_maps(grouped=True)
                except Exception:
                    maps = []
                for item in maps:
                    if _under(getattr(item, "path", "") or "", folder):
                        hit = True
                        break
            if hit:
                out.append((proc, name))
        except Exception:
            continue
    return out


def release_install_locks(install: str, *, psutil_mod=None, log=_say, wait_s: float = 5.0) -> int:
    """Before an update replaces ``install\\_internal``.

    llama-servers that loaded DLLs from that ``_internal`` were started by this
    Eche (they inherit its DLL path), so they are stopped. Any other process
    still holding a file there is named and the update refuses (exit 2), so
    the old install is left whole. Returns 0 when nothing holds the folder.
    """
    internal = os.path.join(str(install), "_internal")
    if not os.path.isdir(internal):
        return 0
    others = []
    for proc, name in holders_of(internal, psutil_mod=psutil_mod):
        if is_llama_name(name):
            if _stop_one(proc, wait_s):
                log(f"[update] Stopped llama-server PID {proc.pid}; it had Eche's _internal DLLs loaded.")
                continue
            log(f"[update] Could not stop llama-server PID {proc.pid}.")
        others.append((proc, name))
    if others:
        for proc, name in others:
            log(f"[update] {name} (PID {proc.pid}) still has files open in {internal}")
        log("[update] Close those programs and run the update again. The current install was not changed.")
        return 2
    return 0


def main(argv=None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m core.runtime.proc_guard <install folder>")
        return 1
    return release_install_locks(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
