# Ported from Waerhouse f8f1490 (waerhouse/runtime/config.py). Keep Waerhouse imports out of this file.
"""llama.cpp launch flags, server discovery, and path checks.

Settings are read through ``public_value``. This module never writes them.
Nothing here is taken from Discord, chat, tools, stdin, or model output.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from core.debuglog import dprint

_HELP_POPEN = subprocess.Popen
_HELP_CACHE: dict[tuple[str, int], "ServerFlags"] = {}
_BACKENDS = ("auto", "vulkan", "hip")
_BUILD_RE = re.compile(r"^b(\d+)", re.IGNORECASE)
_EXE_NAMES = ("llama-server.exe", "llama-server")


@dataclass(frozen=True)
class ServerFlags:
    """Flags this llama-server build advertises in ``--help``."""

    fa: bool = False
    fa_value: bool = False
    ctk: bool = False
    ctv: bool = False
    jinja: bool = False
    no_webui: bool = False
    reasoning: bool = False
    no_reasoning_preserve: bool = False
    no_mmap: bool = False      # older builds: ``--no-mmap``
    load_mode: bool = False    # newer builds (b12628+): ``--load-mode none`` replaced ``--no-mmap``
    n_cpu_moe: bool = False    # --n-cpu-moe / -ncmoe: keep first N MoE layers' experts on CPU
    cpu_moe: bool = False      # --cpu-moe / -cmoe: keep all MoE experts on CPU
    override_tensor: bool = False  # -ot / --override-tensor: regex tensor placement


def mmap_off_args(flags) -> list[str]:
    """The flag this build takes to read weights instead of mapping them; [] when it has none.

    ``--no-mmap`` is refused as an invalid argument by builds that moved to
    ``--load-mode``, and the server then exits before it loads anything.
    """
    if getattr(flags, "no_mmap", False):
        return ["--no-mmap"]
    if getattr(flags, "load_mode", False):
        return ["--load-mode", "none"]
    return []


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved launch defaults. ``auto`` means Vulkan, then any other build."""

    backend: str = "auto"
    flash_attn: str = "on"
    kv_type: str = "q8_0"
    ngl: int = 99
    parallel: int = 1

    @classmethod
    def load(cls) -> "RuntimeConfig":
        backend = _backend(public_value("runtime_backend"))
        return cls(backend=backend)


def public_value(key: str) -> str:
    """Saved setting, or ``""`` when the key is unknown or unset."""
    from core.secrets import public_value as read_setting

    try:
        return str(read_setting(key) or "")
    except Exception:
        return ""


def partial_offload_enabled() -> bool:
    """True when oversized chat models may partially offload layers/experts to CPU/RAM.

    Set ``ECHE_ALLOW_PARTIAL_OFFLOAD=0`` (or public setting ``llama_partial_offload=false``)
    to keep the strict full-GPU-only ``model-too-big`` refusal.
    """
    env = (os.environ.get("ECHE_ALLOW_PARTIAL_OFFLOAD") or "").strip().lower()
    if env in ("0", "off", "false", "no"):
        return False
    if env in ("1", "on", "true", "yes"):
        return True
    saved = public_value("llama_partial_offload").strip().lower()
    if saved in ("0", "off", "false", "no"):
        return False
    return True


def chat_ctx() -> int:
    """Chat context. Default 4096, clamped to 2048–8192. Non-numeric stays 4096.

    PR F's ``ctx_budget.chat_ctx`` delegates here. This is the only copy.
    """
    raw = public_value("chat_ctx").strip()
    if not raw:
        return 4096
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 4096
    if value < 2048:
        return 2048
    if value > 8192:
        return 8192
    return value


def _backend(value: str) -> str:
    choice = str(value or "").strip().lower()
    if choice in _BACKENDS:
        return choice
    if choice:
        dprint(f"[runtime] ignoring runtime_backend {choice!r}")
    return "auto"


def validate_server_path(value) -> Path:
    """Absolute regular file whose basename is exactly ``llama-server(.exe)``.

    Symlinks are resolved and every check applies to the final target.
    A ``..`` segment is rejected before resolution. Raises ``ValueError``.
    """
    text = str(value or "").strip().strip('"')
    if not text:
        raise ValueError("llama-server path is empty")
    path = Path(text)
    if not path.is_absolute():
        raise ValueError("llama-server path must be absolute")
    if any(part == ".." for part in path.parts):
        raise ValueError("llama-server path must not contain ..")
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise ValueError("llama-server path could not be resolved") from exc
    if any(part == ".." for part in resolved.parts):
        raise ValueError("llama-server path must not contain ..")
    if not resolved.exists():
        raise ValueError("llama-server path does not exist")
    if resolved.is_dir() or not resolved.is_file():
        raise ValueError("llama-server path must be a regular file")
    if resolved.name not in _EXE_NAMES:
        raise ValueError("llama-server basename must be llama-server or llama-server.exe")
    try:
        if resolved.is_symlink():
            raise ValueError("llama-server path must be a regular file")
    except OSError as exc:
        raise ValueError("llama-server path could not be resolved") from exc
    return resolved


def validate_extra_dirs(values) -> list[Path]:
    """Absolute existing directories. Invalid entries are ignored, never used.

    Callers may scan these folders for ``*.gguf`` only. They are never executed.
    """
    if values is None:
        return []
    if isinstance(values, str):
        raw_items = [part for part in values.split(os.pathsep) if part.strip()]
    else:
        raw_items = list(values)
    good: list[Path] = []
    seen: set[str] = set()
    for item in raw_items:
        text = str(item or "").strip().strip('"')
        if not text:
            continue
        try:
            path = Path(text)
            if not path.is_absolute() or any(part == ".." for part in path.parts):
                raise ValueError("not an absolute directory")
            resolved = path.resolve()
            if not resolved.is_dir():
                raise ValueError("not an absolute directory")
        except (OSError, ValueError):
            dprint("[runtime] ignoring extra dir")
            continue
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        good.append(resolved)
    return good


def extra_dirs_from_settings() -> list[Path]:
    return validate_extra_dirs(public_value("runtime_extra_dirs"))


def find_server_exe(backend=None, search_dirs=None, override=None) -> Path:
    """Newest ``b*-vulkan`` server, else the newest ``b*`` build.

    ``hip`` is the newest ``b*-hip`` or ``b*-rocm`` build, and a plain error
    when none is installed. ``runtime_server_path`` wins when it validates.
    """
    chosen = override
    if chosen is None:
        chosen = public_value("runtime_server_path")
    if str(chosen or "").strip():
        try:
            return validate_server_path(chosen)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
    if backend is None or str(backend).strip() == "":
        backend = public_value("runtime_backend")
    choice = _backend(str(backend or "auto"))
    if search_dirs is not None:
        return _pick(choice, _collect_builds(list(search_dirs)))
    # Eche's own install first, then the shared ~/llama.cpp other local apps use.
    for group in default_server_roots():
        try:
            return _pick(choice, _collect_builds(group))
        except RuntimeError:
            continue
    raise RuntimeError("llama-server not found")


def default_server_roots() -> list[list[Path]]:
    """Folders searched when no saved server path is set, in priority order.

    1. ``<user_dir>/llama.cpp`` and ``<package_root>/llama.cpp`` (where Eche installs b12628).
    2. ``~/llama.cpp`` (a shared folder other local apps use). Only executables named
       ``llama-server(.exe)`` inside ``b*`` build folders are ever picked.
    """
    own: list[Path] = []
    for maker in (_user_dir, _package_root):
        try:
            folder = Path(maker()) / "llama.cpp"
        except Exception:
            continue
        if all(os.path.normcase(str(folder)) != os.path.normcase(str(item)) for item in own):
            own.append(folder)
    groups = [own] if own else []
    try:
        shared = Path.home() / "llama.cpp"
    except Exception:
        shared = None
    if shared is not None and all(os.path.normcase(str(shared)) != os.path.normcase(str(item)) for item in own):
        groups.append([shared])
    return groups


def _pick(choice: str, builds) -> Path:
    if choice == "hip":
        pool = [item for item in builds if item[0] == "hip"]
        if not pool:
            raise RuntimeError("llama-server not found")
        return max(pool, key=lambda item: (item[1], item[2]))[3]
    if choice == "vulkan":
        pool = [item for item in builds if item[0] == "vulkan"]
        if not pool:
            raise RuntimeError("llama-server not found")
        return max(pool, key=lambda item: (item[1], item[2]))[3]
    vulkan = [item for item in builds if item[0] == "vulkan"]
    pool = vulkan or builds
    if not pool:
        raise RuntimeError("llama-server not found")
    return max(pool, key=lambda item: (item[1], item[2]))[3]


def _collect_builds(roots) -> list[tuple[str, int, int, Path]]:
    found: list[tuple[str, int, int, Path]] = []
    for root in roots:
        try:
            base = Path(root)
            if not base.is_dir():
                continue
            folders = [base]
            folders.extend(path for path in base.glob("b*") if path.is_dir())
        except OSError:
            continue
        for folder in folders:
            match = _BUILD_RE.match(folder.name)
            if match is None and folder != Path(root):
                continue
            if match is None:
                continue
            exe = _exe_in(folder)
            if exe is None:
                continue
            family = _family(folder.name)
            try:
                stamp = exe.stat().st_mtime_ns
            except OSError:
                stamp = 0
            found.append((family, int(match.group(1)), int(stamp), exe))
    return found


def _exe_in(folder: Path) -> Path | None:
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else _EXE_NAMES
    for name in names:
        candidate = folder / name
        try:
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        except OSError:
            continue
    return None


def _family(folder_name: str) -> str:
    low = folder_name.lower()
    if "vulkan" in low:
        return "vulkan"
    if "hip" in low or "rocm" in low:
        return "hip"
    return "plain"


def probe_flags(exe) -> ServerFlags:
    """Run ``exe --help`` once through the Popen captured at import.

    Cached by path and mtime. A patched ``subprocess.Popen`` is not used, so
    a server-start double is not mistaken for ``--help``.
    """
    path = Path(exe)
    try:
        stamp = int(path.stat().st_mtime_ns)
    except OSError:
        return ServerFlags()
    key = (str(path), stamp)
    cached = _HELP_CACHE.get(key)
    if cached is not None:
        return cached
    text = _help_text(path)
    if not text.strip():
        return ServerFlags()
    flags = _parse_help(text)
    if flags == ServerFlags():
        return ServerFlags()
    _HELP_CACHE[key] = flags
    return flags


def clear_help_cache() -> None:
    _HELP_CACHE.clear()


def _help_text(path: Path) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    startup = None
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    try:
        proc = _HELP_POPEN(
            [str(path), "--help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            startupinfo=startup,
        )
    except OSError:
        return ""
    try:
        out, _err = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            out, _err = proc.communicate()
        except Exception:
            return ""
    except Exception:
        return ""
    return (out or b"").decode("utf-8", "replace")


def _parse_help(text: str) -> ServerFlags:
    low = text.lower()
    fa = "-fa" in low or "--flash-attn" in low
    fa_value = False
    if fa:
        fa_value = bool(re.search(r"(-fa|--flash-attn)\b[^\n]{0,80}(on\|off|\[on|auto)", low))
    return ServerFlags(
        fa=fa,
        fa_value=fa_value,
        ctk="-ctk" in low or "--cache-type-k" in low,
        ctv="-ctv" in low or "--cache-type-v" in low,
        jinja="--jinja" in low,
        no_webui="--no-webui" in low,
        reasoning=bool(re.search(r"(?:^|\s)(?:-rea,\s*)?--reasoning(?=[\s\[=,])", low)),
        no_reasoning_preserve="--no-reasoning-preserve" in low,
        no_mmap=bool(re.search(r"--no-mmap\b", low)),
        load_mode=bool(re.search(r"--load-mode\b", low)),
        n_cpu_moe=bool(re.search(r"(?:^|\s)(?:-ncmoe,\s*)?--n-cpu-moe\b", low)),
        cpu_moe=bool(re.search(r"(?:^|\s)(?:-cmoe,\s*)?--cpu-moe\b", low)),
        override_tensor=bool(re.search(r"(?:^|\s)(?:-ot,\s*)?--override-tensor\b", low)),
    )


def _user_dir() -> str:
    from core.paths import user_dir

    return user_dir()


def _package_root() -> str:
    from core.paths import package_root

    return package_root()
