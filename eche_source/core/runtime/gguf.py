# Ported from Waerhouse f8f1490 (waerhouse/runtime/gguf.py). Keep Waerhouse imports out of this file.
"""Find chat GGUF files on disk. Ollama's folder is only read.

The checker does not use this module. It loads the pinned catalog paths.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

_FILE_CAP = 500
_SPLIT = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_SPLIT_PART = re.compile(r"^(?P<base>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)
_MODEL_TYPE = "application/vnd.ollama.image.model"
_PROJECTOR_TYPE = "application/vnd.ollama.image.projector"


@dataclass(frozen=True)
class GgufEntry:
    alias: str
    path: str
    mmproj: str
    size: int
    source: str
    read_only: bool


def split_total_size(path) -> int | None:
    """Bytes of a GGUF model, summing every part of a split model in its folder.

    A split model is named ``<base>-NNNNN-of-MMMMM.gguf``; llama.cpp loads the
    other parts beside the first one, so the size must count all of them.
    Returns None when the file, or any part of a split model, is missing or
    unreadable, so the caller fails closed instead of undercounting.
    """
    try:
        file = Path(path)
        if not file.is_file():
            return None
        match = _SPLIT_PART.match(file.name)
        if match is None:
            return int(file.stat().st_size)
        count = int(match.group("count"))
        base = match.group("base").lower()
        if count <= 1:
            return int(file.stat().st_size)
        found: dict[int, int] = {}
        for item in file.parent.iterdir():
            part = _SPLIT_PART.match(item.name)
            if part is None or part.group("base").lower() != base or int(part.group("count")) != count:
                continue
            if not item.is_file():
                return None
            index = int(part.group("index"))
            if index in found:
                return None
            found[index] = int(item.stat().st_size)
        if set(found) != set(range(1, count + 1)):
            return None
        return sum(found.values())
    except (OSError, TypeError, ValueError):
        return None


def _managed_models_dir(user_root) -> Path | None:
    """``<home>/models/gguf`` when data lives at ``<home>/eche/data``."""
    data = Path(user_root)
    if data.name.lower() != "data" or data.parent.name.lower() != "eche":
        return None
    return data.parent.parent / "models" / "gguf"


def _env_extra_dirs() -> list[Path]:
    """Absolute existing folders from ``ECHE_EXTRA_MODEL_DIRS`` (os.pathsep-separated)."""
    raw = (os.environ.get("ECHE_EXTRA_MODEL_DIRS") or "").strip()
    if not raw:
        return []
    from core.runtime.config import validate_extra_dirs

    return validate_extra_dirs(raw)


def roots() -> list[Path]:
    """Automatic folders, then validated extra directories.

    Automatic: ``<user_dir>/models/gguf`` (where Eche downloads), the install's own
    ``<package_root>/models/gguf`` when the data folder points elsewhere, ``~/models``,
    and ``<home>/models/gguf`` when ``user_dir`` is ``<home>/eche/data``.
    ``ECHE_EXTRA_MODEL_DIRS`` (path-separated absolute folders) is next, then
    the saved extra directories. Missing automatic folders stay in the list;
    invalid env or settings entries are ignored.
    """
    from core.paths import package_root, user_dir
    from core.runtime.config import extra_dirs_from_settings

    data = Path(user_dir())
    found = [data / "models" / "gguf"]
    try:
        found.append(Path(package_root()) / "models" / "gguf")
    except Exception:
        pass
    found.append(Path.home() / "models")
    managed = _managed_models_dir(data)
    if managed is not None:
        found.append(managed)
    try:
        found.extend(_env_extra_dirs())
    except Exception:
        pass
    try:
        found.extend(extra_dirs_from_settings())
    except Exception:
        pass
    unique: list[Path] = []
    seen: set[str] = set()
    for path in found:
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def discover(scan_dirs=None, *, include_ollama: bool = True, ollama_root=None) -> list[GgufEntry]:
    """Folder entries, then read-only Ollama manifests. At most 500 files. Never raises."""
    try:
        return _discover(scan_dirs, include_ollama=include_ollama, ollama_root=ollama_root)
    except Exception:
        return []


def _discover(scan_dirs, *, include_ollama: bool, ollama_root) -> list[GgufEntry]:
    folders = list(scan_dirs) if scan_dirs is not None else roots()
    files: list[Path] = []
    for folder in folders:
        if len(files) >= _FILE_CAP:
            break
        try:
            if not Path(folder).is_dir():
                continue
            found = sorted(
                path for path in Path(folder).rglob("*.gguf")
                if path.is_file() and not path.is_symlink()
            )
        except OSError:
            continue
        for path in found:
            if len(files) >= _FILE_CAP:
                break
            files.append(path)
    entries: list[GgufEntry] = []
    seen: set[str] = set()
    for path in files:
        if path.name.lower().startswith("mmproj"):
            continue
        alias = _SPLIT.sub("", path.stem)
        if not alias or alias.lower() in seen:
            continue
        seen.add(alias.lower())
        size = split_total_size(path)
        if size is None:
            try:
                size = int(path.stat().st_size)
            except OSError:
                size = 0
        entries.append(GgufEntry(
            alias=alias,
            path=str(path),
            mmproj=_mmproj_beside(path),
            size=size,
            source="folder",
            read_only=False,
        ))
    if include_ollama and len(files) < _FILE_CAP:
        for entry in _ollama_refs(ollama_root):
            if entry.alias.lower() in seen:
                continue
            seen.add(entry.alias.lower())
            entries.append(entry)
    return entries


def _mmproj_beside(path: Path) -> str:
    """A user-managed projector beside a chat model. The checker never calls this."""
    try:
        projects = sorted(
            item for item in path.parent.glob("*.gguf")
            if item.is_file() and not item.is_symlink() and item.name.lower().startswith("mmproj")
        )
    except OSError:
        return ""
    return str(projects[0]) if projects else ""


def _ollama_refs(root) -> list[GgufEntry]:
    base = Path(root) if root is not None else Path.home() / ".ollama"
    manifests = base / "models" / "manifests"
    blobs = base / "models" / "blobs"
    try:
        if not manifests.is_dir():
            return []
        files = sorted(path for path in manifests.rglob("*") if path.is_file() and not path.is_symlink())
    except OSError:
        return []
    entries: list[GgufEntry] = []
    seen: set[str] = set()
    for manifest in files[:_FILE_CAP]:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            continue
        if not isinstance(payload, dict):
            continue
        model_blob = ""
        projector = ""
        model_size = 0
        for layer in payload.get("layers") or []:
            if not isinstance(layer, dict):
                continue
            media = str(layer.get("mediaType") or "")
            blob = _blob_path(blobs, str(layer.get("digest") or ""))
            if not blob:
                continue
            if media == _MODEL_TYPE and not model_blob:
                model_blob = blob
                try:
                    model_size = int(layer.get("size") or 0)
                except (TypeError, ValueError):
                    model_size = 0
            elif media == _PROJECTOR_TYPE and not projector:
                projector = blob
        if not model_blob:
            continue
        try:
            rel = manifest.relative_to(manifests).parts
        except ValueError:
            continue
        name = rel[-2] if len(rel) >= 2 else rel[-1]
        tag = rel[-1] if len(rel) >= 2 else "latest"
        alias = f"ollama-{_clean(name)}-{_clean(tag)}"
        if alias.lower() in seen:
            continue
        seen.add(alias.lower())
        if model_size <= 0:
            try:
                model_size = Path(model_blob).stat().st_size
            except OSError:
                model_size = 0
        entries.append(GgufEntry(
            alias=alias,
            path=model_blob,
            mmproj=projector,
            size=int(model_size),
            source="ollama",
            read_only=True,
        ))
    return entries


def _blob_path(blobs: Path, digest: str) -> str:
    text = str(digest or "").strip().lower()
    prefix = "sha256:"
    if not text.startswith(prefix):
        return ""
    hexpart = text[len(prefix):]
    if not hexpart or any(ch not in "0123456789abcdef" for ch in hexpart):
        return ""
    path = blobs / ("sha256-" + hexpart)
    try:
        if path.is_file() and not path.is_symlink():
            return str(path)
    except OSError:
        return ""
    return ""


def _clean(part: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(part or "").strip()).strip("-._")
    return text or "model"
