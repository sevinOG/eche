# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Pinned llama.cpp b12628 release. Nothing is fetched at import or startup.

Asset sizes and sha256 were taken from the GitHub release API for tag b12628
(published 2026-11-22). The only source is
``https://github.com/ggml-org/llama.cpp/releases/download/<tag>/<asset>``.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import stat
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from core.runtime.download import DownloadResult, _close, _on_loop_thread

TAG = "b12628"
REPO = "ggml-org/llama.cpp"
_CONFIRM_S = 10 * 60
_CHUNK = 1024 * 1024

# Windows x64 Vulkan is the build Eche runs. ROCm is listed and selectable.
VULKAN_ASSET = "llama-b12628-bin-win-vulkan-x64.zip"
VULKAN_SIZE = 38877458
VULKAN_SHA256 = "dd28b411feb15b2e2b8bcf6bdb182a33962f27509d0f0e334a6604b11a00cf9a"
ROCM_ASSET = "llama-b12628-bin-win-rocm-10.0-x64.zip"
ROCM_SIZE = 284395085
ROCM_SHA256 = "37ab26f7a7cd933993d8c9c38dcaf12db0672eb89ea826a860e870c6fb23205c"

_ASSETS = {
    VULKAN_ASSET: ("vulkan", VULKAN_SIZE, VULKAN_SHA256),
    ROCM_ASSET: ("rocm", ROCM_SIZE, ROCM_SHA256),
}
_RELEASE_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
})
_EXTRACT_CAP_BYTES = 4 * 1024 * 1024 * 1024
_EXTRACT_CAP_ENTRIES = 20_000


@dataclass(frozen=True)
class ReleaseConfirmation:
    """Created by the UI after it showed repo, tag, asset, size, and hash."""

    repo: str
    tag: str
    asset: str
    size: int
    sha256: str
    created_at: float


def asset_url(asset: str) -> str:
    name = Path(str(asset or "")).name
    return f"https://github.com/{REPO}/releases/download/{TAG}/{name}"


def install_dir(asset: str) -> Path:
    """``<user_dir>/llama.cpp/<tag>-vulkan`` (or ``-rocm`` for the HIP build)."""
    from core.paths import user_dir

    family = _ASSETS.get(Path(str(asset or "")).name, ("vulkan", 0, ""))[0]
    return Path(user_dir()) / "llama.cpp" / f"{TAG}-{family}"


def download_release(asset, dest, confirm, *, session=None, clock=None) -> DownloadResult:
    """Download and extract one pinned asset. Refuses without a fresh confirmation."""
    thread_id = threading.get_ident()
    if _on_loop_thread():
        return DownloadResult("refused", message="download must run off the event loop", thread_id=thread_id)
    name = Path(str(asset or "")).name
    problem = _confirm_problem(name, confirm, clock)
    if problem:
        return DownloadResult("refused", message=problem, thread_id=thread_id)
    try:
        folder = install_dir(name).resolve()
    except OSError:
        return DownloadResult("failed", message="install folder could not be created", thread_id=thread_id)
    if dest is not None:
        try:
            asked = Path(dest).resolve()
        except OSError:
            return DownloadResult("refused", message="refusing install path", thread_id=thread_id)
        if os.path.normcase(str(asked)) != os.path.normcase(str(folder)):
            return DownloadResult("refused", message="refusing install path", thread_id=thread_id)
    if _complete(folder):
        return DownloadResult("refused", message="install already complete", thread_id=thread_id)
    url = asset_url(name)
    if not _release_host_ok(url):
        return DownloadResult("refused", message="refusing non-github url", thread_id=thread_id)
    own = session is None
    http = session or _session()
    blob = folder.parent / f".{name}.{os.getpid()}.{secrets.token_hex(8)}.part"
    try:
        folder.parent.mkdir(parents=True, exist_ok=True)
        try:
            response = _open_release(http, url)
        except _ReleaseRefused as exc:
            return DownloadResult("refused", message=str(exc), thread_id=thread_id)
        except Exception:
            return DownloadResult("failed", message="download failed", thread_id=thread_id)
        status = int(getattr(response, "status_code", 0) or 0)
        if status != 200:
            _close(response)
            return DownloadResult("failed", message="download failed", thread_id=thread_id)
        digest = hashlib.sha256()
        try:
            with blob.open("wb") as handle:
                for chunk in _chunks(response):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
        except Exception:
            return DownloadResult("failed", message="download failed", thread_id=thread_id)
        finally:
            _close(response)
        expected = _ASSETS[name][2]
        if digest.hexdigest() != expected:
            return DownloadResult("failed", message="checksum did not match", thread_id=thread_id)
        try:
            _extract(blob, folder)
        except _ZipSlip:
            return DownloadResult("refused", message="zip slip rejected", thread_id=thread_id)
        except _ZipBomb:
            return DownloadResult("refused", message="refusing oversized archive", thread_id=thread_id)
        except (OSError, zipfile.BadZipFile):
            return DownloadResult("failed", message="extract failed", thread_id=thread_id)
        return DownloadResult("saved", path=str(folder), thread_id=thread_id)
    finally:
        _unlink(blob)
        if own:
            _close(http)


class _ZipSlip(Exception):
    pass


class _ZipBomb(Exception):
    pass


class _ReleaseRefused(Exception):
    pass


def _release_host_ok(url: str) -> bool:
    parts = urlsplit(str(url or ""))
    if parts.scheme != "https":
        return False
    host = str(parts.hostname or "").lower().rstrip(".")
    return host in _RELEASE_HOSTS


def _open_release(http, url):
    """Follow at most three https hops. No header other than ``User-Agent``."""
    current = url
    redirects = 0
    headers = {"User-Agent": "Eche"}
    while True:
        if not _release_host_ok(current):
            raise _ReleaseRefused("refusing release redirect")
        response = http.get(current, headers=headers, stream=True, timeout=(15, 120), allow_redirects=False)
        status = int(getattr(response, "status_code", 0) or 0)
        if status not in {301, 302, 303, 307, 308}:
            return response
        header_map = getattr(response, "headers", {}) or {}
        location = str(header_map.get("Location") or header_map.get("location") or "")
        _close(response)
        redirects += 1
        if redirects > 3 or not location:
            raise _ReleaseRefused("refusing release redirect")
        current = urljoin(current, location)


def _confirm_problem(asset: str, confirm, clock) -> str:
    if not isinstance(confirm, ReleaseConfirmation):
        return "confirmation required"
    pinned = _ASSETS.get(asset)
    if pinned is None:
        return "unknown asset"
    now = float((clock or time.time)())
    try:
        created = float(confirm.created_at)
        size = int(confirm.size)
    except (TypeError, ValueError):
        return "confirmation required"
    if created > now + 60 or now - created > _CONFIRM_S:
        return "confirmation expired"
    digest = str(confirm.sha256 or "").strip().lower()
    family, nbytes, expected = pinned
    if (
        str(confirm.repo).strip() != REPO
        or str(confirm.tag).strip() != TAG
        or Path(str(confirm.asset)).name != asset
        or size != nbytes
        or int(confirm.size) != nbytes
        or digest != expected
    ):
        return "confirmation does not match the pinned release"
    del family
    return ""


def _complete(folder: Path) -> bool:
    for name in ("llama-server.exe", "llama-server"):
        candidate = folder / name
        try:
            if candidate.is_file() and not candidate.is_symlink():
                return True
        except OSError:
            continue
    return False


def _extract(blob: Path, folder: Path) -> None:
    """Extract into a sibling directory and rename it into place only on success.

    An existing complete install is left untouched. A failure deletes the
    sibling and leaves ``folder`` absent.
    """
    if _complete(folder):
        raise OSError("install already complete")
    if folder.exists():
        raise OSError("install folder exists")
    temp = folder.parent / f"{folder.name}.extract-{os.getpid()}-{secrets.token_hex(8)}"
    try:
        temp.mkdir()
        root = temp.resolve()
        with zipfile.ZipFile(blob) as archive:
            infos = list(archive.infolist())
            if len(infos) > int(_EXTRACT_CAP_ENTRIES):
                raise _ZipBomb("too many entries")
            total = 0
            for info in infos:
                _check_member(info, root)
                total += max(0, int(getattr(info, "file_size", 0) or 0))
                if total > int(_EXTRACT_CAP_BYTES):
                    raise _ZipBomb("uncompressed size")
            for info in infos:
                _write_member(archive, info, root)
        os.replace(temp, folder)
    except Exception:
        _discard_tree(temp)
        raise


def _write_member(archive, info: zipfile.ZipInfo, root: Path) -> None:
    target = _member_path(info, root)
    if info.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(info, "r") as source, target.open("wb") as handle:
        while True:
            chunk = source.read(_CHUNK)
            if not chunk:
                break
            handle.write(chunk)


def _discard_tree(path: Path) -> None:
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _check_member(info: zipfile.ZipInfo, root: Path) -> None:
    name = str(info.filename or "")
    if not name or name.startswith("/") or name.startswith("\\"):
        raise _ZipSlip(name)
    if len(name) >= 2 and name[1] == ":":
        raise _ZipSlip(name)
    parts = Path(name.replace("\\", "/")).parts
    if any(part == ".." for part in parts):
        raise _ZipSlip(name)
    mode = (int(info.external_attr) >> 16) & 0o170000
    if mode == stat.S_IFLNK:
        raise _ZipSlip(name)
    is_link = getattr(info, "is_symlink", None)
    if callable(is_link) and is_link():
        raise _ZipSlip(name)
    target = _member_path(info, root)
    if os.path.normcase(str(target)).startswith(os.path.normcase(str(root) + os.sep)) or target == root:
        return
    raise _ZipSlip(name)


def _member_path(info: zipfile.ZipInfo, root: Path) -> Path:
    relative = Path(str(info.filename).replace("\\", "/"))
    return (root.joinpath(*relative.parts)).resolve()


def _chunks(response):
    iterator = getattr(response, "iter_content", None)
    if callable(iterator):
        yield from iterator(_CHUNK)
        return
    body = getattr(response, "content", b"") or b""
    view = memoryview(body)
    for start in range(0, len(view), _CHUNK):
        yield bytes(view[start:start + _CHUNK])


def _session():
    import requests

    return requests.Session()


def _unlink(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass
