# Ported from Waerhouse f8f1490 (waerhouse/runtime/download.py). Keep Waerhouse imports out of this file.
"""Confirmed, resumable Hugging Face download into ``<user_dir>/models/gguf``.

No download runs without a confirmation object. Nothing is fetched at import.
The work runs on a worker thread, never on the bot's event-loop thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

_CHUNK = 1024 * 1024
_CONFIRM_S = 10 * 60
_OFFICIAL_REPOS = frozenset({
    "Qwen/Qwen3-8B-GGUF",
    "Qwen/Qwen3-VL-4B-Instruct-GGUF",
})


@dataclass(frozen=True)
class DownloadConfirmation:
    """Shown to the user before a fetch: repo, revision, file, size, and hash."""

    repo: str
    rev: str
    filename: str
    size: int
    sha256: str
    created_at: float


@dataclass(frozen=True)
class DownloadResult:
    outcome: str
    path: str = ""
    message: str = ""
    thread_id: int = 0


def download_model(confirm, *, progress=None, cancel=None, session=None, clock=None) -> DownloadResult:
    """Download one official GGUF. Refuses to run on the running event-loop thread."""
    if _on_loop_thread():
        return DownloadResult("refused", message="download must run off the event loop", thread_id=threading.get_ident())
    return _download_sync(confirm, progress=progress, cancel=cancel, session=session, clock=clock)


async def adownload_model(confirm, *, progress=None, cancel=None, session=None, clock=None) -> DownloadResult:
    """Hop off the event loop, then download."""
    return await asyncio.to_thread(
        _download_sync, confirm, progress=progress, cancel=cancel, session=session, clock=clock,
    )


def _download_sync(confirm, *, progress=None, cancel=None, session=None, clock=None) -> DownloadResult:
    thread_id = threading.get_ident()
    if _on_loop_thread():
        return DownloadResult("refused", message="download must run off the event loop", thread_id=thread_id)
    reason = _confirm_problem(confirm, clock)
    if reason:
        return DownloadResult("refused", message=reason, thread_id=thread_id)
    repo = str(confirm.repo).strip().strip("/")
    filename = Path(str(confirm.filename)).name
    try:
        root = _models_root()
    except OSError:
        return DownloadResult("failed", message="models folder could not be created", thread_id=thread_id)
    final = root / filename
    part = root / f"{filename}.part"
    digest = str(confirm.sha256).strip().lower()
    size = int(confirm.size)
    if final.is_file():
        try:
            same = final.stat().st_size == size and _sha256(final) == digest
        except OSError:
            same = False
        if same:
            return DownloadResult("saved", path=str(final), message="already saved", thread_id=thread_id)
        return DownloadResult("refused", message="complete file already exists", thread_id=thread_id)
    url = _hf_url(repo, str(confirm.rev).strip(), filename)
    if url is None:
        return DownloadResult("refused", message="refusing non-huggingface url", thread_id=thread_id)
    own_session = session is None
    http = session or _session()
    restarted = False
    try:
        while True:
            if _cancelled(cancel):
                return DownloadResult("cancelled", message="cancelled", thread_id=thread_id)
            existing = _part_size(part)
            if existing > size or (existing == size and _sha256(part) != digest):
                # A bad or oversized part is discarded before the attempt. That
                # discard is not the one restart; a checksum miss after the
                # bytes arrive still gets one fresh download.
                _discard(part)
                existing = 0
            if existing == size and existing > 0 and _sha256(part) == digest:
                part.replace(final)
                return DownloadResult("saved", path=str(final), thread_id=thread_id)
            headers = {"User-Agent": "Eche"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            try:
                response = _open(http, url, headers)
            except _Refused as exc:
                return DownloadResult("refused", message=str(exc), thread_id=thread_id)
            except Exception:
                return DownloadResult("failed", message="download failed", thread_id=thread_id)
            status = int(getattr(response, "status_code", 0) or 0)
            if status == 416 and existing > 0:
                _close(response)
                _discard(part)
                if restarted:
                    return DownloadResult("failed", message="checksum did not match", thread_id=thread_id)
                restarted = True
                continue
            if status in {401, 403}:
                _close(response)
                return DownloadResult("gated", message="gated", thread_id=thread_id)
            if status not in {200, 206}:
                _close(response)
                return DownloadResult("failed", message="download failed", thread_id=thread_id)
            mode = "ab" if status == 206 and existing else "wb"
            done = existing if mode == "ab" else 0
            if mode == "wb" and existing:
                _discard(part)
                done = 0
            try:
                with part.open(mode) as handle:
                    for chunk in _chunks(response):
                        if _cancelled(cancel):
                            return DownloadResult("cancelled", message="cancelled", thread_id=thread_id)
                        if not chunk:
                            continue
                        handle.write(chunk)
                        done += len(chunk)
                        _progress(progress, done, size)
            except Exception:
                return DownloadResult("failed", message="download failed", thread_id=thread_id)
            finally:
                _close(response)
            if not part.is_file():
                return DownloadResult("failed", message="download failed", thread_id=thread_id)
            if _sha256(part) != digest:
                _discard(part)
                if restarted:
                    return DownloadResult("failed", message="checksum did not match", thread_id=thread_id)
                restarted = True
                continue
            if final.is_file():
                return DownloadResult("refused", message="complete file already exists", thread_id=thread_id)
            part.replace(final)
            return DownloadResult("saved", path=str(final), thread_id=thread_id)
    finally:
        if own_session:
            _close(http)


class _Refused(Exception):
    pass


def _confirm_problem(confirm, clock) -> str:
    if not isinstance(confirm, DownloadConfirmation):
        return "confirmation required"
    now = float((clock or time.time)())
    try:
        created = float(confirm.created_at)
    except (TypeError, ValueError):
        return "confirmation required"
    if created > now + 60 or now - created > _CONFIRM_S:
        return "confirmation expired"
    repo = str(confirm.repo or "").strip().strip("/")
    if repo not in _OFFICIAL_REPOS or ".." in repo.split("/"):
        return "refusing unofficial repo"
    filename = Path(str(confirm.filename or "")).name
    if filename != str(confirm.filename or "").strip() or not filename.lower().endswith(".gguf"):
        return "refusing unofficial file"
    if ".." in filename:
        return "refusing unofficial file"
    try:
        size = int(confirm.size)
    except (TypeError, ValueError):
        return "confirmation required"
    if size <= 0:
        return "confirmation required"
    digest = str(confirm.sha256 or "").strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        return "confirmation required"
    rev = str(confirm.rev or "").strip()
    if not rev or ".." in rev or "/" in rev or "\\" in rev:
        return "confirmation required"
    return ""


def _hf_url(repo: str, rev: str, filename: str) -> str | None:
    url = f"https://huggingface.co/{quote(repo, safe='/')}/resolve/{quote(rev)}/{quote(filename)}"
    if urlsplit(url).hostname != "huggingface.co":
        return None
    return url


def _host_ok(url: str) -> bool:
    """https only, and only huggingface.co or hf.co (including their subdomains)."""
    parts = urlsplit(str(url or ""))
    if parts.scheme != "https":
        return False
    host = str(parts.hostname or "").lower().rstrip(".")
    if host == "huggingface.co" or host.endswith(".huggingface.co"):
        return True
    if host == "hf.co" or host.endswith(".hf.co"):
        return True
    return False


def _public_headers(headers) -> dict:
    """Drop ``Authorization``. ``Range`` and ``User-Agent`` stay on every hop."""
    clean = {}
    for key, value in dict(headers or {}).items():
        if str(key).lower() == "authorization":
            continue
        clean[str(key)] = value
    return clean


def _location(response) -> str:
    header_map = getattr(response, "headers", {}) or {}
    return str(header_map.get("Location") or header_map.get("location") or "")


def _open(session, url, headers):
    """Follow at most three https redirects by hand. ``allow_redirects`` stays off."""
    get = getattr(session, "get")
    safe = _public_headers(headers)
    current = url
    redirects = 0
    while True:
        if not _host_ok(current):
            if redirects:
                raise _Refused("refusing redirect off huggingface")
            raise _Refused("refusing non-huggingface url")
        response = get(current, headers=safe, stream=True, timeout=(15, 120), allow_redirects=False)
        status = int(getattr(response, "status_code", 0) or 0)
        if status not in {301, 302, 303, 307, 308}:
            return response
        redirects += 1
        location = _location(response)
        _close(response)
        if redirects > 3 or not location:
            raise _Refused("refusing redirect off huggingface")
        current = urljoin(current, location)


def _chunks(response):
    iterator = getattr(response, "iter_content", None)
    if callable(iterator):
        yield from iterator(_CHUNK)
        return
    body = getattr(response, "content", b"") or b""
    for start in range(0, len(body), _CHUNK):
        yield body[start:start + _CHUNK]


def _models_root() -> Path:
    from core.paths import user_dir

    root = Path(user_dir()) / "models" / "gguf"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _session():
    import requests

    return requests.Session()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _part_size(path: Path) -> int:
    try:
        return int(path.stat().st_size) if path.is_file() else 0
    except OSError:
        return 0


def _discard(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def _cancelled(cancel) -> bool:
    if cancel is None:
        return False
    is_set = getattr(cancel, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return False


def _progress(progress, done: int, total: int) -> None:
    if progress is None:
        return
    try:
        progress(int(done), int(total))
    except Exception:
        pass


def _close(obj) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _on_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
