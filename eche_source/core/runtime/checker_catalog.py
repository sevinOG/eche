"""Pinned llama.cpp checker weights. Not configurable.

Repo ``Qwen/Qwen3-VL-4B-Instruct-GGUF`` (Apache-2.0). The projector is the
named F16 file only — never "the first mmproj in the folder". Files live in
``<user root>/models/checker/``. Optional later: reuse an Ollama blob only
when its sha256 equals these pins. That reuse is not implemented here.

Verified against the Hugging Face tree API (sizes and sha256):
``Qwen3VL-4B-Instruct-Q4_K_M.gguf`` and
``mmproj-Qwen3VL-4B-Instruct-F16.gguf``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

REPO = "Qwen/Qwen3-VL-4B-Instruct-GGUF"
LICENSE = "Apache-2.0"
ALIAS = "qwen3-vl-4b-instruct"

WEIGHTS_NAME = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
WEIGHTS_BYTES = 2497281664
WEIGHTS_SHA256 = "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"

# F16 projector. Not the Q8_0 mmproj.
MMPROJ_NAME = "mmproj-Qwen3VL-4B-Instruct-F16.gguf"
MMPROJ_BYTES = 836180256
MMPROJ_SHA256 = "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331"

# Official header facts (architecture qwen3vl) for the footprint math.
ARCH = "qwen3vl"
BLOCK_COUNT = 36
HEAD_COUNT = 32
HEAD_COUNT_KV = 8
KEY_LENGTH = 128
VALUE_LENGTH = 128
EMBEDDING_LENGTH = 2560

_HASH_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class _Pin:
    name: str
    nbytes: int
    sha256: str


def _pins() -> tuple[_Pin, _Pin]:
    return (
        _Pin(WEIGHTS_NAME, WEIGHTS_BYTES, WEIGHTS_SHA256),
        _Pin(MMPROJ_NAME, MMPROJ_BYTES, MMPROJ_SHA256),
    )


def pinned_header() -> dict:
    """GGUF metadata the footprint math needs for this checker."""
    return {
        "general.architecture": ARCH,
        f"{ARCH}.block_count": BLOCK_COUNT,
        f"{ARCH}.attention.head_count": HEAD_COUNT,
        f"{ARCH}.attention.head_count_kv": HEAD_COUNT_KV,
        f"{ARCH}.attention.key_length": KEY_LENGTH,
        f"{ARCH}.attention.value_length": VALUE_LENGTH,
        f"{ARCH}.embedding_length": EMBEDDING_LENGTH,
    }


def checker_dir() -> Path:
    """``<user root>/models/checker``. Does not create the folder."""
    from core.paths import user_dir

    return Path(user_dir()) / "models" / "checker"


def verify_files(folder) -> list[str]:
    """Problems with the pinned weights and the named F16 projector.

    Each problem is a short string: missing file, not a regular file
    (including a symlink), wrong size, or wrong sha256. Hashing is streamed
    in 1 MiB chunks. An extra mmproj in the folder is ignored; only
    ``MMPROJ_NAME`` counts.
    """
    root = Path(folder)
    problems: list[str] = []
    for pin in _pins():
        problems.extend(_check(root / pin.name, pin))
    return problems


def _check(path: Path, pin: _Pin) -> list[str]:
    name = pin.name
    try:
        link = path.is_symlink()
    except OSError:
        return [f"missing {name}"]
    if link:
        return [f"not a regular file {name}"]
    if not path.exists():
        return [f"missing {name}"]
    if not path.is_file():
        return [f"not a regular file {name}"]
    problems: list[str] = []
    try:
        size = path.stat().st_size
    except OSError:
        return [f"missing {name}"]
    if size != pin.nbytes:
        problems.append(f"wrong size {name}: {size} != {pin.nbytes}")
    digest = _sha256(path)
    if digest is None:
        problems.append(f"missing {name}")
    elif digest != pin.sha256:
        problems.append(f"wrong sha256 {name}")
    return problems


def _sha256(path: Path) -> str | None:
    hasher = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(_HASH_CHUNK)
                if not chunk:
                    break
                hasher.update(chunk)
    except OSError:
        return None
    return hasher.hexdigest()
