# Ported from Waerhouse f8f1490 (waerhouse/runtime/catalog.py). Keep Waerhouse imports out of this file.
"""Default chat GGUF. Not the checker catalog and never used to start the checker."""

from __future__ import annotations

REPO = "Qwen/Qwen3-8B-GGUF"
LICENSE = "Apache-2.0"
FILENAME = "Qwen3-8B-Q4_K_M.gguf"
SIZE = 5027783488
SHA256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
ALIAS = "Qwen3-8B-Q4_K_M"


def chat_model() -> dict:
    """The official chat file a confirmed download may fetch. Not checker weights."""
    return {
        "repo": REPO,
        "license": LICENSE,
        "filename": FILENAME,
        "size": SIZE,
        "sha256": SHA256,
        "alias": ALIAS,
    }
