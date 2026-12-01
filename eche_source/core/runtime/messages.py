# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Plain sentences for GPU reason codes.

PR E renders these. This module only maps a code to one sentence. The text
has no paths, keys, sizes of secret files, or stack traces.
"""

from __future__ import annotations

_GENERIC = "The GPU request could not be completed. Try again in a moment."

_TEXT = {
    "checker-model-mismatch": (
        "The image checker's model file doesn't match the expected size/hash, "
        "so image checks are blocked and images won't be posted. Press Refresh "
        "in Settings to download the checker model again."
    ),
    "checker-unfit": "The image checker does not fit on the GPU, so image checks are blocked.",
    "checker-partial-offload": "The image checker could not load fully onto the GPU, so image checks are blocked.",
    "checker-health": "The image checker did not become ready, so image checks are blocked.",
    "gpu-lock-timeout": "The GPU lock timed out. Try again in a moment.",
    "gpu-lock-path-changed": "The GPU lock path changed, so this request was not started.",
    "preempt-requested": "Another app asked for the GPU first. Your request is waiting its turn.",
    "no-room": "The GPU is busy with another model; try again in a moment.",
    "residency-unknown": "Can't tell what is loaded on the GPU, so nothing was swapped. Try again shortly.",
    "llama-load-failed": "The local model did not finish loading. Try again in a moment.",
    "model-too-big": (
        "This model needs more GPU memory than Eche's budget allows, even with nothing else "
        "loaded. Pick a smaller model or a shorter chat context."
    ),
    "llama-does-not-fit": "The local model does not fit on the GPU, so it was not left loaded.",
    "gpu-share-wait": (
        "Another app has its model on the GPU. Eche asked it to unload and is "
        "waiting for it to finish."
    ),
    "gpu-share-timeout": (
        "Another app kept the GPU busy, so Eche could not load its model. "
        "Try again in a moment."
    ),
    "chat-server-elsewhere": (
        "The local chat model is already running in Eche's other process (the bot or the "
        "desktop window), and Eche runs only one copy. Stop that one first."
    ),
}


def plain_message(code_or_exc) -> str:
    """One plain sentence for a reason code or an exception carrying ``code``."""
    if isinstance(code_or_exc, BaseException):
        code = str(getattr(code_or_exc, "code", "") or "")
    else:
        code = str(code_or_exc or "")
    text = _TEXT.get(code, _GENERIC)
    if len(text) > 200:
        return _GENERIC
    return text
