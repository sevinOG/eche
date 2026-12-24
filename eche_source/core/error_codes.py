# core/error_codes.py
"""Waerhouse Scheduler Protocol v1 error codes, used at Eche's Discord boundary.

The 28 codes match ``docs/scheduler_protocol_v1.json`` on waerhouse-dev
``wh-sched-contract`` (``3a3eed5``). Existing GPU reason codes stay on the
exceptions that already carry them. Discord replies map by these codes.
"""

from __future__ import annotations

from enum import Enum


class ErrorCode(str, Enum):
    IDLE_UNLOAD_FAILED = "idle-unload-failed"
    MODEL_TOO_BIG = "model-too-big"
    LLAMA_DOES_NOT_FIT = "llama-does-not-fit"
    LLAMA_LOAD_FAILED = "llama-load-failed"
    NO_ROOM = "no-room"
    RESIDENCY_UNKNOWN = "residency-unknown"
    GPU_SHARE_TIMEOUT = "gpu-share-timeout"
    GPU_LOCK_TIMEOUT = "gpu-lock-timeout"
    GPU_LOCK_PATH_CHANGED = "gpu-lock-path-changed"
    CHAT_SERVER_ELSEWHERE = "chat-server-elsewhere"
    CHECKER_MODEL_MISMATCH = "checker-model-mismatch"
    CHECKER_UNFIT = "checker-unfit"
    CHECKER_PARTIAL_OFFLOAD = "checker-partial-offload"
    CHECKER_HEALTH = "checker-health"
    CHECKER_UNAVAILABLE = "checker_unavailable"
    UNAUTHORIZED = "unauthorized"
    INVALID_REQUEST = "invalid-request"
    UNKNOWN_CLIENT = "unknown-client"
    JOB_NOT_FOUND = "job-not-found"
    COMMAND_NOT_FOUND = "command-not-found"
    INVALID_STATE_TRANSITION = "invalid-state-transition"
    LEASE_EXPIRED = "lease-expired"
    LEASE_MISMATCH = "lease-mismatch"
    QUEUE_TIMEOUT = "queue-timeout"
    QUEUE_FULL = "queue-full"
    CLIENT_DISCONNECTED = "client-disconnected"
    BROKER_SHUTTING_DOWN = "broker-shutting-down"
    INTERNAL_ERROR = "internal-error"


CONTRACT_CODES = tuple(item.value for item in ErrorCode)

# Underscore spellings some callers still emit, plus checker-health aliases.
_ALIASES = {
    "queue_timeout": ErrorCode.QUEUE_TIMEOUT,
    "queue_full": ErrorCode.QUEUE_FULL,
    "queue_wait_timeout": ErrorCode.QUEUE_TIMEOUT,
    "child-check-error": ErrorCode.CHECKER_UNAVAILABLE,
    "checker-unavailable": ErrorCode.CHECKER_UNAVAILABLE,
    "gpu-share-wait": ErrorCode.GPU_SHARE_TIMEOUT,
    "preempt-requested": ErrorCode.GPU_LOCK_TIMEOUT,
    "checker-busy": ErrorCode.NO_ROOM,
}

# User-facing sentences. Never include provider text, paths, or secrets.
REPLIES = {
    ErrorCode.IDLE_UNLOAD_FAILED: (
        "I couldn't load my local model because another app did not free the GPU."
    ),
    ErrorCode.MODEL_TOO_BIG: (
        "My local model is too big for the GPU budget, so I couldn't answer. Pick a smaller model on the Eche tab."
    ),
    ErrorCode.LLAMA_DOES_NOT_FIT: "My local model doesn't fit in GPU memory, so it wasn't loaded.",
    ErrorCode.LLAMA_LOAD_FAILED: (
        "My local model didn't finish loading, so I couldn't answer. Try again in a moment."
    ),
    ErrorCode.NO_ROOM: (
        "My brain's offline right now, the GPU is busy with another model. Try again in a bit."
    ),
    ErrorCode.RESIDENCY_UNKNOWN: (
        "I couldn't tell what is loaded on the GPU, so my local model wasn't loaded. Try again shortly."
    ),
    ErrorCode.GPU_SHARE_TIMEOUT: (
        "Another app kept the GPU busy, so I could not load my local model. Try again in a moment."
    ),
    ErrorCode.GPU_LOCK_TIMEOUT: "The GPU lock timed out. Try again in a moment.",
    ErrorCode.GPU_LOCK_PATH_CHANGED: "The GPU lock path changed, so this request was not started.",
    ErrorCode.CHAT_SERVER_ELSEWHERE: (
        "My local chat model is already running in Eche's other process, so I couldn't start it here."
    ),
    ErrorCode.CHECKER_MODEL_MISMATCH: (
        "The image checker's model file doesn't match the expected size, so image checks are blocked."
    ),
    ErrorCode.CHECKER_UNFIT: "The image checker does not fit on the GPU, so image checks are blocked.",
    ErrorCode.CHECKER_PARTIAL_OFFLOAD: (
        "The image checker could not load fully onto the GPU, so image checks are blocked."
    ),
    ErrorCode.CHECKER_HEALTH: "The image checker did not become ready, so image checks are blocked.",
    ErrorCode.CHECKER_UNAVAILABLE: "Safety checker unavailable right now, try again shortly.",
    ErrorCode.UNAUTHORIZED: "I couldn't sign in to the work scheduler, so this request was not started.",
    ErrorCode.INVALID_REQUEST: "That scheduler request was not valid, so it was not started.",
    ErrorCode.UNKNOWN_CLIENT: "The work scheduler does not know this client yet. Try again in a moment.",
    ErrorCode.JOB_NOT_FOUND: "That scheduled job is gone, so I couldn't continue it.",
    ErrorCode.COMMAND_NOT_FOUND: "That scheduler command is gone.",
    ErrorCode.INVALID_STATE_TRANSITION: "That scheduled job was not in a state I could continue.",
    ErrorCode.LEASE_EXPIRED: "The GPU slot lease expired, so this request was stopped. Try again.",
    ErrorCode.LEASE_MISMATCH: "The GPU slot lease did not match, so this request was stopped.",
    ErrorCode.QUEUE_TIMEOUT: (
        "My local model is still busy after a long wait. Try again in a minute."
    ),
    ErrorCode.QUEUE_FULL: "My local model queue is full right now. Try again in a minute.",
    ErrorCode.CLIENT_DISCONNECTED: "The work scheduler lost this client, so the job was stopped.",
    ErrorCode.BROKER_SHUTTING_DOWN: "The work scheduler is restarting. Try again in a moment.",
    ErrorCode.INTERNAL_ERROR: "The work scheduler hit an error, so I couldn't answer. Try again in a moment.",
}

_RETRYABLE = {
    ErrorCode.IDLE_UNLOAD_FAILED,
    ErrorCode.LLAMA_LOAD_FAILED,
    ErrorCode.NO_ROOM,
    ErrorCode.RESIDENCY_UNKNOWN,
    ErrorCode.GPU_SHARE_TIMEOUT,
    ErrorCode.GPU_LOCK_TIMEOUT,
    ErrorCode.CHECKER_HEALTH,
    ErrorCode.CHECKER_UNAVAILABLE,
    ErrorCode.UNKNOWN_CLIENT,
    ErrorCode.LEASE_EXPIRED,
    ErrorCode.QUEUE_TIMEOUT,
    ErrorCode.QUEUE_FULL,
    ErrorCode.CLIENT_DISCONNECTED,
    ErrorCode.BROKER_SHUTTING_DOWN,
    ErrorCode.INTERNAL_ERROR,
}


def parse(value) -> ErrorCode | None:
    """An ErrorCode from an enum, a contract string, or None when unknown."""
    if isinstance(value, ErrorCode):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return ErrorCode(text)
    except ValueError:
        pass
    return _ALIASES.get(text) or _ALIASES.get(text.replace("-", "_")) or _ALIASES.get(text.replace("_", "-"))


def from_exception(exc: BaseException | None) -> ErrorCode | None:
    """Map a queue/runtime exception to a contract ErrorCode."""
    if exc is None:
        return None
    named = parse(getattr(exc, "code", None))
    if named is not None:
        return named
    name = type(exc).__name__
    if name == "QueueTimeout":
        return None
    if name == "CancelledByUser":
        return None
    if name in ("GpuBusy", "QueueBusy"):
        text = str(exc or "").lower()
        if "full" in text:
            return ErrorCode.QUEUE_FULL
        if "busy" in text or "wait" in text:
            return ErrorCode.QUEUE_TIMEOUT
        return ErrorCode.NO_ROOM
    if name == "IdleUnloadFailed":
        return ErrorCode.IDLE_UNLOAD_FAILED
    if name == "ResidencyUnknown":
        return ErrorCode.RESIDENCY_UNKNOWN
    if name == "RuntimeLoadFailed":
        return ErrorCode.LLAMA_LOAD_FAILED
    if name == "SchedulerError":
        return parse(getattr(exc, "code", None)) or ErrorCode.INTERNAL_ERROR
    return None


def reply_for(code, *, fallback: str = "") -> str:
    """One fixed sentence for an error code. Empty when the code is unknown."""
    parsed = parse(code)
    if parsed is None:
        return fallback
    return REPLIES.get(parsed, fallback)


def retryable(code) -> bool:
    parsed = parse(code)
    return parsed in _RETRYABLE
