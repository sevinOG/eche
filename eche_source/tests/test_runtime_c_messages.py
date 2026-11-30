# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Plain GPU sentences. No checker or GUI edits."""

from __future__ import annotations

from core.runtime.messages import plain_message

CODES = (
    "checker-model-mismatch",
    "checker-unfit",
    "checker-partial-offload",
    "checker-health",
    "gpu-lock-timeout",
    "gpu-lock-path-changed",
    "preempt-requested",
    "no-room",
    "residency-unknown",
    "llama-load-failed",
    "llama-does-not-fit",
    "model-too-big",
)

MISMATCH = (
    "The image checker's model file doesn't match the expected size/hash, "
    "so image checks are blocked and images won't be posted. Press Refresh "
    "in Settings to download the checker model again."
)
PREEMPT = "Another app asked for the GPU first. Your request is waiting its turn."
NO_ROOM = "The GPU is busy with another model; try again in a moment."
UNKNOWN = "Can't tell what is loaded on the GPU, so nothing was swapped. Try again shortly."


def test_every_code_is_one_safe_sentence():
    for code in CODES:
        text = plain_message(code)
        assert text
        assert len(text) <= 200
        assert "Traceback" not in text
        assert "\\" not in text
        assert "://" not in text
        assert "api-key" not in text.lower()
        assert ".gguf" not in text.lower()


def test_gap_wording_is_exact():
    assert plain_message("checker-model-mismatch") == MISMATCH
    assert plain_message("preempt-requested") == PREEMPT
    assert plain_message("no-room") == NO_ROOM
    assert plain_message("residency-unknown") == UNKNOWN


def test_unknown_code_and_exception_stay_generic():
    generic = plain_message("not-a-real-code")
    assert generic
    assert "not-a-real-code" not in generic
    assert "secret" not in plain_message(r"C:\secret\model.gguf")
    assert "Traceback" not in plain_message("Traceback (most recent call last)")

    class Boom(Exception):
        code = "llama-load-failed"

    assert plain_message(Boom("C:\\secret\\llama-server.exe")) == plain_message("llama-load-failed")
    assert "secret" not in plain_message(Boom("C:\\secret\\llama-server.exe"))


def test_checker_source_does_not_call_the_mapper_or_ollama():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "core"
    for name in ("classifier.py", "runtime/checker.py", "runtime/checker_runtime.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "plain_message" not in text
        assert "local_queue" not in text
    runtime = (root / "runtime" / "checker_runtime.py").read_text(encoding="utf-8")
    assert "CheckerUnsafe" in runtime
    assert "ECHE_RUNTIME_URL" not in runtime
