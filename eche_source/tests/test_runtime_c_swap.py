# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Fit plans from residency.footprint. No GPU and no llama-server."""

from __future__ import annotations

import struct

from core.runtime import swap
from core.runtime.checker_catalog import (
    MMPROJ_BYTES,
    WEIGHTS_BYTES,
    pinned_header,
)
from core.runtime.config import ServerFlags, chat_ctx
from core.runtime.residency import GIB, GpuBudget, Resident, ResidentView, footprint

WEIGHTS_27B = 16_810_714_496


def header_27b() -> dict:
    return {
        "general.architecture": "qwen3",
        "qwen3.block_count": 65,
        "qwen3.attention.head_count": 40,
        "qwen3.attention.head_count_kv": 4,
        "qwen3.attention.key_length": 256,
        "qwen3.attention.value_length": 256,
        "qwen3.embedding_length": 5120,
    }


def budget() -> GpuBudget:
    return GpuBudget(total_bytes=24 * GIB, reserve_bytes=int(1.5 * GIB))


def checker_bytes() -> int:
    return footprint(WEIGHTS_BYTES, MMPROJ_BYTES, 4096, "f16", pinned_header())


def chat_bytes(ctx: int, kv: str = "q8_0") -> int:
    return footprint(WEIGHTS_27B, 0, ctx, kv, header_27b())


def resident(alias, nbytes, *, kind="chat", since=1.0, in_flight=False, loading=False, started_here=True):
    return Resident(
        alias=alias,
        nbytes=int(nbytes),
        since=float(since),
        started_here=started_here,
        in_flight=in_flight,
        loading=loading,
        kind=kind,
    )


def empty_view() -> ResidentView:
    return ResidentView(False, ())


def test_27b_plus_checker_fits_at_4096_and_8192_with_no_eviction(monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    monkeypatch.setenv("ECHE_GPU_RESERVE_GB", "4")
    assert chat_ctx() <= 8192
    card = GpuBudget.from_env()
    checker = resident("checker", checker_bytes(), kind="checker", since=1)
    for ctx in (4096, 8192):
        needed = chat_bytes(ctx, "q8_0")
        plan = swap.plan_llama_job(needed, [checker], [], empty_view(), card, keep_alias="chat")
        assert plan.fits_now is True
        assert plan.victims == ()
        assert plan.blocked is None
        assert card.fits_view(needed, [checker.nbytes], empty_view())


def test_synthetic_footprint_evicts_owned_chat_model_and_keeps_the_checker():
    """A larger-than-8192 footprint is synthetic. chat_ctx() never reaches 16384."""
    assert chat_ctx() <= 8192
    checker = resident("checker", checker_bytes(), kind="checker", since=1)
    owned = swap.OllamaUse("chat-model", 8 * GIB, owned=True, since=1)
    # One mebibyte past the real 8192 chat. That still fits beside the checker.
    # The owned 8 GiB model does not, so it is the only victim.
    needed = chat_bytes(8192) + (1 << 20)
    card = budget()
    assert card.fits_view(needed, [checker.nbytes], empty_view())
    assert card.fits_view(needed, [checker.nbytes, owned.nbytes], empty_view()) is False
    plan = swap.plan_llama_job(needed, [checker], [owned], empty_view(), card, keep_alias="incoming")
    assert plan.blocked is None
    assert [item.key for item in plan.victims] == ["chat-model"]
    assert all(item.kind != "checker" for item in plan.victims)


def test_eviction_order_is_ollama_then_checker_then_other_chat():
    rows = [
        resident("checker", 2 * GIB, kind="checker", since=5),
        resident("other", 2 * GIB, kind="chat", since=3),
        resident("incoming", 1 * GIB, kind="chat", since=9),
        resident("foreign", 2 * GIB, kind="chat", since=1, started_here=False),
        resident("busy", 2 * GIB, kind="chat", since=1, in_flight=True),
    ]
    ollama = [
        swap.OllamaUse("newer", 1 * GIB, owned=True, since=4),
        swap.OllamaUse("older", 1 * GIB, owned=True, since=2),
        swap.OllamaUse("someone-else", 1 * GIB, owned=False, since=1),
    ]
    # 16 GiB needs every evictable victim and still fits on the default card.
    # Context is never 16384; this is a byte footprint, not a context length.
    needed = 16 * GIB
    plan = swap.plan_llama_job(needed, rows, ollama, empty_view(), budget(), keep_alias="incoming")
    assert [(item.kind, item.key) for item in plan.victims] == [
        ("ollama", "older"),
        ("ollama", "newer"),
        ("checker", "checker"),
        ("chat", "other"),
    ]
    assert plan.blocked is None


def test_loading_checker_is_not_a_victim_and_blocks_as_busy():
    rows = [resident("checker", 20 * GIB, kind="checker", loading=True)]
    plan = swap.plan_llama_job(4 * GIB, rows, [], empty_view(), budget(), keep_alias="chat")
    assert plan.victims == ()
    assert plan.blocked == "checker-busy"
    flying = [resident("checker", 20 * GIB, kind="checker", in_flight=True)]
    again = swap.plan_llama_job(4 * GIB, flying, [], empty_view(), budget(), keep_alias="chat")
    assert again.blocked == "checker-busy"


def test_unknown_never_names_a_victim():
    checker = resident("checker", checker_bytes(), kind="checker")
    view = ResidentView(True, ())
    for needed, uses, seen in (
        (None, [], empty_view()),
        (0, [], empty_view()),
        (GIB, [swap.OllamaUse("x", None, owned=True)], empty_view()),
        (GIB, [], view),
        (GIB, [], None),
    ):
        plan = swap.plan_llama_job(needed, [checker], uses, seen, budget(), keep_alias="chat")
        assert plan.blocked == "residency-unknown"
        assert plan.victims == ()
        assert plan.fits_now is False


def test_reserve_is_part_of_the_llama_fit():
    card = budget()
    fits = card.total_bytes - card.reserve_bytes - 1
    over = card.total_bytes - card.reserve_bytes + 1
    assert swap.plan_llama_job(fits, [], [], empty_view(), card).fits_now is True
    blocked = swap.plan_llama_job(over, [], [], empty_view(), card)
    # LDS-26: nothing else is loaded, so the reason is the model's size, not another model.
    assert blocked.blocked == "model-too-big"
    assert blocked.victims == ()


def test_ollama_plan_keeps_its_own_reserve_and_stops_chat_only_when_needed():
    from core.local_queue import Budget

    ollama = Budget(24 * GIB, 4 * GIB)
    checker = resident("checker", 2 * GIB, kind="checker")
    chat = resident("chat", 2 * GIB, kind="chat", since=1)
    small = swap.plan_ollama_job(2 * GIB, [checker, chat], [], empty_view(), ollama, keep_alias="job")
    assert small.fits_now is True
    assert small.victims == ()
    tight = swap.plan_ollama_job(19 * GIB, [checker, chat], [], empty_view(), ollama, keep_alias="job")
    assert [(item.kind, item.key) for item in tight.victims] == [
        ("checker", "checker"),
        ("chat", "chat"),
    ]


def _gguf(pairs) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", len(pairs))
    for key, kind, value in pairs:
        raw = key.encode("utf-8")
        out += struct.pack("<Q", len(raw)) + raw
        out += struct.pack("<I", kind)
        out += struct.pack("<I", int(value))
    return bytes(out)


def test_chat_footprint_uses_chat_ctx_and_q8_only_when_flags_allow(tmp_path, monkeypatch):
    body = _gguf((
        ("general.architecture", 8, 0),
    ))
    # architecture is a string; rebuild with the helper below.
    model = tmp_path / "model.gguf"
    model.write_bytes(_gguf_header())
    monkeypatch.setattr("core.runtime.swap.chat_ctx", lambda: 4096)
    monkeypatch.setattr("core.runtime.swap.probe_flags", lambda exe: ServerFlags())
    assert swap.chat_footprint(model, "", exe=tmp_path / "llama-server.exe") == footprint(
        model.stat().st_size, 0, 4096, "f16", header_27b(),
    )
    monkeypatch.setattr("core.runtime.swap.chat_ctx", lambda: 8192)
    monkeypatch.setattr(
        "core.runtime.swap.probe_flags",
        lambda exe: ServerFlags(fa=True, ctk=True, ctv=True),
    )
    assert swap.chat_footprint(model, "", exe=tmp_path / "llama-server.exe") == footprint(
        model.stat().st_size, 0, 8192, "q8_0", header_27b(),
    )
    assert swap.chat_footprint(tmp_path / "missing.gguf") is None
    assert chat_ctx() <= 8192


def _gguf_header() -> bytes:
    pairs = [
        ("general.architecture", "qwen3"),
        ("qwen3.block_count", 65),
        ("qwen3.attention.head_count", 40),
        ("qwen3.attention.head_count_kv", 4),
        ("qwen3.attention.key_length", 256),
        ("qwen3.attention.value_length", 256),
        ("qwen3.embedding_length", 5120),
    ]
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", len(pairs))

    def put_str(text: str) -> None:
        raw = text.encode("utf-8")
        out.extend(struct.pack("<Q", len(raw)))
        out.extend(raw)

    for key, value in pairs:
        put_str(key)
        if isinstance(value, str):
            out.extend(struct.pack("<I", 8))
            put_str(value)
        else:
            out.extend(struct.pack("<I", 4))
            out.extend(struct.pack("<I", int(value)))
    return bytes(out)
