"""LDS-122: a split GGUF is sized by all of its parts plus the mmproj, and model-too-big names the model.

Mocked files only: sparse files with the live byte sizes, no real model data, no GPU, no llama-server.
"""

from __future__ import annotations

import struct

import pytest

from core.runtime import gguf, swap
from core.runtime.residency import GIB, GpuBudget, ResidentView, footprint

PART1 = 22633979904  # 21.08 GiB, live atomic_qwen4 ...-00001-of-00002.gguf
PART2 = 12799096914  # 11.92 GiB, live atomic_qwen4 ...-00002-of-00002.gguf
MMPROJ = 901943328   # 0.84 GiB
BASE = "atomic_qwen4-Q4_K_M"


def _header() -> bytes:
    pairs = [
        ("general.architecture", "str", "qwen3"),
        ("qwen3.block_count", "u32", 65),
        ("qwen3.attention.head_count", "u32", 40),
        ("qwen3.attention.head_count_kv", "u32", 4),
        ("qwen3.attention.key_length", "u32", 256),
        ("qwen3.attention.value_length", "u32", 256),
    ]
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(pairs))
    for key, kind, value in pairs:
        raw = key.encode()
        out += struct.pack("<Q", len(raw)) + raw
        if kind == "str":
            data = value.encode()
            out += struct.pack("<I", 8) + struct.pack("<Q", len(data)) + data
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", int(value))
    return bytes(out)


def _sparse(path, size, header=b""):
    with path.open("wb") as handle:
        handle.write(header)
        handle.truncate(size)
    return path


def _split_model(folder, *, parts=2, missing=()):
    folder.mkdir(parents=True, exist_ok=True)
    made = {}
    sizes = {1: PART1, 2: PART2}
    for index in range(1, parts + 1):
        if index in missing:
            continue
        path = folder / f"{BASE}-{index:05d}-of-{parts:05d}.gguf"
        _sparse(path, sizes.get(index, 3 * GIB), _header() if index == 1 else b"")
        made[index] = path
    projector = _sparse(folder / f"mmproj-{BASE}.gguf", MMPROJ)
    return made, projector


def _card(monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")


def test_split_total_size_sums_every_part(tmp_path):
    made, _ = _split_model(tmp_path / "m")
    assert gguf.split_total_size(made[1]) == PART1 + PART2
    assert gguf.split_total_size(made[2]) == PART1 + PART2


def test_three_part_split_and_single_file(tmp_path):
    made, _ = _split_model(tmp_path / "m", parts=3)
    assert gguf.split_total_size(made[1]) == PART1 + PART2 + 3 * GIB
    single = _sparse(tmp_path / "plain.gguf", 1234, _header())
    assert gguf.split_total_size(single) == 1234


def test_other_models_in_the_folder_are_not_counted(tmp_path):
    folder = tmp_path / "m"
    made, _ = _split_model(folder)
    _sparse(folder / "other-00001-of-00002.gguf", 5 * GIB)
    _sparse(folder / "other-00002-of-00002.gguf", 5 * GIB)
    _sparse(folder / f"{BASE}-00001-of-00003.gguf", 7 * GIB)  # a different split of the same base name
    assert gguf.split_total_size(made[1]) == PART1 + PART2


def test_missing_part_fails_closed(tmp_path):
    made, _ = _split_model(tmp_path / "m", missing=(2,))
    assert gguf.split_total_size(made[1]) is None
    assert swap.chat_footprint(str(made[1]), "", ctx=4096, kv="f16") is None


def test_chat_footprint_counts_all_parts_plus_mmproj(tmp_path):
    made, projector = _split_model(tmp_path / "m")
    from core.runtime.residency import read_header

    size = swap.chat_footprint(str(made[1]), str(projector), ctx=4096, kv="f16")
    header = read_header(str(made[1]))
    assert size == footprint(PART1 + PART2, MMPROJ, 4096, "f16", header)
    assert size > footprint(PART1, MMPROJ, 4096, "f16", header)


def test_split_model_over_budget_is_model_too_big_on_an_empty_card(tmp_path, monkeypatch):
    _card(monkeypatch)
    made, projector = _split_model(tmp_path / "m")
    size = swap.chat_footprint(str(made[1]), str(projector), ctx=4096, kv="f16")
    assert size > int(22.5 * GIB)
    plan = swap.plan_llama_job(size, [], [], ResidentView(False, ()), GpuBudget.from_env(), keep_alias="chat")
    assert plan.blocked == "model-too-big"


def test_discover_lists_the_whole_split_model_size(tmp_path):
    folder = tmp_path / "m"
    _split_model(folder)
    rows = [row for row in gguf.discover([folder], include_ollama=False) if row.alias == BASE]
    assert len(rows) == 1
    assert rows[0].size == PART1 + PART2


def _discord(text):
    from cogs.events import on_message as om
    from core.client import _public_error

    return om._public_reply(None, _public_error(text))


def test_queue_model_too_big_names_model_size_and_budget(tmp_path, monkeypatch):
    from core.local_queue import GpuBusy
    from tests.test_gpu_share import World, _run, alive  # noqa: F401

    _card(monkeypatch)
    from core import gpu_lock

    gpu_lock.install_test_hooks(pid_alive=lambda pid: True)
    try:
        world = World(tmp_path)
        need = int(34.7 * GIB)
        with pytest.raises(GpuBusy) as caught:
            _run(world.queue.run("atomic_qwen4", lambda: None, base="b", engine="llamacpp",
                                 chat=world.handle(alias="atomic_qwen4", nbytes=need), footprint_bytes=need))
        err = caught.value
        assert err.code == "model-too-big"
        assert err.plain == ("Model too big (model-too-big): My model atomic_qwen4 (34.7 GB) is too big for the "
                             "GPU budget (22.5 GB), so I couldn't answer. Pick a smaller model on the Eche tab.")
        shown = _discord(err.plain)
        assert shown == ("My model atomic_qwen4 (34.7 GB) is too big for the GPU budget (22.5 GB), "
                         "so I couldn't answer. Pick a smaller model on the Eche tab.")
    finally:
        gpu_lock.install_test_hooks()


def test_old_model_too_big_text_still_maps_to_a_specific_reply():
    from core.runtime.messages import plain_message

    shown = _discord(plain_message("model-too-big"))
    assert "doesn't fit in GPU memory" in shown
