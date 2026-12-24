"""Partial GPU offload for oversized llama.cpp chat models (MoE expert offload + dense -ngl fallback).

Mocked sparse GGUF files, fake llama-server Popen, no real GPU, no live processes.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from core.runtime import config, offload
from core.runtime.config import ServerFlags, _parse_help
from core.runtime.residency import GIB, GpuBudget
from core.runtime.server import Launch, ServerManager

PART1 = 22633979904  # 21.08 GiB, atomic_qwen4 part 1
PART2 = 12799096914  # 11.92 GiB, atomic_qwen4 part 2
MMPROJ = 901943328   # 0.84 GiB
BASE = "atomic_qwen4-Q4_K_M"


def _gguf_header(pairs: list[tuple[str, str, object]]) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(pairs))
    for key, kind, value in pairs:
        raw = key.encode()
        out += struct.pack("<Q", len(raw)) + raw
        if kind == "str":
            data = str(value).encode()
            out += struct.pack("<I", 8) + struct.pack("<Q", len(data)) + data
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", int(value))
    return bytes(out)


def _moe_header(*, layers: int = 65, experts: int = 128, arch: str = "qwen3moe", with_dims: bool = True) -> bytes:
    pairs: list[tuple[str, str, object]] = [
        ("general.architecture", "str", arch),
        (f"{arch}.block_count", "u32", layers),
        (f"{arch}.expert_count", "u32", experts),
        (f"{arch}.attention.head_count", "u32", 40),
        (f"{arch}.attention.head_count_kv", "u32", 4),
        (f"{arch}.attention.key_length", "u32", 256),
        (f"{arch}.attention.value_length", "u32", 256),
    ]
    if with_dims:
        pairs.extend([
            (f"{arch}.embedding_length", "u32", 4096),
            (f"{arch}.expert_feed_forward_length", "u32", 1536),
        ])
    return _gguf_header(pairs)


def _dense_header(*, layers: int = 64, arch: str = "llama") -> bytes:
    return _gguf_header([
        ("general.architecture", "str", arch),
        (f"{arch}.block_count", "u32", layers),
        (f"{arch}.attention.head_count", "u32", 64),
        (f"{arch}.attention.head_count_kv", "u32", 8),
        (f"{arch}.attention.key_length", "u32", 128),
        (f"{arch}.attention.value_length", "u32", 128),
    ])


def _sparse(path: Path, size: int, header: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header)
        handle.truncate(size)
    return path


def _split_atomic(folder: Path, header: bytes) -> tuple[Path, Path]:
    p1 = _sparse(folder / f"{BASE}-00001-of-00002.gguf", PART1, header)
    _sparse(folder / f"{BASE}-00002-of-00002.gguf", PART2)
    mm = _sparse(folder / f"mmproj-{BASE}.gguf", MMPROJ)
    return p1, mm


def _card(monkeypatch, *, vram_gb: str = "24", reserve_gb: str = "1.5", ram_gb: str = "64"):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", vram_gb)
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", reserve_gb)
    monkeypatch.setenv("ECHE_SYSTEM_RAM_GB", ram_gb)
    monkeypatch.delenv("ECHE_ALLOW_PARTIAL_OFFLOAD", raising=False)


def test_parse_help_detects_moe_and_override_tensor_flags():
    help_text = """
    usage: llama-server
    -fa, --flash-attn [on|off|auto]
    -ctk, --cache-type-k TYPE
    -ctv, --cache-type-v TYPE
    -cmoe, --cpu-moe                     keep all Mixture of Experts (MoE) weights in the CPU
    -ncmoe, --n-cpu-moe N                keep the Mixture of Experts weights of the first N layers in the CPU
    -ot, --override-tensor <tensor name pattern>=<buffer type>
    --jinja
    --no-webui
    --load-mode MODE
    """
    flags = _parse_help(help_text)
    assert flags.n_cpu_moe is True
    assert flags.cpu_moe is True
    assert flags.override_tensor is True
    assert flags.fa is True
    assert flags.load_mode is True


def test_is_moe_detects_expert_count():
    assert offload.is_moe({"general.architecture": "qwen3moe", "qwen3moe.expert_count": 128}) is True
    assert offload.is_moe({"general.architecture": "llama", "llama.block_count": 32}) is False
    assert offload.is_moe({"general.architecture": "llama", "llama.expert_count": 1}) is False
    assert offload.is_moe({}) is False


def test_atomic_qwen4_moe_uses_n_cpu_moe_within_budget(tmp_path, monkeypatch):
    _card(monkeypatch)
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True, n_cpu_moe=True, cpu_moe=True, override_tensor=True)
    plan = offload.plan_chat_offload(str(model), str(mmproj), ctx=4096, budget=GpuBudget.from_env(), flags=flags)

    assert plan is not None
    assert plan.partial is True
    assert plan.method == "moe-n-cpu"
    assert plan.ngl == 99
    assert plan.total_layers == 65
    assert plan.gpu_layers == 65
    assert plan.total_moe_layers == 65
    assert 0 < plan.cpu_moe_layers < 65
    assert plan.extra_args == ("--n-cpu-moe", str(plan.cpu_moe_layers))
    assert plan.gpu_bytes <= int(22.5 * GIB)
    assert plan.cpu_bytes > 0
    desc = plan.describe("atomic_qwen4")
    assert "--n-cpu-moe" in desc
    assert "65/65 attention layers" in desc
    assert f"{plan.gpu_moe_layers}/65 expert layers on GPU" in desc
    assert f"{plan.cpu_moe_layers}/65 expert layers on CPU" in desc


def test_atomic_qwen4_moe_falls_back_to_override_tensor_when_no_n_cpu_moe(tmp_path, monkeypatch):
    _card(monkeypatch)
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True, override_tensor=True)
    plan = offload.plan_chat_offload(str(model), str(mmproj), ctx=4096, budget=GpuBudget.from_env(), flags=flags)

    assert plan is not None
    assert plan.partial is True
    assert plan.method == "moe-override-tensor"
    assert plan.ngl == 99
    assert len(plan.extra_args) == 2
    assert plan.extra_args[0] == "-ot"
    assert "ffn_.*_exps=CPU" in plan.extra_args[1]
    assert plan.gpu_bytes <= int(22.5 * GIB)


def test_atomic_qwen4_moe_falls_back_to_cpu_moe_all_when_only_cpu_moe_supported(tmp_path, monkeypatch):
    _card(monkeypatch)
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True, cpu_moe=True)
    plan = offload.plan_chat_offload(str(model), str(mmproj), ctx=4096, budget=GpuBudget.from_env(), flags=flags)

    assert plan is not None
    assert plan.partial is True
    assert plan.method == "moe-cpu-all"
    assert plan.ngl == 99
    assert plan.cpu_moe_layers == 65
    assert plan.extra_args == ("--cpu-moe",)
    assert plan.gpu_bytes <= int(22.5 * GIB)


def test_moe_falls_back_to_dense_ngl_when_server_has_no_moe_flags(tmp_path, monkeypatch):
    _card(monkeypatch)
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True)
    plan = offload.plan_chat_offload(str(model), str(mmproj), ctx=4096, budget=GpuBudget.from_env(), flags=flags)

    assert plan is not None
    assert plan.partial is True
    assert plan.method == "dense-ngl"
    assert 0 < plan.ngl < 65
    assert plan.extra_args == ()
    assert plan.gpu_bytes <= int(22.5 * GIB)


def test_dense_oversized_model_computes_partial_ngl(tmp_path, monkeypatch):
    _card(monkeypatch)
    model = _sparse(tmp_path / "dense.gguf", 33 * GIB, _dense_header(layers=64))
    flags = ServerFlags(fa=True, ctk=True, ctv=True, n_cpu_moe=True, override_tensor=True)
    plan = offload.plan_chat_offload(str(model), "", ctx=4096, budget=GpuBudget.from_env(), flags=flags)

    assert plan is not None
    assert plan.partial is True
    assert plan.method == "dense-ngl"
    assert 35 <= plan.ngl <= 45
    assert plan.extra_args == ()
    assert plan.gpu_bytes <= int(22.5 * GIB)
    assert f"-ngl {plan.ngl}" in plan.describe("dense-70b")
    assert f"{plan.ngl}/64 layers on GPU" in plan.describe("dense-70b")


def test_model_that_fits_uses_full_gpu_offload(tmp_path, monkeypatch):
    _card(monkeypatch)
    model = _sparse(tmp_path / "small.gguf", 14 * GIB, _moe_header(layers=48, experts=64))
    flags = ServerFlags(fa=True, ctk=True, ctv=True, n_cpu_moe=True)
    plan = offload.plan_chat_offload(str(model), "", ctx=4096, budget=GpuBudget.from_env(), flags=flags)

    assert plan is not None
    assert plan.partial is False
    assert plan.method == "full"
    assert plan.ngl == 99
    assert plan.extra_args == ()


def test_offload_disabled_returns_impossible_and_queue_raises_model_too_big(tmp_path, monkeypatch):
    from core import gpu_lock
    from core.local_queue import GpuBusy
    from tests.test_gpu_share import World, _run

    _card(monkeypatch)
    monkeypatch.setenv("ECHE_ALLOW_PARTIAL_OFFLOAD", "0")
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True, n_cpu_moe=True)
    plan = offload.plan_chat_offload(str(model), str(mmproj), ctx=4096, budget=GpuBudget.from_env(), flags=flags)
    assert plan is not None
    assert plan.method == "impossible"
    assert plan.reason == "offload-disabled"

    gpu_lock.install_test_hooks(pid_alive=lambda pid: True)
    try:
        world = World(tmp_path)
        handle = world.handle(alias="atomic_qwen4", nbytes=int(34.7 * GIB))
        handle.model = str(model)
        handle.mmproj = str(mmproj)
        with pytest.raises(GpuBusy) as caught:
            _run(world.queue.run("atomic_qwen4", lambda: None, base="b", engine="llamacpp",
                                 chat=handle, footprint_bytes=int(34.7 * GIB)))
        assert caught.value.code == "model-too-big"
    finally:
        gpu_lock.install_test_hooks()


def test_insufficient_system_ram_returns_model_too_big(tmp_path, monkeypatch):
    from core import gpu_lock
    from core.local_queue import GpuBusy
    from tests.test_gpu_share import World, _run

    _card(monkeypatch, ram_gb="8")  # usable RAM = 4 GiB, far less than ~12 GiB CPU offload
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True, n_cpu_moe=True)
    plan = offload.plan_chat_offload(str(model), str(mmproj), ctx=4096, budget=GpuBudget.from_env(), flags=flags)
    assert plan is not None
    assert plan.method == "impossible"
    assert plan.reason == "insufficient-ram"

    gpu_lock.install_test_hooks(pid_alive=lambda pid: True)
    try:
        world = World(tmp_path)
        monkeypatch.setattr(config, "probe_flags", lambda _exe: flags)
        handle = world.handle(alias="atomic_qwen4", nbytes=int(34.7 * GIB))
        handle.model = str(model)
        handle.mmproj = str(mmproj)
        with pytest.raises(GpuBusy) as caught:
            _run(world.queue.run("atomic_qwen4", lambda: None, base="b", engine="llamacpp",
                                 chat=handle, footprint_bytes=int(34.7 * GIB)))
        assert caught.value.code == "model-too-big"
        assert "system RAM" in caught.value.plain
    finally:
        gpu_lock.install_test_hooks()


def test_queue_loads_oversized_moe_with_partial_offload_and_asks_idle_ollama_first(tmp_path, monkeypatch):
    from core import gpu_lock
    from tests.test_gpu_share import World, _run

    _card(monkeypatch, ram_gb="64")
    monkeypatch.setenv("ECHE_LLAMA_MMAP", "off")  # partial offload must still keep mmap
    model, mmproj = _split_atomic(tmp_path / "m", _moe_header())
    flags = ServerFlags(fa=True, ctk=True, ctv=True, load_mode=True, n_cpu_moe=True, override_tensor=True)
    monkeypatch.setattr(config, "probe_flags", lambda _exe: flags)

    gpu_lock.install_test_hooks(pid_alive=lambda pid: True)
    try:
        world = World(tmp_path)
        # An idle foreign Ollama model holds 12 GiB on the card; Eche must ask it to unload first.
        foreign_loaded = [True]
        unload_calls = []

        async def ps(_base):
            return [("gemma:12b", 12 * GIB)] if foreign_loaded[0] else []

        async def unload(_base, name):
            unload_calls.append(name)
            foreign_loaded[0] = False

        world.queue.ps = ps
        world.queue.unload = unload

        handle = world.handle(alias="atomic_qwen4", nbytes=int(34.7 * GIB))
        handle.model = str(model)
        handle.mmproj = str(mmproj)

        ran = []

        async def _fn():
            ran.append("ok")

        _run(world.queue.run("atomic_qwen4", _fn, base="b", engine="llamacpp",
                             chat=handle, footprint_bytes=int(34.7 * GIB)))

        assert ran == ["ok"]
        assert unload_calls == ["gemma:12b"]
        assert len(world.popen.calls) == 1
        argv = world.popen.calls[0]
        assert argv[argv.index("-ngl") + 1] == "99"
        assert "--n-cpu-moe" in argv
        cpu_moe = int(argv[argv.index("--n-cpu-moe") + 1])
        assert 0 < cpu_moe < 65
        assert "--load-mode" not in argv  # mmap kept for partial offload
        assert "--no-mmap" not in argv
        assert handle.offload is not None and handle.offload.partial is True
    finally:
        gpu_lock.install_test_hooks()


def test_checker_launch_ignores_partial_offload_fields(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"fake")
    model = tmp_path / "checker.gguf"
    model.write_bytes(b"fake")
    monkeypatch.setattr(config, "probe_flags", lambda _e: ServerFlags(load_mode=True, n_cpu_moe=True))
    mgr = ServerManager(popen=lambda *_a, **_k: None, log_path=tmp_path / "s.log")
    launch = Launch(
        alias="checker",
        kind="checker",
        exe=str(exe),
        model=str(model),
        ngl=10,
        extra_args=("--n-cpu-moe", "5"),
    )
    argv, _key, _port = mgr._argv(launch, "on")
    assert argv[argv.index("-ngl") + 1] == "99"
    assert "--n-cpu-moe" not in argv
    assert "--load-mode" in argv


def test_queue_loads_oversized_dense_model_with_computed_ngl(tmp_path, monkeypatch):
    from core import gpu_lock
    from tests.test_gpu_share import World, _run

    _card(monkeypatch, ram_gb="64")
    model = _sparse(tmp_path / "dense70b.gguf", 33 * GIB, _dense_header(layers=64))
    flags = ServerFlags(fa=True, ctk=True, ctv=True, load_mode=True, n_cpu_moe=True)
    monkeypatch.setattr(config, "probe_flags", lambda _exe: flags)

    gpu_lock.install_test_hooks(pid_alive=lambda pid: True)
    try:
        world = World(tmp_path)
        handle = world.handle(alias="dense70b", nbytes=int(34.5 * GIB))
        handle.model = str(model)
        ran = []

        async def _fn():
            ran.append("ok")

        _run(world.queue.run("dense70b", _fn, base="b", engine="llamacpp",
                             chat=handle, footprint_bytes=int(34.5 * GIB)))
        assert ran == ["ok"]
        assert len(world.popen.calls) == 1
        argv = world.popen.calls[0]
        ngl = int(argv[argv.index("-ngl") + 1])
        assert 35 <= ngl <= 45
        assert "--n-cpu-moe" not in argv
        assert "-ot" not in argv
        assert handle.offload is not None and handle.offload.method == "dense-ngl"
    finally:
        gpu_lock.install_test_hooks()
