"""Partial GPU offload planning for oversized llama.cpp chat models.

When a chat model's full GPU footprint exceeds the GPU budget (card VRAM minus
reserve), this module plans a partial offload instead of refusing with
``model-too-big``:

1. **MoE models** (GGUF metadata ``<arch>.expert_count > 1``): keep attention,
   embeddings, output, KV cache, and as many MoE layers' routed expert FFN
   tensors as fit on the GPU, placing only the excess routed experts on CPU/RAM
   via ``--n-cpu-moe N`` (preferred), ``--cpu-moe``, or ``-ot`` /
   ``--override-tensor`` regexes, keeping ``-ngl 99``.
2. **Dense models** (or MoE models on a ``llama-server`` build without MoE
   offload flags, or when even non-expert weights exceed VRAM): compute the
   maximum ``-ngl`` layer count that fits within the GPU budget and place the
   remaining layers on CPU/RAM.

``model-too-big`` is kept only for genuinely impossible cases: partial offload
explicitly disabled, fixed GPU overhead alone exceeding the GPU budget, or
insufficient system RAM for the CPU-offloaded portion.

The safety checker never calls this module and always requires full GPU offload.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from core.runtime import config as _config
from core.runtime.config import ServerFlags
from core.runtime.residency import (
    COMPUTE_ALLOWANCE,
    GIB,
    GpuBudget,
    _arch,
    _num,
    footprint,
    kv_bytes,
    read_header,
)

# Leave 4 GiB of physical RAM for the OS and Eche/Waerhouse processes.
_RAM_RESERVE_BYTES = 4 * GIB
_MIN_EXPERT_FRAC = 0.50
_MAX_EXPERT_FRAC = 0.90
_FALLBACK_MAX_EXPERT_FRAC = 0.85


@dataclass(frozen=True)
class OffloadPlan:
    """Computed GPU/CPU split for one chat model."""

    partial: bool
    method: str  # "full", "moe-n-cpu", "moe-cpu-all", "moe-override-tensor", "dense-ngl", "impossible"
    ngl: int
    total_layers: int
    gpu_layers: int
    total_moe_layers: int = 0
    cpu_moe_layers: int = 0
    extra_args: tuple[str, ...] = ()
    gpu_bytes: int = 0
    cpu_bytes: int = 0
    full_bytes: int = 0
    reason: str = ""

    @property
    def gpu_moe_layers(self) -> int:
        return max(0, int(self.total_moe_layers) - int(self.cpu_moe_layers))

    def describe(self, alias: str = "") -> str:
        name = str(alias or "model").strip() or "model"
        gpu_gb = f"{self.gpu_bytes / GIB:.1f} GB"
        cpu_gb = f"{self.cpu_bytes / GIB:.1f} GB"
        if not self.partial:
            if self.method == "impossible":
                return f"partial offload impossible for {name}: {self.reason or 'over budget'}"
            return f"full GPU offload for {name}: {self.total_layers}/{self.total_layers} layers on GPU (~{gpu_gb} VRAM)"
        if self.method in ("moe-n-cpu", "moe-cpu-all", "moe-override-tensor"):
            flag_str = " ".join(self.extra_args)
            return (
                f"partial GPU offload for {name} (MoE, {flag_str}): "
                f"{self.gpu_layers}/{self.total_layers} attention layers + "
                f"{self.gpu_moe_layers}/{self.total_moe_layers} expert layers on GPU (~{gpu_gb} VRAM), "
                f"{self.cpu_moe_layers}/{self.total_moe_layers} expert layers on CPU (~{cpu_gb} RAM)"
            )
        return (
            f"partial GPU offload for {name} (dense, -ngl {self.ngl}): "
            f"{self.gpu_layers}/{self.total_layers} layers on GPU (~{gpu_gb} VRAM), "
            f"{max(0, self.total_layers - self.gpu_layers)}/{self.total_layers} layers on CPU (~{cpu_gb} RAM)"
        )


def is_moe(header: dict | None) -> bool:
    """True when GGUF metadata declares a Mixture-of-Experts model (expert_count > 1)."""
    if not isinstance(header, dict) or not header:
        return False
    arch = _arch(header)
    experts = _num(header, arch, "expert_count")
    return experts is not None and experts > 1


def system_ram_bytes() -> int | None:
    """Total physical system RAM in bytes, or None if unavailable.

    ``ECHE_SYSTEM_RAM_GB`` overrides detection (useful in tests or constrained hosts).
    """
    raw = (os.environ.get("ECHE_SYSTEM_RAM_GB") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return int(val * GIB)
        except (TypeError, ValueError):
            pass
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)) and stat.ullTotalPhys > 0:
                return int(stat.ullTotalPhys)
        except Exception:
            return None
        return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _usable_ram(ram_bytes: int | None) -> int | None:
    total = system_ram_bytes() if ram_bytes is None else ram_bytes
    if total is None or total <= 0:
        return None
    return max(0, int(total) - _RAM_RESERVE_BYTES)


def _expert_weight_fraction(header: dict, arch: str, expert_count: float) -> float:
    """Fraction of model weight bytes belonging to routed MoE expert FFN tensors."""
    d = _num(header, arch, "embedding_length")
    d_ff_exp = _num(header, arch, "expert_feed_forward_length") or _num(header, arch, "feed_forward_length")
    heads = _num(header, arch, "attention.head_count")
    kv_heads = _num(header, arch, "attention.head_count_kv")
    if d and d > 0 and d_ff_exp and d_ff_exp > 0 and heads and heads > 0 and kv_heads and kv_heads > 0:
        attn = d * d * (2.0 + 2.0 * (kv_heads / heads))
        routed = 3.0 * expert_count * d * d_ff_exp
        shared_count = _num(header, arch, "expert_shared_count") or 0.0
        d_ff_shared = _num(header, arch, "expert_shared_feed_forward_length") or d_ff_exp
        shared = 3.0 * max(0.0, shared_count) * d * d_ff_shared
        total = attn + routed + shared
        if total > 0:
            # 0.95 accounts for ~5% non-block weights (token embeddings + lm_head).
            frac = (routed / total) * 0.95
            return max(_MIN_EXPERT_FRAC, min(_MAX_EXPERT_FRAC, frac))
    # Fallback when dimension keys are absent: conservative curve capped at 0.85.
    return min(_FALLBACK_MAX_EXPERT_FRAC, (expert_count * 1.5) / (expert_count * 1.5 + 2.0))


def _override_tensor_pattern(first_moe: int, cpu_moe_layers: int, total_moe_layers: int) -> str:
    """Regex for llama-server ``-ot`` to place routed MoE expert tensors on CPU."""
    if cpu_moe_layers >= total_moe_layers:
        return "ffn_.*_exps=CPU"
    indices = "|".join(str(first_moe + i) for i in range(cpu_moe_layers))
    return f"blk\\.({indices})\\.ffn_.*_exps=CPU"


def _weights_size(path) -> int | None:
    if not path:
        return None
    try:
        from core.runtime.gguf import split_total_size

        return split_total_size(path)
    except Exception:
        return None


def _file_size(path) -> int | None:
    if not path:
        return None
    try:
        if not os.path.isfile(path):
            return None
        return int(os.path.getsize(path))
    except OSError:
        return None


def _kv_type(kv, flags: ServerFlags) -> str:
    if kv:
        return str(kv)
    if flags.fa and flags.ctk and flags.ctv:
        return "q8_0"
    return "f16"


def plan_chat_offload(
    model_path,
    mmproj_path="",
    *,
    ctx=None,
    kv=None,
    exe=None,
    budget: GpuBudget | None = None,
    ram_bytes: int | None = None,
    flags: ServerFlags | None = None,
) -> OffloadPlan | None:
    """Plan GPU/CPU offload for one chat GGUF.

    Returns ``None`` when the file or GGUF header cannot be read (callers fall
    back to the existing fail-closed path). Returns an ``OffloadPlan`` with:
    - ``partial=False, method="full"`` when the model fits fully on GPU
    - ``partial=True`` with MoE expert offload or dense ``-ngl`` when oversized
    - ``partial=False, method="impossible"`` when partial offload is disabled,
      fixed GPU overhead exceeds the GPU budget, or system RAM is too small.
    """
    weights = _weights_size(model_path)
    if weights is None or weights <= 0:
        return None
    projector = 0
    if mmproj_path:
        projector = _file_size(mmproj_path)
        if projector is None:
            return None
    header = read_header(model_path)
    if not isinstance(header, dict) or not header:
        return None
    arch = _arch(header)
    layers_raw = _num(header, arch, "block_count")
    if not layers_raw or layers_raw <= 0:
        return None
    total_layers = int(layers_raw)
    try:
        ctx_n = int(_config.chat_ctx() if ctx is None else ctx)
    except (TypeError, ValueError):
        return None
    if ctx_n <= 0:
        return None

    if flags is None:
        try:
            flags = _config.probe_flags(exe) if exe else ServerFlags()
        except Exception:
            flags = ServerFlags()
    kv_kind = _kv_type(kv, flags)
    kv_total = kv_bytes(header, ctx_n, kv_kind)
    full = footprint(weights, projector, ctx_n, kv_kind, header)
    if full <= 0:
        return None

    card = budget if budget is not None else GpuBudget.from_env()
    gpu_budget = max(0, int(card.total_bytes) - int(card.reserve_bytes))
    if gpu_budget <= 0:
        return OffloadPlan(
            partial=False,
            method="impossible",
            ngl=99,
            total_layers=total_layers,
            gpu_layers=0,
            gpu_bytes=full,
            cpu_bytes=0,
            full_bytes=full,
            reason="fixed-gpu-over-budget",
        )

    if full <= gpu_budget:
        return OffloadPlan(
            partial=False,
            method="full",
            ngl=99,
            total_layers=total_layers,
            gpu_layers=total_layers,
            gpu_bytes=full,
            cpu_bytes=0,
            full_bytes=full,
        )

    if not _config.partial_offload_enabled():
        return OffloadPlan(
            partial=False,
            method="impossible",
            ngl=99,
            total_layers=total_layers,
            gpu_layers=0,
            gpu_bytes=full,
            cpu_bytes=0,
            full_bytes=full,
            reason="offload-disabled",
        )

    usable_ram = _usable_ram(ram_bytes)

    # 1. MoE expert offload (preferred for MoE models when server supports MoE flags).
    experts = _num(header, arch, "expert_count")
    has_moe_flag = bool(flags.n_cpu_moe or flags.cpu_moe or flags.override_tensor)
    if experts is not None and experts > 1 and has_moe_flag:
        lead_dense = int(_num(header, arch, "leading_dense_block_count") or 0)
        lead_dense = max(0, min(total_layers - 1, lead_dense))
        total_moe = total_layers - lead_dense
        frac = _expert_weight_fraction(header, arch, experts)
        expert_weights = int(weights * frac)
        non_expert_weights = weights - expert_weights
        base_gpu = non_expert_weights + projector + kv_total + COMPUTE_ALLOWANCE

        if base_gpu <= gpu_budget and expert_weights > 0:
            per_moe = expert_weights / total_moe
            room_for_experts = gpu_budget - base_gpu
            gpu_moe = min(total_moe - 1, max(0, int(room_for_experts // per_moe)))
            cpu_moe = total_moe - gpu_moe

            # Choose the best flag supported by this llama-server build.
            if cpu_moe >= total_moe:
                if flags.cpu_moe:
                    method = "moe-cpu-all"
                    extra = ("--cpu-moe",)
                elif flags.n_cpu_moe:
                    method = "moe-n-cpu"
                    extra = ("--n-cpu-moe", str(cpu_moe))
                else:
                    method = "moe-override-tensor"
                    extra = ("-ot", "ffn_.*_exps=CPU")
            elif flags.n_cpu_moe:
                method = "moe-n-cpu"
                extra = ("--n-cpu-moe", str(cpu_moe))
            elif flags.override_tensor:
                method = "moe-override-tensor"
                extra = ("-ot", _override_tensor_pattern(lead_dense, cpu_moe, total_moe))
            else:
                # Server only advertises --cpu-moe (all experts on CPU).
                cpu_moe = total_moe
                gpu_moe = 0
                method = "moe-cpu-all"
                extra = ("--cpu-moe",)

            gpu_expert_bytes = int(gpu_moe * per_moe)
            cpu_bytes = max(0, expert_weights - gpu_expert_bytes)
            gpu_bytes = min(gpu_budget, base_gpu + gpu_expert_bytes)
            if usable_ram is not None and cpu_bytes > usable_ram:
                return OffloadPlan(
                    partial=False,
                    method="impossible",
                    ngl=99,
                    total_layers=total_layers,
                    gpu_layers=0,
                    total_moe_layers=total_moe,
                    cpu_moe_layers=cpu_moe,
                    gpu_bytes=gpu_bytes,
                    cpu_bytes=cpu_bytes,
                    full_bytes=full,
                    reason="insufficient-ram",
                )
            return OffloadPlan(
                partial=True,
                method=method,
                ngl=99,
                total_layers=total_layers,
                gpu_layers=total_layers,
                total_moe_layers=total_moe,
                cpu_moe_layers=cpu_moe,
                extra_args=extra,
                gpu_bytes=gpu_bytes,
                cpu_bytes=cpu_bytes,
                full_bytes=full,
            )

    # 2. Dense -ngl fallback (dense models, or MoE when server lacks MoE flags or non-expert weights exceed VRAM).
    fixed_gpu = projector + COMPUTE_ALLOWANCE
    if fixed_gpu >= gpu_budget:
        return OffloadPlan(
            partial=False,
            method="impossible",
            ngl=0,
            total_layers=total_layers,
            gpu_layers=0,
            gpu_bytes=full,
            cpu_bytes=0,
            full_bytes=full,
            reason="fixed-gpu-over-budget",
        )

    weight_per_layer = weights / (total_layers + 1)
    kv_per_layer = kv_total / total_layers
    per_layer_gpu = weight_per_layer + kv_per_layer
    avail = gpu_budget - fixed_gpu
    gpu_layers = min(total_layers, max(0, int(avail // per_layer_gpu)))
    gpu_bytes = min(gpu_budget, fixed_gpu + int(gpu_layers * per_layer_gpu))
    cpu_weights = max(0, weights - int(gpu_layers * weight_per_layer))
    cpu_kv = max(0, kv_total - int(gpu_layers * kv_per_layer))
    cpu_bytes = cpu_weights + cpu_kv

    if usable_ram is not None and cpu_bytes > usable_ram:
        return OffloadPlan(
            partial=False,
            method="impossible",
            ngl=gpu_layers,
            total_layers=total_layers,
            gpu_layers=gpu_layers,
            gpu_bytes=gpu_bytes,
            cpu_bytes=cpu_bytes,
            full_bytes=full,
            reason="insufficient-ram",
        )

    return OffloadPlan(
        partial=True,
        method="dense-ngl",
        ngl=gpu_layers,
        total_layers=total_layers,
        gpu_layers=gpu_layers,
        extra_args=(),
        gpu_bytes=gpu_bytes,
        cpu_bytes=cpu_bytes,
        full_bytes=full,
    )
