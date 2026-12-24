"""LDS-108: reload after an idle unload must not fail with a phantom "GPU is busy". Mocks only."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest

from core import gpu_share
from core.local_queue import GpuBusy, IdleUnloadFailed
from core.runtime.residency import GIB
from tests.test_gpu_share import (  # noqa: F401
    OTHER_PID,
    World,
    _dir,
    _long_loaded_and_idle,
    _our_request,
    _run,
    _waerhouse,
    alive,
)

GEMMA = "gemma-4-26B-A4B-it-ARA-heresy.Q4_K_M"
GEMMA_BYTES = 19595493408
LIVE_GPU_DIR = Path("/workspace/eche_ctx_work/live/EcheGpu")


def _idle_unload(world):
    _long_loaded_and_idle()
    gpu_share.watch_once(release=world.manager.yield_idle, inflight=world.manager.share_inflight,
                         resident=world.manager.share_resident)


async def _reply():
    return "reply"


def _chat(world, fn=_reply):
    return _run(world.queue.run("m", fn, base="b", engine="llamacpp",
                                chat=world.handle(alias=GEMMA, nbytes=GEMMA_BYTES), footprint_bytes=GEMMA_BYTES))


def test_reload_after_idle_unload(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_IDLE_UNLOAD_S", "600")
    world = World(tmp_path)
    assert _chat(world) == "reply"
    _idle_unload(world)
    assert world.stops == [(GEMMA, "idle-unload")]
    assert _chat(world) == "reply"
    assert world.manager.live(GEMMA) is not None


def test_reload_after_idle_unload_with_the_live_resident_folder(tmp_path, alive, monkeypatch):
    if not LIVE_GPU_DIR.is_dir():
        pytest.skip("live EcheGpu copy not present")
    for p in LIVE_GPU_DIR.iterdir():
        if p.name.startswith("gpu.resident"):
            shutil.copy(p, _dir() / p.name)
    world = World(tmp_path)
    assert _chat(world) == "reply"
    _idle_unload(world)
    assert _chat(world) == "reply"


def _stale_eche_claim_that_looks_alive(alive):
    """A crashed earlier Eche whose pid was reused (or still has an open handle): looks alive."""
    alive.add(21124)
    gpu_share.install_test_hooks(same_process=lambda pid, started: True)
    (_dir() / "gpu.resident.eche-21124.json").write_text(json.dumps({
        "app": "eche", "pid": 21124, "started": 1.0, "updated": time.time(), "busy": 0,
        "models": [{"alias": GEMMA, "bytes": GEMMA_BYTES, "since": 1.0}]}), encoding="utf-8")


def test_stale_eche_claim_does_not_block_reload_after_idle_unload(tmp_path, alive, monkeypatch):
    world = World(tmp_path)
    assert _chat(world) == "reply"
    _idle_unload(world)
    _stale_eche_claim_that_looks_alive(alive)
    assert _chat(world) == "reply"
    assert world.manager.live(GEMMA) is not None


def test_dead_own_server_with_stale_call_count_does_not_block(tmp_path, alive):
    world = World(tmp_path)
    dead = world.plant("old-model", nbytes=GEMMA_BYTES, calls=1)
    dead.proc.returncode = 1  # died on its own, never stopped through the manager
    assert _chat(world) == "reply"
    assert world.manager._servers["old-model"].stopped is True


def test_real_waerhouse_holder_is_still_asked_and_still_refused_when_it_stays(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE_WAIT_S", "3")
    world = World(tmp_path)
    world.queue.queue_timeout = 3.0
    world.queue.hard_wait_s = 3.0
    _waerhouse([("llamacpp:atomic_muse1.5", 22 * GIB)], busy=1)
    with pytest.raises(IdleUnloadFailed) as caught:
        _chat(world)
    assert caught.value.code == "idle-unload-failed"
    assert not _our_request().exists()


def test_real_waerhouse_holder_unloads_after_the_ask(tmp_path, alive):
    world = World(tmp_path)
    _waerhouse([("llamacpp:atomic_muse1.5", 22 * GIB)], busy=1)
    seen = {"asked": False}

    def frees():
        if _our_request().exists():
            seen["asked"] = True
            _waerhouse([])

    world.on_pause = frees
    assert _chat(world) == "reply"
    assert seen["asked"] is True


def test_discord_says_gpu_busy_instead_of_lost_my_train_of_thought():
    from cogs.events import on_message as om

    busy = "Sorry, I hit a backend error: The GPU is busy with another model; try again in a moment."
    timeout = ("Sorry, I hit a backend error: Another app kept the GPU busy, so Eche could not load its model. "
               "Try again in a moment.")
    other = "Sorry, I hit a backend error: The local model did not finish loading. Try again in a moment."
    assert om._public_reply(None, busy) == om.GPU_BUSY_REPLY
    assert om._public_reply(None, timeout) == om.GPU_BUSY_REPLY
    assert om._public_reply(None, other) == "My local model didn't finish loading, so I couldn't answer. Try again in a moment."
    assert om.GPU_BUSY_REPLY == ("My brain's offline right now, the GPU is busy with another model. "
                                 "Try again in a bit.")
