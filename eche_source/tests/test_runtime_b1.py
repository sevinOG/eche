"""PR B1: checker contract, catalog pins, residency math, GPU file lock."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from core import gpu_lock
from core.gpu_lock import (
    CHAT,
    MEDIA,
    SAFETY,
    FileLockBackend,
    GpuLockTimeout,
    ahold,
    acquire,
    checker_lock_wait,
    default_lock_path,
    heartbeat_running,
    hold,
    inflight_count,
    install_test_hooks,
    lock_file_path,
    lock_held,
    release,
    reset_for_tests,
    resident_json_path,
    resident_json_paths,
    yield_point,
)
from core.runtime import checker as checker_mod
from core.runtime import checker_catalog as catalog
from core.runtime.checker import (
    CheckerEndpoint,
    CheckerUnavailable,
    CheckerUnsafe,
    get_checker_runtime,
    set_checker_runtime,
)
from core.runtime.residency import (
    _atomic_write_text,
    CHECKER_CTX,
    CHECKER_KV,
    COMPUTE_ALLOWANCE,
    GIB,
    GpuBudget,
    Resident,
    amutate,
    footprint,
    kv_bytes,
    mutate,
    read_all_resident_files,
    read_header,
    read_resident_directory,
    read_resident_file,
    write_resident_file,
)
from tests.runtime_fakes import FakeCheckerRuntime, FakeClock, FakeLockBackend, FakePids

WEIGHTS = 16_810_714_496
SECRET = "sk-test-DO-NOT-LEAK-999"


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def gguf(pairs) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", len(pairs))
    for key, kind, value in pairs:
        out += _s(key)
        out += struct.pack("<I", kind)
        if kind == 8:
            out += _s(value)
        elif kind == 4:
            out += struct.pack("<I", int(value))
        elif kind == 9:
            inner, items = value
            out += struct.pack("<I", inner)
            out += struct.pack("<Q", len(items))
            for item in items:
                out += _s(item)
        else:
            raise AssertionError(kind)
    return bytes(out)


def checker_header() -> dict:
    return catalog.pinned_header()


def model_27b_header() -> dict:
    return {
        "general.architecture": "qwen3",
        "qwen3.block_count": 65,
        "qwen3.attention.head_count": 40,
        "qwen3.attention.head_count_kv": 4,
        "qwen3.attention.key_length": 256,
        "qwen3.attention.value_length": 256,
        "qwen3.embedding_length": 5120,
    }


@pytest.fixture
def gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_LOCK", str(tmp_path / "gpu.lock"))
    clock = FakeClock()
    pids = FakePids()
    backend = FakeLockBackend(pids)

    def poll(seconds):
        clock.advance(seconds if seconds > 0 else 0.05)

    install_test_hooks(clock=clock, pid_alive=pids, backend=backend, poll=poll)
    try:
        yield type("Gpu", (), {"clock": clock, "pids": pids, "backend": backend, "root": tmp_path})()
    finally:
        reset_for_tests()


def _sidecar(root: Path) -> dict:
    return json.loads((root / "gpu.lock.json").read_text(encoding="utf-8"))


def test_stub_is_unavailable_and_ignores_runtime_url(monkeypatch):
    set_checker_runtime(None)
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://127.0.0.1:9/v1")
    runtime = get_checker_runtime()
    with pytest.raises(CheckerUnavailable, match="llama.cpp checker runtime not installed"):
        runtime.ensure(timeout_s=1)
    assert runtime.health() is False
    runtime.stop("unused")
    assert runtime.inflight() == 0
    doc = checker_mod.__doc__ or ""
    assert "Any failure is unsafe" in doc
    assert "Never retry a timeout or a parse failure on another engine" in doc
    assert "ECHE_RUNTIME_URL" in doc and "never used for the checker" in doc
    assert "127.0.0.1:11434" in doc
    assert "xAI" in doc


def test_set_checker_runtime_none_restores_the_stub():
    fake = FakeCheckerRuntime(error=CheckerUnsafe("hash mismatch"))
    set_checker_runtime(fake)
    assert get_checker_runtime() is fake
    with pytest.raises(CheckerUnsafe, match="hash mismatch"):
        get_checker_runtime().ensure(timeout_s=3)
    assert fake.calls == [("ensure", 3.0)]
    set_checker_runtime(None)
    with pytest.raises(CheckerUnavailable):
        get_checker_runtime().ensure(timeout_s=1)


def test_endpoint_repr_hides_the_api_key():
    key = SECRET
    endpoint = CheckerEndpoint(
        chat_url="http://127.0.0.1:43111/v1/chat/completions",
        api_key=key,
        alias="qwen3-vl-4b-instruct",
        host="127.0.0.1",
        port=43111,
    )
    text = repr(endpoint) + str(endpoint)
    assert key not in text
    assert "api_key='***'" in text
    with pytest.raises(ValueError):
        CheckerEndpoint("http://x", key, "qwen3-vl-4b-instruct", "0.0.0.0", 1)


def test_fake_checker_records_stop_reasons():
    endpoint = CheckerEndpoint(
        "http://127.0.0.1:1/v1/chat/completions", "k", "qwen3-vl-4b-instruct", "127.0.0.1", 1,
    )
    fake = FakeCheckerRuntime(endpoint=endpoint)
    assert fake.ensure(timeout_s=2) is endpoint
    assert fake.inflight() == 1
    fake.stop("idle")
    assert fake.stops == ["idle"]
    assert fake.inflight() == 0
    down = FakeCheckerRuntime(error=CheckerUnavailable("model missing"))
    with pytest.raises(CheckerUnavailable):
        down.ensure(timeout_s=1)


def test_catalog_pins_and_verify_files(tmp_path, monkeypatch):
    assert catalog.WEIGHTS_BYTES == 2497281664
    assert catalog.WEIGHTS_SHA256 == "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"
    assert catalog.MMPROJ_BYTES == 836180256
    assert catalog.MMPROJ_SHA256 == "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331"
    assert catalog.ALIAS == "qwen3-vl-4b-instruct"
    assert catalog.KEY_LENGTH == 128
    problems = catalog.verify_files(tmp_path)
    assert any(catalog.WEIGHTS_NAME in item and item.startswith("missing") for item in problems)
    assert any(catalog.MMPROJ_NAME in item and item.startswith("missing") for item in problems)
    (tmp_path / "mmproj-other.gguf").write_bytes(b"nope")
    again = catalog.verify_files(tmp_path)
    assert any(catalog.MMPROJ_NAME in item and item.startswith("missing") for item in again)

    blob = b"a" * (1024 * 1024 + 10)
    digest = hashlib.sha256(blob).hexdigest()
    (tmp_path / catalog.WEIGHTS_NAME).write_bytes(blob)
    (tmp_path / catalog.MMPROJ_NAME).write_bytes(blob)
    monkeypatch.setattr(catalog, "WEIGHTS_BYTES", len(blob))
    monkeypatch.setattr(catalog, "MMPROJ_BYTES", len(blob))
    monkeypatch.setattr(catalog, "WEIGHTS_SHA256", digest)
    monkeypatch.setattr(catalog, "MMPROJ_SHA256", digest)
    assert catalog.verify_files(tmp_path) == []
    monkeypatch.setattr(catalog, "WEIGHTS_SHA256", "0" * 64)
    hashed = catalog.verify_files(tmp_path)
    assert any(item.startswith("wrong sha256") and catalog.WEIGHTS_NAME in item for item in hashed)

    monkeypatch.setattr(catalog, "MMPROJ_BYTES", len(blob) + 5)
    sized = catalog.verify_files(tmp_path)
    assert any(item.startswith("wrong size") and catalog.MMPROJ_NAME in item for item in sized)

    nested = tmp_path / "dirproj"
    nested.mkdir()
    target = nested / catalog.MMPROJ_NAME
    target.mkdir()
    monkeypatch.setattr(catalog, "MMPROJ_BYTES", 1)
    listed = catalog.verify_files(nested)
    assert any("not a regular file" in item and catalog.MMPROJ_NAME in item for item in listed)


def test_catalog_rejects_a_symlink(tmp_path, monkeypatch):
    blob = b"abcd"
    real = tmp_path / "real.gguf"
    real.write_bytes(blob)
    link = tmp_path / catalog.WEIGHTS_NAME
    try:
        os.symlink(real, link)
    except OSError:
        pytest.skip("symlink not permitted")
    (tmp_path / catalog.MMPROJ_NAME).write_bytes(blob)
    monkeypatch.setattr(catalog, "WEIGHTS_BYTES", 4)
    monkeypatch.setattr(catalog, "MMPROJ_BYTES", 4)
    problems = catalog.verify_files(tmp_path)
    assert any("not a regular file" in item and catalog.WEIGHTS_NAME in item for item in problems)


def test_read_header_and_kv_uses_key_length_not_embedding(tmp_path):
    pairs = [
        ("general.architecture", 8, "qwen3vl"),
        ("tokenizer.ggml.tokens", 9, (8, ["a"])),
        ("qwen3vl.block_count", 4, 36),
        ("qwen3vl.attention.head_count", 4, 32),
        ("qwen3vl.attention.head_count_kv", 4, 8),
        ("qwen3vl.attention.key_length", 4, 128),
        ("qwen3vl.attention.value_length", 4, 128),
        ("qwen3vl.embedding_length", 4, 2560),
    ]
    blob = gguf(pairs)
    folder = tmp_path
    target = folder / "sample.gguf"
    target.write_bytes(blob)
    parsed = read_header(target)
    assert parsed["qwen3vl.block_count"] == 36
    assert parsed["qwen3vl.attention.key_length"] == 128
    assert kv_bytes(parsed, 4096, "f16") == kv_bytes(checker_header(), 4096, "f16")
    assert read_header(folder) == {}
    assert read_header(folder / "missing.gguf") == {}
    target.write_bytes(b"not a gguf header at all")
    assert read_header(target) == {}
    right = kv_bytes(checker_header(), CHECKER_CTX, CHECKER_KV)
    wrong = int(2 * 36 * 8 * 80 * 4096 * 2.0)
    assert right == 603_979_776
    assert abs((wrong / right) - (80 / 128)) < 0.001

    bare = {
        "general.architecture": "qwen3vl",
        "qwen3vl.block_count": 36,
        "qwen3vl.attention.head_count": 32,
        "qwen3vl.attention.head_count_kv": 8,
        "qwen3vl.embedding_length": 2560,
    }
    assert kv_bytes(bare, 4096, "f16") == 471_859_200
    assert kv_bytes({}, 4096, "f16") >= 64 * GIB
    assert kv_bytes({"general.architecture": "qwen3vl"}, 4096, "f16") != 0


def test_footprints_and_shared_budget():
    header = checker_header()
    weights = catalog.WEIGHTS_BYTES
    mmproj = catalog.MMPROJ_BYTES
    kv = kv_bytes(header, 4096, "f16")
    assert abs(weights / GIB - 2.33) / 2.33 <= 0.03
    assert abs(mmproj / GIB - 0.78) / 0.78 <= 0.03
    assert abs(kv / GIB - 0.56) / 0.56 <= 0.03
    assert footprint(weights, mmproj, 4096, "f16", header) == weights + mmproj + kv + COMPUTE_ALLOWANCE
    assert COMPUTE_ALLOWANCE == GIB // 2

    big = model_27b_header()
    expected = {4096: 0.54, 8192: 1.08, 16384: 2.16}
    chats = {}
    for ctx, figure in expected.items():
        got = kv_bytes(big, ctx, "q8_0")
        assert abs(got / GIB - figure) / figure <= 0.03
        chats[ctx] = footprint(WEIGHTS, 0, ctx, "q8_0", big)

    checker = footprint(weights, mmproj, 4096, "f16", header)
    budget = GpuBudget(total_bytes=24 * GIB, reserve_bytes=int(1.5 * GIB))
    assert budget.fits(chats[4096], [checker])
    assert budget.fits(chats[8192], [checker])
    # 16384 is only a headroom check. Eche's chat_ctx default is 4096 and the
    # hard max is 8192. The exact formula fits at 16384; one more KV step does not.
    assert budget.fits(chats[16384], [checker])
    margin = budget.total_bytes - budget.reserve_bytes - chats[16384] - checker
    assert margin > 0
    step = kv_bytes(big, 1024, "q8_0")
    assert not budget.fits(chats[16384] + step, [checker])
    assert budget.fits(chats[8192], [checker])
    assert (budget.total_bytes - budget.reserve_bytes - chats[8192] - checker) > kv_bytes(big, 4096, "q8_0")


def test_budget_from_env_uses_the_llama_reserve(monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    monkeypatch.setenv("ECHE_GPU_RESERVE_GB", "4")
    budget = GpuBudget.from_env()
    assert budget.total_bytes == 24 * GIB
    assert budget.reserve_bytes == int(1.5 * GIB)
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "nope")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "-3")
    fallback = GpuBudget.from_env()
    assert fallback.total_bytes == 24 * GIB
    assert fallback.reserve_bytes == int(1.5 * GIB)


def test_plan_evictions_is_lru_and_skips_a_busy_checker():
    budget = GpuBudget(1000, 0)
    oldest = Resident("old", 100, since=1)
    middle = Resident("mid", 100, since=2)
    newest = Resident("new", 100, since=3)
    dropped = budget.plan_evictions([newest, oldest, middle], 850)
    assert [row.alias for row in dropped] == ["old", "mid"]

    checker = Resident("qwen3-vl-4b-instruct", 500, since=0, loading=True, kind="checker")
    foreign = Resident("other", 100, since=0, started_here=False)
    chat = Resident("chat", 100, since=5, started_here=True)
    busy = GpuBudget(200, 0)
    evicted = busy.plan_evictions([checker, foreign, chat], 150)
    assert checker not in evicted
    assert foreign not in evicted
    assert [row.alias for row in evicted] == ["chat"]

    inflight = Resident("qwen3-vl-4b-instruct", 500, since=0, in_flight=True, kind="checker")
    assert busy.plan_evictions([inflight], 10_000) == []


def test_mutate_serialises_threads_and_keeps_a_loading_checker():
    peak = {"n": 0, "inside": 0}
    gate = threading.Lock()
    flag = {"loading": False}
    order = []
    inside = threading.Event()

    def loader():
        with mutate():
            flag["loading"] = True
            order.append("load")
            inside.set()
            with gate:
                peak["inside"] += 1
                peak["n"] = max(peak["n"], peak["inside"])
            time.sleep(0.05)
            with gate:
                peak["inside"] -= 1

    def planner():
        assert inside.wait(2)
        with mutate():
            order.append("plan")
            with gate:
                peak["inside"] += 1
                peak["n"] = max(peak["n"], peak["inside"])
            checker = Resident(
                "qwen3-vl-4b-instruct", 10 ** 12, since=0,
                loading=flag["loading"], in_flight=flag["loading"], started_here=True,
                kind="checker",
            )
            dropped = GpuBudget(24 * GIB, int(1.5 * GIB)).plan_evictions([checker], 10 ** 12)
            assert dropped == []
            with gate:
                peak["inside"] -= 1

    threads = [threading.Thread(target=loader), threading.Thread(target=planner)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
    assert peak["n"] == 1
    assert order == ["load", "plan"]


def test_amutate_serialises_and_releases_on_cancel():
    async def scenario():
        order = []

        async def worker(name):
            async with amutate():
                order.append(name + "-in")
                await asyncio.sleep(0.02)
                order.append(name + "-out")

        await asyncio.gather(worker("a"), worker("b"))
        assert order[0].endswith("-in")
        assert order[1].endswith("-out")
        try:
            async with amutate():
                raise asyncio.CancelledError()
        except asyncio.CancelledError:
            pass

        async def again():
            async with amutate():
                order.append("after")

        await asyncio.wait_for(again(), timeout=2)
        assert order[-1] == "after"

    asyncio.run(scenario())


def test_resident_file_unknown_is_not_empty(tmp_path):
    path = tmp_path / "gpu.resident.eche.json"
    missing = read_resident_file(path, pid_alive=lambda pid: True)
    assert missing.unknown is True
    assert missing.models == ()

    path.write_text("{", encoding="utf-8")
    assert read_resident_file(path, pid_alive=lambda pid: True).unknown is True
    path.write_text("[]", encoding="utf-8")
    assert read_resident_file(path, pid_alive=lambda pid: True).unknown is True
    path.write_text('{"pid": "nope", "models": []}', encoding="utf-8")
    assert read_resident_file(path, pid_alive=lambda pid: True).unknown is True

    write_resident_file(
        path, app="eche", pid=77, updated=10,
        models=[Resident("chat", 100, since=3)],
    )
    dead = read_resident_file(path, pid_alive=lambda pid: False)
    assert dead.unknown is False
    assert dead.models == ()
    live = read_resident_file(path, pid_alive=lambda pid: pid == 77)
    assert live.unknown is False
    assert live.models[0].alias == "chat"
    assert live.models[0].nbytes == 100
    assert live.models[0].started_here is False
    text = path.read_text(encoding="utf-8")
    assert SECRET not in text


def test_acquire_release_and_inflight_only(gpu):
    assert not lock_held()
    assert inflight_count() == 0
    ticket = acquire(CHAT, "chat", 1)
    assert lock_held()
    assert inflight_count() == 1
    release(ticket)
    assert inflight_count() == 0
    assert not lock_held()
    assert not (gpu.root / "gpu.lock.json").exists()
    release(ticket)


def test_two_threads_join_and_release_from_another_thread(gpu):
    got_a = threading.Event()
    release_a = threading.Event()
    joined = threading.Event()
    tickets = {}

    def thread_a():
        tickets["a"] = acquire(CHAT, "a", 2)
        got_a.set()
        release_a.wait(3)

    def thread_b():
        assert got_a.wait(3)
        tickets["b"] = acquire(CHAT, "b", 2)
        assert inflight_count() == 2
        assert lock_held()
        release(tickets["a"])
        assert inflight_count() == 1
        assert lock_held()
        joined.set()

    first = threading.Thread(target=thread_a)
    second = threading.Thread(target=thread_b)
    first.start()
    second.start()
    assert joined.wait(3)
    release_a.set()
    first.join(timeout=3)
    second.join(timeout=3)
    release(tickets["b"])
    assert inflight_count() == 0
    assert not lock_held()


def test_hold_releases_on_prepare_ensure_and_infer(gpu):
    for phase in ("prepare", "ensure", "infer"):
        with pytest.raises(TimeoutError, match=f"mid-{phase}"):
            with hold(CHAT, phase, 1):
                raise TimeoutError(f"mid-{phase}")
        assert inflight_count() == 0
        assert not lock_held()


def test_ahold_releases_on_cancel_and_on_executor_failure(gpu):
    async def cancelled():
        try:
            async with ahold(CHAT, "m", 1):
                raise asyncio.CancelledError()
        except asyncio.CancelledError:
            pass
        assert inflight_count() == 0
        assert not lock_held()

    asyncio.run(cancelled())

    def boom():
        raise RuntimeError("executor failed")

    gpu.backend.try_lock = boom
    async def failed():
        with pytest.raises(RuntimeError, match="executor failed"):
            async with ahold(CHAT, "m", 1):
                pass
        assert inflight_count() == 0
        assert not lock_held()

    asyncio.run(failed())


def _wait_until_clear(timeout: float = 5.0) -> None:
    """Wait until a cancelled acquire has dropped its ticket. No timing race."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if inflight_count() == 0 and not lock_held():
            return
        time.sleep(0.01)
    raise AssertionError("in-flight count did not return to 0")


def test_cancel_during_a_blocked_acquire_releases(gpu):
    """Cancel while acquire is inside the worker, then let it obtain the ticket."""
    entered = threading.Event()
    allow = threading.Event()

    def blocking_try_lock():
        entered.set()
        assert allow.wait(5)
        gpu.backend.block = None
        return FakeLockBackend.try_lock(gpu.backend)

    gpu.backend.try_lock = blocking_try_lock

    async def scenario():
        task = asyncio.create_task(ahold(CHAT, "m", 5).__aenter__())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        allow.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    _wait_until_clear()


def test_cancel_before_acquire_worker_starts(gpu):
    """The queued future is cancelled before a pool thread runs acquire."""
    pool = gpu_lock._executor
    occupied = threading.Event()
    release_workers = threading.Event()
    running = {"n": 0}
    gate = threading.Lock()

    def block():
        with gate:
            running["n"] += 1
            if running["n"] >= 8:
                occupied.set()
        assert release_workers.wait(5)

    fillers = [pool.submit(block) for _ in range(8)]
    assert occupied.wait(5)
    entered = threading.Event()
    real = gpu_lock.acquire

    def watch(priority, model, wait_s):
        entered.set()
        return real(priority, model, wait_s)

    gpu_lock.acquire = watch
    try:
        async def scenario():
            task = asyncio.create_task(ahold(CHAT, "m", 5).__aenter__())
            await asyncio.sleep(0)
            assert entered.is_set() is False
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        assert entered.is_set() is False
        assert inflight_count() == 0
        assert not lock_held()
    finally:
        gpu_lock.acquire = real
        release_workers.set()
        for filler in fillers:
            filler.result(timeout=5)


def test_cancel_after_ticket_before_aenter_resumes(gpu, monkeypatch):
    """The worker already returned a ticket; __aenter__ was cancelled first."""
    import concurrent.futures

    held = {}

    class Immediate:
        def submit(self, fn, *args):
            fut = concurrent.futures.Future()
            fut.set_result(fn(*args))
            held["source"] = fut
            return fut

    def wrap(source, *, loop=None):
        loop = loop or asyncio.get_running_loop()
        af = loop.create_future()
        held["af"] = af
        return af

    monkeypatch.setattr(gpu_lock, "_executor", Immediate())
    monkeypatch.setattr(asyncio, "wrap_future", wrap)

    async def scenario():
        task = asyncio.create_task(ahold(CHAT, "m", 5).__aenter__())
        await asyncio.sleep(0)
        assert held["source"].done()
        assert inflight_count() == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    _wait_until_clear()


def test_heartbeat_starts_and_stops_and_renews_the_lease(gpu):
    install_test_hooks(heartbeat_s=0.02)
    ticket = acquire(CHAT, "chat", 1)
    assert heartbeat_running()
    other = acquire(MEDIA, "warm", 1)
    assert inflight_count() == 2
    assert heartbeat_running()
    first = _sidecar(gpu.root)["lease_until"]
    gpu.clock.advance(10)
    deadline = time.monotonic() + 2.0
    renewed = first
    while time.monotonic() < deadline:
        renewed = _sidecar(gpu.root)["lease_until"]
        if renewed > first:
            break
        time.sleep(0.01)
    assert renewed == pytest.approx(gpu.clock.now + 60, abs=0.01)
    assert renewed > first
    release(other)
    assert heartbeat_running()
    release(ticket)
    assert not heartbeat_running()
    assert inflight_count() == 0
    assert not lock_held()


def test_sidecar_priority_is_the_max_and_drops(gpu):
    chat = acquire(CHAT, "chat-model", 1)
    side = _sidecar(gpu.root)
    assert side["priority"] == CHAT
    assert side["app"] == "eche"
    assert side["model"] == "chat-model"
    safety = acquire(SAFETY, "checker", 1)
    side = _sidecar(gpu.root)
    assert side["priority"] == SAFETY
    assert side["model"] == "checker"
    release(safety)
    side = _sidecar(gpu.root)
    assert side["priority"] == CHAT
    assert side["model"] == "chat-model"
    release(chat)


def test_sidecar_has_no_secrets(gpu, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    monkeypatch.setenv("ECHE_DEBUG", "1")
    with hold(CHAT, "qwen", 1):
        text = (gpu.root / "gpu.lock.json").read_text(encoding="utf-8")
        payload = json.loads(text)
    captured = capsys.readouterr().out
    assert SECRET not in text
    assert SECRET not in captured
    assert set(payload) == {
        "pid", "exe", "app", "model", "priority", "since", "lease_until", "preempt_requested",
    }


def test_dead_pid_is_recovered_and_a_live_pid_is_not_stolen(gpu):
    gpu.backend.foreign_pid = 4242
    gpu.pids.kill(4242)
    (gpu.root / "gpu.lock.json").write_text(json.dumps({
        "pid": 4242, "exe": "old", "app": "other", "model": "old",
        "priority": 1, "since": 1, "lease_until": 1, "preempt_requested": False,
    }), encoding="utf-8")
    ticket = acquire(SAFETY, "checker", 1)
    side = _sidecar(gpu.root)
    assert side["pid"] == os.getpid()
    assert side["app"] == "eche"
    release(ticket)

    gpu.backend.foreign_pid = 77
    gpu.pids.alive.add(77)
    (gpu.root / "gpu.lock.json").write_text(json.dumps({
        "pid": 77, "exe": "live", "app": "waerhouse", "model": "hero",
        "priority": 1, "since": 1, "lease_until": gpu.clock.now - 1000,
        "preempt_requested": False,
    }), encoding="utf-8")
    with pytest.raises(GpuLockTimeout, match="gpu-lock-timeout"):
        acquire(SAFETY, "checker", 0)
    assert inflight_count() == 0
    assert not lock_held()
    left = _sidecar(gpu.root)
    assert left["pid"] == 77
    assert left["preempt_requested"] is True
    assert left["lease_until"] == gpu.clock.now - 1000


def test_equal_priority_does_not_request_preempt(gpu):
    gpu.backend.foreign_pid = 88
    gpu.pids.alive.add(88)
    (gpu.root / "gpu.lock.json").write_text(json.dumps({
        "pid": 88, "exe": "live", "app": "eche", "model": "chat",
        "priority": CHAT, "since": 1, "lease_until": 1, "preempt_requested": False,
    }), encoding="utf-8")
    with pytest.raises(GpuLockTimeout):
        acquire(CHAT, "other", 0)
    assert _sidecar(gpu.root)["preempt_requested"] is False


def test_preempt_blocks_new_chat_and_not_an_inflight_checker(gpu):
    with hold(CHAT, "chat", 1):
        path = gpu.root / "gpu.lock.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["preempt_requested"] = True
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(GpuLockTimeout, match="preempt-requested"):
            acquire(CHAT, "next", 1)
        assert inflight_count() == 1
        safety = acquire(SAFETY, "checker", 1)
        assert inflight_count() == 2
        assert yield_point() is False
        assert lock_held()
        release(safety)
        assert lock_held()
        assert yield_point() is False
    assert not lock_held()
    assert inflight_count() == 0
    assert yield_point() is True
    assert yield_point() is False


def test_env_path_override_and_default_location(tmp_path, monkeypatch):
    target = tmp_path / "custom" / "gpu.lock"
    monkeypatch.setenv("ECHE_GPU_LOCK", str(target))
    reset_for_tests()
    try:
        assert lock_file_path() == target
        clock = FakeClock()
        backend = FakeLockBackend(FakePids())
        install_test_hooks(clock=clock, pid_alive=FakePids(), backend=backend, poll=lambda _s: None)
        ticket = acquire(CHAT, "m", 1)
        assert target.parent.is_dir()
        assert (tmp_path / "custom" / "gpu.lock.json").is_file()
        release(ticket)
    finally:
        reset_for_tests()
    default = default_lock_path()
    assert default.name == "gpu.lock"
    assert "EcheGpu" in default.parts or default.parent.name == "eche-gpu"


def test_checker_lock_wait_keeps_fifteen_seconds():
    assert checker_lock_wait(40) == 25
    assert checker_lock_wait(15) == 0
    assert checker_lock_wait(10) == 0
    assert checker_lock_wait("nope") == 0


def test_real_file_backend_locks_and_unlocks(tmp_path):
    backend = FileLockBackend(tmp_path / "gpu.lock")
    assert backend.try_lock() is True
    assert backend.try_lock() is True
    epoch = backend.held_epoch()
    assert backend.same_hold(epoch)
    backend.unlock()
    assert not backend.same_hold(epoch)
    assert backend.try_lock() is True
    backend.unlock()


def _other_process_can_lock(path: Path) -> bool:
    """True when a different process can take the file lock right now."""
    code = (
        "import os, sys\n"
        "fd = os.open(sys.argv[1], os.O_RDWR)\n"
        "try:\n"
        "    if os.name == 'nt':\n"
        "        import ctypes, msvcrt\n"
        "        from ctypes import wintypes\n"
        "        kernel = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "        kernel.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]\n"
        "        kernel.LockFileEx.restype = wintypes.BOOL\n"
        "        class OVERLAPPED(ctypes.Structure):\n"
        "            _fields_ = [('Internal', ctypes.c_void_p), ('InternalHigh', ctypes.c_void_p), ('Offset', wintypes.DWORD), ('OffsetHigh', wintypes.DWORD), ('hEvent', wintypes.HANDLE)]\n"
        "        ov = OVERLAPPED()\n"
        "        ok = kernel.LockFileEx(msvcrt.get_osfhandle(fd), 0x2 | 0x1, 0, 1, 0, ctypes.byref(ov))\n"
        "        raise SystemExit(0 if ok else 1)\n"
        "    import fcntl\n"
        "    try:\n"
        "        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    except OSError:\n"
        "        raise SystemExit(1)\n"
        "    raise SystemExit(0)\n"
        "finally:\n"
        "    os.close(fd)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        timeout=15,
    )
    return completed.returncode == 0


def _sample_locked() -> tuple[int, bool]:
    with gpu_lock._state.mu:
        return len(gpu_lock._state.jobs), bool(gpu_lock._state.held)


def test_release_acquire_race_keeps_the_os_lock(tmp_path, monkeypatch):
    """Release blocks inside unlock. Acquire waits on the state lock, then keeps the OS lock.

    The main thread must not take ``_state.mu`` while unlock is gated: that
    lock is held across teardown, so a probe there deadlocks until the wait
    times out and the unlock error is swallowed.
    """
    lock_path = tmp_path / "gpu.lock"
    monkeypatch.setenv("ECHE_GPU_LOCK", str(lock_path))
    reset_for_tests()
    entered = threading.Event()
    proceed = threading.Event()
    taker_started = threading.Event()
    original = FileLockBackend.unlock
    original_path = gpu_lock.lock_file_path

    def slow_unlock(self):
        entered.set()
        proceed.wait(3)
        return original(self)

    def mark_path():
        taker_started.set()
        return original_path()

    try:
        first = acquire(CHAT, "chat", 1)
        assert inflight_count() == 1
        assert not _other_process_can_lock(lock_path)
        monkeypatch.setattr(FileLockBackend, "unlock", slow_unlock)
        monkeypatch.setattr(gpu_lock, "lock_file_path", mark_path)
        releaser = threading.Thread(target=lambda: release(first))
        releaser.start()
        assert entered.wait(3)
        caught: dict = {}

        def take():
            try:
                caught["ticket"] = acquire(SAFETY, "checker", 2)
            except BaseException as exc:
                caught["error"] = exc

        taker = threading.Thread(target=take)
        taker.start()
        assert taker_started.wait(3)
        time.sleep(0.02)
        proceed.set()
        releaser.join(timeout=3)
        taker.join(timeout=3)
        assert not releaser.is_alive()
        assert not taker.is_alive()
        assert "error" not in caught
        assert inflight_count() == 1
        count, held = _sample_locked()
        assert count == 1 and held
        backend = gpu_lock._state.backend
        assert backend is not None and backend._held
        assert not _other_process_can_lock(lock_path)
        release(caught["ticket"])
        assert inflight_count() == 0
        assert not lock_held()
        assert not backend._held
        assert _other_process_can_lock(lock_path)
    finally:
        proceed.set()
        reset_for_tests()


def test_inflight_holds_the_lock_under_stress(gpu):
    rng = random.Random(0)
    errors: list[str] = []
    stop = threading.Event()

    def worker():
        local = random.Random(rng.randrange(1_000_000))
        for _ in range(200):
            priority = local.choice((CHAT, SAFETY, MEDIA))
            ticket = acquire(priority, "m", 2)
            with gpu_lock._state.mu:
                if gpu_lock._state.jobs and not gpu.backend.held:
                    errors.append("unlocked while in flight")
                if gpu_lock._state.jobs and not gpu_lock._state.held:
                    errors.append("state dropped while in flight")
            release(ticket)
            if stop.is_set():
                return

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert inflight_count() == 0
    assert not gpu.backend.held
    assert not lock_held()


def test_sidecar_removed_before_unlock_foreign_pid_kept(gpu, monkeypatch):
    order: list[str] = []
    original_remove = gpu_lock._remove_our_sidecar
    original_unlock = gpu.backend.unlock

    def remove(path):
        order.append("remove")
        return original_remove(path)

    def unlock():
        order.append("unlock")
        return original_unlock()

    monkeypatch.setattr(gpu_lock, "_remove_our_sidecar", remove)
    monkeypatch.setattr(gpu.backend, "unlock", unlock)

    ticket = acquire(CHAT, "chat", 1)
    side_path = gpu.root / "gpu.lock.json"
    existed = {"at_unlock": None}

    def unlock_seen():
        existed["at_unlock"] = side_path.exists()
        order.append("unlock")
        return original_unlock()

    monkeypatch.setattr(gpu.backend, "unlock", unlock_seen)
    release(ticket)
    assert order == ["remove", "unlock"]
    assert existed["at_unlock"] is False
    assert not side_path.exists()

    order.clear()
    ticket = acquire(CHAT, "chat", 1)
    payload = json.loads(side_path.read_text(encoding="utf-8"))
    payload["pid"] = 424242
    side_path.write_text(json.dumps(payload), encoding="utf-8")
    release(ticket)
    assert order == ["remove", "unlock"]
    left = json.loads(side_path.read_text(encoding="utf-8"))
    assert left["pid"] == 424242


def test_atomic_writes_do_not_collide(tmp_path):
    path = tmp_path / "gpu.lock.json"
    errors: list[BaseException] = []

    def writer(n: int):
        try:
            for i in range(400):
                _atomic_write_text(path, json.dumps({"writer": n, "i": i}))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    json.loads(path.read_text(encoding="utf-8"))
    assert list(tmp_path.glob("*.tmp")) == []


def test_heartbeat_survives_sidecar_oserror(gpu, monkeypatch):
    install_test_hooks(heartbeat_s=0.02)
    from core.runtime import residency as residency_mod

    real = residency_mod._atomic_write_text
    seen = {"n": 0, "fail": 3}
    renewed = threading.Event()

    def flaky(path, text):
        if not str(path).endswith("gpu.lock.json"):
            return real(path, text)
        seen["n"] += 1
        if seen["n"] == 1:
            return real(path, text)
        if seen["fail"] > 0:
            seen["fail"] -= 1
            gpu.clock.advance(5)
            raise OSError("busy")
        renewed.set()
        return real(path, text)

    monkeypatch.setattr(residency_mod, "_atomic_write_text", flaky)
    ticket = acquire(CHAT, "chat", 1)
    assert renewed.wait(2)
    assert heartbeat_running()
    assert inflight_count() == 1
    assert lock_held()
    side = _sidecar(gpu.root)
    assert side["lease_until"] == pytest.approx(gpu.clock.now + 60, abs=0.01)
    release(ticket)
    assert inflight_count() == 0
    assert not lock_held()


def test_preempt_oserror_does_not_fail_acquire(gpu, monkeypatch):
    from core.runtime import residency as residency_mod

    def boom(path, text):
        raise OSError("busy")

    monkeypatch.setattr(residency_mod, "_atomic_write_text", boom)
    gpu.backend.foreign_pid = 77
    gpu.pids.alive.add(77)
    (gpu.root / "gpu.lock.json").write_text(json.dumps({
        "pid": 77, "exe": "live", "app": "waerhouse", "model": "hero",
        "priority": 1, "since": 1, "lease_until": 1, "preempt_requested": False,
    }), encoding="utf-8")
    with pytest.raises(GpuLockTimeout, match="gpu-lock-timeout"):
        acquire(SAFETY, "checker", 0)
    assert inflight_count() == 0
    assert json.loads((gpu.root / "gpu.lock.json").read_text(encoding="utf-8"))["pid"] == 77


def test_amutate_many_waiters_and_cancel_do_not_deadlock():
    async def scenario():
        release_holder = asyncio.Event()
        started = asyncio.Event()

        async def holder():
            async with amutate():
                started.set()
                await release_holder.wait()

        hold_task = asyncio.create_task(holder())
        await asyncio.wait_for(started.wait(), timeout=2)
        results: list[int] = []

        async def waiter(number: int):
            async with amutate():
                results.append(number)

        tasks = [asyncio.create_task(waiter(i)) for i in range(12)]
        await asyncio.sleep(0.05)
        for task in tasks[:3]:
            task.cancel()
        release_holder.set()
        done, pending = await asyncio.wait(tasks, timeout=5)
        assert pending == set()
        for task in tasks[:3]:
            assert task.cancelled()
        for task in tasks[3:]:
            assert task in done and not task.cancelled() and task.exception() is None
        await asyncio.wait_for(hold_task, timeout=2)

        async def again():
            async with amutate():
                results.append(99)

        await asyncio.wait_for(again(), timeout=2)
        assert 99 in results
        assert len(results) >= 10

    asyncio.run(scenario())


def test_mutate_and_amutate_exclude_each_other():
    async def scenario():
        thread_in = threading.Event()
        release_thread = threading.Event()

        def thread_body():
            with mutate():
                thread_in.set()
                release_thread.wait(3)

        worker = threading.Thread(target=thread_body)
        worker.start()
        assert thread_in.wait(2)
        entered = asyncio.Event()

        async def task_body():
            async with amutate():
                entered.set()

        job = asyncio.create_task(task_body())
        await asyncio.sleep(0.05)
        assert not job.done()
        release_thread.set()
        await asyncio.wait_for(job, timeout=3)
        assert entered.is_set()
        worker.join(timeout=3)

        task_holds = asyncio.Event()
        release_task = asyncio.Event()
        thread_done = threading.Event()

        async def hold_task():
            async with amutate():
                task_holds.set()
                await release_task.wait()

        holder = asyncio.create_task(hold_task())
        await asyncio.wait_for(task_holds.wait(), timeout=2)

        def other():
            with mutate():
                thread_done.set()

        second = threading.Thread(target=other)
        second.start()
        await asyncio.sleep(0.05)
        assert not thread_done.is_set()
        release_task.set()
        await asyncio.wait_for(holder, timeout=2)
        assert thread_done.wait(3)
        second.join(timeout=3)

    asyncio.run(scenario())


def test_fits_none_fails_closed_and_empty_list_does_not():
    budget = GpuBudget(1000, 0)
    assert budget.fits(10, None) is False
    assert budget.fits(10, []) is True
    assert budget.fits(1001, []) is False
    unknown = residency_view(True, ())
    known = residency_view(False, (Resident("a", 50, started_here=False),))
    assert budget.fits_view(10, [], unknown) is False
    assert budget.fits_view(10, [20], known) is True
    assert budget.fits_view(1000, [20], known) is False
    poisoned = residency_view(True, (Resident("a", 1, started_here=False),))
    assert budget.fits_view(1, [], poisoned) is False
    assert budget.plan_evictions(None, 10) == []
    assert budget.fits(10, None) is False
    chat = Resident("chat", 100, since=1)
    assert [row.alias for row in budget.plan_evictions([chat], 950)] == ["chat"]


def residency_view(unknown: bool, models: tuple):
    from core.runtime.residency import ResidentView
    return ResidentView(unknown, models)


def _resident_payload(app: str, pid: int, alias: str, nbytes: int) -> dict:
    return {
        "app": app,
        "pid": pid,
        "models": [{"alias": alias, "bytes": nbytes, "since": 1.0}],
        "updated": 1.0,
    }


def test_per_app_resident_union(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_LOCK", str(tmp_path / "gpu.lock"))
    reset_for_tests()
    try:
        eche = resident_json_path("eche")
        house = resident_json_path("waerhouse")
        assert eche.name == "gpu.resident.eche.json"
        assert house.name == "gpu.resident.waerhouse.json"
        assert eche.parent == house.parent
        for bad in ("../x", "A", "", "Eche", "has space", "a" * 33):
            with pytest.raises(ValueError):
                resident_json_path(bad)

        write_resident_file(
            eche, app="eche", pid=10, updated=1,
            models=[Resident("checker", 100, since=1)],
        )
        write_resident_file(
            house, app="waerhouse", pid=11, updated=2,
            models=[Resident("hero", 200, since=2)],
        )
        eche_before = eche.read_text(encoding="utf-8")
        write_resident_file(
            house, app="waerhouse", pid=11, updated=3,
            models=[Resident("hero", 250, since=3)],
        )
        assert eche.read_text(encoding="utf-8") == eche_before
        assert SECRET not in eche.read_text(encoding="utf-8")
        assert SECRET not in house.read_text(encoding="utf-8")
        assert set(json.loads(eche.read_text(encoding="utf-8"))) == {"app", "pid", "models", "updated"}

        alive = lambda pid: pid in {10, 11}
        both = read_all_resident_files([eche, house], pid_alive=alive)
        assert both.unknown is False
        assert {row.alias for row in both.models} == {"checker", "hero"}
        dropped = read_all_resident_files([eche, house], pid_alive=alive, exclude_app="eche")
        assert [row.alias for row in dropped.models] == ["hero"]

        dead_path = tmp_path / "gpu.resident.other.json"
        dead_path.write_text(json.dumps(_resident_payload("other", 99, "gone", 5)), encoding="utf-8")
        known = read_all_resident_files([eche, dead_path], pid_alive=lambda pid: pid == 10)
        assert known.unknown is False
        assert [row.alias for row in known.models] == ["checker"]

        bad = tmp_path / "gpu.resident.bad.json"
        bad.write_text("{", encoding="utf-8")
        mixed = read_all_resident_files([eche, bad], pid_alive=lambda pid: True)
        assert mixed.unknown is True
        assert [row.alias for row in mixed.models] == ["checker"]

        empty = tmp_path / "gpu.resident.empty.json"
        empty.write_text("", encoding="utf-8")
        unread = tmp_path / "gpu.resident.locked.json"
        unread.write_text(json.dumps(_resident_payload("locked", 11, "x", 1)), encoding="utf-8")
        real_open = open

        def deny(file, *args, **kwargs):
            if os.path.basename(os.fspath(file)) == "gpu.resident.locked.json":
                raise OSError("denied")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", deny)
        unreadable = read_all_resident_files([eche, unread], pid_alive=lambda pid: True)
        assert unreadable.unknown is True
        monkeypatch.setattr("builtins.open", real_open)

        wrong = tmp_path / "gpu.resident.wrong.json"
        wrong.write_text(json.dumps({"pid": 10, "models": "nope"}), encoding="utf-8")
        negative = tmp_path / "gpu.resident.neg.json"
        negative.write_text(json.dumps({
            "pid": 10, "app": "neg",
            "models": [{"alias": "a", "bytes": -1}],
        }), encoding="utf-8")
        missing_pid = tmp_path / "gpu.resident.nopid.json"
        missing_pid.write_text(json.dumps({"app": "nopid", "models": []}), encoding="utf-8")
        for path in (empty, wrong, negative, missing_pid):
            view = read_all_resident_files([eche, path], pid_alive=lambda pid: True)
            assert view.unknown is True
            assert [row.alias for row in view.models] == ["checker"]

        def explode(pid):
            raise RuntimeError("pid check failed")

        raised = read_all_resident_files([eche], pid_alive=explode)
        assert raised.unknown is True

        absent = tmp_path / "gpu.resident.missing.json"
        only = read_all_resident_files([eche, absent], pid_alive=lambda pid: pid == 10)
        assert only.unknown is False
        assert [row.alias for row in only.models] == ["checker"]
        assert read_all_resident_files([], pid_alive=lambda pid: True) == residency_view(False, ())
        assert read_resident_file(absent, pid_alive=lambda pid: True).unknown is True

        leftover = tmp_path / "gpu.resident.eche.json.1.2.abcd.tmp"
        leftover.write_text(json.dumps(_resident_payload("eche", 10, "tmp-model", 9)), encoding="utf-8")
        listed = resident_json_paths()
        assert leftover not in listed
        assert eche in listed and house in listed
        ignored = read_all_resident_files([eche, leftover], pid_alive=lambda pid: pid == 10)
        assert [row.alias for row in ignored.models] == ["checker"]

        def listing(_path):
            raise OSError("listing failed")

        monkeypatch.setattr(os, "listdir", listing)
        broken = read_resident_directory(pid_alive=lambda pid: True)
        assert broken.unknown is True
        assert broken.models == ()
    finally:
        reset_for_tests()
