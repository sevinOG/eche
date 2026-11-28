"""PR B1: checker contract, catalog pins, residency math, GPU file lock."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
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
    read_header,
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
    # Exact bytes at 16384 land about 19 MiB under the 22.5 GiB ceiling, so
    # fits() is true. The published "does not fit" used rounded GiB figures
    # and does not match this formula. The next 32 MiB does not fit.
    assert budget.fits(chats[16384], [checker])
    margin = budget.total_bytes - budget.reserve_bytes - chats[16384] - checker
    assert 0 < margin < 32 * 1024 * 1024
    assert not budget.fits(chats[16384] + margin + 1, [checker])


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
    path = tmp_path / "gpu.resident.json"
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


def test_cancel_during_a_blocked_acquire_releases(gpu):
    gpu.backend.block = threading.Event()

    async def scenario():
        task = asyncio.create_task(ahold(CHAT, "m", 2).__aenter__())
        await asyncio.sleep(0.05)
        task.cancel()
        gpu.backend.block.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(50):
            if inflight_count() == 0 and not lock_held():
                return
            await asyncio.sleep(0.02)
        raise AssertionError("in-flight count did not return to 0")

    asyncio.run(scenario())


def test_heartbeat_starts_and_stops_and_renews_the_lease(gpu):
    install_test_hooks(heartbeat_s=0.02)
    ticket = acquire(CHAT, "chat", 1)
    assert heartbeat_running()
    other = acquire(MEDIA, "warm", 1)
    assert inflight_count() == 2
    assert heartbeat_running()
    first = _sidecar(gpu.root)["lease_until"]
    gpu.clock.advance(10)
    time.sleep(0.08)
    renewed = _sidecar(gpu.root)["lease_until"]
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
    backend.unlock()
    assert backend.try_lock() is True
    backend.unlock()
