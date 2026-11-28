"""llama.cpp checker runtime, managed servers, and the chat client. No GPU and no network."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from core.gpu_lock import (
    MEDIA,
    SAFETY,
    acquire,
    inflight_count,
    install_test_hooks,
    lock_held,
    release,
    reset_for_tests as reset_lock,
    sidecar_path,
    yield_point,
)
from core.runtime import chat_client, checker_catalog, checker_runtime, config, gguf, server
from core.runtime.chat_client import ChatError, ChatHandle, assert_loopback
from core.runtime.checker import CheckerUnavailable, CheckerUnsafe, get_checker_runtime, set_checker_runtime
from core.runtime.checker_catalog import ALIAS, MMPROJ_NAME, WEIGHTS_NAME
from core.runtime.checker_runtime import LlamaCheckerRuntime, idle_minutes, install_default
from core.runtime.config import ServerFlags
from core.runtime.lockguard import LockPathChanged, pinned_lock_path, reset_for_tests as reset_pin
from core.runtime.residency import (
    CHECKER_CTX,
    CHECKER_KV,
    GIB,
    GpuBudget,
    ResidentView,
    footprint,
    mutate,
)
from core.runtime.server import Launch, parse_offload
from tests.runtime_fakes import FakeClock, FakeLockBackend, FakePids, ScriptedHTTP, ScriptedPopen

ROOT = Path(__file__).resolve().parents[1]
OK = (
    "load_tensors: offloading 36 repeating layers to GPU\n"
    "load_tensors: offloading output layer to GPU\n"
    "load_tensors: offloaded 37/37 layers to GPU\n"
)
WORDINGS = (
    "load_tensors: offloaded 37/37 layers to GPU",
    "llama_model_load: offloaded 37/37 layers to GPU",
    "llm_load_tensors: offloaded 37/37 layers to GPU",
)


class ManualScheduler:
    def __init__(self, clock):
        self.clock = clock
        self.jobs = []

    def call_later(self, delay, fn):
        self.jobs = [(self.clock() + float(delay), fn)]

    def cancel(self):
        self.jobs.clear()

    def run_due(self):
        now = self.clock()
        due = [fn for at, fn in self.jobs if at <= now]
        self.jobs = [(at, fn) for at, fn in self.jobs if at > now]
        for fn in due:
            fn()


def _flags(**overrides):
    fields = dict(fa=False, fa_value=False, ctk=False, ctv=False, jinja=True, no_webui=True, reasoning=True)
    fields.update(overrides)
    return ServerFlags(**fields)


@pytest.fixture
def box(tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    lock = tmp_path / "gpu" / "gpu.lock"
    monkeypatch.setenv("ECHE_USER_ROOT", str(user))
    monkeypatch.setenv("ECHE_GPU_LOCK", str(lock))
    monkeypatch.setenv("ECHE_DEBUG", "1")
    monkeypatch.delenv("ECHE_CHECKER_IDLE_MIN", raising=False)
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    reset_lock()
    reset_pin()
    set_checker_runtime(None)
    clock = FakeClock()
    pids = FakePids()
    backend = FakeLockBackend(pids)

    def poll(seconds):
        clock.advance(seconds if seconds > 0 else 0.05)

    install_test_hooks(clock=clock, pid_alive=pids, backend=backend, poll=poll)
    state = {"jump": 1.0}

    def sleep(seconds):
        clock.advance(state["jump"])

    builds = tmp_path / "builds"
    exe = builds / "b12628-vulkan" / "llama-server.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"not-a-real-server")
    popen = ScriptedPopen()
    http = ScriptedHTTP()
    ports = {"n": 20000}

    def bind_port():
        ports["n"] += 1
        return ports["n"]

    manager = server.ServerManager(
        popen=popen,
        http_get=http,
        clock=clock,
        sleep=sleep,
        bind_port=bind_port,
        log_path=user / "logs" / "llama-server.log",
    )
    scheduler = ManualScheduler(clock)
    runtime = LlamaCheckerRuntime(manager, search_dirs=[builds], clock=clock, sleep=sleep, scheduler=scheduler)
    monkeypatch.setattr(checker_runtime, "verify_files", lambda folder: [])
    monkeypatch.setattr(config, "probe_flags", lambda path: _flags())
    holder = type("Box", (), {})()
    holder.user = user
    holder.lock = lock
    holder.clock = clock
    holder.pids = pids
    holder.backend = backend
    holder.jump = state
    holder.exe = exe
    holder.builds = builds
    holder.popen = popen
    holder.http = http
    holder.manager = manager
    holder.scheduler = scheduler
    holder.runtime = runtime
    holder.monkeypatch = monkeypatch
    try:
        yield holder
    finally:
        server.reset_for_tests()
        set_checker_runtime(None)
        reset_pin()
        reset_lock()
        config.clear_help_cache()


def _key(argv):
    return argv[argv.index("--api-key") + 1]


def _hidden(key, *parts):
    blob = "\n".join(str(part) for part in parts)
    assert key not in blob
    assert key not in repr(parts)


def _surfaces(box, captured, endpoint=None, exc=None):
    log_path = box.user / "logs" / "llama-server.log"
    log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    parts = [
        captured.out,
        captured.err,
        log,
        repr(box.manager),
        str(box.manager),
        json.dumps(box.manager.diagnostics()),
        json.dumps(box.manager.audit),
    ]
    for item in box.manager._servers.values():
        parts.append(repr(item))
        parts.append(str(item))
    if endpoint is not None:
        parts.append(repr(endpoint))
        parts.append(str(endpoint))
    if exc is not None:
        parts.append(str(exc))
        parts.append(repr(exc))
    return parts


def _argv_flags(argv):
    text = " ".join(argv)
    assert "--host" in argv and argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "0.0.0.0" not in text
    assert "--no-mmap" in argv
    assert argv[argv.index("-c") + 1] == "4096"
    assert "--mmproj" in argv
    assert argv[argv.index("--alias") + 1] == ALIAS
    assert argv[argv.index("-ngl") + 1] == "99"
    assert argv[argv.index("--parallel") + 1] == "1"
    assert "--api-key" in argv
    port = int(argv[argv.index("--port") + 1])
    assert port not in (11434, 8090)
    assert "--no-kv-offload" not in argv
    assert "--no-mmproj-offload" not in argv
    assert "-fa" not in argv
    assert WEIGHTS_NAME in text
    assert MMPROJ_NAME in text
    return port


def test_checker_argv_health_offload_and_hidden_key(box, capsys):
    endpoint = box.runtime.ensure(timeout_s=30)
    argv = box.popen.calls[0]
    port = _argv_flags(argv)
    key = _key(argv)
    assert endpoint.api_key == key
    assert endpoint.host == "127.0.0.1"
    assert endpoint.port == port
    assert endpoint.alias == ALIAS
    assert urlsplit(endpoint.chat_url).hostname == "127.0.0.1"
    assert box.http.calls[0][1]["Authorization"] == f"Bearer {key}"
    assert box.runtime.health() is True
    assert box.runtime.inflight() == 1
    assert inflight_count() == 1
    side = json.loads(sidecar_path(box.lock).read_text(encoding="utf-8"))
    assert side["priority"] == SAFETY
    assert side["model"] == ALIAS
    box.runtime.release_call()
    assert box.runtime.inflight() == 0
    assert inflight_count() == 0
    assert lock_held() is False
    first = endpoint
    box.runtime.stop("swap")
    endpoint = box.runtime.ensure(timeout_s=30)
    second = _key(box.popen.calls[1])
    assert second != key
    box.runtime.release_call()
    captured = capsys.readouterr()
    _hidden(key, *_surfaces(box, captured, first))
    _hidden(second, *_surfaces(box, captured, endpoint))


def test_offload_wordings_pass_and_partial_stops(box, capsys):
    for line in WORDINGS:
        box.popen.add(stdout=(line + "\n").encode())
        endpoint = box.runtime.ensure(timeout_s=30)
        key = _key(box.popen.calls[-1])
        box.runtime.release_call()
        box.runtime.stop("next")
        _hidden(key, *_surfaces(box, capsys.readouterr(), endpoint))
    failures = [
        b"offloaded 36/37 layers to GPU\n",
        b"offloaded 37/37 layers to GPU\nassigned to CPU\n",
        b"hello\n",
        b"offloaded layers maybe\n",
    ]
    for blob in failures:
        box.popen.add(stdout=blob)
        with pytest.raises(CheckerUnsafe, match="checker-partial-offload") as caught:
            box.runtime.ensure(timeout_s=30)
        assert box.runtime.inflight() == 0
        assert inflight_count() == 0
        assert lock_held() is False
        assert box.popen.procs[-1].terminated or box.popen.procs[-1].returncode is not None
        key = _key(box.popen.calls[-1])
        _hidden(key, *_surfaces(box, capsys.readouterr(), exc=caught.value))


def test_cpu_buffer_text_is_not_a_cpu_offload(box):
    box.popen.add(stdout=b"load_tensors: offloaded 37/37 layers to GPU\nCPU_Mapped model buffer size = 1\n")
    endpoint = box.runtime.ensure(timeout_s=30)
    assert endpoint.port not in (11434, 8090)
    box.runtime.release_call()


def test_health_failures_release_the_lock(box, capsys):
    box.http.script.append(500)
    with pytest.raises(CheckerUnsafe, match="checker-health") as caught:
        box.runtime.ensure(timeout_s=30)
    assert box.popen.procs[-1].terminated
    assert inflight_count() == 0 and box.runtime.inflight() == 0
    key = _key(box.popen.calls[-1])
    _hidden(key, *_surfaces(box, capsys.readouterr(), exc=caught.value))

    box.jump["jump"] = 1000
    box.http.sticky = TimeoutError("slow")
    with pytest.raises(CheckerUnsafe, match="checker-health"):
        box.runtime.ensure(timeout_s=30)
    assert inflight_count() == 0
    assert box.popen.procs[-1].terminated
    box.http.sticky = None
    box.jump["jump"] = 1

    box.popen.add(alive=False)
    with pytest.raises(CheckerUnavailable, match="llama-server failed to start"):
        box.runtime.ensure(timeout_s=30)
    assert inflight_count() == 0
    assert box.runtime.inflight() == 0


def test_exception_mid_ensure_and_early_context_exit(box):
    def boom(*args, **kwargs):
        raise RuntimeError("mid-ensure")

    original = box.manager.launch_locked
    box.monkeypatch.setattr(box.manager, "launch_locked", boom)
    with pytest.raises(CheckerUnsafe):
        box.runtime.ensure(timeout_s=30)
    assert inflight_count() == 0
    assert box.runtime.inflight() == 0
    box.monkeypatch.setattr(box.manager, "launch_locked", original)
    with box.runtime.checker_call(30) as endpoint:
        assert endpoint.host == "127.0.0.1"
        assert box.runtime.inflight() == 1
        assert lock_held() is True
    assert box.runtime.inflight() == 0
    assert lock_held() is False
    assert box.manager.live(ALIAS) is not None
    with pytest.raises(RuntimeError, match="caller"):
        with box.runtime.checker_call(30):
            raise RuntimeError("caller")
    assert box.runtime.inflight() == 0
    assert inflight_count() == 0


def test_verification_and_missing_exe_never_download(box, monkeypatch):
    monkeypatch.setattr(checker_runtime, "verify_files", checker_catalog.verify_files)

    def explode(*args, **kwargs):
        raise AssertionError("download attempted")

    monkeypatch.setattr("requests.get", explode)
    monkeypatch.setattr("requests.post", explode)
    monkeypatch.setattr("urllib.request.urlopen", explode)
    with pytest.raises(CheckerUnavailable, match="model missing"):
        box.runtime.ensure(timeout_s=30)
    folder = checker_catalog.checker_dir()
    folder.mkdir(parents=True)
    blob = b"weights"
    digest = __import__("hashlib").sha256(blob).hexdigest()
    monkeypatch.setattr(checker_catalog, "WEIGHTS_BYTES", len(blob))
    monkeypatch.setattr(checker_catalog, "WEIGHTS_SHA256", digest)
    monkeypatch.setattr(checker_catalog, "MMPROJ_BYTES", len(blob))
    monkeypatch.setattr(checker_catalog, "MMPROJ_SHA256", digest)
    (folder / WEIGHTS_NAME).write_bytes(blob)
    with pytest.raises(CheckerUnavailable, match="model missing"):
        box.runtime.ensure(timeout_s=30)
    (folder / MMPROJ_NAME).write_bytes(blob)
    monkeypatch.setattr(checker_catalog, "WEIGHTS_SHA256", "a" * 64)
    with pytest.raises(CheckerUnsafe, match="checker-model-mismatch"):
        box.runtime.ensure(timeout_s=30)
    monkeypatch.setattr(checker_catalog, "WEIGHTS_BYTES", len(blob) + 5)
    monkeypatch.setattr(checker_catalog, "WEIGHTS_SHA256", __import__("hashlib").sha256(blob).hexdigest())
    with pytest.raises(CheckerUnsafe, match="checker-model-mismatch"):
        box.runtime.ensure(timeout_s=30)
    monkeypatch.setattr(checker_runtime, "verify_files", lambda folder: [])
    box.runtime.search_dirs = [box.user / "empty-builds"]
    with pytest.raises(CheckerUnavailable, match="llama-server not found"):
        box.runtime.ensure(timeout_s=30)
    assert box.popen.calls == []


def test_vram_evicts_idle_chat_and_fails_closed(box):
    def plant(alias, nbytes, calls=0, loading=False):
        with mutate():
            launched, status = box.manager.launch_locked(Launch(
                alias=alias,
                kind="chat",
                exe=str(box.exe),
                model=str(box.user / "chat.gguf"),
                nbytes=nbytes,
                deadline=box.clock() + 30,
            ))
            assert status == "ok"
            launched.calls = calls
            launched.loading = loading
            launched.nbytes = nbytes
            box.manager.publish_locked()
            return launched

    idle = plant("chat-idle", 10**12)
    endpoint = box.runtime.ensure(timeout_s=30)
    assert endpoint.alias == ALIAS
    assert idle.proc.terminated
    assert box.manager.live(ALIAS) is not None
    box.runtime.release_call()
    box.runtime.stop("clear")

    busy = plant("chat-busy", 10**12, calls=1)
    box.jump["jump"] = 1000
    with pytest.raises(CheckerUnsafe, match="checker-unfit"):
        box.runtime.ensure(timeout_s=30)
    assert busy.proc.terminated is False
    assert inflight_count() == 0
    box.jump["jump"] = 1
    box.manager.stop_locked("chat-busy", "clear")

    loading = plant("chat-loading", 10**12, loading=True)
    box.jump["jump"] = 1000
    with pytest.raises(CheckerUnsafe, match="checker-unfit"):
        box.runtime.ensure(timeout_s=30)
    assert loading.proc.terminated is False
    box.jump["jump"] = 1
    loading.loading = False
    box.manager.stop_locked("chat-loading", "clear")

    box.pids.alive.add(5151)
    box.lock.parent.mkdir(parents=True, exist_ok=True)
    (box.lock.parent / "gpu.resident.other.json").write_text(
        json.dumps({
            "app": "other",
            "pid": 5151,
            "models": [{"alias": "foreign", "bytes": 10**12, "since": 1}],
            "updated": 1,
        }),
        encoding="utf-8",
    )
    before = len(box.popen.calls)
    with pytest.raises(CheckerUnsafe, match="checker-unfit"):
        box.runtime.ensure(timeout_s=30)
    assert len(box.popen.calls) == before
    (box.lock.parent / "gpu.resident.other.json").write_text("{", encoding="utf-8")
    with pytest.raises(CheckerUnsafe, match="checker-unfit"):
        box.runtime.ensure(timeout_s=30)
    (box.lock.parent / "gpu.resident.other.json").unlink()
    both = plant("chat-small", 1_000_000)
    endpoint = box.runtime.ensure(timeout_s=30)
    assert endpoint.port > 0
    assert both.proc.terminated is False
    payload = json.loads((box.lock.parent / "gpu.resident.eche.json").read_text(encoding="utf-8"))
    aliases = {row["alias"] for row in payload["models"]}
    assert ALIAS in aliases and "chat-small" in aliases
    assert payload["app"] == "eche"
    box.runtime.release_call()


def test_27b_chat_and_checker_fit_the_default_budget(monkeypatch):
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    big = {
        "general.architecture": "qwen3",
        "qwen3.block_count": 65,
        "qwen3.attention.head_count": 40,
        "qwen3.attention.head_count_kv": 4,
        "qwen3.attention.key_length": 256,
        "qwen3.attention.value_length": 256,
        "qwen3.embedding_length": 5120,
    }
    weights = 16_810_714_496
    budget = GpuBudget.from_env()
    checker = footprint(
        checker_catalog.WEIGHTS_BYTES,
        checker_catalog.MMPROJ_BYTES,
        CHECKER_CTX,
        CHECKER_KV,
        checker_catalog.pinned_header(),
    )
    view = ResidentView(False, ())
    for ctx in (4096, 8192):
        chat = footprint(weights, 0, ctx, "q8_0", big)
        assert budget.fits_view(checker, [chat], view)
        assert budget.fits_view(chat, [checker], view)


def test_lock_timeout_and_path_change(box):
    box.pids.alive.add(77)
    box.backend.foreign_pid = 77
    with pytest.raises(CheckerUnsafe, match="gpu-lock-timeout"):
        box.runtime.ensure(timeout_s=16)
    assert inflight_count() == 0
    assert box.popen.calls == []
    box.backend.foreign_pid = None
    before = len(box.backend.calls)
    pinned_lock_path()
    box.monkeypatch.setenv("ECHE_GPU_LOCK", str(box.lock.parent.parent / "other" / "gpu.lock"))
    with pytest.raises(CheckerUnsafe, match="gpu-lock-path-changed"):
        box.runtime.ensure(timeout_s=30)
    assert len(box.backend.calls) == before
    assert box.popen.calls == []
    assert inflight_count() == 0


def test_ensure_and_chat_prepare_do_not_deadlock_or_double_load(box):
    async def scenario():
        handle = ChatHandle(
            box.manager,
            "qwen3-8b",
            str(box.exe),
            str(box.user / "Qwen3-8B-Q4_K_M.gguf"),
            nbytes=1_000_000,
        )

        async def checker():
            return await asyncio.to_thread(box.runtime.ensure, timeout_s=30)

        endpoint, launched = await asyncio.wait_for(asyncio.gather(checker(), handle.aprepare()), timeout=5)
        return endpoint, launched

    endpoint, launched = asyncio.run(scenario())
    aliases = [call[call.index("--alias") + 1] for call in box.popen.calls]
    assert aliases.count(ALIAS) == 1
    assert aliases.count("qwen3-8b") == 1
    assert endpoint.alias == ALIAS
    assert launched.alias == "qwen3-8b"
    box.runtime.release_call()


def test_idle_park_and_warm_reuse(box, monkeypatch):
    assert idle_minutes() == 3
    monkeypatch.setenv("ECHE_CHECKER_IDLE_MIN", "nope")
    assert idle_minutes() == 3
    monkeypatch.setenv("ECHE_CHECKER_IDLE_MIN", "1")
    assert idle_minutes() == 2
    monkeypatch.setenv("ECHE_CHECKER_IDLE_MIN", "9")
    assert idle_minutes() == 5
    monkeypatch.setenv("ECHE_CHECKER_IDLE_MIN", "2")
    box.runtime.ensure(timeout_s=30)
    box.runtime.release_call()
    first = len(box.popen.calls)
    box.runtime.ensure(timeout_s=30)
    assert len(box.popen.calls) == first
    box.clock.advance(120)
    box.scheduler.run_due()
    assert box.manager.live(ALIAS) is not None
    box.runtime.release_call()
    box.clock.advance(119)
    box.scheduler.run_due()
    assert box.manager.live(ALIAS) is not None
    box.clock.advance(2)
    box.scheduler.run_due()
    assert box.manager.live(ALIAS) is None

    monkeypatch.setenv("ECHE_CHECKER_IDLE_MIN", "2")
    box.runtime.ensure(timeout_s=30)
    box.runtime.release_call()
    box.runtime.ensure(timeout_s=30)
    box.clock.advance(121)
    box.scheduler.run_due()
    assert box.manager.live(ALIAS) is not None
    box.runtime.release_call()


def test_external_servers_and_runtime_url_are_untouched(box, monkeypatch):
    from tests.runtime_fakes import FakeLlamaProcess

    foreign = FakeLlamaProcess(alive=True)
    monkeypatch.setenv("ECHE_RUNTIME_URL", "http://10.1.2.3:9/v1")
    box.runtime.ensure(timeout_s=30)
    urls = [call[0] for call in box.http.calls]
    assert all(urlsplit(url).hostname == "127.0.0.1" for url in urls)
    assert all(":9/" not in url for url in urls)
    box.runtime.release_call()
    box.runtime.stop("once")
    box.runtime.stop("twice")
    assert box.manager.live(ALIAS) is None
    server._stop_ours()
    assert foreign.terminated is False
    assert foreign.killed is False
    text = Path(checker_runtime.__file__).read_text(encoding="utf-8")
    assert "ECHE_RUNTIME_URL" not in text
    assert "discover(" not in text

    def boom(*args, **kwargs):
        raise AssertionError("discovery used")

    monkeypatch.setattr(gguf, "discover", boom)
    box.runtime.ensure(timeout_s=30)
    box.runtime.release_call()


def test_chat_ctx_flag_retry_and_loopback_post(box, capsys, monkeypatch):
    monkeypatch.setattr(config, "chat_ctx", lambda: 3000)
    monkeypatch.setattr(config, "probe_flags", lambda path: _flags(fa=True, ctk=True, ctv=True))
    box.popen.add(alive=False, stdout=b"failed to start\n")
    handle = ChatHandle(
        box.manager,
        "qwen3-8b",
        str(box.exe),
        str(box.user / "Qwen3-8B-Q4_K_M.gguf"),
        nbytes=1000,
        http_post=lambda url, headers, payload, timeout: box.__dict__.setdefault("post", []).append((url, headers, payload, timeout)) or {"status": 200},
    )
    with mutate():
        launched = handle._prepare_locked(box.clock() + 30)
        box.manager.publish_locked()
    assert [call[call.index("-c") + 1] for call in box.popen.calls] == ["3000", "3000"]
    retried = box.popen.calls[1]
    assert retried[retried.index("-fa") + 1] == "auto"
    assert retried[retried.index("-ctk") + 1] == "f16"
    assert retried[retried.index("-ctv") + 1] == "f16"
    assert "--no-mmap" not in retried
    captured = capsys.readouterr()
    log_path = box.user / "logs" / "llama-server.log"
    log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    assert "llama-server-retry" in captured.out
    key = _key(retried)
    first_key = _key(box.popen.calls[0])
    assert key not in captured.out and key not in log
    assert first_key not in captured.out and first_key not in log
    seen = {}

    def post(url, headers, payload, timeout):
        seen["url"] = url
        seen["headers"] = headers
        seen["payload"] = payload
        seen["timeout"] = timeout
        seen["held"] = lock_held()
        return {"status": 200}

    handle.http_post = post
    handle.complete([{"role": "user", "content": "hello from the test"}])
    assert seen["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["headers"]["Authorization"] == f"Bearer {launched.api_key}"
    assert urlsplit(seen["url"]).hostname == "127.0.0.1"
    assert seen["timeout"] == 60
    assert seen["held"] is True
    assert lock_held() is False
    assert launched.calls == 0
    with pytest.raises(ChatError):
        assert_loopback("http://10.0.0.8/v1/chat/completions")
    later = capsys.readouterr().out
    log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    assert "hello from the test" not in later and "hello from the test" not in log
    assert launched.api_key not in later and launched.api_key not in log


def test_idle_checker_stops_for_chat_and_inflight_checker_does_not(box):
    box.runtime.ensure(timeout_s=30)
    with mutate():
        assert box.manager.stop_idle_checker_locked() is False
    assert box.manager.live(ALIAS) is not None
    ticket = acquire(MEDIA, "clip", 0)
    assert box.manager.live(ALIAS) is not None
    assert yield_point() is False
    release(ticket)
    box.runtime.release_call()
    with mutate():
        assert box.manager.stop_idle_checker_locked() is True
    assert box.manager.live(ALIAS) is None


def test_one_server_per_chat_model(box):
    first = ChatHandle(box.manager, "alpha", str(box.exe), str(box.user / "a.gguf"), nbytes=1000)
    second = ChatHandle(box.manager, "beta", str(box.exe), str(box.user / "b.gguf"), nbytes=1000)
    with mutate():
        left = first._prepare_locked(box.clock() + 30)
        right = second._prepare_locked(box.clock() + 30)
        box.manager.publish_locked()
    assert left.port != right.port
    box.manager.stop_locked("alpha", "drop")
    box.manager.stop_locked("alpha", "drop")
    assert right.proc.terminated is False
    assert box.manager.live("beta") is not None


def test_stub_stays_default_until_install(box, monkeypatch):
    set_checker_runtime(None)
    with pytest.raises(CheckerUnavailable, match="not installed"):
        get_checker_runtime().ensure(timeout_s=1)
    monkeypatch.setattr(checker_runtime, "verify_files", lambda folder: ["missing model"])
    assert install_default() is False
    with pytest.raises(CheckerUnavailable, match="not installed"):
        get_checker_runtime().ensure(timeout_s=1)
    empty = box.user / "no-builds"
    empty.mkdir()
    monkeypatch.setattr(config, "find_server_exe", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("missing")))
    assert install_default() is False
    monkeypatch.setattr(config, "find_server_exe", lambda *args, **kwargs: box.exe)
    monkeypatch.setattr(checker_runtime, "verify_files", lambda folder: [])
    assert install_default() is True
    assert isinstance(get_checker_runtime(), LlamaCheckerRuntime)
    set_checker_runtime(None)


def test_lock_file_is_only_opened_in_gpu_lock_and_comments_are_provenance():
    core = ROOT / "core"
    for path in core.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name != "gpu_lock.py":
            assert "LockFileEx" not in text
            assert "msvcrt" not in text
            assert "fcntl" not in text
            assert "os.open(" not in text
        if path.parent.name == "runtime" and path.name != "checker.py" and path.name != "residency.py" and path.name != "checker_catalog.py":
            for line in text.splitlines():
                if "waerhouse" in line.lower():
                    assert line.lstrip().startswith("#"), path
        if path.parent.name == "runtime" and path.name != "checker.py":
            assert "0.0.0.0" not in text
    runtime = checker_runtime.__file__
    body = Path(runtime).read_text(encoding="utf-8")
    assert "ECHE_RUNTIME_URL" not in body
    init = (ROOT / "core" / "runtime" / "__init__.py").read_text(encoding="utf-8")
    assert init.strip() == ""


def test_parse_offload_fails_closed_without_a_full_line(monkeypatch):
    assert parse_offload(OK).full
    assert parse_offload("CPU_Mapped buffer\n" + OK).full
    assert not parse_offload("offloaded 36/37 layers to GPU").full
    assert not parse_offload("offloaded 37/37 layers to GPU\nnot offloaded").full
    assert not parse_offload("").full
    assert not parse_offload("garbage").decided
    from core.runtime.lockguard import assert_lock_path_unchanged

    reset_pin()
    monkeypatch.setenv("ECHE_GPU_LOCK", r"C:\eche-b2-pin\gpu.lock")
    pinned_lock_path()
    monkeypatch.setenv("ECHE_GPU_LOCK", r"C:\eche-b2-other\gpu.lock")
    with pytest.raises(LockPathChanged):
        assert_lock_path_unchanged()
    reset_pin()
