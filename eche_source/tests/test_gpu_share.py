"""GPU turn-taking with another app (core.gpu_share). Mocks only: no GPU, no llama-server, no Waerhouse."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from core import gpu_lock, gpu_share
from core.local_queue import GpuBusy, IdleUnloadFailed, LocalQueue, QueueBusy
from core.runtime.chat_client import ChatHandle
from core.runtime.residency import GIB, GpuBudget
from core.runtime.residency import read_resident_file
from core.runtime.server import ManagedServer, ServerManager
from tests.runtime_fakes import FakeClock, ScriptedHTTP, ScriptedPopen

OTHER_PID = 424242  # a fake Waerhouse process; liveness comes from the hook below


class Proc:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 1

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def alive(monkeypatch):
    pids = {OTHER_PID, os.getpid()}
    gpu_lock.install_test_hooks(pid_alive=lambda pid: int(pid) in pids)
    monkeypatch.setenv("ECHE_GPU_VRAM_GB", "24")
    monkeypatch.setenv("ECHE_LLAMA_RESERVE_GB", "1.5")
    return pids


def _dir() -> Path:
    folder = gpu_share.share_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _waerhouse(models, *, busy=0, pid=OTHER_PID):
    path = _dir() / "gpu.resident.waerhouse.json"
    body = {"app": "waerhouse", "pid": pid, "updated": time.time(), "busy": busy, "last_active": time.time(),
            "models": [{"alias": alias, "bytes": int(size), "since": 1.0} for alias, size in models]}
    path.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
    return path


def _request_from_waerhouse(*, age=0.0, expires_in=20.0, pid=OTHER_PID):
    path = _dir() / f"gpu.yield.eche.waerhouse-{pid}.json"
    now = time.time()
    body = {"v": 1, "target": "eche", "from": "waerhouse", "pid": pid, "model": "Qwen3.8-27B",
            "need_bytes": 18 * GIB, "requested": now - age, "expires": now + expires_in, "id": "t"}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _long_loaded_and_idle() -> None:
    gpu_share._state.loaded_at = time.time() - 3600
    gpu_share._state.last_active = time.time() - 3600


def _our_request() -> Path:
    return _dir() / f"gpu.yield.waerhouse.eche-{os.getpid()}.json"


class World:
    def __init__(self, tmp_path: Path):
        self.exe = tmp_path / "llama-server.exe"
        self.exe.write_bytes(b"not-a-real-server")
        self.model = tmp_path / "model.gguf"
        self.model.write_bytes(b"gguf-placeholder")
        self.popen = ScriptedPopen()
        self.ports = iter(range(27000, 28000))
        self.manager = ServerManager(popen=self.popen, http_get=ScriptedHTTP(), bind_port=lambda: next(self.ports),
                                     log_path=tmp_path / "logs" / "llama-server.log")
        self.queue = LocalQueue()

        async def ps(base):
            return []

        self.queue.ps = ps
        self.stops = []
        real_stop = self.manager.stop_locked

        def stop(alias, reason):
            self.stops.append((alias, reason))
            return real_stop(alias, reason)

        self.manager.stop_locked = stop
        self.clock = FakeClock(0.0)
        self.queue.clock = self.clock
        self.on_pause = None
        self.notices = []

        async def pause(seconds):
            self.notices.append(self.queue.notice)
            self.clock.advance(max(seconds, 0.01))
            if self.on_pause is not None:
                self.on_pause()

        self.queue._pause = pause

    def handle(self, alias="chat", nbytes=10 * GIB):
        return ChatHandle(self.manager, alias, str(self.exe), str(self.model), nbytes=int(nbytes))

    def plant(self, alias, *, kind="chat", nbytes=10 * GIB, calls=0, loading=False):
        server = ManagedServer(alias, kind, 26000 + len(self.manager._servers), "sk-plant", Proc(), int(nbytes), 1.0)
        server.calls, server.loading = calls, loading
        self.manager._servers[alias] = server
        return server


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


# ---- the files --------------------------------------------------------------------------------------------------


def test_holders_group_other_apps_and_skip_ourselves_the_dead_and_eche(alive):
    _waerhouse([("llamacpp:Qwen", 18 * GIB)], busy=1)
    (_dir() / "gpu.resident.eche-999.json").write_text(json.dumps(
        {"app": "eche", "pid": 999, "models": [{"alias": "x", "bytes": GIB}], "updated": 1.0}), encoding="utf-8")
    (_dir() / f"gpu.resident.eche-{os.getpid()}.json").write_text(json.dumps(
        {"app": "eche", "pid": os.getpid(), "models": [{"alias": "x", "bytes": GIB}], "updated": 1.0}),
        encoding="utf-8")
    holders = gpu_share.read_holders()
    assert not holders.unknown
    assert [(row.app, row.nbytes, row.busy) for row in holders.rows] == [("waerhouse", 18 * GIB, 1)]
    gpu_share.install_test_hooks(same_process=lambda pid, started: started is None)
    body = json.loads((_dir() / "gpu.resident.waerhouse.json").read_text("utf-8"))
    body["started"] = 1.0  # a crashed Waerhouse whose pid was reused
    (_dir() / "gpu.resident.waerhouse.json").write_text(json.dumps(body), encoding="utf-8")
    assert gpu_share.read_holders().rows == []
    alive.discard(OTHER_PID)
    assert gpu_share.read_holders().rows == []


def test_a_corrupt_resident_file_is_no_information(alive):
    (_dir() / "gpu.resident.waerhouse.json").write_text("{not json", encoding="utf-8")
    assert gpu_share.read_holders().unknown is True


def test_requests_round_trip_and_void_ones_are_removed(alive):
    path = gpu_share.post_request("waerhouse", need_bytes=5 * GIB, model="Inkling")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["target"] == "waerhouse" and data["from"] == "eche" and data["pid"] == os.getpid()
    first = data["requested"]
    gpu_share.post_request("waerhouse", need_bytes=5 * GIB, model="Inkling")
    assert json.loads(path.read_text(encoding="utf-8"))["requested"] == first  # a refresh keeps its place
    assert gpu_share.pending_requests("eche") == []  # not addressed to us
    gpu_share.withdraw("waerhouse")
    assert not path.exists()
    stale = _request_from_waerhouse(expires_in=-1)
    assert gpu_share.pending_requests("eche") == [] and not stale.exists()
    dead = _request_from_waerhouse()
    alive.discard(OTHER_PID)
    assert gpu_share.pending_requests("eche") == [] and not dead.exists()


def test_should_yield_needs_idle_residency_and_grace_or_fairness(alive, monkeypatch):
    now = [10_000.0]
    gpu_share.install_test_hooks(clock=lambda: now[0])
    _request_from_waerhouse()
    req = gpu_share.pending_requests("eche")
    req[0].requested = now[0]
    gpu_share.note_loaded()
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is None  # minimum residency
    now[0] += gpu_share.min_residency_s() + 1
    gpu_share.note_activity()
    req[0].requested = now[0]  # a fresh request
    assert gpu_share.should_yield(inflight=1, resident=True, requests=req) is None  # never mid-request
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is None  # inside the grace
    now[0] += gpu_share.grace_s() + 0.5
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is req[0]
    gpu_share.note_activity()  # steady work here...
    req[0].requested = now[0] - gpu_share.fair_wait_s() - 1  # ...but the other app has waited its turn
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is req[0]
    assert gpu_share.should_yield(inflight=0, resident=False, requests=req) is None
    monkeypatch.setenv("ECHE_GPU_SHARE", "off")
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is None


def test_handoff_lasts_while_the_askers_request_is_open(alive):
    path = _request_from_waerhouse()
    req = gpu_share.pending_requests("eche")[0]
    gpu_share.mark_handoff(req)
    assert gpu_share.handoff_pending() == "waerhouse"
    path.unlink()
    assert gpu_share.handoff_pending() == ""


def test_watch_once_yields_only_idle_servers_we_started(tmp_path, alive):
    world = World(tmp_path)
    server = world.plant("chat", calls=1)
    _long_loaded_and_idle()
    _request_from_waerhouse(age=0)
    kwargs = dict(release=world.manager.yield_idle, inflight=world.manager.share_inflight,
                  resident=world.manager.share_resident)
    gpu_share.watch_once(**kwargs)
    assert world.stops == [] and world.manager.live("chat") is server  # a call is running
    server.calls = 0
    ticket = gpu_lock.acquire(gpu_lock.CHAT, "chat", 1.0)  # a queued job holds the GPU lock
    try:
        gpu_share.watch_once(**kwargs)
        assert world.stops == []
    finally:
        gpu_lock.release(ticket)
    gpu_share.watch_once(**kwargs)
    assert world.stops == [("chat", "yield-to-waerhouse")]
    assert world.manager.live("chat") is None
    assert gpu_share.handoff_pending() == "waerhouse"
    rows = json.loads((gpu_share.share_dir() / f"gpu.resident.eche-{os.getpid()}.json").read_text("utf-8"))
    assert rows["models"] == []


def test_our_resident_file_carries_busy_and_stays_readable(tmp_path, alive):
    world = World(tmp_path)
    world.plant("chat", calls=1)
    world.manager.publish_locked()
    path = gpu_share.share_dir() / f"gpu.resident.eche-{os.getpid()}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["busy"] == 1 and data["share"] == 1 and "last_active" in data
    view = read_resident_file(path, pid_alive=lambda pid: True)
    assert not view.unknown and [row.alias for row in view.models] == ["chat"]


# ---- the queue asks, waits, and loads ---------------------------------------------------------------------------


def test_queue_asks_waerhouse_waits_for_it_then_loads(tmp_path, alive):
    world = World(tmp_path)
    holder = _waerhouse([("llamacpp:Qwen", 18 * GIB)], busy=1)
    seen = {"asked": False, "during": None}

    def waerhouse_finishes():
        if _our_request().exists():
            seen["asked"] = True
            data = json.loads(_our_request().read_text(encoding="utf-8"))
            assert data["need_bytes"] == 10 * GIB
            _waerhouse([], pid=OTHER_PID)  # Waerhouse went idle and unloaded

    world.on_pause = waerhouse_finishes

    async def fn():
        seen["during"] = _our_request().exists()
        return "reply"

    value = _run(world.queue.run("m", fn, base="b", engine="llamacpp", chat=world.handle(),
                                 footprint_bytes=10 * GIB))
    assert value == "reply"
    assert seen["asked"] is True
    assert seen["during"] is False  # withdrawn once our server was published
    assert any(n and "Another app" in n for n in world.notices)
    assert world.popen.calls and holder.exists()
    assert gpu_lock.lock_held() is False


def test_queue_gives_up_clearly_when_the_other_app_stays_busy(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE_WAIT_S", "3")
    world = World(tmp_path)
    world.queue.queue_timeout = 3.0
    world.queue.hard_wait_s = 3.0
    _waerhouse([("llamacpp:Qwen", 18 * GIB)], busy=1)
    called = []

    async def fn():
        called.append(1)

    with pytest.raises(IdleUnloadFailed) as caught:
        _run(world.queue.run("m", fn, base="b", engine="llamacpp", chat=world.handle(), footprint_bytes=10 * GIB))
    assert caught.value.code == "idle-unload-failed"
    assert called == [] and world.popen.calls == []
    assert not _our_request().exists()
    assert gpu_lock.lock_held() is False


def test_share_off_keeps_the_old_no_room_answer(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE", "off")
    world = World(tmp_path)
    world.queue.queue_timeout = 0.4
    world.queue.hard_wait_s = 0.4
    _waerhouse([("llamacpp:Qwen", 18 * GIB)])
    with pytest.raises(QueueBusy) as caught:
        _run(world.queue.run("m", lambda: None, base="b", engine="llamacpp", chat=world.handle(),
                             footprint_bytes=10 * GIB))
    assert caught.value.code == "queue-timeout"
    assert not _our_request().exists()


def test_asking_does_not_help_a_model_that_never_fits(tmp_path, alive):
    world = World(tmp_path)
    _waerhouse([("llamacpp:Qwen", 18 * GIB)])
    with pytest.raises(GpuBusy) as caught:
        _run(world.queue.run("m", lambda: None, base="b", engine="llamacpp", chat=world.handle(nbytes=30 * GIB),
                             footprint_bytes=30 * GIB))
    assert caught.value.code in ("model-too-big", "no-room")
    assert not _our_request().exists()


def test_between_jobs_eche_yields_then_lets_waerhouse_load_first(tmp_path, alive):
    world = World(tmp_path)
    world.plant("chat")
    _long_loaded_and_idle()
    request = _request_from_waerhouse(age=60)  # waited a minute already
    state = {"pauses": 0}

    def waerhouse_loaded():
        state["pauses"] += 1
        if state["pauses"] == 2:
            request.unlink()  # Waerhouse loaded, used its turn, and is idle again with nothing resident

    world.on_pause = waerhouse_loaded
    value = _run(world.queue.run("m", lambda: _reply(), base="b", engine="llamacpp", chat=world.handle(),
                                 footprint_bytes=10 * GIB))
    assert value == "ok"
    assert ("chat", "yield-to-waerhouse") in world.stops
    assert state["pauses"] >= 2  # it waited for the hand-off before loading again
    assert world.popen.calls  # and then loaded on demand
    assert world.manager.live("chat") is not None


async def _reply():
    return "ok"


def test_a_fresh_request_does_not_interrupt_a_reply_then_summary_run(tmp_path, alive):
    world = World(tmp_path)
    world.plant("chat")
    gpu_share.note_activity()  # the reply just ended
    _request_from_waerhouse(age=0)
    value = _run(world.queue.run("m", _reply, base="b", engine="llamacpp", chat=world.handle(),
                                 footprint_bytes=10 * GIB))
    assert value == "ok"
    assert world.stops == []  # inside the grace: the summary runs on the loaded model


# ---- the image checker asks too, and still fails closed ---------------------------------------------------------


def test_checker_waits_for_room_then_fails_closed_on_time(tmp_path, alive):
    from core.runtime.checker_runtime import LlamaCheckerRuntime

    clock = FakeClock(0.0)
    world = World(tmp_path)

    class NoTimer:
        def call_later(self, delay, fn):
            pass

        def cancel(self):
            pass

    freed = {"at": None}

    def sleep(seconds):
        clock.advance(seconds)
        if freed["at"] is not None and clock() >= freed["at"]:
            _waerhouse([])

    runtime = LlamaCheckerRuntime(world.manager, clock=clock, sleep=sleep, scheduler=NoTimer())
    budget = GpuBudget(24 * GIB, int(1.5 * GIB))
    _waerhouse([("llamacpp:Qwen", 20 * GIB)])
    freed["at"] = 3.0
    assert runtime._wait_for_share(budget, 4 * GIB, 30.0) is True
    assert _our_request().exists()  # stays open until ensure() has started the checker
    runtime._share_withdraw()
    assert not _our_request().exists()
    _waerhouse([("llamacpp:Qwen", 20 * GIB)])
    freed["at"] = None
    assert runtime._wait_for_share(budget, 4 * GIB, clock() + 5.0) is False  # fail closed when time runs out
    runtime._share_withdraw()
    (_dir() / "gpu.resident.waerhouse.json").write_text("{bad", encoding="utf-8")
    assert runtime._wait_for_share(budget, 4 * GIB, clock() + 5.0) is False  # unknown never waits


# ---- idle unload, live busy, no mapped weights ----------------------------------------------------


def test_idle_model_unloads_after_the_idle_time_with_no_request(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_IDLE_UNLOAD_S", "600")
    now = [time.time()]
    gpu_share.install_test_hooks(clock=lambda: now[0])
    world = World(tmp_path)
    world.plant("chat")
    gpu_share.note_loaded()
    kwargs = dict(release=world.manager.yield_idle, inflight=world.manager.share_inflight,
                  resident=world.manager.share_resident)
    now[0] += 599
    gpu_share.watch_once(**kwargs)
    assert world.stops == []
    gpu_share.note_activity()  # a call ended: the clock restarts
    now[0] += 599
    gpu_share.watch_once(**kwargs)
    assert world.stops == []
    now[0] += 2
    gpu_share.watch_once(**kwargs)
    assert world.stops == [("chat", "idle-unload")]
    assert world.manager.live("chat") is None
    rows = json.loads((gpu_share.share_dir() / f"gpu.resident.eche-{os.getpid()}.json").read_text("utf-8"))
    assert rows["models"] == []


def test_idle_unload_never_stops_a_running_call_and_zero_turns_it_off(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_IDLE_UNLOAD_S", "60")
    world = World(tmp_path)
    server = world.plant("chat", calls=1)
    _long_loaded_and_idle()
    kwargs = dict(release=world.manager.yield_idle, inflight=world.manager.share_inflight,
                  resident=world.manager.share_resident)
    gpu_share.watch_once(**kwargs)
    assert world.stops == []
    server.calls = 0
    monkeypatch.setenv("ECHE_IDLE_UNLOAD_S", "0")
    gpu_share.watch_once(**kwargs)
    assert world.stops == [] and world.manager.live("chat") is server


def test_idle_unload_works_with_sharing_off(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE", "off")
    monkeypatch.setenv("ECHE_IDLE_UNLOAD_S", "60")
    world = World(tmp_path)
    world.plant("chat")
    _long_loaded_and_idle()
    _request_from_waerhouse(age=0)  # ignored: sharing is off
    gpu_share.watch_once(release=world.manager.yield_idle, inflight=world.manager.share_inflight,
                         resident=world.manager.share_resident)
    assert world.stops == [("chat", "idle-unload")]
    assert gpu_share.handoff_pending() == ""


def test_busy_is_republished_when_it_changes_even_without_a_request(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_IDLE_UNLOAD_S", "0")
    world = World(tmp_path)
    server = world.plant("chat", calls=1)
    path = gpu_share.share_dir() / f"gpu.resident.eche-{os.getpid()}.json"
    kwargs = dict(release=world.manager.yield_idle, inflight=world.manager.share_inflight,
                  resident=world.manager.share_resident, publish=world.manager._share_publish)
    last = gpu_share.watch_once(**kwargs)
    assert json.loads(path.read_text("utf-8"))["busy"] == 1
    server.calls = 0
    last = gpu_share.watch_once(last_busy=last, **kwargs)
    assert json.loads(path.read_text("utf-8"))["busy"] == 0
    path.unlink()
    gpu_share.watch_once(last_busy=last, **kwargs)
    assert not path.exists()  # unchanged: no rewrite every second


def test_chat_maps_by_default_and_reads_only_when_asked(monkeypatch):
    from types import SimpleNamespace

    from core.runtime import server as server_mod

    monkeypatch.delenv("ECHE_LLAMA_MMAP", raising=False)
    assert server_mod._no_mmap(SimpleNamespace(ngl=99)) is False  # default: mapped, works on every build
    monkeypatch.setenv("ECHE_LLAMA_MMAP", "off")
    assert server_mod._no_mmap(SimpleNamespace(ngl=99)) is True
    assert server_mod._no_mmap(SimpleNamespace(ngl=20)) is False  # partial offload still maps


def test_the_read_flag_follows_what_the_build_advertises():
    from core.runtime.config import ServerFlags, _parse_help, mmap_off_args

    new_help = "-lm,   --load-mode MODE   model loading mode (default: auto)\n - mmap: memory-map model\n"
    old_help = "--mmap, --no-mmap   whether to memory-map model\n"
    assert mmap_off_args(_parse_help(new_help)) == ["--load-mode", "none"]
    assert mmap_off_args(_parse_help(old_help)) == ["--no-mmap"]
    assert mmap_off_args(ServerFlags()) == []  # neither advertised: send nothing rather than an invalid argument


def test_a_server_that_exits_on_a_bad_flag_says_why(capsys):
    from core.runtime.server import exit_reason

    text = "0.00.1 I srv init\nerror: invalid argument: --no-mmap\n"
    assert exit_reason(text) == "error: invalid argument: --no-mmap"
    assert exit_reason("all good\n") == ""


def test_a_failed_load_is_noted_with_its_reason(tmp_path, capsys):
    from types import SimpleNamespace

    world = World(tmp_path)
    launch = SimpleNamespace(alias="gemma", kind="chat")
    world.manager._load_failed(launch, "exit", "error: invalid argument: --no-mmap\n")
    row = [r for r in world.manager.audit if r.get("event") == "llama-server-load-failed"][-1]
    assert row["reason"] == "error: invalid argument: --no-mmap" and row["status"] == "exit"
