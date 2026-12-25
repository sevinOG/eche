"""Phase 1 Waerhouse scheduler client. Fakes and mocks only: no models, no images."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from jsonschema import Draft202012Validator

from core import error_codes as codes
from core import local_queue as Q
from core import scheduler_client as sched
from core import wait_notice as notices
from core.turn_origin import bind_hosted, bind_message
from tests.test_local_queue import FakeOllama, job, make_queue, run

SCHEMA = json.loads((Path(__file__).parent / "fixtures" / "scheduler_protocol_v1.json").read_text("utf-8"))


def validate(instance, def_name: str) -> None:
    schema = {
        "$schema": SCHEMA["$schema"],
        "$defs": SCHEMA["$defs"],
        "$ref": f"#/$defs/{def_name}",
    }
    Draft202012Validator(schema).validate(instance)


class FakeSent:
    def __init__(self, text):
        self.content = text
        self.edits = []
        self.deleted = False

    async def edit(self, content=None, **_kw):
        self.content = content
        self.edits.append(content)

    async def delete(self):
        self.deleted = True


class FakeChannel:
    def __init__(self, cid=77):
        self.id = cid
        self.sent = []

    async def send(self, text, **_kw):
        msg = FakeSent(text)
        self.sent.append(msg)
        return msg


class FakeMessage:
    def __init__(self, channel, mid=9):
        self.channel = channel
        self.id = mid
        self.guild = None


class FakeBroker(sched.SchedulerTransport):
    def __init__(self):
        self.calls = []
        self.jobs = {}
        self.seq = 0
        self.pending = []
        self.grant_immediately = False
        self.token_seen = []

    def _env(self, event, data):
        self.seq += 1
        env = {"seq": self.seq, "event": event, "ts": 1.0, "data": data}
        validate(env, "EventEnvelope")
        self.pending.append(env)
        return env

    async def request(self, method, path, *, json_body=None, query=None):
        self.calls.append((method, path, json_body, query))
        if path.endswith("/clients/register"):
            validate(json_body, "ClientRegisterRequest")
            body = {
                "client_id": "eche",
                "kind": "eche",
                "session_id": "sess_test",
                "protocol_version": 1,
                "heartbeat_interval_s": 10.0,
                "lease_ttl_s": 30.0,
                "wait_timer_interval_s": 5.0,
                "server_time": 1.0,
            }
            validate(body, "ClientRegisterResponse")
            return 200, body
        if path.endswith("/jobs") and method == "POST":
            validate(json_body, "JobSubmitRequest")
            job_id = "job_test_1"
            record = {
                "job_id": job_id,
                "client_id": "eche",
                "model": json_body.get("model") or "",
                "resource": json_body["resource"],
                "state": "granted" if self.grant_immediately else "queued",
                "priority": json_body.get("priority", 0),
                "position": 0 if self.grant_immediately else 2,
                "wait_s": 0.0,
                "eta_s": 12.0,
                "enqueued_at": 1.0,
                "granted_at": 1.0 if self.grant_immediately else None,
                "started_at": None,
                "lease_id": "lease_test" if self.grant_immediately else None,
                "lease_expires_at": 31.0 if self.grant_immediately else None,
                "channel_hint": json_body.get("channel_hint"),
                "error_code": None,
            }
            validate(record, "JobRecord")
            self.jobs[job_id] = record
            if self.grant_immediately:
                return 201, record
            self._env("job.queued", {
                "job_id": job_id, "client_id": "eche", "model": record["model"],
                "resource": record["resource"], "state": "queued", "position": 2,
                "wait_s": 0.0, "eta_s": 12.0, "channel_hint": record["channel_hint"],
            })
            self._env("job.wait_timer", {
                "job_id": job_id, "client_id": "eche", "model": record["model"],
                "resource": record["resource"], "position": 2, "ahead_count": 1,
                "wait_s": 1.0, "eta_s": 11.0, "holder_client_id": "waerhouse",
                "channel_hint": record["channel_hint"],
                "message": "GPU is busy (position #2).",
            })
            return 202, record
        if path.endswith("/ack") and "/jobs/" in path:
            validate(json_body, "JobAckRequest")
            job_id = path.split("/")[-2]
            record = dict(self.jobs[job_id])
            record["state"] = "running"
            record["started_at"] = 2.0
            record["lease_id"] = record.get("lease_id") or "lease_test"
            validate(record, "JobRecord")
            return 200, record
        if path.endswith("/heartbeat"):
            validate(json_body, "JobHeartbeatRequest")
            return 200, {"job_id": "job_test_1", "lease_id": json_body["lease_id"],
                         "lease_expires_at": 40.0, "state": "running"}
        if path.endswith("/release"):
            validate(json_body, "JobReleaseRequest")
            return 200, {"ok": True}
        if path.endswith("/cancel"):
            return 200, {"state": "cancelled"}
        if "/commands/" in path and path.endswith("/ack"):
            validate(json_body, "ClearIdleWeightsAckRequest")
            return 200, {"ok": True}
        if path.endswith("/events/poll"):
            events = list(self.pending)
            self.pending.clear()
            last = events[-1]["seq"] if events else int((query or {}).get("since") or 0)
            return 200, {"events": events, "last_seq": last, "ts": 1.0}
        if method == "GET" and "/jobs/" in path:
            job_id = path.rsplit("/", 1)[-1]
            return 200, self.jobs.get(job_id) or {}
        return 404, {"error": "job-not-found", "detail": "missing"}

    async def events(self, *, since: int = 0):
        # Force the long-poll fallback path in acquire by failing SSE once.
        raise RuntimeError("sse-unavailable")
        yield  # pragma: no cover

    async def poll(self, *, since: int = 0, timeout_s: float = 25.0):
        # After the client has seen wait timers, grant the slot.
        record = self.jobs.get("job_test_1")
        if record and record.get("state") == "queued":
            record["state"] = "granted"
            record["position"] = 0
            record["lease_id"] = "lease_test"
            record["lease_expires_at"] = 31.0
            record["granted_at"] = 2.0
            self._env("job.granted", {
                "job_id": "job_test_1", "client_id": "eche", "model": record["model"],
                "resource": record["resource"], "lease_id": "lease_test",
                "lease_expires_at": 31.0, "wait_s": 1.0,
                "channel_hint": record.get("channel_hint"),
            })
        status, payload = await self.request("GET", "/api/v1/events/poll", query={"since": since})
        return payload


def test_error_code_enum_matches_contract_schema():
    schema_codes = SCHEMA["$defs"]["ErrorCode"]["enum"]
    assert list(codes.CONTRACT_CODES) == schema_codes
    assert len(schema_codes) == 28
    assert codes.ErrorCode.CHECKER_UNAVAILABLE.value == "checker_unavailable"
    assert codes.ErrorCode.QUEUE_TIMEOUT.value == "queue-timeout"
    assert codes.ErrorCode.QUEUE_FULL.value == "queue-full"
    assert codes.parse("no-room") is codes.ErrorCode.NO_ROOM
    busy = Q.GpuBusy("no-room")
    assert codes.from_exception(busy) is codes.ErrorCode.NO_ROOM
    assert "try again shortly" in codes.reply_for(codes.ErrorCode.CHECKER_UNAVAILABLE)
    assert "gpu_busy" not in schema_codes
    assert "safety_blocked" not in schema_codes
    assert "bad_signature" not in schema_codes
    assert codes.parse("gpu_busy") is None
    assert codes.parse("safety_blocked") is None
    assert codes.parse("bad_signature") is None


def test_on_message_maps_by_code_not_substring():
    from cogs.events import on_message as om

    assert om.backend_error_reply("unrelated", code="no-room") == codes.reply_for("no-room")
    assert om.backend_error_reply("unrelated", code="queue-timeout") == codes.reply_for("queue-timeout")
    assert om.backend_error_reply("unrelated", code="cancelled") == "Stopped."
    assert "took too long" in om.backend_error_reply("The local model took too long to answer.")


def test_register_and_job_submit_match_schema():
    reg = sched.register_request(pid=12, host="test-host")
    validate(reg, "ClientRegisterRequest")
    job = sched.job_submit_request(
        resource="gpu", model="local", estimated_vram_bytes=1024, priority="chat",
        label="Discord chat reply", max_wait_s=1800,
        channel_hint={
            "platform": "discord", "channel_id": "123", "thread_id": None,
            "message_id": "456", "label": "#general",
        },
        idempotency_key="eche-msg-456",
    )
    validate(job, "JobSubmitRequest")
    assert job["max_wait_s"] == 1800
    indefinite = sched.job_submit_request(resource="gpu", model="local")
    validate(indefinite, "JobSubmitRequest")
    assert indefinite["max_wait_s"] == 0
    validate(sched.job_ack_request(lease_id="lease_x"), "JobAckRequest")
    validate(sched.job_heartbeat_request(lease_id="lease_x"), "JobHeartbeatRequest")
    validate(sched.job_release_request(lease_id="lease_x"), "JobReleaseRequest")
    validate(sched.clear_idle_weights_ack_request(status="ok", freed_vram_bytes=8), "ClearIdleWeightsAckRequest")
    err = {"error": "queue-timeout", "detail": "waited", "retryable": True, "protocol_version": 1, "ts": 1.0}
    validate(err, "ErrorResponse")


def test_token_is_not_logged(monkeypatch, capsys):
    monkeypatch.setenv("ECHE_SCHEDULER_TOKEN", "super-secret-bearer-token")
    redacted = sched._redact("Authorization Bearer super-secret-bearer-token")
    assert "super-secret-bearer-token" not in redacted
    headers = sched.HttpTransport("http://127.0.0.1:7488")._headers()
    assert headers["Authorization"] == "Bearer super-secret-bearer-token"
    # Building headers must not print the token.
    captured = capsys.readouterr()
    assert "super-secret-bearer-token" not in captured.out
    assert "super-secret-bearer-token" not in captured.err


def test_standalone_falls_back_to_local_scheduler_events():
    seen = []
    sched.on_event(seen.append)

    async def work():
        return "ok"

    assert run(sched.submit(work, kind="chat")) == "ok"
    kinds = [e.get("event") for e in seen]
    assert "job.queued" in kinds
    assert "job.started" in kinds
    assert "job.released" in kinds
    for env in seen:
        validate(env, "EventEnvelope")
    assert not sched.waerhouse_configured()


def test_queue_wait_emits_position_and_keeps_waiting_past_the_old_limit():
    fake = FakeOllama()
    events = []

    async def main():
        q = make_queue(fake, queue_timeout=0.4, hard_wait_s=0.4)
        q.queue_timeout = 0.25
        gate = asyncio.Event()
        first = asyncio.create_task(q.run("m", job(fake, [], "m", gate=gate), base="b"))
        await asyncio.sleep(0.01)
        with mock.patch.object(sched, "emit_event", side_effect=events.append):
            waiter = asyncio.create_task(q.run("m", job(fake, [], "m", "late"), base="b"))
            await asyncio.sleep(0.05)
            assert not waiter.done()
            gate.set()
            await first
            assert await waiter == "late"
        queued = [e for e in events if e.get("event") in ("job.queued", "job.wait_timer")]
        assert queued
        assert queued[0]["data"]["position"] >= 1
        assert "eta_s" in queued[0]["data"]
        validate(queued[0], "EventEnvelope")

    run(main())


def test_hard_ceiling_yields_queue_timeout_and_user_stop_cancels():
    fake = FakeOllama()

    async def main():
        q = make_queue(fake, queue_timeout=0.05, hard_wait_s=0.05)
        gate = asyncio.Event()
        first = asyncio.create_task(q.run("m", job(fake, [], "m", gate=gate), base="b"))
        await asyncio.sleep(0.01)
        with pytest.raises(Q.QueueBusy) as caught:
            await q.run("m", job(fake, [], "m", "late"), base="b")
        assert caught.value.code == "queue-timeout"
        gate.set()
        await first

        q2 = make_queue(fake, queue_timeout=2.0, hard_wait_s=2.0)
        gate2 = asyncio.Event()
        hold = asyncio.create_task(q2.run("m", job(fake, [], "m", gate=gate2), base="b"))
        await asyncio.sleep(0.01)
        waiting = asyncio.create_task(q2.run("m", job(fake, [], "m", "stopped"), base="b"))
        await asyncio.sleep(0.02)
        q2.cancel_waiting(user_stop=True)
        with pytest.raises(Q.CancelledByUser):
            await waiting
        gate2.set()
        await hold

    run(main())


def test_wait_notice_posts_edits_and_clears_on_start():
    channel = FakeChannel()
    message = FakeMessage(channel)

    async def main():
        with bind_message(message):
            async with notices.watching() as notice:
                notice.edit_every = 0.0
                await notice.update(position=2, eta_s=40)
                assert channel.sent and "#2 in queue" in channel.sent[0].content
                await notice.update(position=1, eta_s=10)
                assert channel.sent[0].edits
                await notice.clear()
                assert channel.sent[0].deleted is True

    run(main())


def test_wait_timer_uses_echoed_channel_hint():
    channel = FakeChannel(cid=555)
    bot = SimpleNamespace(get_channel=lambda cid: channel if cid == 555 else None)

    async def main():
        with bind_hosted(discord_channel_id=555, discord_message_id=9, bot=bot):
            async with notices.watching() as notice:
                notice.edit_every = 0.0
                notice.grace_s = 0.0
                notices.note_wait_timer({
                    "job_id": "job_1",
                    "position": 3,
                    "eta_s": 60,
                    "channel_hint": {
                        "platform": "discord",
                        "channel_id": "555",
                        "thread_id": None,
                        "message_id": "9",
                        "label": "#general",
                    },
                })
                await asyncio.sleep(0.05)
                assert channel.sent
                assert "#3 in queue" in channel.sent[0].content

    run(main())


def test_clear_idle_weights_unloads_only_when_idle():
    stopped = []

    class Row:
        def __init__(self, nbytes, inflight=False, loading=False, alias="chat"):
            self.nbytes = nbytes
            self.in_flight = inflight
            self.loading = loading
            self.alias = alias

    class Mgr:
        def __init__(self, busy=False):
            self.busy = busy
            self.rows = [Row(8 * 1024 * 1024)]

        def share_inflight(self):
            return 1 if self.busy else 0

        def resident_rows(self):
            return list(self.rows)

        def yield_idle(self, reason):
            if self.busy:
                return False
            stopped.append(reason)
            self.rows = []
            return True

    idle = Mgr(busy=False)
    with mock.patch("core.runtime.manager.peek_manager", return_value=idle), \
            mock.patch("core.runtime.server._MANAGERS", []), \
            mock.patch("core.local_queue.get_queue", return_value=SimpleNamespace(inflight=0)):
        ack = sched.handle_clear_idle_weights(reason="host-asked")
    validate(ack, "ClearIdleWeightsAckRequest")
    assert ack["status"] == "ok"
    assert ack["freed_vram_bytes"] == 8 * 1024 * 1024
    assert stopped == ["host-asked"]

    busy = Mgr(busy=True)
    stopped.clear()
    with mock.patch("core.runtime.manager.peek_manager", return_value=busy), \
            mock.patch("core.runtime.server._MANAGERS", []), \
            mock.patch("core.local_queue.get_queue", return_value=SimpleNamespace(inflight=1)):
        ack = sched.handle_clear_idle_weights(reason="host-asked")
    validate(ack, "ClearIdleWeightsAckRequest")
    assert ack["status"] == "busy"
    assert ack["freed_vram_bytes"] == 0
    assert stopped == []


def test_clear_idle_weights_defers_inside_min_residency():
    stopped = []
    now = 1000.0

    class Row:
        def __init__(self):
            self.nbytes = 4 * 1024 * 1024
            self.in_flight = False
            self.loading = False
            self.alias = "chat"
            self.since = now - 10.0

    class Mgr:
        def share_inflight(self):
            return 0

        def resident_rows(self):
            return [Row()]

        def clock(self):
            return now

        def yield_idle(self, reason):
            stopped.append(reason)
            return True

    command = {
        "command_id": "cmd_1",
        "deadline_at": now + 30.0,
        "min_residency_s": 45.0,
        "grace_s": 5.0,
        "reason": "need-vram",
    }
    with mock.patch("core.runtime.manager.peek_manager", return_value=Mgr()), \
            mock.patch("core.runtime.server._MANAGERS", []), \
            mock.patch("core.local_queue.get_queue", return_value=SimpleNamespace(inflight=0)):
        ack = sched.handle_clear_idle_weights(command=command)
    validate(ack, "ClearIdleWeightsAckRequest")
    assert ack["status"] == "deferred"
    assert ack["freed_vram_bytes"] == 0
    assert ack["retry_after_s"] > 0
    assert stopped == []

    command["wait_s"] = 31.0
    with mock.patch("core.runtime.manager.peek_manager", return_value=Mgr()), \
            mock.patch("core.runtime.server._MANAGERS", []), \
            mock.patch("core.local_queue.get_queue", return_value=SimpleNamespace(inflight=0)):
        ack = sched.handle_clear_idle_weights(command=command)
    validate(ack, "ClearIdleWeightsAckRequest")
    assert ack["status"] == "ok"
    assert stopped == ["need-vram"]


def test_local_summary_requests_gpu_not_cpu():
    seen = []
    sched.on_event(seen.append)

    async def work():
        return "ok"

    assert run(sched.submit(work, kind="summary")) == "ok"
    queued = [e for e in seen if e.get("event") == "job.queued"]
    assert queued
    assert queued[0]["data"]["resource"] == "gpu"


def test_checker_unavailable_blocks_with_honest_message_and_safety_stays():
    from core.asset_safety import CHECKER_UNAVAILABLE, prepare_generation
    from core.blocklist import REFUSAL
    from core.imagine import ImagineError

    async def boom(_text):
        raise RuntimeError("checker down")

    with mock.patch("core.blocklist.is_blocked", return_value=False), \
            mock.patch("core.guardrails.asks_to_bypass_filter", return_value=False), \
            mock.patch("core.classifier.asset_prompt_check_async", new=boom), \
            mock.patch("core.audit.record"):
        with pytest.raises(ImagineError) as err:
            asyncio.run(prepare_generation("a red paper boat"))
    assert err.value.text == CHECKER_UNAVAILABLE
    assert err.value.status == "error"
    assert err.value.category == "checker_unavailable"
    assert err.value.text != REFUSAL

    with mock.patch("core.blocklist.is_blocked", return_value=False), \
            mock.patch("core.guardrails.asks_to_bypass_filter", return_value=False), \
            mock.patch("core.classifier.asset_prompt_check_async", new=mock.AsyncMock(return_value="child-check-unsafe")), \
            mock.patch("core.audit.record"):
        with pytest.raises(ImagineError) as blocked:
            asyncio.run(prepare_generation("a red paper boat"))
    assert blocked.value.text == REFUSAL


def test_broker_queues_on_202_and_wait_timer_echoes_channel_hint(monkeypatch):
    broker = FakeBroker()
    sched.set_transport(broker)
    channel = FakeChannel(cid=555)
    bot = SimpleNamespace(get_channel=lambda cid: channel if int(cid) == 555 else None)
    seen = []
    sched.on_event(seen.append)

    async def work():
        return "ran"

    async def main():
        with bind_hosted(discord_channel_id=555, discord_message_id=9, bot=bot):
            async with notices.watching() as notice:
                notice.grace_s = 0.0
                result = await sched.submit(work, kind="chat", model="local")
                await asyncio.sleep(0.05)
                return result

    async def wrapped():
        try:
            return await main()
        finally:
            await sched.shutdown_for_tests()

    assert run(wrapped()) == "ran"
    posts = [c for c in broker.calls if c[0] == "POST" and c[1] == "/api/v1/jobs"]
    assert posts
    validate(posts[0][2], "JobSubmitRequest")
    assert posts[0][2]["channel_hint"]["channel_id"] == "555"
    assert any(e.get("event") == "job.wait_timer" for e in seen)
    assert channel.sent
    assert "position" in channel.sent[0].content or "Waiting" in channel.sent[0].content


def test_scheduler_client_schedule_maps_origin_to_channel_hint():
    broker = FakeBroker()
    broker.grant_immediately = True

    async def main():
        client = sched.SchedulerClient("http://127.0.0.1:7488", "token-not-logged", transport=broker)
        await client.start()
        job = await client.schedule(
            "chat",
            {"discord_channel_id": "555", "discord_message_id": "9"},
            priority=5,
            model="local",
        )
        assert job.job_id
        await client.cancel(job, user_stop=False)
        await sched.shutdown_for_tests()
        return job

    job = run(main())
    posts = [c for c in broker.calls if c[0] == "POST" and c[1] == "/api/v1/jobs"]
    assert posts
    validate(posts[0][2], "JobSubmitRequest")
    assert posts[0][2]["channel_hint"]["channel_id"] == "555"
    assert posts[0][2]["resource"] == "gpu"
    assert posts[0][2]["max_wait_s"] == 0
    assert not any(str(c[1]).endswith("/cancel") for c in broker.calls)
    assert job.record["state"] == "granted"


def test_cancel_is_ignored_unless_user_stop():
    broker = FakeBroker()
    sched.set_transport(broker)

    async def main():
        await sched.cancel("job_test_1", user_stop=False)
        await sched.cancel("job_test_1", user_stop=True)

    async def wrapped():
        try:
            await main()
        finally:
            await sched.shutdown_for_tests()

    run(wrapped())
    cancels = [c for c in broker.calls if str(c[1]).endswith("/cancel")]
    assert len(cancels) == 1
