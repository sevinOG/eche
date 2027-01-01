"""Tests for the dedicated fast voice LLM (abliterated Gemma 3 4B GGUF)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import control, fast_model, stage_log  # noqa: E402
from voice.capabilities import VoiceCaps  # noqa: E402
from voice.context_store import (  # noqa: E402
    VoiceContextStore,
    VoiceSettings,
    _GuildState,
    normalize_settings,
    parse_record,
    serialize_record,
)
from voice.llm_stream import VoiceStream, stream_voice_reply  # noqa: E402
from voice.session import VoiceManager, VoiceSession  # noqa: E402
from voice.turns import Utterance  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_fast_singleton():
    fast_model.reset_fast_voice_server_for_tests()
    yield
    fast_model.reset_fast_voice_server_for_tests()


def test_pinned_hf_model_constants_and_isolated_folder(tmp_path, monkeypatch):
    assert fast_model.VOICE_MODEL_REPO == "bartowski/mlabonne_gemma-3-4b-it-abliterated-GGUF"
    assert fast_model.VOICE_MODEL_FILENAME == "mlabonne_gemma-3-4b-it-abliterated-Q4_K_M.gguf"
    assert fast_model.VOICE_MODEL_SIZE == 2489894304
    assert len(fast_model.VOICE_MODEL_SHA256) == 64
    assert fast_model.VOICE_MODEL_URL.startswith("https://huggingface.co/")
    monkeypatch.delenv("ECHE_VOICE_MODEL_PATH", raising=False)
    monkeypatch.setattr("core.paths.user_dir", lambda: str(tmp_path))
    p = fast_model.voice_model_path()
    assert p == tmp_path / "models" / "voice_llm" / fast_model.VOICE_MODEL_FILENAME
    # Must stay outside models/gguf so main model discovery is untouched.
    assert "gguf" not in p.parent.parts


def test_download_voice_model_resumes_verifies_and_caches(tmp_path):
    payload = b"GGUF" + b"x" * 2044
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "voice_llm" / "model.gguf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Pre-seed half-downloaded .part file to test resume.
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(payload[:1000])

    seen_headers = []

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body

        def iter_content(self, chunk_size=1024):
            yield self._body

        def close(self):
            pass

    class FakeSession:
        def get(self, url, headers=None, stream=True, timeout=None):
            seen_headers.append(dict(headers or {}))
            if headers and "Range" in headers:
                return FakeResp(206, payload[1000:])
            return FakeResp(200, payload)

        def close(self):
            pass

    ok, path, reason = fast_model.download_voice_model(
        dest_path=dest,
        url="https://huggingface.co/test/resolve/main/model.gguf",
        expected_size=len(payload),
        expected_sha256=digest,
        session=FakeSession(),
    )
    assert ok and path == dest and reason == "downloaded"
    assert seen_headers[0].get("Range") == "bytes=1000-"
    assert dest.read_bytes() == payload
    assert not part.exists()

    # Second call hits cache without network.
    ok2, path2, reason2 = fast_model.download_voice_model(
        dest_path=dest,
        expected_size=len(payload),
        expected_sha256=digest,
        session=MagicMock(side_effect=AssertionError("should not fetch")),
    )
    assert ok2 and path2 == dest and reason2 == "cached"


def test_build_voice_server_argv_gpu_flags(tmp_path, monkeypatch):
    from core.runtime import config as rt_cfg

    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    model = tmp_path / "gemma.gguf"
    model.write_bytes(b"GGUF")
    fake_flags = rt_cfg.ServerFlags(
        fa=True, fa_value=True, ctk=True, ctv=True, jinja=True,
        no_webui=True, reasoning=True, no_reasoning_preserve=True,
    )
    monkeypatch.setattr(rt_cfg, "probe_flags", lambda _p: fake_flags)

    argv = fast_model.build_voice_server_argv(exe, model, 51234, "secret-key", fa_mode="on")
    assert argv[0] == str(exe.resolve())
    assert "--host" in argv and argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "--port" in argv and argv[argv.index("--port") + 1] == "51234"
    assert "-ngl" in argv and argv[argv.index("-ngl") + 1] == "99"
    assert "-c" in argv and argv[argv.index("-c") + 1] == "4096"
    assert "-fa" in argv and argv[argv.index("-fa") + 1] == "on"
    assert "-ctk" in argv and argv[argv.index("-ctk") + 1] == "q8_0"
    assert "--jinja" in argv and "--no-webui" in argv

    argv_auto = fast_model.build_voice_server_argv(exe, model, 51234, "secret-key", fa_mode="auto")
    assert argv_auto[argv_auto.index("-fa") + 1] == "auto"
    assert argv_auto[argv_auto.index("-ctk") + 1] == "f16"
    redacted = fast_model._redact_argv(argv, "secret-key")
    assert "secret-key" not in " ".join(redacted)


def test_fast_server_skips_download_when_no_binary():
    called = []
    srv = fast_model.FastVoiceModelServer(
        find_exe=lambda: None,
        downloader=lambda **k: called.append(1) or (True, Path("/tmp/x.gguf"), "ok"),
    )
    assert srv._ensure_ready_sync() is False
    assert not called
    assert srv.state == "error"
    assert srv.get_target() == "fast_no_llama_server"


def test_fast_server_lifecycle_retries_and_does_not_touch_main_manager(tmp_path, monkeypatch):
    from core.runtime import config as rt_cfg
    from core.runtime import manager as rt_mgr

    rt_mgr.reset_manager_for_tests()
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"ELF")
    model = tmp_path / "gemma.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(
        rt_cfg, "probe_flags",
        lambda _p: rt_cfg.ServerFlags(fa=True, ctk=True, ctv=True, jinja=True, no_webui=True),
    )

    spawned = []

    class FakeProc:
        def __init__(self, alive: bool, output: bytes):
            self._alive = alive
            self.stdout = io.BytesIO(output)
            self.terminated = False

        def poll(self):
            return None if self._alive else 1

        def terminate(self):
            self.terminated = True
            self._alive = False

        def wait(self, timeout=None):
            self._alive = False
            return 0

        def kill(self):
            self._alive = False

    def fake_popen(argv, **kwargs):
        spawned.append(list(argv))
        if len(spawned) == 1:
            # First start fails with -fa on; should retry with -fa auto.
            return FakeProc(alive=False, output=b"vulkan flash attn error\n")
        return FakeProc(alive=True, output=b"load_tensors: offloaded 35/35 layers to GPU\n")

    class FakeHealthSession:
        def get(self, url, headers=None, timeout=None, allow_redirects=False):
            return SimpleNamespace(status_code=200)

        def close(self):
            pass

    ports = iter([51901, 51902])
    srv = fast_model.FastVoiceModelServer(
        popen=fake_popen,
        bind_port=lambda: next(ports),
        find_exe=lambda: exe,
        downloader=lambda **k: (True, model, "cached"),
        health_session_factory=FakeHealthSession,
        sleep=lambda _s: None,
    )
    assert srv._ensure_ready_sync() is True
    assert len(spawned) == 2
    assert spawned[0][spawned[0].index("-fa") + 1] == "on"
    assert spawned[1][spawned[1].index("-fa") + 1] == "auto"
    assert srv.state == "ready"
    target = srv.get_target()
    assert isinstance(target, tuple) and target[0] == "http://127.0.0.1:51902/v1/chat/completions"
    # Main runtime ServerManager was never even instantiated.
    assert rt_mgr.peek_manager() is None

    assert srv.stop() is True
    assert srv.state == "idle"


def test_stream_voice_reply_uses_fast_model_when_ready():
    async def run():
        sse = [
            b'data: {"choices":[{"delta":{"content":"Yo, "}}]}',
            b'data: {"choices":[{"delta":{"content":"all good!"}}]}',
            b"data: [DONE]",
        ]

        class FakeSession:
            def post(self, url, json=None, headers=None, timeout=None, allow_redirects=False, stream=True):
                assert url == "http://127.0.0.1:51999/v1/chat/completions"
                assert json["model"] == fast_model.VOICE_MODEL_ALIAS
                assert json["stream"] is True
                return SimpleNamespace(status_code=200, iter_lines=lambda: iter(sse))

            def close(self):
                pass

        fake_srv = MagicMock()
        fake_srv.get_target.return_value = (
            "http://127.0.0.1:51999/v1/chat/completions",
            {"Authorization": "Bearer tok"},
            FakeSession(),
            fast_model.VOICE_MODEL_ALIAS,
        )
        state = VoiceStream()
        out = []
        with (
            patch.object(fast_model, "get_fast_voice_server", return_value=fake_srv),
            patch("voice.llm_stream._dispatch", side_effect=AssertionError("main backend should not run")),
        ):
            async for delta in stream_voice_reply(
                "Sam: Hey Eche", user_id=1, max_completion_tokens=120, state=state, voice_model="fast"
            ):
                out.append(delta)
        return "".join(out), state

    text, state = asyncio.run(run())
    assert text == "Yo, all good!"
    assert state.model_mode == "fast"
    assert state.model_name == fast_model.VOICE_MODEL_ALIAS
    assert not state.fallback


def test_stream_voice_reply_falls_back_to_main_when_fast_unavailable():
    async def run():
        fake_srv = MagicMock()
        fake_srv.get_target.return_value = "fast_downloading"

        async def fake_main_dispatch(prompt, messages, budget, backend, model, stream):
            stream.emitted = True
            yield "Main reply."

        events = []
        state = VoiceStream()
        out = []
        with (
            patch.object(fast_model, "get_fast_voice_server", return_value=fake_srv),
            patch("voice.llm_stream._dispatch", side_effect=fake_main_dispatch),
            patch.object(stage_log, "event", side_effect=events.append),
        ):
            async for delta in stream_voice_reply(
                "Sam: Hey Eche", user_id=1, max_completion_tokens=120, state=state, voice_model="fast"
            ):
                out.append(delta)
        return "".join(out), state, events, fake_srv

    text, state, events, fake_srv = asyncio.run(run())
    assert text == "Main reply."
    assert state.model_mode == "main"
    assert state.fast_fallback_reason == "fast_downloading"
    assert any("falling back to main model" in e and "fast_downloading" in e for e in events)
    fake_srv.ensure_ready_background.assert_called_once()


def test_settings_persistence_control_and_timing_log():
    # Context store round-trip and legacy default.
    st = _GuildState(settings=VoiceSettings(voice_id="af_sky", voice_model="main"))
    raw = serialize_record(42, st)
    parsed = parse_record(raw, 42)
    assert parsed.settings.voice_model == "main"

    legacy = "Voice 42:\n{\"v\":1,\"voice_id\":\"af_sky\",\"addressing\":\"auto\",\"barge_in\":\"never\"}\n"
    assert parse_record(legacy, 42).settings.voice_model == "fast"
    assert normalize_settings({"voice_model": "bogus"}).voice_model == "fast"

    # Control protocol supports both 4-arg (backward-compat) and 5-arg VOICE_SET.
    assert control.parse("VOICE_SET r1 123 af_bella auto never") is not None
    assert control.parse("VOICE_SET r1 123 af_bella auto never main") is not None
    assert control.parse("VOICE_SET r1 123 - - - fast") is not None
    assert control.parse("VOICE_SET r1 123 - - - bogus") is None

    async def run_ctrl():
        with patch.object(VoiceContextStore, "load", AsyncMock(return_value=None)):
            mgr = VoiceManager(None)
            bot = SimpleNamespace(
                voice_manager=mgr,
                guilds=[SimpleNamespace(id=1, name="alpha")],
                get_guild=lambda gid: SimpleNamespace(id=1, name="alpha") if gid == 1 else None,
                get_cog=lambda _n: None,
            )
            snap = await control.handle(bot, "VOICE_GET g1")
            assert snap["voice_model_modes"] == ["fast", "main"]
            assert snap["guilds"][0]["voice_model"] == "fast"

            res = await control.handle(bot, "VOICE_SET g2 1 - - - main")
            assert res["ok"] and res["guilds"][0]["voice_model"] == "main"
            assert (await mgr.get_guild_settings(1)).voice_model == "main"

            # 4-arg VOICE_SET preserves existing voice_model.
            res2 = await control.handle(bot, "VOICE_SET g3 1 af_sky - -")
            assert res2["ok"] and res2["guilds"][0]["voice_model"] == "main"

    asyncio.run(run_ctrl())


def test_voice_timing_logs_model_used_and_unload_stops_fast_server():
    async def run():
        bot = MagicMock()
        bot.user = SimpleNamespace(id=999)
        bot.loop = asyncio.get_running_loop()
        store = MagicMock()
        store.prompt_context = MagicMock(return_value="")
        store.add_reply = MagicMock()
        mgr = VoiceManager(bot, context_store=store)
        sess = VoiceSession(
            manager=mgr, guild_id=7, voice_channel=SimpleNamespace(name="VC"),
            voice_client=MagicMock(), caps=VoiceCaps(False, False, ""),
            settings=VoiceSettings(voice_id="af_heart", voice_model="fast"), mixer=None,
        )
        state = VoiceStream()

        async def fake_gen():
            state.emitted = True
            state.model_mode = "fast"
            yield "Quick reply."

        events = []
        fake_tts = SimpleNamespace(synthesize=AsyncMock(return_value=b"\x00" * 3840))
        fake_fast = MagicMock()
        fake_fast.astop = AsyncMock(return_value=True)

        with (
            patch.object(mgr, "stream_voice_reply", lambda *a, **k: (state, fake_gen())),
            patch.object(mgr, "ensure_tts", lambda caps: fake_tts),
            patch.object(sess, "_play_pcm", AsyncMock(return_value="ok")),
            patch.object(stage_log, "event", side_effect=events.append),
            patch.object(fast_model, "get_fast_voice_server", return_value=fake_fast),
        ):
            utt = Utterance(
                speaker_id=1, speaker_name="Sam", text="Hey Eche",
                confidence=0.9, no_speech_prob=0.01, duration_s=1.0, ts=time.monotonic(), addressed=True,
            )
            await sess._run_turn((utt,), 1)
            unloaded = await mgr.unload_models()
        return events, unloaded, fake_fast

    events, unloaded, fake_fast = asyncio.run(run())
    timing = [e for e in events if "voice timing" in e]
    assert timing and "model=fast" in timing[0]
    assert unloaded is True
    fake_fast.astop.assert_awaited_once()


def test_voice_model_command_reads_updates_and_validates():
    from voice.commands import VoiceChat

    async def run():
        with patch.object(VoiceContextStore, "load", AsyncMock(return_value=None)):
            bot = SimpleNamespace(voice_manager=None, is_owner=AsyncMock(return_value=True))
            mgr = VoiceManager(bot)
            cog = VoiceChat(bot, manager=mgr)
            sent = []
            ctx = SimpleNamespace(
                guild=SimpleNamespace(id=55),
                author=SimpleNamespace(guild_permissions=SimpleNamespace(administrator=True)),
                bot=bot,
                send=AsyncMock(side_effect=lambda msg: sent.append(msg)),
            )
            await cog.voice_model.callback(cog, ctx, "")
            assert "fast" in sent[-1]
            await cog.voice_model.callback(cog, ctx, "bogus")
            assert "Valid voice model modes" in sent[-1]
            await cog.voice_model.callback(cog, ctx, "main")
            assert (await mgr.get_guild_settings(55)).voice_model == "main"
            await cog.voice_model.callback(cog, ctx, "fast")
            assert (await mgr.get_guild_settings(55)).voice_model == "fast"

    asyncio.run(run())
