"""Voice capabilities, STT, TTS, and catalog. Mocks only: no models, network, or devices."""

from __future__ import annotations

import asyncio
import io
import math
import struct
import sys
import types
import wave
from unittest import mock

import pytest

from voice import capabilities as C
from voice import stt as S
from voice import tts as T
from voice import voices as V
from voice.capabilities import VoiceCaps


def _run(coro):
    return asyncio.run(coro)


def _tone_pcm(seconds=0.4, rate=48000, channels=2, freq=440.0, amp=0.3, split=False):
    n = int(seconds * rate)
    frames = []
    for i in range(n):
        sample = int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate))
        if channels == 1:
            frames.append(struct.pack("<h", sample))
        elif split:
            other = int(amp * 32767 * math.sin(2 * math.pi * (freq * 1.5) * i / rate))
            frames.append(struct.pack("<hh", sample, other))
        else:
            frames.append(struct.pack("<hh", sample, sample))
    return b"".join(frames)


def _silence_pcm(seconds=0.4, rate=48000, channels=2):
    n = int(seconds * rate) * channels
    return b"\x00\x00" * n


def _wav_bytes(pcm: bytes, rate=48000, channels=2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    return buf.getvalue()


class FakeSeg:
    def __init__(self, text, nsp=0.1, logprob=-0.2):
        self.text = text
        self.no_speech_prob = nsp
        self.avg_logprob = logprob
        self.start = 0.0
        self.end = 1.0


class FakeInfo:
    language = "en"
    duration = 0.4


@pytest.fixture(autouse=True)
def _reset_voice_modules():
    C.reset_for_tests()
    S.reset_for_tests()
    T.reset_for_tests()
    yield
    C.reset_for_tests()
    S.reset_for_tests()
    T.reset_for_tests()


# --- capabilities ---------------------------------------------------------------------------


class TestVoiceCaps:
    def test_dataclass_fields(self):
        caps = VoiceCaps(native_audio_in=True, native_audio_out=False)
        assert caps.native_audio_in is True
        assert caps.native_audio_out is False
        assert caps.notes == ""

    def test_gemini_audio_in_from_existing_registry(self):
        with mock.patch("core.client._provider_backend", return_value="openrouter"), \
                mock.patch("core.client._model", return_value="google/gemini-2.5-pro"):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is True
        # audio-in alone is not treated as audio-out
        assert caps.native_audio_out is False

    def test_omni_gets_audio_in_and_out(self):
        with mock.patch("core.client._provider_backend", return_value="openrouter"), \
                mock.patch("core.client._model", return_value="qwen/qwen3-omni-30b"):
            caps = _run(C.probe_voice_caps(object(), 99))
        assert caps.native_audio_in is True
        assert caps.native_audio_out is True

    def test_gpt4o_audio_out(self):
        with mock.patch("core.client._provider_backend", return_value="openrouter"), \
                mock.patch("core.client._model", return_value="openai/gpt-4o-audio-preview"):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is True
        assert caps.native_audio_out is True

    def test_grok_image_only_has_neither(self):
        with mock.patch("core.client._provider_backend", return_value="xai"), \
                mock.patch("core.client._model", return_value="grok-4.7"):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is False
        assert caps.native_audio_out is False

    def test_unknown_model_fail_closed(self):
        with mock.patch("core.client._provider_backend", return_value="cloud"), \
                mock.patch("core.client._model", return_value="mystery-model"):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is False
        assert caps.native_audio_out is False

    def test_probe_exception_fail_closed(self):
        with mock.patch("core.model_capabilities.detect_chat_capabilities", side_effect=RuntimeError("boom")), \
                mock.patch("core.client._provider_backend", return_value="cloud"), \
                mock.patch("core.client._model", return_value="x"):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is False
        assert caps.native_audio_out is False
        assert "probe failed" in caps.notes

    def test_local_llamacpp_audio_in_not_out(self):
        fake = types.SimpleNamespace(backend="llamacpp", model="omni_local", audio=True, source="llamacpp-props")
        with mock.patch("core.client._provider_backend", return_value="llamacpp"), \
                mock.patch("core.client._model", return_value="omni_local"), \
                mock.patch("core.model_capabilities.detect_chat_capabilities", return_value=fake):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is True
        assert caps.native_audio_out is False

    def test_cache_reuses_probe(self):
        detect = mock.Mock(return_value=types.SimpleNamespace(
            backend="cloud", model="mystery", audio=False, source="default"
        ))
        with mock.patch("core.client._provider_backend", return_value="cloud"), \
                mock.patch("core.client._model", return_value="mystery"), \
                mock.patch("core.model_capabilities.detect_chat_capabilities", detect):
            a = _run(C.probe_voice_caps(None, 1))
            b = _run(C.probe_voice_caps(None, 2))
        assert detect.call_count == 1
        assert a.native_audio_in is False and b.native_audio_out is False

    def test_empty_model_unknown_is_unsupported(self):
        with mock.patch("core.client._provider_backend", return_value="xai"), \
                mock.patch("core.client._model", return_value=""):
            caps = _run(C.probe_voice_caps(None, 1))
        assert caps.native_audio_in is False
        assert caps.native_audio_out is False


# --- voices ---------------------------------------------------------------------------------


class TestVoices:
    def test_list_and_default_match_kokoro_catalog(self):
        voices = V.list_voices()
        ids = [v.id for v in voices]
        assert V.default_voice_id() == "af_heart"
        assert "af_heart" in ids and "am_adam" in ids and "bf_emma" in ids
        assert all(v.engine == "kokoro" for v in voices)
        heart = next(v for v in voices if v.id == "af_heart")
        assert "Heart" in heart.name
        assert heart.description

    def test_resolve_voice_aliases(self):
        assert V.resolve_voice_id("af_bella") == "af_bella"
        assert V.resolve_voice_id("Heart") == "af_heart"
        assert V.resolve_voice_id("heart (female)") == "af_heart"
        assert V.resolve_voice_id("nonsense") == "af_heart"
        assert V.resolve_voice_id("") == "af_heart"


# --- STT format conversion ------------------------------------------------------------------


class TestSttConversion:
    def test_48k_stereo_pcm_becomes_16k_mono(self):
        pcm = _tone_pcm(0.3, 48000, 2)
        mixed, duration, extras = S.pcm_to_whisper_audio(pcm, 48000, 2)
        assert extras == []
        assert 0.29 < duration < 0.31
        assert abs(len(mixed) - int(0.3 * 16000)) <= 2
        assert max(abs(x) for x in mixed) > 0.05

    def test_wav_wrapper_is_accepted(self):
        pcm = _tone_pcm(0.25, 48000, 2)
        mixed, duration, _ = S.pcm_to_whisper_audio(_wav_bytes(pcm), 48000, 2)
        assert duration > 0.2
        assert len(mixed) > 1000

    def test_ogg_opus_is_decoded_through_ffmpeg(self):
        pcm = _tone_pcm(0.25, 48000, 2)

        def fake_run(args, **kwargs):
            return types.SimpleNamespace(returncode=0, stdout=pcm)

        with mock.patch("core.paths.find_ffmpeg", return_value="/usr/bin/ffmpeg"), \
                mock.patch.object(S.subprocess, "run", side_effect=fake_run):
            mixed, duration, _ = S.pcm_to_whisper_audio(b"OggS" + b"OpusHead" + b"\x00" * 32, 48000, 2)
        assert duration > 0.2
        assert len(mixed) > 1000

    def test_empty_and_short_clips(self):
        mixed, duration, extras = S.pcm_to_whisper_audio(b"", 48000, 2)
        assert mixed == [] and duration == 0.0 and extras == []
        short = _tone_pcm(0.02, 48000, 2)
        mixed, duration, _ = S.pcm_to_whisper_audio(short, 48000, 2)
        assert duration < S.MIN_SECONDS

    def test_stereo_overlap_keeps_channel_views(self):
        pcm = _tone_pcm(0.3, 48000, 2, split=True)
        _mixed, _duration, extras = S.pcm_to_whisper_audio(pcm, 48000, 2)
        assert len(extras) == 2
        assert extras[0] != extras[1]


# --- STT backends ---------------------------------------------------------------------------


def _fake_whisper(made, texts=(" hello  there ",), nsp=0.1):
    class WhisperModel:
        def __init__(self, name, **kw):
            made.append((name, kw))

        def transcribe(self, audio, **kw):
            made.append(("transcribe", kw, audio))
            segs = [FakeSeg(t, nsp=nsp) for t in texts]
            return iter(segs), FakeInfo()

        def close(self):
            made.append(("close",))

    return types.SimpleNamespace(WhisperModel=WhisperModel)


class TestSttBackends:
    def test_native_in_still_transcribes_with_whisper(self, tmp_path):
        made = []
        caps = VoiceCaps(True, False)
        backend = S.get_stt(caps)
        assert isinstance(backend, S.NativeSTTBackend)
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(made)}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            result = _run(backend.transcribe(_tone_pcm(0.4), 48000, 2))
        assert result.text == "hello there"
        assert made[0][0] == "small"
        assert S._model is not None

    def test_missing_native_in_lazy_loads_small_on_first_need(self, tmp_path):
        made = []
        caps = VoiceCaps(False, False)
        backend = S.get_stt(caps)
        assert isinstance(backend, S.WhisperSTTBackend)
        assert S._model is None
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(made)}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            empty = _run(backend.transcribe(b"", 48000, 2))
            assert empty.text == ""
            assert made == []  # empty clip is not a need
            result = _run(backend.transcribe(_tone_pcm(0.4), 48000, 2))
        assert made[0][0] == "small"
        assert made[0][1]["device"] == "cpu"
        assert made[0][1]["compute_type"] == "int8"
        assert made[0][1]["download_root"] == str(tmp_path)
        transcribe_kw = made[1][1]
        assert transcribe_kw["vad_filter"] is True
        assert transcribe_kw["condition_on_previous_text"] is False
        assert result.text == "hello there"
        assert result.language == "en"
        assert result.confidence > 0
        # second call reuses the loaded model
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(made)}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            _run(backend.transcribe(_tone_pcm(0.4), 48000, 2))
        loads = [row for row in made if isinstance(row, tuple) and row and row[0] == "small"]
        assert len(loads) == 1

    def test_unload_frees_model(self, tmp_path):
        made = []
        backend = S.get_stt(VoiceCaps(False, True))
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(made)}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            _run(backend.transcribe(_tone_pcm(0.4), 48000, 2))
            assert S._model is not None
            _run(backend.unload())
        assert S._model is None
        assert ("close",) in made

    def test_silent_and_noisy_nonspeech_return_empty(self, tmp_path):
        made = []
        backend = S.get_stt(VoiceCaps(False, False))
        with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(made, texts=("♪",), nsp=0.95)}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            silent = _run(backend.transcribe(_silence_pcm(0.4), 48000, 2))
            noisy = _run(backend.transcribe(_tone_pcm(0.4), 48000, 2))
        assert silent.text == ""
        assert made  # noisy non-silence still ran the model
        assert noisy.text == ""
        assert noisy.no_speech_prob >= 0.9

    def test_overlapping_channels_transcribed_when_mix_is_empty(self, tmp_path):
        calls = {"n": 0}

        class WhisperModel:
            def __init__(self, name, **kw):
                pass

            def transcribe(self, audio, **kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    return iter([FakeSeg("", nsp=0.9)]), FakeInfo()
                if calls["n"] == 2:
                    return iter([FakeSeg("left speaker")]), FakeInfo()
                return iter([FakeSeg("right speaker")]), FakeInfo()

        backend = S.get_stt(VoiceCaps(False, False))
        with mock.patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=WhisperModel)}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            result = _run(backend.transcribe(_tone_pcm(0.4, split=True), 48000, 2))
        assert "left speaker" in result.text and "right speaker" in result.text

    def test_whisper_missing_fail_closed(self, tmp_path):
        backend = S.get_stt(VoiceCaps(False, False))
        with mock.patch.dict(sys.modules, {"faster_whisper": None}), \
                mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)):
            # ImportError path: injecting None makes import fail
            result = _run(backend.transcribe(_tone_pcm(0.4), 48000, 2))
        assert result.text == ""

    def test_get_stt_switches_with_caps(self):
        native = S.get_stt(VoiceCaps(True, False))
        local = S.get_stt(VoiceCaps(False, False))
        assert native is S.get_stt(VoiceCaps(True, True))
        assert local is S.get_stt(VoiceCaps(False, True))
        assert native is not local


# --- TTS ------------------------------------------------------------------------------------


class FakeRunner:
    loads = 0

    def __init__(self, files=None):
        self.files = files
        self.closed = False
        self.said = []

    def load(self):
        FakeRunner.loads += 1

    def close(self):
        self.closed = True

    def say(self, text, voice):
        self.said.append((text, voice))
        n = 2400  # 0.1 s at 24 kHz
        return [0.2 * math.sin(2 * math.pi * 220 * i / 24000) for i in range(n)]


class TestTtsConversion:
    def test_24k_mono_to_48k_stereo_pcm(self):
        samples = [0.0, 0.5, -0.5, 0.25]
        pcm = T.mono_f32_to_discord_pcm(samples, 24000)
        # 4 samples at 24 kHz -> 8 frames at 48 kHz, stereo s16 -> 8 * 4 bytes
        assert len(pcm) == 8 * 2 * 2
        left, right = struct.unpack_from("<hh", pcm, 0)
        assert left == right
        # peak around the 0.5 sample after upsample
        values = struct.unpack("<" + "h" * (len(pcm) // 2), pcm)
        assert max(values) > 10000

    def test_empty_samples_make_empty_pcm(self):
        assert T.mono_f32_to_discord_pcm([], 24000) == b""

    def test_pcm_to_ogg_empty_without_audio(self):
        assert T.pcm_to_ogg_opus(b"") == b""


class TestTtsBackends:
    def test_native_out_still_synthesizes_pcm(self):
        FakeRunner.loads = 0
        backend = T.get_tts(VoiceCaps(False, True))
        assert isinstance(backend, T.NativeTTSBackend)
        created = []

        def factory():
            runner = FakeRunner()
            runner.load()
            created.append(runner)
            T._runner = runner
            return runner

        with mock.patch.object(T, "_get_runner", side_effect=factory):
            pcm = _run(backend.synthesize("hello", "af_heart"))
        assert len(created) == 1
        assert FakeRunner.loads == 1
        assert len(pcm) > 0
        assert len(pcm) % 4 == 0

    def test_missing_native_out_lazy_loads_and_returns_discord_pcm(self):
        FakeRunner.loads = 0
        backend = T.get_tts(VoiceCaps(True, False))
        assert isinstance(backend, T.KokoroTTSBackend)
        assert T._runner is None
        created = []

        def factory():
            runner = FakeRunner()
            runner.load()
            created.append(runner)
            T._runner = runner
            return runner

        with mock.patch.object(T, "_get_runner", side_effect=factory):
            empty = _run(backend.synthesize("   ", "af_heart"))
            assert empty == b""
            assert created == []  # blank text is not a need
            pcm = _run(backend.synthesize("Hello there.", "Heart"))
        assert len(created) == 1
        assert FakeRunner.loads == 1
        assert len(pcm) > 0
        assert len(pcm) % 4 == 0  # stereo s16
        # 0.1 s at 24 kHz -> ~0.1 s at 48 kHz stereo
        frames = len(pcm) // 4
        assert 4000 < frames < 6000

    def test_unknown_voice_falls_back_to_default(self):
        seen = []

        class Runner(FakeRunner):
            def say(self, text, voice):
                seen.append(voice)
                return super().say(text, voice)

        backend = T.get_tts(VoiceCaps(False, False))
        with mock.patch.object(T, "_get_runner", return_value=Runner()):
            _run(backend.synthesize("Hi", "not-a-voice"))
        assert seen == ["af_heart"]

    def test_unload_releases_runner(self):
        runner = FakeRunner()
        T._runner = runner
        backend = T.get_tts(VoiceCaps(False, False))
        _run(backend.unload())
        assert T._runner is None
        assert runner.closed is True

    def test_synthesize_runs_off_event_loop(self):
        backend = T.get_tts(VoiceCaps(False, False))
        with mock.patch.object(T.asyncio, "to_thread", wraps=T.asyncio.to_thread) as threaded, \
                mock.patch.object(T, "_get_runner", return_value=FakeRunner()):
            _run(backend.synthesize("Hi", "af_bella"))
        assert threaded.called

    def test_ogg_helper_invokes_ffmpeg_when_present(self, tmp_path):
        pcm = T.mono_f32_to_discord_pcm([0.1] * 240, 24000)
        fake_ogg = b"OggSfake"

        def fake_run(args, **kwargs):
            dst = args[-1]
            with open(dst, "wb") as handle:
                handle.write(fake_ogg)
            return types.SimpleNamespace(returncode=0)

        with mock.patch("core.paths.find_ffmpeg", return_value="/usr/bin/ffmpeg"), \
                mock.patch.object(T.subprocess, "run", side_effect=fake_run):
            out = T.pcm_to_ogg_opus(pcm)
        assert out == fake_ogg

    def test_get_tts_switches_with_caps(self):
        native = T.get_tts(VoiceCaps(False, True))
        local = T.get_tts(VoiceCaps(False, False))
        assert native is T.get_tts(VoiceCaps(True, True))
        assert local is T.get_tts(VoiceCaps(True, False))
        assert native is not local

    def test_kokoro_failure_returns_empty_pcm(self):
        backend = T.get_tts(VoiceCaps(False, False))
        with mock.patch.object(T, "_get_runner", side_effect=RuntimeError("missing")):
            pcm = _run(backend.synthesize("Hello", "af_heart"))
        assert pcm == b""


class TestNativeCapableModelsStillSpeak:
    """Gemini / Omni / gpt-4o-audio still get transcripts and PCM for live VC."""

    MODELS = (
        ("openrouter", "google/gemini-2.5-pro", True, False),
        ("openrouter", "qwen/qwen3-omni-30b", True, True),
        ("openrouter", "openai/gpt-4o-audio-preview", True, True),
    )

    def test_probe_still_reports_native_caps(self):
        for backend, model, audio_in, audio_out in self.MODELS:
            C.reset_for_tests()
            with mock.patch("core.client._provider_backend", return_value=backend), \
                    mock.patch("core.client._model", return_value=model):
                caps = _run(C.probe_voice_caps(None, 1))
            assert caps.native_audio_in is audio_in, model
            assert caps.native_audio_out is audio_out, model

    def test_live_turn_gets_transcript_and_pcm_for_native_models(self, tmp_path):
        pcm_in = _tone_pcm(0.4)
        for backend_name, model, _ain, _aout in self.MODELS:
            C.reset_for_tests()
            S.reset_for_tests()
            T.reset_for_tests()
            with mock.patch("core.client._provider_backend", return_value=backend_name), \
                    mock.patch("core.client._model", return_value=model):
                caps = _run(C.probe_voice_caps(None, 7))
            assert caps.native_audio_in is True, model
            made = []
            stt = S.get_stt(caps)
            tts = T.get_tts(caps)
            with mock.patch.dict(sys.modules, {"faster_whisper": _fake_whisper(made)}), \
                    mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)), \
                    mock.patch.object(T, "_get_runner", return_value=FakeRunner()):
                transcript = _run(stt.transcribe(pcm_in, 48000, 2))
                pcm_out = _run(tts.synthesize("Hey Alice, loud and clear!", "af_heart"))
            assert transcript.text == "hello there", model
            assert len(pcm_out) > 0 and len(pcm_out) % 4 == 0, model

    def test_voice_message_native_in_can_skip_stt_but_tts_still_returns_pcm(self):
        caps = VoiceCaps(True, False, "native-in")
        # Session attaches raw audio for native-in voice messages and may skip STT.
        # Replies still need PCM from synthesize().
        tts = T.get_tts(caps)
        with mock.patch.object(T, "_get_runner", return_value=FakeRunner()):
            pcm_out = _run(tts.synthesize("Hey Alice, loud and clear!", "am_adam"))
        assert len(pcm_out) > 0
        assert len(pcm_out) % 4 == 0


class TestVoiceRequirements:
    def test_voice_requirements_pin_kokoro_and_espeak(self):
        from pathlib import Path

        text = (Path(__file__).resolve().parents[1] / "requirements-voice.txt").read_text(encoding="utf-8")
        assert "kokoro-onnx==0.7.0" in text
        assert "espeakng-loader==0.2.4" in text
        assert "--hash=sha256:" in text
        blocks = [b for b in text.split("\n\n") if b.strip() and not b.lstrip().startswith("#")]
        names = set()
        for block in blocks:
            head = block.strip().splitlines()[0]
            assert "==" in head, head
            assert "--hash=sha256:" in block, head
            names.add(head.split("==")[0].lower())
        assert {"discord-ext-voice-recv", "kokoro-onnx", "espeakng-loader"} <= names
