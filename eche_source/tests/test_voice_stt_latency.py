"""Voice STT latency work: device/model choice, single worker, timing fields,
queued-speech cooldown, and wake-name variants used as a direct address."""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
import types
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import stt as S  # noqa: E402
from voice.capabilities import VoiceCaps  # noqa: E402
from voice.turns import TurnConfig, TurnCoordinator, is_addressed_to_bot  # noqa: E402
from voice.stt import Transcript  # noqa: E402


def _run(coro):
    return asyncio.run(coro)


def _tone_pcm(seconds=0.5, rate=48000, channels=2, amp=6000):
    import math
    import struct

    n = int(seconds * rate)
    out = bytearray()
    for i in range(n):
        v = int(amp * math.sin(2 * math.pi * 220 * i / rate))
        out += struct.pack("<h", v) * channels
    return bytes(out)


class FakeSeg:
    def __init__(self, text, nsp=0.1, lp=-0.2):
        self.text = text
        self.no_speech_prob = nsp
        self.avg_logprob = lp


class FakeInfo:
    language = "en"
    duration = 0.5


def _fake_module(made, cuda_fail=False, cuda_infer_fail=False):
    class WhisperModel:
        def __init__(self, name, **kw):
            made.append((name, kw))
            self.device = kw.get("device")
            if cuda_fail and self.device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found")

        def transcribe(self, audio, **kw):
            made.append(("transcribe", self.device, kw))
            if cuda_infer_fail and self.device == "cuda":
                raise RuntimeError("CUDA failed")
            return iter([FakeSeg(" hello eche ")]), FakeInfo()

        def close(self):
            made.append(("close", self.device))

    return types.SimpleNamespace(WhisperModel=WhisperModel)


def setup_function(_fn):
    S.reset_for_tests()
    S._cuda_failed = False


# --- wake name ---------------------------------------------------------------


def test_wake_variants_match_as_direct_address():
    for text in (
        "Edgy, are you there?",
        "Edgey, tell me a joke",
        "Itchy, what do you think?",
        "Etchy, are you there?",
        "Echy, how is it going?",
        "Eachy, are you listening?",
        "Hey ecchi, what time is it?",
        "Echi, you there?",
        "Eggy, say something",
        "Eddy, are you there?",
        "Eddie, are you there?",
        "are you there, edgy?",
        "Hello, eddy, what is up",
        "Edgie, are you there?",
    ):
        assert is_addressed_to_bot(text), text


def test_wake_variants_do_not_match_ordinary_use():
    for text in (
        "this sweater is itchy",
        "that joke was edgy",
        "that is so edgy",
        "on the edge of the table",
        "each of you should look",
        "Eddie Vedder is playing tonight",
        "I told etchy a joke yesterday",
        "we had eggy bread",
    ):
        assert not is_addressed_to_bot(text), text


def test_core_name_still_matches_anywhere():
    assert is_addressed_to_bot("what do you think eche")
    assert not is_addressed_to_bot("Echo, what time is it?")


# --- STT settings ------------------------------------------------------------


def test_default_hint_is_initial_prompt_with_pronunciation():
    hint = S._name_hint()
    assert hint == {"initial_prompt": "Eche (pronounced ecchi)"}
    with mock.patch.dict(os.environ, {"ECHE_VOICE_STT_HINT": "off"}):
        assert S._name_hint() == {}


def test_default_language_is_english_and_auto_restores_detection():
    assert S._language_for("small") == "en"
    assert S._language_for("small.en") == "en"
    with mock.patch.dict(os.environ, {"ECHE_VOICE_STT_LANGUAGE": "auto"}):
        assert S._language_for("small") is None


def test_model_setting_accepts_known_names_only():
    assert S._whisper_name() == "small"
    with mock.patch.dict(os.environ, {"ECHE_VOICE_STT_MODEL": "distil-small.en"}):
        assert S._whisper_name() == "distil-small.en"
    with mock.patch.dict(os.environ, {"ECHE_VOICE_STT_MODEL": "not-a-model"}):
        assert S._whisper_name() == "small"


def test_cpu_when_no_cuda_device():
    with mock.patch.object(S, "_cuda_device_count", return_value=0):
        assert S._pick_device() == ("cpu", "int8")


def test_cuda_load_failure_falls_back_to_cpu(tmp_path):
    made = []
    backend = S.get_stt(VoiceCaps(False, False))
    with mock.patch.dict(sys.modules, {"faster_whisper": _fake_module(made, cuda_fail=True)}), \
            mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)), \
            mock.patch.object(S, "_cuda_device_count", return_value=1):
        result = _run(backend.transcribe(_tone_pcm(), 48000, 2))
    devices = [kw["device"] for row in made if isinstance(row, tuple) and len(row) == 2 and isinstance(row[1], dict) for kw in [row[1]]]
    assert devices == ["cuda", "cpu"]
    assert result.text == "hello eche"
    assert S._device == "cpu"


def test_cuda_used_when_available(tmp_path):
    made = []
    backend = S.get_stt(VoiceCaps(False, False))
    with mock.patch.dict(sys.modules, {"faster_whisper": _fake_module(made)}), \
            mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)), \
            mock.patch.object(S, "_cuda_device_count", return_value=1):
        result = _run(backend.transcribe(_tone_pcm(), 48000, 2))
    loads = [row[1] for row in made if len(row) == 2 and isinstance(row[1], dict)]
    assert loads[0]["device"] == "cuda"
    assert loads[0]["compute_type"] == "int8_float16"
    assert result.text == "hello eche"
    assert result.audio_s > 0.4
    assert result.stt_segment_ms >= 0.0


def test_transcribe_passes_language_and_hint(tmp_path):
    made = []
    backend = S.get_stt(VoiceCaps(False, False))
    with mock.patch.dict(sys.modules, {"faster_whisper": _fake_module(made)}), \
            mock.patch.object(S, "_whisper_folder", return_value=str(tmp_path)), \
            mock.patch.object(S, "_cuda_device_count", return_value=0):
        _run(backend.transcribe(_tone_pcm(), 48000, 2))
    calls = [row for row in made if row[0] == "transcribe"]
    assert calls[0][2]["language"] == "en"
    assert calls[0][2]["initial_prompt"] == "Eche (pronounced ecchi)"


def test_single_worker_runs_segments_one_at_a_time_in_order():
    order = []
    active = {"n": 0, "max": 0}
    lock = threading.Lock()

    class Backend(S.WhisperSTTBackend):
        def _transcribe_sync(self, pcm, sample_rate, channels, queued=None):
            with lock:
                active["n"] += 1
                active["max"] = max(active["max"], active["n"])
            time.sleep(0.05)
            order.append(pcm)
            with lock:
                active["n"] -= 1
            t = Transcript("ok", 0.9, 0.1, "en", 0.5)
            if queued is not None:
                t.stt_queue_ms = (time.monotonic() - queued) * 1000.0
            return t

    async def go():
        b = Backend()
        return await asyncio.gather(*(b.transcribe(bytes([i]), 48000, 2) for i in range(4)))

    results = _run(go())
    assert active["max"] == 1
    assert order == [bytes([i]) for i in range(4)]
    assert results[-1].stt_queue_ms > 50


# --- queued speech skips the post-reply cooldown -----------------------------


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def test_speech_queued_during_reply_skips_min_reply_interval():
    clk = Clock()
    coord = TurnCoordinator(TurnConfig(addressing="always", debounce_s=0.45, min_reply_interval_s=2.5), clock=clk)
    coord.on_transcript(1, "A", Transcript("hello there friend", 0.9, 0.01, "en", 1.0))
    clk.advance(0.5)
    assert coord.flush_ready().action == "respond"
    coord.mark_generation_started(speaker_id=1)
    clk.advance(3.0)
    d = coord.on_transcript(2, "B", Transcript("and another thing to say", 0.9, 0.01, "en", 1.0))
    assert d.reason == "in_flight_queued"
    clk.advance(1.0)
    coord.mark_generation_finished(spoke=True, speaker_id=1)
    clk.advance(0.5)
    ready = coord.flush_ready()
    assert ready.action == "respond", ready
    assert len(ready.utterances) == 1


def test_new_speech_after_reply_still_waits_min_reply_interval():
    clk = Clock()
    coord = TurnCoordinator(TurnConfig(addressing="always", debounce_s=0.0, min_reply_interval_s=2.5), clock=clk)
    coord.mark_generation_started(speaker_id=1)
    coord.mark_generation_finished(spoke=True, speaker_id=1)
    clk.advance(0.5)
    d = coord.on_transcript(1, "A", Transcript("something new to say", 0.9, 0.01, "en", 1.0))
    assert d.reason == "rate_limited"
