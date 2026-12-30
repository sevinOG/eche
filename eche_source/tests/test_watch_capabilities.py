"""Regression tests for model capability detection, capability-aware watch_video, and audio fallback."""

from __future__ import annotations

import asyncio
import types
import unittest
from unittest import mock

from core import client as C
from core import model_capabilities as MC
from core import tools_watch as W
from core import watch_auto as WA
from core import watch_listen as L


def _run(coro):
    return asyncio.run(coro)


class TestModelCapabilities(unittest.TestCase):
    def test_cloud_video_and_audio_models(self):
        for backend, model in (
            ("openrouter", "google/gemini-2.5-pro"),
            ("openrouter", "google/gemini-2.5-flash"),
            ("openrouter", "gemini-2.0-flash"),
            ("openrouter", "qwen/qwen3-omni-30b"),
        ):
            caps = MC.capabilities_for_model(backend, model)
            self.assertTrue(caps.video, (backend, model))
            self.assertTrue(caps.audio, (backend, model))
            self.assertTrue(caps.image, (backend, model))
            self.assertEqual(caps.needs_for_video(), (False, False))

    def test_cloud_video_without_audio_models(self):
        for model in ("qwen/qwen3-vl-32b", "qwen/qwen2.5-vl-72b-instruct", "internvl2.5-78b"):
            caps = MC.capabilities_for_model("openrouter", model)
            self.assertTrue(caps.video, model)
            self.assertFalse(caps.audio, model)
            self.assertTrue(caps.image, model)
            self.assertEqual(caps.needs_for_video(), (False, True))

    def test_cloud_audio_without_video_models(self):
        caps = MC.capabilities_for_model("openrouter", "openai/gpt-4o-audio-preview")
        self.assertFalse(caps.video)
        self.assertTrue(caps.audio)
        self.assertTrue(caps.image)
        self.assertEqual(caps.needs_for_video(), (True, False))

    def test_cloud_image_only_models(self):
        for backend, model in (
            ("xai", "grok-4.20-0309-reasoning"),
            ("xai", "grok-4.7"),
            ("openrouter", "openai/gpt-4o"),
            ("openrouter", "anthropic/claude-sonnet-4"),
            ("meta", "llama-4-maverick"),
            ("cloud", "meta-llama/llama-4-scout-17b-16e-instruct"),
        ):
            caps = MC.capabilities_for_model(backend, model)
            self.assertFalse(caps.video, (backend, model))
            self.assertFalse(caps.audio, (backend, model))
            self.assertTrue(caps.image, (backend, model))
            self.assertEqual(caps.needs_for_video(), (True, True))

    def test_text_only_models(self):
        for backend, model in (
            ("cloud", "qwen/qwen3.8-27b"),
            ("ollama", "llama3"),
            ("openrouter", "openrouter/free"),
        ):
            caps = MC.capabilities_for_model(backend, model)
            self.assertFalse(caps.video, (backend, model))
            self.assertFalse(caps.audio, (backend, model))
            self.assertFalse(caps.image, (backend, model))
            self.assertEqual(caps.summary(), "text-only")

    def test_llamacpp_detects_mmproj_image_only(self):
        fake_entries = [
            types.SimpleNamespace(name="atomic_qwen4", path="/models/atomic_qwen4.gguf", mmproj="/models/mmproj.gguf"),
            types.SimpleNamespace(name="text_only_9b", path="/models/text_only_9b.gguf", mmproj=""),
        ]
        with mock.patch.object(MC, "_llamacpp_props_modalities", return_value=None),              mock.patch("core.runtime.gguf.discover", return_value=fake_entries):
            qwen = MC.detect_chat_capabilities("llamacpp", "atomic_qwen4")
            self.assertEqual((qwen.image, qwen.video, qwen.audio), (True, False, False))
            self.assertEqual(qwen.source, "llamacpp-mmproj")

            plain = MC.detect_chat_capabilities("llamacpp", "text_only_9b")
            self.assertEqual((plain.image, plain.video, plain.audio), (False, False, False))
            self.assertEqual(plain.source, "llamacpp-mmproj")

    def test_llamacpp_detects_props_modalities(self):
        with mock.patch.object(MC, "_llamacpp_props_modalities", return_value=(True, True)):
            caps = MC.detect_chat_capabilities("llamacpp", "omni_local")
            self.assertEqual((caps.image, caps.video, caps.audio), (True, False, True))
            self.assertEqual(caps.source, "llamacpp-props")

    def test_ollama_detects_show_capabilities(self):
        with mock.patch.object(MC, "_ollama_show_capabilities", return_value=["completion", "vision"]):
            caps = MC.detect_chat_capabilities("ollama", "qwen3-vl:4b")
            self.assertEqual((caps.image, caps.video, caps.audio), (True, False, False))
            self.assertEqual(caps.source, "ollama-show")


class TestWatchCapabilityMatrix(unittest.TestCase):
    def setUp(self):
        W._seen.clear()

    def tearDown(self):
        W._seen.clear()

    def test_native_video_and_audio_skips_frames_and_whisper(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="google/gemini-2.5-pro",
            image=True, video=True, audio=True, source="registry",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        with mock.patch.object(W, "probe_bytes", return_value=(18.0, True, True)) as m_probe,              mock.patch.object(W, "sample_frames") as m_frames,              mock.patch.object(W, "describe") as m_desc,              mock.patch.object(W, "hear") as m_hear,              mock.patch("core.chat_media.record_viewed", return_value=True) as m_audit:
            text = _run(W.watch(b"fake-mp4-bytes", "video/mp4", {"user_id": 1}, notes, caps=caps, media_out=media_out))
        m_probe.assert_called_once()
        m_frames.assert_not_called()
        m_desc.assert_not_called()
        m_hear.assert_not_called()
        m_audit.assert_called_once()
        self.assertEqual(len(media_out), 1)
        self.assertEqual(media_out[0]["type"], "video_url")
        self.assertTrue(media_out[0]["video_url"]["url"].startswith("data:video/mp4;base64,"))
        self.assertIn("Video attached natively", text)
        self.assertIn("Audio is included in the attached video.", text)
        self.assertIn("video: native", notes)
        self.assertIn("audio: native", notes)

    def test_native_video_without_audio_runs_whisper_only(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="qwen/qwen3-vl-32b",
            image=True, video=True, audio=False, source="registry",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        heard = L.Heard(L.HEARD, [{"start": 1.0, "end": 3.0, "text": "hello world"}])
        with mock.patch.object(W, "probe_bytes", return_value=(12.0, True, True)),              mock.patch.object(W, "sample_frames") as m_frames,              mock.patch.object(W, "describe") as m_desc,              mock.patch.object(W, "hear", return_value=heard) as m_hear,              mock.patch.object(W, "_blocked", return_value=False),              mock.patch("core.chat_media.record_viewed", return_value=True):
            text = _run(W.watch(b"fake-mp4-bytes-2", "video/mp4", {"user_id": 1}, notes, caps=caps, media_out=media_out))
        m_frames.assert_not_called()
        m_desc.assert_not_called()
        m_hear.assert_called_once()
        self.assertEqual(len(media_out), 1)
        self.assertEqual(media_out[0]["type"], "video_url")
        self.assertIn("Heard: [0:01] hello world", text)

    def test_native_video_too_long_falls_back_to_frames(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="google/gemini-2.5-pro",
            image=True, video=True, audio=False, source="registry",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        heard = L.Heard(L.NO_AUDIO)
        with mock.patch.object(W, "probe_bytes", return_value=(W.NATIVE_VIDEO_MAX_SECONDS + 30.0, True, False)),              mock.patch.object(W, "sample_frames", return_value=([(0.0, b"\xff\xd8frame")], 150.0, False)) as m_frames,              mock.patch.object(W, "describe", return_value="[0:00] scene\nOverall: clip") as m_desc,              mock.patch.object(W, "hear", return_value=heard),              mock.patch("core.chat_media.record_viewed", return_value=True):
            text = _run(W.watch(b"long-video", "video/mp4", {"user_id": 1}, notes, caps=caps, media_out=media_out))
        m_frames.assert_called_once()
        m_desc.assert_called_once()
        self.assertEqual(media_out, [])
        self.assertIn("video: fallback too_long", notes)
        self.assertIn("[0:00] scene", text)

    def test_native_video_too_large_falls_back_to_frames(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="google/gemini-2.5-pro",
            image=True, video=True, audio=False, source="registry",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        big = b"x" * (W.NATIVE_VIDEO_MAX_BYTES + 1)
        with mock.patch.object(W, "probe_bytes") as m_probe,              mock.patch.object(W, "sample_frames", return_value=([(0.0, b"\xff\xd8frame")], 20.0, False)) as m_frames,              mock.patch.object(W, "describe", return_value="[0:00] big\nOverall: big"),              mock.patch.object(W, "hear", return_value=L.Heard(L.NO_AUDIO)),              mock.patch("core.chat_media.record_viewed", return_value=True):
            _run(W.watch(big, "video/mp4", {"user_id": 1}, notes, caps=caps, media_out=media_out))
        m_probe.assert_not_called()
        m_frames.assert_called_once()
        self.assertEqual(media_out, [])
        self.assertIn("video: fallback too_large", notes)

    def test_native_audio_without_video_samples_frames_and_attaches_audio(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="openai/gpt-4o-audio-preview",
            image=True, video=False, audio=True, source="registry",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        with mock.patch.object(W, "sample_frames", return_value=([(0.0, b"\xff\xd8frame")], 10.0, True)),              mock.patch.object(W, "describe", return_value="[0:00] person talking\nOverall: talk"),              mock.patch.object(W, "extract_wav_bytes", return_value=b"RIFF" + b"0" * 5000),              mock.patch.object(W, "hear") as m_hear,              mock.patch("core.chat_media.record_viewed", return_value=True):
            text = _run(W.watch(b"vid-with-audio", "video/mp4", {"user_id": 1}, notes, caps=caps, media_out=media_out))
        m_hear.assert_not_called()
        self.assertEqual(len(media_out), 1)
        self.assertEqual(media_out[0]["type"], "input_audio")
        self.assertEqual(media_out[0]["input_audio"]["format"], "wav")
        self.assertIn("Audio is attached natively", text)
        self.assertIn("audio: native", notes)

    def test_image_only_model_keeps_existing_frame_and_whisper_behavior(self):
        caps = MC.ModelCapabilities(
            backend="llamacpp", model="atomic_qwen4",
            image=True, video=False, audio=False, source="llamacpp-mmproj",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        with mock.patch.object(W, "sample_frames", return_value=([(0.0, b"\xff\xd8frame")], 10.0, True)) as m_frames,              mock.patch.object(W, "describe", return_value="[0:00] cat\nOverall: cat"),              mock.patch.object(W, "hear", return_value=L.Heard(L.NOT_INSTALLED)),              mock.patch("core.chat_media.record_viewed", return_value=True):
            text = _run(W.watch(b"qwen-vid", "video/mp4", {"user_id": 1}, notes, caps=caps, media_out=media_out))
        m_frames.assert_called_once()
        self.assertEqual(media_out, [])
        self.assertIn("local speech-to-text isn't installed", text)

    def test_native_video_audit_fail_closed(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="google/gemini-2.5-pro",
            image=True, video=True, audio=True, source="registry",
        )
        media_out: list[dict] = []
        with mock.patch.object(W, "probe_bytes", return_value=(10.0, True, True)),              mock.patch("core.chat_media.record_viewed", return_value=False):
            with self.assertRaises(PermissionError):
                _run(W.watch(b"audit-fail-vid", "video/mp4", {"user_id": 1}, [], caps=caps, media_out=media_out))
        self.assertEqual(media_out, [])

    def test_native_audio_clip_skips_whisper(self):
        caps = MC.ModelCapabilities(
            backend="openrouter", model="google/gemini-2.5-pro",
            image=True, video=True, audio=True, source="registry",
        )
        notes: list[str] = []
        media_out: list[dict] = []
        with mock.patch.object(W, "probe_bytes", return_value=(8.0, False, True)),              mock.patch("core.chat_media.record_viewed", return_value=True),              mock.patch.object(L, "transcribe") as m_transcribe:
            text, status = _run(
                W.listen_clip(b"ID3mp3bytes", "audio/mpeg", {"user_id": 1}, notes, caps=caps, media_out=media_out)
            )
        m_transcribe.assert_not_called()
        self.assertEqual(status, "")
        self.assertEqual(len(media_out), 1)
        self.assertEqual(media_out[0]["type"], "input_audio")
        self.assertEqual(media_out[0]["input_audio"]["format"], "mp3")
        self.assertIn("Audio is attached natively", text)

    def test_client_native_media_safety_tokens_and_fallback(self):
        vpart = W.video_part(b"mp4data", "video/mp4")
        apart = W.audio_part(b"wavdata", "wav")
        msgs = [{"role": "user", "content": [{"type": "text", "text": "watch this"}, vpart, apart]}]
        self.assertTrue(C._messages_have_images(msgs))
        self.assertTrue(C._messages_have_native_media(msgs))
        self.assertGreaterEqual(C.image_parts_tokens([vpart]), 1000)
        self.assertGreaterEqual(C.image_parts_tokens([apart]), 256)
        self.assertTrue(C._images_rejected("video_url is not supported by this model"))
        self.assertTrue(C._images_rejected("input_audio unsupported content type"))

        # Even when precleared, _sanitize_outgoing must keep _request_images=True for native media.
        tok = C.set_precleared_images([vpart, apart])
        try:
            C._sanitize_outgoing(msgs)
            self.assertTrue(C._request_images.get())
        finally:
            C.reset_precleared_images(tok)
            C._request_images.set(False)

        # Flattening removes native media parts cleanly.
        self.assertTrue(C._flatten_image_messages(msgs))
        self.assertIsInstance(msgs[0]["content"], str)
        self.assertIn(C.IMAGES_DROPPED_NOTE, msgs[0]["content"])

    def test_watch_prompt_native_media_variant(self):
        p = WA.watch_prompt("user asked what happens", "Video, 0:10 long.", has_native_media=True)
        self.assertIn("attached natively", p)
        p_legacy = WA.watch_prompt("user asked what happens", "Video, 0:10 long.")
        self.assertNotIn("attached natively", p_legacy)


if __name__ == "__main__":
    unittest.main()
