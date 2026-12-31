"""Discord voice-message helpers. Mock Discord objects and HTTP; no network.

Decode/encode use local ffmpeg (already required by Eche). Nothing here talks
to Discord, a bot token, or a real server.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import math
import struct
import unittest
from types import SimpleNamespace
from unittest import mock

from voice import voice_message as VM


def run(coro):
    return asyncio.run(coro)


def sine_pcm(seconds=0.25, freq=440.0, amplitude=12000, sample_rate=48000, channels=2):
    n = int(sample_rate * seconds)
    frames = bytearray()
    for i in range(n):
        sample = int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
        frames += struct.pack("<h", sample) * channels
    return bytes(frames)


class FakeFlags:
    def __init__(self, voice=False, value=0):
        self.voice = voice
        self.value = value if value else (VM.IS_VOICE_MESSAGE_FLAG if voice else 0)


class FakeAttachment:
    def __init__(
        self,
        data=b"ogg",
        *,
        filename="voice-message.ogg",
        content_type="audio/ogg",
        duration=None,
        waveform=None,
        voice=None,
    ):
        self.filename = filename
        self.content_type = content_type
        self.duration = duration
        self.waveform = waveform
        self._voice = voice
        self.read = mock.AsyncMock(return_value=data)

    def is_voice_message(self):
        if self._voice is not None:
            return self._voice
        return self.duration is not None and self.waveform is not None


class FakeHTTP:
    def __init__(self, upload=None, send=None, fail_on=None):
        self.calls = []
        self.upload = upload or {
            "attachments": [
                {
                    "id": 0,
                    "upload_url": "https://upload.example/voice",
                    "upload_filename": "uploads/voice-message.ogg",
                }
            ]
        }
        self.send = send or {"id": "99"}
        self.fail_on = fail_on

    async def request(self, route, **kwargs):
        self.calls.append((route, kwargs))
        if self.fail_on and self.fail_on in (route.path, route.url):
            raise RuntimeError(f"http failed: {route.path}")
        if route.path.endswith("/attachments"):
            return self.upload
        if route.path.endswith("/messages"):
            return self.send
        raise AssertionError(f"unexpected route {route.method} {route.path}")


class FakeChannel:
    def __init__(self, channel_id=111):
        self.id = channel_id
        self.send = mock.AsyncMock()


class FakeMessage:
    def __init__(
        self,
        *,
        flags=None,
        attachments=None,
        http=None,
        channel=None,
        message_id=42,
        guild_id=7,
    ):
        self.flags = flags if flags is not None else FakeFlags()
        self.attachments = list(attachments or [])
        self.channel = channel or FakeChannel()
        self.id = message_id
        self.guild = SimpleNamespace(id=guild_id)
        self._state = SimpleNamespace(http=http or FakeHTTP())
        self.reply = mock.AsyncMock()


class FakePutResponse:
    def __init__(self, status=200):
        self.status = status

    async def read(self):
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, status=200):
        self.status = status
        self.puts = []

    def put(self, url, data=None, headers=None):
        self.puts.append({"url": url, "data": data, "headers": headers})
        return FakePutResponse(self.status)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class DetectionTests(unittest.TestCase):
    def test_flag_marks_voice_message(self):
        msg = FakeMessage(flags=FakeFlags(voice=True), attachments=[])
        self.assertTrue(VM.is_voice_message(msg))

    def test_raw_flag_bits(self):
        msg = FakeMessage(flags=VM.IS_VOICE_MESSAGE_FLAG, attachments=[])
        self.assertTrue(VM.is_voice_message(msg))

    def test_discord_py_attachment_helper(self):
        att = FakeAttachment(duration=1.2, waveform=b"\x10\x20", voice=True)
        msg = FakeMessage(attachments=[att])
        self.assertTrue(VM.is_voice_message(msg))

    def test_audio_attachment_with_duration_only(self):
        att = FakeAttachment(duration=0.8, waveform=None, voice=False)
        msg = FakeMessage(attachments=[att])
        self.assertTrue(VM.is_voice_message(msg))

    def test_audio_attachment_with_waveform_only(self):
        att = FakeAttachment(duration=None, waveform=b"\x01\x02", voice=False)
        msg = FakeMessage(attachments=[att])
        self.assertTrue(VM.is_voice_message(msg))

    def test_plain_audio_file_is_not_a_voice_message(self):
        att = FakeAttachment(
            filename="song.mp3",
            content_type="audio/mpeg",
            duration=None,
            waveform=None,
            voice=False,
        )
        msg = FakeMessage(attachments=[att])
        self.assertFalse(VM.is_voice_message(msg))

    def test_image_with_duration_is_not_a_voice_message(self):
        att = FakeAttachment(
            filename="clip.mp4",
            content_type="video/mp4",
            duration=3.0,
            waveform=None,
            voice=False,
        )
        # video is not audio; duration alone on a video should not count
        # unless discord.py's is_voice_message() is true.
        att.is_voice_message = lambda: False
        msg = FakeMessage(attachments=[att])
        self.assertFalse(VM.is_voice_message(msg))

    def test_text_message_is_not_voice(self):
        msg = FakeMessage(flags=FakeFlags(voice=False), attachments=[])
        self.assertFalse(VM.is_voice_message(msg))
        self.assertFalse(VM.is_voice_message(None))

    def test_contract_signature(self):
        self.assertEqual(
            str(inspect.signature(VM.is_voice_message)),
            "(message) -> 'bool'",
        )
        self.assertEqual(
            str(inspect.signature(VM.fetch_voice_audio)),
            "(message) -> 'tuple[bytes, int, int]'",
        )
        self.assertEqual(
            str(inspect.signature(VM.send_voice_reply)),
            "(message, pcm: 'bytes', text_fallback: 'str') -> 'None'",
        )


class WaveformDurationTests(unittest.TestCase):
    def test_duration_from_pcm_length(self):
        pcm = sine_pcm(seconds=0.5)
        self.assertAlmostEqual(VM.pcm_duration_secs(pcm), 0.5, places=5)

    def test_waveform_is_bytes_capped_at_256(self):
        pcm = sine_pcm(seconds=0.35, amplitude=20000)
        wave = VM.compute_waveform(pcm)
        self.assertIsInstance(wave, bytes)
        self.assertGreaterEqual(len(wave), 1)
        self.assertLessEqual(len(wave), 256)
        self.assertTrue(any(b > 0 for b in wave))

    def test_long_clip_downsamples_to_256(self):
        # 30 s at 100 ms windows = 300 peaks, must shrink to 256.
        pcm = sine_pcm(seconds=30.0, amplitude=8000)
        wave = VM.compute_waveform(pcm)
        self.assertEqual(len(wave), 256)

    def test_silence_waveform_is_zeros(self):
        pcm = b"\x00\x00" * 48000 * 2  # 1 second of stereo silence
        wave = VM.compute_waveform(pcm)
        self.assertTrue(wave)
        self.assertEqual(set(wave), {0})

    def test_waveform_base64_roundtrip(self):
        raw = bytes(range(16))
        encoded = VM.encode_waveform_b64(raw)
        self.assertEqual(base64.b64decode(encoded), raw)

    def test_waveform_base64_caps_at_256(self):
        encoded = VM.encode_waveform_b64(bytes([7] * 300))
        self.assertEqual(len(base64.b64decode(encoded)), 256)


class CodecTests(unittest.TestCase):
    def test_encode_produces_ogg_opus(self):
        pcm = sine_pcm(seconds=0.2)
        ogg = VM.encode_pcm_to_ogg_opus(pcm)
        self.assertTrue(ogg.startswith(b"OggS"))
        self.assertGreater(len(ogg), 32)

    def test_decode_restores_pcm_shape(self):
        pcm = sine_pcm(seconds=0.2)
        ogg = VM.encode_pcm_to_ogg_opus(pcm)
        decoded = VM.decode_ogg_opus_to_pcm(ogg)
        self.assertEqual(len(decoded) % 4, 0)
        # Opus priming can add a few frames; duration should stay close.
        self.assertAlmostEqual(
            VM.pcm_duration_secs(decoded),
            VM.pcm_duration_secs(pcm),
            delta=0.05,
        )

    def test_fetch_downloads_and_decodes(self):
        pcm = sine_pcm(seconds=0.2)
        ogg = VM.encode_pcm_to_ogg_opus(pcm)
        att = FakeAttachment(data=ogg, duration=0.2, waveform=b"\x10", voice=True)
        msg = FakeMessage(flags=FakeFlags(voice=True), attachments=[att])
        out, rate, channels = run(VM.fetch_voice_audio(msg))
        att.read.assert_awaited()
        self.assertEqual(rate, 48000)
        self.assertEqual(channels, 2)
        self.assertEqual(len(out) % 4, 0)
        self.assertGreater(len(out), 0)

    def test_fetch_rejects_non_voice_message(self):
        msg = FakeMessage(attachments=[])
        with self.assertRaises(VM.VoiceMessageError):
            run(VM.fetch_voice_audio(msg))

    def test_fetch_does_not_import_watch_helpers(self):
        source = inspect.getsource(VM)
        self.assertNotIn("tools_watch", source)
        self.assertNotIn("watch_listen", source)
        self.assertNotIn("watch_video", source)
        self.assertNotIn("watch_auto", source)


class SendTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.session_patch = mock.patch(
            "voice.voice_message.aiohttp.ClientSession",
            return_value=self.session,
        )
        self.session_patch.start()
        self.addCleanup(self.session_patch.stop)

    def _voice_message(self, http=None):
        return FakeMessage(
            flags=FakeFlags(voice=True),
            attachments=[FakeAttachment(duration=0.2, waveform=b"\x01", voice=True)],
            http=http or FakeHTTP(),
        )

    def test_send_sets_flag_duration_waveform_and_upload_flow(self):
        http = FakeHTTP()
        msg = self._voice_message(http)
        pcm = sine_pcm(seconds=0.25, amplitude=16000)
        run(VM.send_voice_reply(msg, pcm, "fallback text"))

        msg.reply.assert_not_called()
        self.assertEqual(len(http.calls), 2)

        reserve_route, reserve_kw = http.calls[0]
        self.assertEqual(reserve_route.method, "POST")
        self.assertEqual(reserve_route.path, "/channels/{channel_id}/attachments")
        files = reserve_kw["json"]["files"]
        self.assertEqual(files[0]["filename"], "voice-message.ogg")
        self.assertGreater(files[0]["file_size"], 0)

        self.assertEqual(len(self.session.puts), 1)
        put = self.session.puts[0]
        self.assertEqual(put["url"], "https://upload.example/voice")
        self.assertTrue(put["data"].startswith(b"OggS"))
        self.assertEqual(put["headers"]["Content-Type"], "audio/ogg")

        send_route, send_kw = http.calls[1]
        self.assertEqual(send_route.method, "POST")
        self.assertEqual(send_route.path, "/channels/{channel_id}/messages")
        payload = send_kw["json"]
        self.assertEqual(payload["flags"], 1 << 13)
        self.assertNotIn("content", payload)
        attachment = payload["attachments"][0]
        self.assertEqual(attachment["filename"], "voice-message.ogg")
        self.assertEqual(attachment["uploaded_filename"], "uploads/voice-message.ogg")
        self.assertAlmostEqual(attachment["duration_secs"], 0.25, places=5)
        wave = base64.b64decode(attachment["waveform"])
        self.assertGreaterEqual(len(wave), 1)
        self.assertLessEqual(len(wave), 256)
        self.assertEqual(payload["message_reference"]["message_id"], "42")

    def test_fallback_when_encode_fails(self):
        msg = self._voice_message()
        with mock.patch.object(
            VM, "encode_pcm_to_ogg_opus", side_effect=VM.VoiceMessageError("encode")
        ):
            run(VM.send_voice_reply(msg, sine_pcm(0.1), "sorry, text instead"))
        msg.reply.assert_awaited_once_with("sorry, text instead")
        self.assertEqual(msg._state.http.calls, [])

    def test_fallback_when_upload_reservation_fails(self):
        http = FakeHTTP(fail_on="/channels/{channel_id}/attachments")
        msg = self._voice_message(http)
        run(VM.send_voice_reply(msg, sine_pcm(0.1), "text fallback"))
        msg.reply.assert_awaited_once_with("text fallback")

    def test_fallback_when_put_fails(self):
        self.session.status = 500
        msg = self._voice_message()
        run(VM.send_voice_reply(msg, sine_pcm(0.1), "put failed"))
        msg.reply.assert_awaited_once_with("put failed")

    def test_fallback_when_message_post_fails(self):
        http = FakeHTTP(fail_on="/channels/{channel_id}/messages")
        msg = self._voice_message(http)
        run(VM.send_voice_reply(msg, sine_pcm(0.1), "post failed"))
        msg.reply.assert_awaited_once_with("post failed")

    def test_fallback_when_pcm_empty(self):
        msg = self._voice_message()
        run(VM.send_voice_reply(msg, b"", "empty pcm"))
        msg.reply.assert_awaited_once_with("empty pcm")

    def test_fallback_uses_channel_send_without_reply(self):
        msg = self._voice_message()
        msg.reply = None
        with mock.patch.object(
            VM, "encode_pcm_to_ogg_opus", side_effect=RuntimeError("boom")
        ):
            run(VM.send_voice_reply(msg, sine_pcm(0.1), "channel fallback"))
        msg.channel.send.assert_awaited_once_with("channel fallback")
