"""Tests for the isolated whisper.cpp (Vulkan GPU) STT backend and fallback."""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import struct
import threading
import wave
import zipfile
from pathlib import Path
from unittest import mock

import pytest

from voice import stage_log
from voice import stt as S
from voice import whispercpp_stt as W


@pytest.fixture(autouse=True)
def _clean_stt_state():
    S.reset_for_tests()
    stage_log.reset_for_tests()
    yield
    S.reset_for_tests()
    stage_log.reset_for_tests()


class _FakeResp:
    def __init__(self, status_code=200, body=b'', json_data=None, chunks=None):
        self.status_code = status_code
        self._body = body
        self._json = json_data
        self._chunks = chunks if chunks is not None else ([body] if body else [])
        self.closed = False

    def iter_content(self, chunk_size=1024):
        for c in self._chunks:
            yield c

    def json(self):
        if isinstance(self._json, Exception):
            raise self._json
        return self._json

    def close(self):
        self.closed = True


class _FakeProc:
    def __init__(self, stderr_lines=(), returncode=None):
        self.pid = 42424
        self._rc = returncode
        self.terminated = False
        self.killed = False
        raw = b''.join((line + '\n').encode('utf-8') for line in stderr_lines)
        self.stderr = io.BytesIO(raw)

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        if self._rc is None:
            self._rc = 0

    def kill(self):
        self.killed = True
        if self._rc is None:
            self._rc = -9

    def wait(self, timeout=None):
        if self._rc is None:
            self._rc = 0
        return self._rc


def _make_speech_pcm(seconds: float = 0.5, rate: int = 48000, channels: int = 2) -> bytes:
    import math
    frames = int(seconds * rate)
    out = []
    for i in range(frames):
        val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / rate))
        for _ in range(channels):
            out.append(val)
    return struct.pack('<' + 'h' * len(out), *out)


# --- WAV encoding & verbose_json parsing ------------------------------------


def test_samples_to_wav_bytes_roundtrip():
    samples = [0.0, 0.5, -0.5, 1.5, -1.5]
    wav_data = W.samples_to_wav_bytes(samples, sample_rate=16000)
    with wave.open(io.BytesIO(wav_data), 'rb') as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == len(samples)
        pcm = struct.unpack('<' + 'h' * len(samples), wf.readframes(len(samples)))
    assert pcm[0] == 0
    assert pcm[3] == 32767
    assert pcm[4] == -32768


def test_parse_verbose_json_maps_confidence_and_filters_no_speech():
    payload = {
        'language': 'english',
        'duration': 3.5,
        'text': 'Eche hello [noise]',
        'segments': [
            {'text': ' Eche, hello! ', 'avg_logprob': -0.2, 'no_speech_prob': 0.05},
            {'text': ' hallucination ', 'avg_logprob': -0.1, 'no_speech_prob': 0.92},
        ],
    }
    res = W.parse_verbose_json(payload, fallback_duration_s=1.0)
    assert res['text'] == 'Eche, hello!'
    assert res['language'] == 'en'
    assert res['duration_s'] == pytest.approx(3.5)
    assert res['no_speech_prob'] == pytest.approx(0.05)
    assert 0.80 < res['confidence'] < 0.83


def test_parse_verbose_json_all_filtered_returns_empty():
    payload = {
        'language': 'en',
        'duration': 1.2,
        'segments': [
            {'text': 'uh', 'avg_logprob': -0.8, 'no_speech_prob': 0.85},
        ],
    }
    res = W.parse_verbose_json(payload)
    assert res['text'] == ''
    assert res['confidence'] == 0.0
    assert res['no_speech_prob'] == pytest.approx(0.85)


def test_parse_verbose_json_top_level_text_fallback():
    res = W.parse_verbose_json({'text': 'hello world', 'language': 'english'}, fallback_duration_s=2.0)
    assert res['text'] == 'hello world'
    assert res['language'] == 'en'
    assert res['duration_s'] == pytest.approx(2.0)
    assert res['confidence'] == pytest.approx(0.6)
    assert res['no_speech_prob'] == 0.0


# --- Verified download & bundle extraction ----------------------------------


def test_download_verified_file_resumes_and_verifies_sha(tmp_path):
    full = b'0123456789abcdef' * 4
    sha = hashlib.sha256(full).hexdigest()
    dest = tmp_path / 'model.bin'
    part = dest.with_suffix('.bin.part')
    part.write_bytes(full[:16])
    seen_headers = []

    def fake_get(url, headers=None, **kwargs):
        seen_headers.append(dict(headers or {}))
        return _FakeResp(status_code=206, body=full[16:])

    ok, path, err = W.download_verified_file(
        url='https://example.test/model.bin',
        dest=dest,
        expected_size=len(full),
        expected_sha256=sha,
        http_get=fake_get,
    )
    assert ok and path == dest and err == ''
    assert dest.read_bytes() == full
    assert seen_headers[0].get('Range') == 'bytes=16-'

    # Second call reuses existing verified file without HTTP.
    called = []
    ok2, path2, err2 = W.download_verified_file(
        url='https://example.test/model.bin',
        dest=dest,
        expected_size=len(full),
        expected_sha256=sha,
        http_get=lambda *a, **k: called.append(1),
    )
    assert ok2 and path2 == dest and not called


def test_download_verified_file_retries_once_on_bad_sha_then_fails(tmp_path):
    dest = tmp_path / 'bad.bin'
    calls = []

    def fake_get(url, **kwargs):
        calls.append(1)
        return _FakeResp(status_code=200, body=b'wrong')

    ok, path, err = W.download_verified_file(
        url='https://example.test/bad.bin',
        dest=dest,
        expected_size=5,
        expected_sha256='0' * 64,
        http_get=fake_get,
    )
    assert not ok and path is None
    assert 'sha256_mismatch' in err
    assert len(calls) == 2


def test_extract_whisper_bundle_success_and_rejects_traversal(tmp_path):
    good_zip = tmp_path / 'good.zip'
    with zipfile.ZipFile(good_zip, 'w') as zf:
        zf.writestr('Release/whisper-server.exe', b'MZ-server')
        zf.writestr('Release/ggml-vulkan.dll', b'MZ-vk')
        zf.writestr('Release/whisper.dll', b'MZ-w')
        zf.writestr('README.txt', b'ignored')
    ok, exe, err = W.extract_whisper_bundle(good_zip, tmp_path / 'bin')
    assert ok and err == ''
    assert exe == tmp_path / 'bin' / 'whisper-server.exe'
    assert (tmp_path / 'bin' / 'ggml-vulkan.dll').is_file()
    assert not (tmp_path / 'bin' / 'README.txt').exists()

    bad_zip = tmp_path / 'bad.zip'
    with zipfile.ZipFile(bad_zip, 'w') as zf:
        zf.writestr('../escape.dll', b'nope')
    ok2, exe2, err2 = W.extract_whisper_bundle(bad_zip, tmp_path / 'bin2')
    assert not ok2 and exe2 is None and err2 == 'whispercpp_zip_unsafe_path'


def test_ensure_whisper_server_exe_override_and_mirror_fallback(tmp_path):
    custom = tmp_path / 'my-whisper-server'
    custom.write_bytes(b'bin')
    with mock.patch.dict(os.environ, {'ECHE_VOICE_STT_WHISPER_SERVER_EXE': str(custom)}):
        ok, path, err = W.ensure_whisper_server_exe(root_dir=tmp_path)
    assert ok and path == custom and err == ''

    # Simulate Windows with primary mirror failing (404) and second mirror succeeding.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('whisper-server.exe', b'MZ-s')
        zf.writestr('ggml-vulkan.dll', b'MZ-v')
    zip_bytes = buf.getvalue()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    sources = (
        W.BinarySourceSpec('primary', 'https://a.test/1.zip', '1.zip', 10, 'a' * 64),
        W.BinarySourceSpec('mirror', 'https://b.test/2.zip', '2.zip', len(zip_bytes), zip_sha),
    )

    def fake_get(url, **kwargs):
        if 'a.test' in url:
            return _FakeResp(status_code=404)
        return _FakeResp(status_code=200, body=zip_bytes)

    with mock.patch.object(W.os, 'name', 'nt'):
        ok, path, err = W.ensure_whisper_server_exe(
            root_dir=tmp_path / 'win',
            http_get=fake_get,
            has_vulkan=lambda: True,
            sources=sources,
        )
    assert ok and path is not None and path.name == 'whisper-server.exe' and err == ''


# --- Server lifecycle, retries & inference client ---------------------------


def test_server_lifecycle_vulkan_detection_and_inference(tmp_path):
    exe = tmp_path / 'whisper-server.exe'
    mod = tmp_path / 'ggml-small.en-q5_1.bin'
    exe.write_bytes(b'x')
    mod.write_bytes(b'y')
    procs = []
    seen_post = []

    def fake_popen(argv, **kwargs):
        p = _FakeProc(stderr_lines=['ggml_vulkan: Found 1 Vulkan devices:', 'AMD Radeon RX 7900 XTX'])
        procs.append((argv, p))
        return p

    def fake_get(url, timeout=1.0):
        assert url.endswith('/health')
        return _FakeResp(status_code=200, json_data={'status': 'ok'})

    def fake_post(url, data=None, files=None, timeout=30.0):
        seen_post.append((url, data, files))
        return _FakeResp(
            status_code=200,
            json_data={
                'language': 'english',
                'duration': 0.5,
                'segments': [{'text': 'Eche are you there?', 'avg_logprob': -0.15, 'no_speech_prob': 0.02}],
            },
        )

    srv = W.WhisperCppSTTServer(
        resolve_exe=lambda cancel=None: (True, exe, ''),
        resolve_model=lambda spec=None, cancel=None: (True, mod, ''),
        popen=fake_popen,
        bind_port=lambda: 19991,
        http_get=fake_get,
        http_post=fake_post,
    )
    assert srv.ensure_ready_sync(wait_s=5.0)
    assert srv.is_ready()
    assert srv.device == 'vulkan'
    assert '--port' in procs[0][0] and '19991' in procs[0][0]

    out = srv.transcribe_samples([0.1, -0.1] * 800, language='en', prompt='Eche (pronounced ecchi)')
    assert out is not None
    assert out['text'] == 'Eche are you there?'
    assert out['language'] == 'en'
    assert seen_post[0][1]['prompt'] == 'Eche (pronounced ecchi)'
    assert seen_post[0][1]['response_format'] == 'verbose_json'

    assert srv.stop() is True
    assert not srv.is_ready()
    assert procs[0][1].terminated


def test_server_retries_without_flash_attn_on_flag_error(tmp_path):
    exe = tmp_path / 'whisper-server'
    mod = tmp_path / 'model.bin'
    exe.write_bytes(b'x')
    mod.write_bytes(b'y')
    argvs = []

    def fake_popen(argv, **kwargs):
        argvs.append(list(argv))
        if len(argvs) == 1:
            return _FakeProc(stderr_lines=['error: unknown argument -fa'], returncode=1)
        return _FakeProc(stderr_lines=['ggml_vulkan: device 0'])

    srv = W.WhisperCppSTTServer(
        resolve_exe=lambda cancel=None: (True, exe, ''),
        resolve_model=lambda spec=None, cancel=None: (True, mod, ''),
        popen=fake_popen,
        bind_port=lambda: 19992,
        http_get=lambda url, timeout=1.0: _FakeResp(200, json_data={'status': 'ok'}),
    )
    assert srv.ensure_ready_sync(wait_s=5.0)
    assert '-fa' in argvs[0]
    assert '-nfa' in argvs[1]
    srv.stop()


def test_server_inference_failure_stops_process_and_enters_cooldown(tmp_path):
    exe = tmp_path / 'whisper-server'
    mod = tmp_path / 'model.bin'
    exe.write_bytes(b'x')
    mod.write_bytes(b'y')
    proc = _FakeProc(stderr_lines=['ggml_vulkan: device 0'])
    now = [100.0]

    srv = W.WhisperCppSTTServer(
        resolve_exe=lambda cancel=None: (True, exe, ''),
        resolve_model=lambda spec=None, cancel=None: (True, mod, ''),
        popen=lambda argv, **kwargs: proc,
        bind_port=lambda: 19993,
        http_get=lambda url, timeout=1.0: _FakeResp(200, json_data={'status': 'ok'}),
        http_post=lambda url, **kwargs: _FakeResp(status_code=500),
        clock=lambda: now[0],
        retry_cooldown_s=60.0,
    )
    assert srv.ensure_ready_sync(wait_s=5.0)
    res = srv.transcribe_samples([0.1] * 1600, language='en')
    assert res is None
    assert not srv.is_ready()
    assert srv.state == 'error'
    assert 'http_500' in srv.last_error
    assert proc.terminated
    # Within cooldown, ensure_ready_sync does not relaunch.
    assert srv.ensure_ready_sync(wait_s=1.0) is False


# --- voice.stt backend routing & fallback -----------------------------------


def test_stt_auto_uses_whispercpp_when_ready_and_reports_status():
    fake_srv = mock.MagicMock()
    fake_srv.is_ready.return_value = True
    fake_srv.device = 'vulkan'
    fake_srv.model_key = 'small.en-q5_1'
    fake_srv.transcribe_samples.return_value = {
        'text': 'Eche hello',
        'confidence': 0.91,
        'no_speech_prob': 0.03,
        'language': 'en',
        'duration_s': 0.5,
    }
    pcm = _make_speech_pcm(0.5)
    backend = S.WhisperSTTBackend()
    with mock.patch.object(W, 'get_whispercpp_server', return_value=fake_srv):
        with mock.patch.object(S, '_get_model') as fw_get:
            tr = asyncio.run(backend.transcribe(pcm, sample_rate=48000, channels=2))
            st = S.stt_status()
            asyncio.run(backend.unload())
    assert tr.text == 'Eche hello'
    assert tr.backend == 'whispercpp'
    assert tr.device == 'vulkan'
    assert st['backend'] == 'whispercpp'
    assert st['device'] == 'vulkan'
    fw_get.assert_not_called()
    fake_srv.stop.assert_called()


def test_stt_falls_back_to_faster_whisper_on_whispercpp_failure():
    fake_srv = mock.MagicMock()
    fake_srv.is_ready.return_value = True
    fake_srv.device = 'vulkan'
    fake_srv.model_key = 'small.en-q5_1'
    fake_srv.transcribe_samples.return_value = None  # simulated inference failure

    class _Seg:
        text = 'fallback works'
        avg_logprob = -0.2
        no_speech_prob = 0.05

    class _Info:
        language = 'en'
        duration = 0.5

    fake_fw = mock.MagicMock()
    fake_fw.transcribe.return_value = ([_Seg()], _Info())
    pcm = _make_speech_pcm(0.5)
    backend = S.WhisperSTTBackend()

    with mock.patch.object(W, 'get_whispercpp_server', return_value=fake_srv):
        with mock.patch.object(S, '_get_model', return_value=fake_fw):
            with mock.patch.object(S, '_device', 'cpu'):
                tr = asyncio.run(backend.transcribe(pcm, sample_rate=48000, channels=2))
    assert tr.text == 'fallback works'
    assert tr.backend == 'faster_whisper'
    assert tr.device == 'cpu'


def test_stt_backend_env_faster_whisper_skips_whispercpp():
    fake_srv = mock.MagicMock()
    fake_srv.is_ready.return_value = True

    class _Seg:
        text = 'cpu only'
        avg_logprob = -0.2
        no_speech_prob = 0.05

    class _Info:
        language = 'en'
        duration = 0.5

    fake_fw = mock.MagicMock()
    fake_fw.transcribe.return_value = ([_Seg()], _Info())
    pcm = _make_speech_pcm(0.5)
    backend = S.WhisperSTTBackend()

    with mock.patch.dict(os.environ, {'ECHE_VOICE_STT_BACKEND': 'faster_whisper'}):
        with mock.patch.object(W, 'get_whispercpp_server', return_value=fake_srv):
            with mock.patch.object(S, '_get_model', return_value=fake_fw):
                tr = asyncio.run(backend.transcribe(pcm, sample_rate=48000, channels=2))
    assert tr.text == 'cpu only'
    assert tr.backend == 'faster_whisper'
    fake_srv.transcribe_samples.assert_not_called()
