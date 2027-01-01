"""Voice wake-name detection for GPU Whisper spellings such as "Eshii"."""
from __future__ import annotations

import asyncio
import io
import math
import struct
from unittest import mock

import pytest

from voice import stt as S
from voice import whispercpp_stt as W
from voice.turns import TurnConfig, TurnCoordinator, is_addressed_to_bot

LOGGED_ADDRESS = "But she's not responding to me, what the fuck? Eshii!"
LOGGED_THIRD_PERSON = "Did Eshii just call you Zatsu?"
LOGGED_UNCERTAIN = "Listen here, getcha!"

NEW_ALIASES = (
    "eshii", "eshi", "eshy", "eshie", "eshee", "eechee",
    "eechi", "etchee", "etchie", "ehchi", "ehchee", "ecchie",
)


def _speech_pcm(seconds=0.5, rate=48000, channels=2):
    frames = int(seconds * rate)
    return b"".join(
        struct.pack("<h", int(12000 * math.sin(2.0 * math.pi * 440.0 * i / rate))) * channels
        for i in range(frames)
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        (LOGGED_ADDRESS, True),
        (LOGGED_THIRD_PERSON, False),
        (LOGGED_UNCERTAIN, False),
    ],
)
def test_logged_call_lines(text, expected):
    assert is_addressed_to_bot(text) is expected
    coordinator = TurnCoordinator(TurnConfig(addressing="name", debounce_s=0.0))
    transcript = S.Transcript(
        text=text, confidence=0.95, no_speech_prob=0.01, language="en", duration_s=2.0
    )
    decision = coordinator.on_transcript(1, "speaker", transcript)
    if expected:
        assert decision.action == "respond"
        assert decision.utterances[0].addressed
    else:
        assert decision.action == "ignore"
        assert decision.reason == "not_addressed"


@pytest.mark.parametrize("alias", NEW_ALIASES)
def test_new_whisper_spellings_count_as_direct_address(alias):
    name = alias.capitalize()
    for text in (
        f"{name}!",
        f"{name} can you hear me?",
        f"{name}, play some music",
        f"Hey {name} are you there?",
        f"Hey, {name} are you there?",
        f"What do you think {name}?",
        f"Can you hear me {name}",
        f"Nobody answered me. {name}!",
        f"Nobody answered me. {name} can you hear me?",
        f"Are you there, {name}?",
    ):
        assert is_addressed_to_bot(text), text


@pytest.mark.parametrize("alias", NEW_ALIASES)
def test_new_whisper_spellings_ignore_third_person(alias):
    name = alias.capitalize()
    for text in (
        f"Did {name} just call you Zatsu?",
        f"She called you {name}",
        f"I was talking about {name} yesterday",
        f"Yesterday I talked to {name}.",
        f"Did she ask {name}?",
        f"{name}'s answer was pretty funny",
    ):
        assert not is_addressed_to_bot(text), text

@pytest.mark.parametrize("name", ["Eeshii", "Eshhi", "Eeshi", "Ashii", "Eetchi"])
def test_fuzzy_name_matching(name):
    from voice.turns import _fuzzy_address_name

    low = name.lower()
    assert _fuzzy_address_name(low), name
    assert is_addressed_to_bot(f"{name}, are you there?")
    assert is_addressed_to_bot(f"Can you hear me {name}?")
    assert not is_addressed_to_bot(f"Did {name} just call you Zatsu?")


@pytest.mark.parametrize(
    "text",
    [
        "Ashy!",
        "My elbows are ashy",
        "Ashy knees are the worst",
        "Are you there, ashy?",
        "this sweater is itchy",
        "that joke was edgy",
        "that is so edgy",
        "Nope. Edgy jokes are annoying",
        "Eddie Vedder is playing tonight",
        "I went with Eddie",
        "we had eggy bread",
        "The edges are rough",
        "She is achy",
        "Ashley, are you there?",
        "getcha!",
    ],
)
def test_common_words_and_existing_ambiguous_aliases_stay_unaddressed(text):
    assert not is_addressed_to_bot(text), text


@pytest.mark.parametrize(
    "text",
    ["Edgy, are you there?", "Hey Edgy", "are you there, edgy?", "Itchy!", "Eddy, are you there?"],
)
def test_existing_ambiguous_aliases_still_work_as_direct_address(text):
    assert is_addressed_to_bot(text), text


@pytest.mark.parametrize(
    "text",
    ["what do you think eche", "what do you think echee", "Did Eche just call you Zatsu?", "Echo, what time is it?"],
)
def test_existing_plain_aliases_unchanged(text):
    assert is_addressed_to_bot(text), text


class _Proc:
    def __init__(self):
        self.pid = 42424
        self.stderr = io.BytesIO(b"")
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    kill = terminate

    def wait(self, timeout=None):
        return self.returncode


class _Resp:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body

    def close(self):
        pass


@pytest.mark.parametrize("backend_mode", ["auto", "whispercpp"])
@pytest.mark.parametrize(
    "override, expected",
    [
        (None, "Eche (pronounced ecchi)"),
        ("Eche, the Discord bot", "Eche, the Discord bot"),
        ("off", None),
    ],
)
@pytest.mark.parametrize("text", [LOGGED_ADDRESS, LOGGED_THIRD_PERSON])
def test_stt_hint_reaches_whispercpp_http_request(tmp_path, monkeypatch, backend_mode, override, expected, text):
    exe = tmp_path / "whisper-server"
    model = tmp_path / "model.bin"
    exe.write_bytes(b"x")
    model.write_bytes(b"y")
    posts = []

    def post(url, data=None, files=None, timeout=None):
        posts.append((url, dict(data)))
        return _Resp({
            "language": "english",
            "duration": 0.5,
            "segments": [{"text": text, "avg_logprob": -0.15, "no_speech_prob": 0.02}],
        })

    if override is None:
        monkeypatch.delenv("ECHE_VOICE_STT_HINT", raising=False)
    else:
        monkeypatch.setenv("ECHE_VOICE_STT_HINT", override)
    monkeypatch.setenv("ECHE_VOICE_STT_BACKEND", backend_mode)

    srv = W.WhisperCppSTTServer(
        resolve_exe=lambda cancel=None: (True, exe, ""),
        resolve_model=lambda spec=None, cancel=None: (True, model, ""),
        popen=lambda argv, **kwargs: _Proc(),
        bind_port=lambda: 19994,
        http_get=lambda url, timeout=1.0: _Resp({"status": "ok"}),
        http_post=post,
    )
    S.reset_for_tests()
    try:
        assert srv.ensure_ready_sync(wait_s=5.0)
        with mock.patch.object(W, "get_whispercpp_server", return_value=srv), \
                mock.patch.object(S, "_get_model") as fallback:
            result = asyncio.run(S.WhisperSTTBackend().transcribe(_speech_pcm(), sample_rate=48000, channels=2))
        fallback.assert_not_called()
        assert result.backend == "whispercpp"
        assert len(posts) == 1
        url, data = posts[0]
        assert url.endswith("/inference")
        if expected is None:
            assert "prompt" not in data
        else:
            assert data["prompt"] == expected
        assert result.text == text
        assert is_addressed_to_bot(result.text) is (text == LOGGED_ADDRESS)
    finally:
        srv.stop()
        S.reset_for_tests()
