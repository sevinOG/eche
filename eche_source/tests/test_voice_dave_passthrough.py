"""Plain Opus frames reported as UnencryptedWhenPassthroughDisabled must reach the decoder."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import dave_receive as D  # noqa: E402
from voice import stage_log  # noqa: E402
from voice.turns import is_addressed_to_bot  # noqa: E402


class Session:
    def __init__(self, error=None):
        self.error = error

    def decrypt(self, user_id, media_type, packet):
        if self.error is not None:
            raise self.error
        return b"plain:" + packet


def vc(session):
    return SimpleNamespace(
        _connection=SimpleNamespace(dave_session=session, dave_protocol_version=1),
        _ssrc_to_id={55: 1234},
    )


def setup_function(_fn):
    D.reset_for_tests()
    stage_log.reset_for_tests()


def test_unencrypted_frame_passes_through_unchanged():
    frame = b"\x78\x11\x22\x33"
    err = ValueError("Failed to decrypt: DecryptionFailed(UnencryptedWhenPassthroughDisabled)")
    assert D.dave_decrypt(vc(Session(err)), 55, frame) == frame
    assert D.stats()["plain"] == 1
    assert D.stats()["failed"] == 0


def test_real_decrypt_failure_still_becomes_silence():
    err = ValueError("Failed to decrypt: DecryptionFailed(InvalidCiphertext)")
    assert D.dave_decrypt(vc(Session(err)), 55, b"\x78\x11") == D.OPUS_SILENCE
    assert D.stats()["failed"] == 1


def test_successful_decrypt_returns_plaintext_and_counts():
    assert D.dave_decrypt(vc(Session()), 55, b"\x78\x11") == b"plain:\x78\x11"
    counts = stage_log.snapshot()["all"]
    assert counts["dave_ok"] == 1
    assert counts["rtp_packets"] == 1


def test_fuzzy_wake_name_matches_whisper_spellings():
    for text in ("Echo, what time is it?", "Eshay hello", "Etchy hi", "Echi are you there"):
        assert is_addressed_to_bot(text), text


def test_fuzzy_wake_name_ignores_ordinary_words():
    for text in ("each of them", "the edge", "etch a sketch", "hello there"):
        assert not is_addressed_to_bot(text), text
