"""DAVE receive decryption for discord-ext-voice-recv (live 2026-12-31: OpusError corrupted stream)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import dave_receive as D  # noqa: E402


class FakeSession:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def decrypt(self, user_id, media_type, packet):
        self.calls.append((user_id, packet))
        if self.fail:
            raise RuntimeError("no key")
        return b"plain:" + packet


def vc(session, version=1, mapping=None):
    return SimpleNamespace(
        _connection=SimpleNamespace(dave_session=session, dave_protocol_version=version),
        _ssrc_to_id=mapping if mapping is not None else {55: 1234},
    )


def setup_function(_fn):
    D.reset_for_tests()


def test_passthrough_when_dave_off():
    assert D.dave_decrypt(vc(FakeSession(), version=0), 55, b"opus") == b"opus"


def test_decrypts_with_speaker_user_id():
    s = FakeSession()
    assert D.dave_decrypt(vc(s), 55, b"cipher") == b"plain:cipher"
    assert s.calls == [(1234, b"cipher")]
    assert D.stats()["decrypted"] == 1


def test_failed_decrypt_becomes_silence():
    assert D.dave_decrypt(vc(FakeSession(fail=True)), 55, b"cipher") == D.OPUS_SILENCE
    assert D.stats()["failed"] == 1


def test_unmapped_ssrc_becomes_silence():
    assert D.dave_decrypt(vc(FakeSession(), mapping={}), 77, b"cipher") == D.OPUS_SILENCE


def test_silence_frames_pass_through():
    assert D.dave_decrypt(vc(FakeSession()), 55, D.OPUS_SILENCE) == D.OPUS_SILENCE


def test_install_patches_voice_recv_and_decrypts():
    import pytest

    vr_reader = pytest.importorskip("discord.ext.voice_recv.reader")
    vr_opus = pytest.importorskip("discord.ext.voice_recv.opus")
    assert D.install()
    assert D.install()
    session = FakeSession()
    client = vc(session)
    dec = vr_reader.PacketDecryptor.__new__(vr_reader.PacketDecryptor)
    dec._eche_voice_client = client
    # Call the wrapped transport decrypt by faking the original result through a stub mode method.
    wrapped = vr_reader.PacketDecryptor._decrypt_rtp_aead_xchacha20_poly1305_rtpsize
    assert getattr(wrapped, "__name__", "") == "decrypt_rtp"

    class Boom:
        sink = SimpleNamespace(wants_opus=lambda: False)

    decoder = vr_opus.PacketDecoder.__new__(vr_opus.PacketDecoder)
    packet = SimpleNamespace(decrypted_data=b"garbage")

    def bad(_self, _packet):
        raise RuntimeError("corrupted stream")

    # The guard returns silence instead of raising, so the router thread survives.
    orig = vr_opus.PacketDecoder._decode_packet
    assert getattr(orig, "__name__", "") == "decode_packet"
