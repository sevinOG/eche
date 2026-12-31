"""DAVE (Discord end-to-end encryption) decryption for received voice.

Since Discord turned on DAVE, every voice packet carries a second encryption
layer under the transport encryption. discord-ext-voice-recv 0.5.2a179 only
removes the transport layer, so the Opus decoder gets DAVE ciphertext and the
PacketRouter thread dies with ``discord.opus.OpusError: corrupted stream``.
Live on 2026-12-31: Eche joined VC but never heard anyone.

discord.py 2.7 already runs the DAVE session for sending (davey). This module
wraps the reader's transport decryptor so each RTP payload is also DAVE-decrypted
with that session, keyed by the speaker's user id (from the ssrc map). It also
stops one bad packet from killing the router thread.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger("voice.dave")

OPUS_SILENCE = b"\xf8\xff\xfe"

_installed = False
_lock = threading.Lock()
_stats = {
    "decrypted": 0,
    "failed": 0,
    "unmapped": 0,
    "passthrough": 0,
    "plain": 0,
    "decode_errors": 0,
}
_logged: set[str] = set()


def _stage(name: str) -> None:
    try:
        from voice import stage_log

        stage_log.bump(name)
    except Exception:
        pass


def stats() -> dict:
    return dict(_stats)


def reset_for_tests() -> None:
    for key in _stats:
        _stats[key] = 0
    _logged.clear()


def _log_once(key: str, level: int, msg: str, *args) -> None:
    if key in _logged:
        return
    _logged.add(key)
    log.log(level, msg, *args)


def _dave_session(voice_client):
    conn = getattr(voice_client, "_connection", None)
    if conn is None:
        return None, 0
    return getattr(conn, "dave_session", None), int(getattr(conn, "dave_protocol_version", 0) or 0)


def dave_decrypt(voice_client, ssrc: int, payload: bytes) -> bytes:
    """Return the Opus frame inside a transport-decrypted payload.

    Payloads pass through unchanged when DAVE is off for this call. When DAVE is
    on but the frame cannot be decrypted, Opus silence is returned so the router
    thread keeps running.
    """
    _stage("rtp_packets")
    if not payload or payload == OPUS_SILENCE:
        _stage("opus_silence_frames")
        return payload
    session, version = _dave_session(voice_client)
    if version == 0 or session is None:
        _stats["passthrough"] += 1
        return payload
    user_id = (getattr(voice_client, "_ssrc_to_id", None) or {}).get(ssrc)
    if not user_id:
        _stats["unmapped"] += 1
        _stage("dave_unmapped")
        _log_once("unmapped", logging.INFO, "voice: DAVE packet from unmapped ssrc %s dropped", ssrc)
        return OPUS_SILENCE
    try:
        import davey

        plain = session.decrypt(int(user_id), davey.MediaType.audio, bytes(payload))
    except Exception as exc:
        if "UnencryptedWhenPassthroughDisabled" in str(exc):
            # The sender sent plain Opus (silence/keepalive or not yet in the MLS group).
            # It has no DAVE layer, so hand it to Opus unchanged instead of silencing it.
            _stats["plain"] += 1
            _stage("dave_plain")
            return payload
        _stats["failed"] += 1
        _stage("dave_failed")
        _log_once(
            "fail:" + type(exc).__name__,
            logging.WARNING,
            "voice: DAVE decrypt failed for user %s: %s: %s",
            user_id,
            type(exc).__name__,
            exc,
        )
        return OPUS_SILENCE
    if not plain:
        _stats["failed"] += 1
        return OPUS_SILENCE
    _stats["decrypted"] += 1
    _stage("dave_ok")
    if _stats["decrypted"] == 1:
        log.info("voice: DAVE receive decryption working (protocol v%s)", version)
    return bytes(plain)


def install() -> bool:
    """Patch discord-ext-voice-recv once. Returns True when receive can decrypt DAVE."""
    global _installed
    with _lock:
        if _installed:
            return True
        try:
            from discord.ext.voice_recv import opus as vr_opus
            from discord.ext.voice_recv import reader as vr_reader
        except Exception:
            return False

        original_init = vr_reader.AudioReader.__init__

        def reader_init(self, sink, voice_client, *args, **kwargs):
            original_init(self, sink, voice_client, *args, **kwargs)
            try:
                self.decryptor._eche_voice_client = voice_client
            except Exception:
                pass

        vr_reader.AudioReader.__init__ = reader_init

        decryptor_cls = vr_reader.PacketDecryptor
        for name in list(vars(decryptor_cls)):
            if not name.startswith("_decrypt_rtp_"):
                continue
            original = getattr(decryptor_cls, name)

            def make(original):
                def decrypt_rtp(self, packet):
                    payload = original(self, packet)
                    vc = getattr(self, "_eche_voice_client", None)
                    if vc is None:
                        return payload
                    try:
                        return dave_decrypt(vc, int(getattr(packet, "ssrc", 0) or 0), payload)
                    except Exception:
                        return payload

                return decrypt_rtp

            setattr(decryptor_cls, name, make(original))

        decoder_cls = vr_opus.PacketDecoder
        original_decode = decoder_cls._decode_packet

        def decode_packet(self, packet):
            try:
                return original_decode(self, packet)
            except Exception as exc:
                _stats["decode_errors"] += 1
                _stage("opus_decode_errors")
                _log_once(
                    "decode:" + type(exc).__name__,
                    logging.WARNING,
                    "voice: Opus decode failed (%s: %s); packet replaced with silence",
                    type(exc).__name__,
                    exc,
                )
                if packet:
                    try:
                        packet.decrypted_data = OPUS_SILENCE
                    except Exception:
                        pass
                return packet, b"\x00" * (960 * 2 * 2)

        decoder_cls._decode_packet = decode_packet
        _installed = True
        return True
