"""STT backlog handling: skip tiny clips, join same-speaker clips, drop stale
clips under backlog, and the addressed fast path."""
from __future__ import annotations

import asyncio
import math
import os
import struct
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from voice import stage_log  # noqa: E402
from voice import stt_backlog as B  # noqa: E402
from voice.capabilities import VoiceCaps  # noqa: E402
from voice.context_store import VoiceSettings  # noqa: E402
from voice.receiver import SpeechSegment  # noqa: E402
from voice.session import VoiceManager, VoiceSession  # noqa: E402
from voice.stt import Transcript  # noqa: E402
from voice.turns import TurnConfig  # noqa: E402

RATE = 48000
CH = 2


def _tone(seconds, amp=6000):
    n = int(seconds * RATE)
    out = bytearray()
    for i in range(n):
        v = int(amp * math.sin(2 * math.pi * 220 * i / RATE))
        out += struct.pack("<h", v) * CH
    return bytes(out)


def _silence(seconds):
    return b"\x00\x00" * CH * int(seconds * RATE)


def seg(speaker, start, dur, pcm=None, name=None):
    pcm = _tone(dur) if pcm is None else pcm
    return SpeechSegment(
        speaker_id=speaker, speaker_name=name or f"u{speaker}", pcm=pcm,
        sample_rate=RATE, channels=CH, started_ts=start, ended_ts=start + dur,
        duration_s=dur, mean_rms=4000.0,
    )


def q(segment, queued_ts, seq):
    return B.QueuedSegment(segment=segment, queued_ts=queued_ts, seq=seq)


# --- skip tiny / mostly silent ---------------------------------------------


def test_skip_tiny_segments():
    assert B.skip_reason(seg(1, 0.0, 0.4)) == "too_short"
    assert B.skip_reason(seg(1, 0.0, 0.59)) == "too_short"
    assert B.skip_reason(seg(1, 0.0, 1.2)) == ""


def test_skip_mostly_silence():
    pcm = _tone(0.2) + _silence(1.8)
    assert B.skip_reason(seg(1, 0.0, 2.0, pcm=pcm)) == "mostly_silence"
    # A short word followed by the VAD's ~0.6 s trailing silence is kept.
    pcm = _tone(0.5) + _silence(0.6)
    assert B.skip_reason(seg(1, 0.0, 1.1, pcm=pcm)) == ""


# --- joining -----------------------------------------------------------------


def test_join_back_to_back_same_speaker_across_other_speakers():
    a1 = seg(1, 0.0, 2.0)
    b1 = seg(2, 1.0, 2.0)
    a2 = seg(1, 2.8, 2.0)   # gap 0.8 s after a1 ended
    queue = [q(a1, 0, 1), q(b1, 0, 2), q(a2, 0, 3)]
    batch = B.plan_batch(queue, {}, 0.0)
    assert batch.speaker_id == 1
    assert [it.segment for it in batch.items] == [a1, a2]
    assert batch.merged == 1
    assert batch.ended_ts == a2.ended_ts
    assert [it.segment for it in queue] == [b1]
    # Joined audio = both clips plus the gap of silence.
    expect = len(a1.pcm) + len(a2.pcm) + len(_silence(B.MERGE_SILENCE_MAX_S))  # gap capped
    assert abs(len(batch.pcm) - expect) <= CH * 2 * 2


def test_do_not_join_when_gap_or_total_too_long():
    a1 = seg(1, 0.0, 2.0)
    a2 = seg(1, 4.0, 2.0)   # gap 2.0 s >= 1.5
    queue = [q(a1, 0, 1), q(a2, 0, 2)]
    batch = B.plan_batch(queue, {}, 0.0)
    assert len(batch.items) == 1 and len(queue) == 1

    long1 = seg(1, 0.0, 8.0)
    long2 = seg(1, 8.5, 8.0)  # total > 15 s
    queue = [q(long1, 0, 1), q(long2, 0, 2)]
    batch = B.plan_batch(queue, {}, 0.0)
    assert len(batch.items) == 1 and len(queue) == 1


def test_priority_for_recently_addressed_speaker():
    queue = [q(seg(2, 0.0, 2.0), 0, 1), q(seg(3, 1.0, 2.0), 0, 2), q(seg(1, 2.0, 2.0), 0, 3)]
    batch = B.plan_batch(queue, {1: 5.0}, 6.0)
    assert batch.speaker_id == 1
    # Priority expires.
    queue = [q(seg(2, 0.0, 2.0), 0, 1), q(seg(1, 2.0, 2.0), 0, 2)]
    batch = B.plan_batch(queue, {1: 5.0}, 5.0 + B.ADDRESSED_RECENT_S + 1)
    assert batch.speaker_id == 2


# --- stale drops -------------------------------------------------------------


def test_stale_drops_under_backlog_keep_newest():
    now = 100.0
    # Speakers repeat, so later clips from a speaker are droppable.
    spec = [(1, 40), (2, 39), (1, 38), (2, 37), (3, 36), (3, 3), (4, 1)]
    queue = [q(seg(spk, 0.0, 2.0), now - age, i) for i, (spk, age) in enumerate(spec, start=1)]
    dropped = B.stale_drops(queue, now, {})
    # seq 1, 2 and 5 are each speaker's oldest queued clip: kept. seq 6, 7 are newest.
    assert [d.seq for d in dropped] == [3, 4]
    assert [k.seq for k in queue] == [1, 2, 5, 6, 7]


def test_live_backlog_age_is_not_dropped():
    # The 22:55 log had waits of 17-25 s; those clips must still be transcribed.
    now = 100.0
    spec = [(1, 25), (2, 24), (1, 23), (2, 22), (3, 20), (4, 2)]
    queue = [q(seg(spk, 0.0, 2.0), now - age, i) for i, (spk, age) in enumerate(spec, start=1)]
    assert B.stale_drops(queue, now, {}) == []
    assert len(queue) == 6


def test_no_drops_when_not_behind():
    now = 100.0
    queue = [q(seg(1, 0.0, 2.0), now - 2, 1), q(seg(2, 0.0, 2.0), now - 1, 2)]
    assert B.stale_drops(queue, now, {}) == []
    assert len(queue) == 2


def test_stale_drops_protect_recent_addresser_and_newest():
    now = 100.0
    spec = [(1, 45), (2, 44), (3, 43), (1, 42), (2, 41), (3, 40), (4, 39), (5, 38)]
    queue = [q(seg(spk, 0.0, 2.0), now - age, i) for i, (spk, age) in enumerate(spec, start=1)]
    dropped = B.stale_drops(queue, now, {2: now - 5})
    # 1, 2, 3 are each speaker's oldest; 2 and its later clip are protected as a
    # recent addresser; 4 and 5 are the newest two.
    assert [d.seq for d in dropped] == [4, 6]
    assert [k.seq for k in queue] == [1, 2, 3, 5, 7, 8]


def test_behind_by_oldest_wait():
    now = 100.0
    queue = [q(seg(1, 0.0, 2.0), now - 7, 1), q(seg(2, 0.0, 2.0), now - 1, 2)]
    assert B.backlog_behind(queue, now)


# --- session fast path -------------------------------------------------------


class FakeSTT:
    """Maps the first sample of a clip to a transcript; takes `delay` per call."""

    def __init__(self, texts, delay=0.3):
        self.texts = texts
        self.delay = delay
        self.calls = []

    async def transcribe(self, pcm, sample_rate=48000, channels=2):
        key = pcm[:4]
        self.calls.append(key)
        await asyncio.sleep(self.delay)
        text = self.texts.get(key, "just talking about stuff here")
        t = Transcript(text, 0.9, 0.05, "en", len(pcm) / float(RATE * CH * 2))
        t.audio_s = t.duration_s
        return t


def _marked(speaker, start, dur):
    pcm = struct.pack("<h", 1000 + speaker) * CH + _tone(dur)[CH * 2:]
    return seg(speaker, start, dur, pcm=pcm)


def _key(speaker):
    return struct.pack("<h", 1000 + speaker) * CH


def _session(stt, addressing="name"):
    bot = MagicMock()
    bot.user = SimpleNamespace(id=999)
    bot.loop = asyncio.get_event_loop()
    store = MagicMock()
    store.prompt_context = MagicMock(return_value="")
    mgr = VoiceManager(bot, context_store=store)
    mgr.ensure_stt = lambda caps: stt
    sess = VoiceSession(
        manager=mgr, guild_id=7, voice_channel=SimpleNamespace(name="VC"),
        voice_client=MagicMock(), caps=VoiceCaps(False, False, ""),
        settings=VoiceSettings(voice_id="af_heart"),
        turn_config=TurnConfig(addressing=addressing),
    )
    sess.receiver.poll_timeouts = lambda: None
    launched = []

    async def fake_turn(utterances, lead):
        return None

    def launch(utterances):
        launched.append((time.monotonic(), utterances))
        sess.coordinator.mark_generation_started(speaker_id=utterances[-1].speaker_id)
        sess._in_flight_task = asyncio.get_running_loop().create_task(fake_turn(utterances, 0))

    sess._launch_turn = launch
    sess._poller_task = asyncio.create_task(sess._poll_loop())
    return sess, launched


async def _close(sess):
    sess.active = False
    if sess._poller_task:
        sess._poller_task.cancel()
    if sess._stt_worker_task:
        sess._stt_worker_task.cancel()
    await asyncio.sleep(0)


def test_addressed_fast_path_with_unrelated_pending():
    async def go():
        texts = {_key(1): "Eche would you like to be a space marine?"}
        stt = FakeSTT(texts, delay=0.3)
        sess, launched = _session(stt)
        t0 = time.monotonic()
        # Speaker 1 addresses Eche, then four other speakers pile up behind.
        sess._on_segment(_marked(1, 0.0, 2.0))
        await asyncio.sleep(0.05)
        for spk in (2, 3, 4, 5, 2):
            sess._on_segment(_marked(spk, 3.0, 2.0))
        while not launched and time.monotonic() - t0 < 5:
            await asyncio.sleep(0.02)
        elapsed = launched[0][0] - t0 if launched else None
        pending_at_launch = sess._stt_pending
        await _close(sess)
        return elapsed, pending_at_launch, launched

    elapsed, pending, launched = asyncio.run(go())
    assert launched, "turn never started"
    # Addressed clip takes ~0.3 s; the turn must start well before the other
    # five clips (another ~1.5 s) are transcribed.
    assert elapsed < 1.0, elapsed
    assert pending > 0
    assert any("space marine" in u.text for u in launched[0][1])


def test_fast_path_waits_for_same_speaker_pending():
    async def go():
        texts = {_key(1): "Eche what do you think", _key(11): "about the new update today"}
        stt = FakeSTT(texts, delay=0.3)
        sess, launched = _session(stt)
        first = _marked(1, 0.0, 2.0)
        sess._on_segment(first)
        await asyncio.sleep(0.05)
        # Same speaker continues (queued right behind), plus other speakers.
        cont = _marked(11, 2.5, 2.0)
        cont = SpeechSegment(**{**cont.__dict__, "speaker_id": 1})
        sess._on_segment(cont)
        for spk in (2, 3, 4):
            sess._on_segment(_marked(spk, 3.0, 2.0))
        t0 = time.monotonic()
        while not launched and time.monotonic() - t0 < 5:
            await asyncio.sleep(0.02)
        utts = launched[0][1] if launched else ()
        calls_before = list(stt.calls)
        await _close(sess)
        return utts, calls_before

    utts, calls = asyncio.run(go())
    assert utts
    texts = " | ".join(u.text for u in utts)
    assert "new update" in texts, texts


def test_session_skips_tiny_and_joins_queued_same_speaker():
    async def go():
        stage_log.reset_for_tests()
        stt = FakeSTT({}, delay=0.4)
        sess, launched = _session(stt)
        # Occupy the worker so the next clips queue up together.
        sess._on_segment(_marked(9, 0.0, 2.0))
        await asyncio.sleep(0.05)
        sess._on_segment(_marked(1, 1.0, 1.5))
        sess._on_segment(_marked(2, 1.2, 1.5))
        sess._on_segment(_marked(1, 3.0, 1.5))   # gap 0.5 s after speaker 1's clip
        sess._on_segment(seg(3, 3.0, 0.3))       # tiny: skipped
        await asyncio.sleep(2.0)
        calls = len(stt.calls)
        snap = stage_log.snapshot()
        await _close(sess)
        return calls, snap

    calls, snap = asyncio.run(go())
    # 9, then speaker 1's two clips joined, then speaker 2: 3 transcriptions.
    assert calls == 3, calls
    total = {}
    for counts in snap.values():
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
    assert total.get("merged", 0) == 1, total
    assert total.get("dropped", 0) == 1, total
