"""Speech-to-text backlog control: skip, join, and drop queued segments.

Pure helpers used by ``VoiceSession`` so a busy call (several people talking)
does not leave addressed speech waiting 20+ seconds behind unrelated clips.

* ``skip_reason`` rejects tiny or mostly-silent segments before they queue.
* ``plan_batch`` joins back-to-back queued segments from the same speaker into
  one transcription, and prefers speakers who recently addressed Eche.
* ``stale_drops`` drops old queued segments while the queue is behind, always
  keeping the newest ones and anything from a speaker who recently addressed Eche.
"""

from __future__ import annotations

import array
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

# Skip before queueing.
SKIP_UNDER_S = 0.6            # shorter than this is a click, breath, or fragment
MOSTLY_SILENCE_RATIO = 0.2    # voiced share of the clip below this is mostly silence
FRAME_S = 0.02

# Join same-speaker segments queued together.
MERGE_GAP_S = 1.5
MERGE_MAX_AUDIO_S = 15.0
MERGE_SILENCE_MAX_S = 0.6     # silence inserted between joined clips

# Backpressure.
BACKLOG_PENDING = 3           # queued (not yet started) segments above this = behind
BACKLOG_OLDEST_WAIT_S = 6.0
STALE_AGE_S = 30.0         # well past the 17-25 s waits seen live, so a delayed question is not thrown away
KEEP_NEWEST = 2
ADDRESSED_RECENT_S = 30.0     # a speaker who addressed Eche this recently is protected

# Fast path.
SAME_SPEAKER_WAIT_CAP_S = 1.5


def _rms_frames(pcm: bytes, sample_rate: int, channels: int) -> list[float]:
    if not pcm:
        return []
    usable = len(pcm) - (len(pcm) % 2)
    samples = array.array("h")
    samples.frombytes(bytes(pcm[:usable]))
    per_frame = max(1, int(sample_rate * FRAME_S)) * max(1, int(channels))
    out: list[float] = []
    for start in range(0, len(samples), per_frame):
        chunk = samples[start:start + per_frame]
        if not chunk:
            break
        acc = 0.0
        for s in chunk:
            acc += float(s) * float(s)
        out.append(math.sqrt(acc / len(chunk)))
    return out


def voiced_ratio(pcm: bytes, sample_rate: int = 48000, channels: int = 2, threshold: float = 450.0) -> float:
    """Share of 20 ms frames at or above the VAD speech threshold."""
    frames = _rms_frames(pcm, sample_rate, channels)
    if not frames:
        return 0.0
    return sum(1 for r in frames if r >= threshold) / float(len(frames))


def skip_reason(segment: Any, *, energy_threshold: float = 450.0) -> str:
    """'' to keep the segment, else why it is not worth transcribing."""
    dur = float(getattr(segment, "duration_s", 0.0) or 0.0)
    if dur < SKIP_UNDER_S:
        return "too_short"
    pcm = getattr(segment, "pcm", b"") or b""
    if pcm:
        ratio = voiced_ratio(
            pcm,
            int(getattr(segment, "sample_rate", 48000) or 48000),
            int(getattr(segment, "channels", 2) or 2),
            energy_threshold,
        )
        if ratio < MOSTLY_SILENCE_RATIO:
            return "mostly_silence"
    return ""


@dataclass
class QueuedSegment:
    segment: Any
    queued_ts: float
    seq: int = 0


@dataclass
class Batch:
    items: list[QueuedSegment] = field(default_factory=list)
    pcm: bytes = b""
    sample_rate: int = 48000
    channels: int = 2
    speaker_id: int = 0
    speaker_name: str = ""
    ended_ts: float = 0.0
    audio_s: float = 0.0

    @property
    def merged(self) -> int:
        return max(0, len(self.items) - 1)


def _silence(seconds: float, sample_rate: int, channels: int) -> bytes:
    n = int(max(0.0, seconds) * sample_rate) * max(1, channels) * 2
    return b"\x00" * n


def join_pcm(segments: list[Any]) -> bytes:
    """Concatenate clips, keeping up to MERGE_SILENCE_MAX_S of the real gap between them."""
    if not segments:
        return b""
    first = segments[0]
    rate = int(getattr(first, "sample_rate", 48000) or 48000)
    ch = int(getattr(first, "channels", 2) or 2)
    out = bytearray(getattr(first, "pcm", b"") or b"")
    prev = first
    for seg in segments[1:]:
        gap = float(getattr(seg, "started_ts", 0.0) or 0.0) - float(getattr(prev, "ended_ts", 0.0) or 0.0)
        out += _silence(min(max(0.0, gap), MERGE_SILENCE_MAX_S), rate, ch)
        out += getattr(seg, "pcm", b"") or b""
        prev = seg
    return bytes(out)


def _recent(speaker_id: int, addressed_at: dict[int, float], now: float) -> bool:
    ts = addressed_at.get(int(speaker_id))
    return ts is not None and (now - ts) <= ADDRESSED_RECENT_S


def pick_index(queue: list[QueuedSegment], addressed_at: dict[int, float], now: float) -> int:
    """Oldest queued segment from a recently-addressing speaker, else the oldest."""
    for i, q in enumerate(queue):
        if _recent(q.segment.speaker_id, addressed_at, now):
            return i
    return 0


def plan_batch(
    queue: list[QueuedSegment],
    addressed_at: dict[int, float] | None = None,
    now: float | None = None,
) -> Batch | None:
    """Remove and return the next transcription batch from ``queue``.

    Starts from the priority pick, then joins later queued segments from the
    same speaker while each gap to the previous joined one is under
    MERGE_GAP_S and the joined audio stays under MERGE_MAX_AUDIO_S.
    """
    if not queue:
        return None
    addressed_at = addressed_at or {}
    now = 0.0 if now is None else float(now)
    idx = pick_index(queue, addressed_at, now)
    first = queue.pop(idx)
    items = [first]
    speaker = int(first.segment.speaker_id)
    total = float(getattr(first.segment, "duration_s", 0.0) or 0.0)
    prev = first.segment
    i = 0
    while i < len(queue):
        seg = queue[i].segment
        if int(seg.speaker_id) != speaker:
            i += 1
            continue
        gap = float(getattr(seg, "started_ts", 0.0) or 0.0) - float(getattr(prev, "ended_ts", 0.0) or 0.0)
        dur = float(getattr(seg, "duration_s", 0.0) or 0.0)
        if abs(gap) > MERGE_GAP_S:
            # Same speaker but a separate thought: stop joining for this batch.
            break
        if total + max(0.0, gap) + dur > MERGE_MAX_AUDIO_S:
            break
        items.append(queue.pop(i))
        total += max(0.0, gap) + dur
        prev = seg
    segs = [q.segment for q in items]
    last = segs[-1]
    return Batch(
        items=items,
        pcm=join_pcm(segs),
        sample_rate=int(getattr(first.segment, "sample_rate", 48000) or 48000),
        channels=int(getattr(first.segment, "channels", 2) or 2),
        speaker_id=speaker,
        speaker_name=str(getattr(first.segment, "speaker_name", "") or speaker),
        ended_ts=float(getattr(last, "ended_ts", 0.0) or 0.0),
        audio_s=total,
    )


def backlog_behind(queue: list[QueuedSegment], now: float) -> bool:
    if len(queue) > BACKLOG_PENDING:
        return True
    if queue and (now - min(q.queued_ts for q in queue)) > BACKLOG_OLDEST_WAIT_S:
        return True
    return False


def stale_drops(
    queue: list[QueuedSegment],
    now: float,
    addressed_at: dict[int, float] | None = None,
) -> list[QueuedSegment]:
    """Remove and return stale queued segments when the backlog is behind.

    Never drops one of the KEEP_NEWEST newest queued segments, a speaker's
    oldest queued segment, nor a segment from a speaker who addressed Eche in
    the last ADDRESSED_RECENT_S.
    """
    addressed_at = addressed_at or {}
    if not backlog_behind(queue, now):
        return []
    newest = set(id(q) for q in sorted(queue, key=lambda q: q.seq)[-KEEP_NEWEST:])
    # Never drop a speaker's oldest queued segment: before transcription we
    # cannot tell whether it is the line that addresses Eche, and the oldest
    # ones are exactly the ones that have waited longest.
    oldest_per_speaker: dict[int, int] = {}
    for q in sorted(queue, key=lambda q: q.seq):
        oldest_per_speaker.setdefault(int(q.segment.speaker_id), id(q))
    protected = set(oldest_per_speaker.values())
    dropped: list[QueuedSegment] = []
    kept: list[QueuedSegment] = []
    for q in queue:
        age = now - q.queued_ts
        if (
            age > STALE_AGE_S
            and id(q) not in newest
            and id(q) not in protected
            and not _recent(q.segment.speaker_id, addressed_at, now)
        ):
            dropped.append(q)
        else:
            kept.append(q)
    queue[:] = kept
    return dropped


def count_speaker(items: Iterable[QueuedSegment], speaker_id: int) -> int:
    return sum(1 for q in items if int(q.segment.speaker_id) == int(speaker_id))
