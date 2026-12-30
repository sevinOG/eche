"""watch_video: adaptive frame scaling, 2x2 contact-sheet tiling, 4096-token batching, early stop, and safety.

Mock-only: real PIL JPEGs generated in memory, no ffmpeg, Ollama, or network calls.
"""
from __future__ import annotations

import io
import os
import unittest
from unittest import mock

from PIL import Image

from core import client as C
from core import ctx_budget as B
from core import tools as T
from core import tools_watch as W
from core.blocklist import REFUSAL
from core.chat_media import sha256_hex
from core.model_capabilities import ModelCapabilities
from tests.test_watch_video import Att, Base, msg, run


def make_jpeg(w: int = 448, h: int = 252, color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def make_frames(n: int, duration: float, w: int = 448, h: int = 252) -> list[tuple[float, bytes]]:
    times = W.even_times(duration, n)
    return [
        (t, make_jpeg(w, h, ((i * 37) % 255, (i * 73) % 255, (i * 113) % 255)))
        for i, t in enumerate(times)
    ]


class AdaptiveFrameScaling(unittest.TestCase):
    def test_short_clips_watched_densely_and_long_clips_frame_skipped(self):
        # Very short clip hits MIN_FRAMES floor
        self.assertEqual(W.target_frame_count(0.5), W.MIN_FRAMES)
        self.assertEqual(W.target_frame_count(1.0), W.MIN_FRAMES)
        # Short clips (<= 12 s) get ~2 fps dense coverage
        self.assertEqual(W.target_frame_count(5.0), 10)
        self.assertEqual(W.target_frame_count(10.0), 20)
        self.assertEqual(W.target_frame_count(12.0), 24)
        # Medium clips (12..60 s) taper smoothly
        self.assertEqual(W.target_frame_count(30.0), 33)
        self.assertEqual(W.target_frame_count(60.0), 48)
        # Long clips (> 60 s) frame-skip up to MAX_FRAMES cap
        self.assertEqual(W.target_frame_count(120.0), 52)
        self.assertEqual(W.target_frame_count(300.0), W.MAX_FRAMES)
        self.assertEqual(W.target_frame_count(600.0), W.MAX_FRAMES)
        self.assertEqual(W.target_frame_count(1800.0), W.MAX_FRAMES)

    def test_curve_is_monotonic_and_fps_decreases_with_length(self):
        durations = [1.0, 2.0, 5.0, 10.0, 12.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0]
        counts = [W.target_frame_count(d) for d in durations]
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[4] / durations[4], counts[8] / durations[8])
        self.assertGreater(counts[8] / durations[8], counts[10] / durations[10])

    def test_scene_changes_kept_and_topped_up_to_target(self):
        scenes = [4.0, 11.5, 22.0]
        times = W.pick_times(30.0, scenes)
        self.assertEqual(len(times), W.target_frame_count(30.0))
        self.assertEqual(times[0], 0.0)
        for s in scenes:
            self.assertIn(s, times)
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(b - a >= W.MIN_FRAME_GAP_S - 1e-6 for a, b in zip(times, times[1:])))

    def test_many_scenes_thinned_to_target_and_capped(self):
        scenes = [i * 1.5 for i in range(1, 200)]
        times = W.pick_times(300.0, scenes)
        self.assertLessEqual(len(times), W.MAX_FRAMES)
        self.assertEqual(times[0], 0.0)
        self.assertTrue(all(t < W.MAX_SECONDS for t in times))


class ContactSheetTiling(unittest.TestCase):
    def test_small_frame_sets_stay_untiled(self):
        frames = make_frames(4, 4.0)
        sheets = W.tile_frames(frames)
        self.assertEqual(len(sheets), 4)
        self.assertEqual([ts for ts, _b in sheets], [[t] for t, _b in frames])

    def test_large_frame_sets_tile_into_2x2_sheets_and_save_tokens(self):
        frames = make_frames(16, 16.0, w=448, h=252)
        sheets = W.tile_frames(frames)
        self.assertEqual(len(sheets), 4)
        self.assertTrue(all(len(ts) == 4 for ts, _b in sheets))
        # Verify real JPEG dimensions and substantial token savings vs untiled
        raw_tokens = sum(W._sheet_tokens(b) for _t, b in frames)
        tiled_tokens = sum(W._sheet_tokens(b) for _ts, b in sheets)
        self.assertLess(tiled_tokens, raw_tokens * 0.5)
        with Image.open(io.BytesIO(sheets[0][1])) as im:
            self.assertEqual(im.size, (768, 432))

    def test_two_frame_remainder_uses_2x1_strip_and_corrupt_bytes_fallback_untiled(self):
        frames = make_frames(6, 6.0, w=448, h=252)
        sheets = W.tile_frames(frames)
        self.assertEqual(len(sheets), 2)
        self.assertEqual(len(sheets[0][0]), 4)
        self.assertEqual(len(sheets[1][0]), 2)
        with Image.open(io.BytesIO(sheets[1][1])) as im:
            self.assertEqual(im.size, (768, 216))
        # Non-JPEG placeholder bytes fall back gracefully to individual untiled items
        fake = [(float(i), b"\xff\xd8placeholder") for i in range(6)]
        fallback = W.tile_frames(fake)
        self.assertEqual(len(fallback), 6)
        self.assertTrue(all(len(ts) == 1 for ts, _b in fallback))


class BudgetBatchingAndEarlyStop(Base):
    def _assert_calls_fit_budget(self, ctx_limit: int = 4096):
        sys_prompt = C._format_system_prompt("", job=C._job_name("watch", True), tools=None, extra="", voice=None)
        sys_tokens = B.overhead_tokens(sys_prompt)
        for prompt, kw in self.model_calls:
            img_tok = C.image_parts_tokens(kw.get("images"))
            prompt_tok = B.est_tokens(prompt)
            reply_tok = kw.get("max_completion_tokens") or 0
            total = sys_tokens + prompt_tok + img_tok + reply_tok
            self.assertLessEqual(
                total,
                ctx_limit,
                f"Call exceeded {ctx_limit} tokens: sys={sys_tokens} prompt={prompt_tok} img={img_tok} reply={reply_tok}",
            )

    def test_64_frames_batched_under_4096_with_text_only_combine(self):
        frames = make_frames(64, 300.0, w=448, h=252)
        W.sample_frames.return_value = (frames, 300.0, False)
        with mock.patch.object(B, "chat_ctx", return_value=4096):
            result = self.watch(msg([Att(b"long-vid")]))
        self.assertTrue(result.for_model)
        # 64 frames -> 16 2x2 sheets -> 4 vision batches + 1 text-only combine call = 5 calls
        self.assertEqual(len(self.model_calls), 5)
        for _prompt, kw in self.model_calls[:4]:
            self.assertEqual(len(kw["images"]), 4)
        self.assertIsNone(self.model_calls[4][1]["images"])
        self.assertIn("Combine them", self.model_calls[4][0])
        self._assert_calls_fit_budget(4096)

    def test_square_frames_and_tight_2048_budget_still_fit(self):
        frames = make_frames(20, 10.0, w=448, h=448)
        W.sample_frames.return_value = (frames, 10.0, False)
        with mock.patch.object(B, "chat_ctx", return_value=2048):
            result = self.watch(msg([Att(b"sq-vid")]))
        self.assertTrue(result.for_model)
        self.assertGreaterEqual(len(self.model_calls), 3)  # multiple vision batches + combine
        self._assert_calls_fit_budget(2048)

    def test_max_vision_batches_cap_truncates_cleanly(self):
        sheets = [([float(i)], make_jpeg(448, 448)) for i in range(12)]
        batches, truncated = W.pack_batches(
            sheets, ctx_tokens=2048, system_tokens=200, reply_tokens=350, max_batches=3
        )
        self.assertEqual(len(batches), 3)
        self.assertTrue(truncated)

    def test_early_stop_on_time_budget_summarizes_seen_batches(self):
        frames = make_frames(48, 60.0, w=448, h=252)
        W.sample_frames.return_value = (frames, 60.0, False)
        # Chat-only route: start at t=0, batch 2 check at t=10 (ok), batch 3 check at t=200 (>= VISION_TIME_BUDGET_S)
        clock = iter([0.0, 10.0, 200.0])
        with (
            mock.patch.dict(os.environ, {"ECHE_WATCH_VISION": "chat"}),
            mock.patch.object(B, "chat_ctx", return_value=4096),
            mock.patch.object(W, "_monotonic", side_effect=lambda: next(clock, 200.0)),
        ):
            result = self.watch(msg([Att(b"slow-vid")]))
        self.assertTrue(result.for_model)
        # 2 vision batches + 1 combine call (stopped before batch 3)
        self.assertEqual(len(self.model_calls), 3)
        self.assertIn("early_stop batches=2/3", result.detail)
        self.assertIn("stopped early", self.model_calls[2][0])

    def test_mid_run_batch_timeout_summarizes_partial_results(self):
        frames = make_frames(32, 30.0, w=448, h=252)
        W.sample_frames.return_value = (frames, 30.0, False)
        calls = 0

        async def flaky(prompt, **kw):
            nonlocal calls
            calls += 1
            self.model_calls.append((prompt, kw))
            if calls == 2:
                return C.ModelTurn("", "", [], True)  # quota/timeout on batch 2
            return C.ModelTurn("[0:01] person walking\nOverall: walking.", "", [], False)

        with (
            mock.patch.object(B, "chat_ctx", return_value=4096),
            mock.patch.object(C, "call_groq_turn", new=flaky),
        ):
            result = run(W.watch_video(T.ToolContext(bot=None, message=msg([Att(b"flaky")])), {}))
        self.assertTrue(result.for_model)
        self.assertIn("partial timeout", result.detail)
        self.assertIn("Stopped early", result.text)


class SafetyScreeningEveryFrame(Base):
    def test_every_individual_frame_audited_before_tiling_and_precleared_scoped(self):
        frames = make_frames(24, 12.0, w=448, h=252)
        W.sample_frames.return_value = (frames, 12.0, False)
        order = []
        orig_tile = W.tile_frames

        def record_spy(ids, *, source, items, kinds):
            order.append(("audit", len(items), [i["sha256"] for i in items]))
            return self._record(ids, source=source, items=items, kinds=kinds)

        def tile_spy(f):
            order.append(("tile", len(f)))
            return orig_tile(f)

        with (
            mock.patch("core.chat_media.record_viewed", side_effect=record_spy),
            mock.patch.object(W, "tile_frames", side_effect=tile_spy),
            mock.patch.object(B, "chat_ctx", return_value=4096),
        ):
            result = self.watch(msg([Att(b"safe-vid")]))
        self.assertTrue(result.for_model)
        self.assertEqual(order[0][0], "audit")
        self.assertEqual(order[0][1], 24)
        self.assertEqual(order[0][2], [sha256_hex(b) for _t, b in frames])
        self.assertEqual(order[1], ("tile", 24))
        # Pre-cleared contextvar is always cleaned up after batch calls
        self.assertEqual(C._precleared_images.get(frozenset()), frozenset())

    def test_audit_failure_fails_closed_before_tiling_or_vision(self):
        frames = make_frames(24, 12.0, w=448, h=252)
        W.sample_frames.return_value = (frames, 12.0, False)
        with (
            mock.patch("core.chat_media.record_viewed", return_value=False),
            mock.patch.object(W, "tile_frames") as tile_mock,
        ):
            result = self.watch(msg([Att(b"no-audit")]))
        self.assertEqual((result.text, result.status, result.for_model), (W.NO_AUDIT, "audit", False))
        tile_mock.assert_not_called()
        self.assertEqual(self.model_calls, [])

    def test_refusal_in_second_batch_aborts_and_never_caches(self):
        frames = make_frames(32, 30.0, w=448, h=252)
        W.sample_frames.return_value = (frames, 30.0, False)
        calls = 0

        async def refuse_second(prompt, **kw):
            nonlocal calls
            calls += 1
            self.model_calls.append((prompt, kw))
            if calls == 2:
                return C.ModelTurn(REFUSAL, "", [], False)
            return C.ModelTurn("[0:01] ok", "", [], False)

        with (
            mock.patch.object(B, "chat_ctx", return_value=4096),
            mock.patch.object(C, "call_groq_turn", new=refuse_second),
        ):
            result = run(W.watch_video(T.ToolContext(bot=None, message=msg([Att(b"bad-b2")])), {}))
        self.assertEqual((result.text, result.status), (REFUSAL, "blocked"))
        self.assertEqual(W._seen, {})

    def test_native_video_model_still_skips_frame_sampling_and_tiling(self):
        caps = ModelCapabilities(video=True, audio=False, source="test")
        media_out: list[dict] = []
        with (
            mock.patch.object(W, "probe_bytes", return_value=(12.0, True, False)),
            mock.patch.object(W, "tile_frames") as tile_mock,
        ):
            text = run(W.watch(b"vid", "video/mp4", {"user_id": 1}, [], caps=caps, media_out=media_out))
        self.assertIn("natively", text)
        self.assertEqual(len(media_out), 1)
        self.assertEqual(media_out[0]["type"], "video_url")
        W.sample_frames.assert_not_called()
        tile_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
