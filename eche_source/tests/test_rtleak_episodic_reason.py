"""LDS-26: '[episodic] gave up on an episode after 3 tries' says why."""

from __future__ import annotations

import contextlib
import io
from unittest import mock

from core import episodic as ep
from tests.test_memory_rework import TempRoot, run


class GiveUpReason(TempRoot):
    GUILD = 1183815265402753094

    def setUp(self):
        super().setUp()
        self._mirror = mock.patch.object(ep, "write_mirror", mock.AsyncMock(return_value=True))
        self._mirror.start()

    def tearDown(self):
        self._mirror.stop()
        super().tearDown()

    def _patched(self, replies):
        calls = []

        async def raw(prompt, **k):
            calls.append(prompt)
            return replies[min(len(calls) - 1, len(replies) - 1)]

        return calls, mock.patch("core.client.call_groq_raw", raw)

    def _record(self, text, at, *, author=1, channel=10, reply="ok"):
        run(ep.append_episodic(None, self.GUILD, "Home", [], channel_id=channel, author_id=author,
                               text=text, reply=reply, at=at))

    def _give_up_log(self, reply):
        _calls, patch = self._patched([reply])
        t = 1_700_000_000.0
        out = io.StringIO()
        with patch, contextlib.redirect_stdout(out):
            self._record("hello there friend", t)
            self._record("later", t + 30 * 60)
            run(ep.close_pending(None, self.GUILD))
            run(ep.close_pending(None, self.GUILD))
        return out.getvalue()

    def test_empty_reply_reason(self):
        log = self._give_up_log("")
        self.assertIn("gave up on an episode after 3 tries (last: empty reply", log)
        self.assertIn("try 1/3 failed", log)

    def test_error_reason_drops_body_and_keys(self):
        log = self._give_up_log(
            "ERROR: llama.cpp (local) HTTP 400: exceed_context_size_error Bearer abc123 "
            "Body: the user said something private"
        )
        line = [l for l in log.splitlines() if "gave up" in l][0]
        self.assertIn("model error: llama.cpp (local) HTTP 400: exceed_context_size_error", line)
        self.assertNotIn("private", line)
        self.assertNotIn("abc123", line)

    def test_not_json_reason(self):
        log = self._give_up_log('{"summary": "cut')
        self.assertIn("reply was not JSON", log)
        self.assertNotIn('"summary"', log)

    def test_exception_reason(self):
        t = 1_700_000_000.0

        async def boom(*_a, **_k):
            raise TimeoutError("x")

        out = io.StringIO()
        with mock.patch("core.client.call_groq_raw", boom), contextlib.redirect_stdout(out):
            self._record("hello there friend", t)
            self._record("later", t + 30 * 60)
            run(ep.close_pending(None, self.GUILD))
            run(ep.close_pending(None, self.GUILD))
        self.assertIn("(last: exception TimeoutError)", out.getvalue())


def test_summary_failure_categories():
    assert ep.summary_failure("").startswith("empty reply")
    assert ep.summary_failure("ERROR: Chat context too small - raise it in Settings (max 8192).").startswith(
        "model error: Chat context too small"
    )
    assert "xai-SECRET" not in ep.summary_failure("ERROR: denied xai-SECRET")
