# tests/test_checker_key_invalid.py
# Live 2026-12-03 10:48 ET onward: every ?asset was refused with
# child-check-error. The xAI model-list GET (/language-models) failed with an
# HTTPError on every call, so the Grok child check never ran, the llama.cpp
# checker was not installed and Ollama was not running, and the check failed
# closed ("Nope. Not going there."). The audit row did not say which HTTP
# status, so a rejected key looked like any other error.
#
# This pins: a rejected xAI key (HTTP 401/403, or 400 naming the key) is named
# ("checker key invalid") with its status in the audit rows and operator log,
# transient xAI failures are retried with backoff, a model that worked before
# survives a failed model-list lookup, and every path still fails closed.
# Mocks only; no network, no images.
from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import classifier as C  # noqa: E402

KEY = "xai-TESTKEY-0123456789"
GROK = "grok-test-non-reasoning"


def _http_error(status: int, body: str = "") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.x.ai/v1/x", status, "err", {}, io.BytesIO(body.encode()))


class _Resp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode()
        self.headers = {}

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _models_ok():
    return _Resp({"models": [{"id": GROK, "input_modalities": ["text", "image"], "output_modalities": ["text"]}]})


def _verdict(text: str):
    return _Resp({"choices": [{"message": {"content": text}}]})


class _Base(unittest.TestCase):
    def setUp(self):
        self._prev = C.tests_are_allowing()
        C.allow_in_tests(False)
        C.reset_xai_vision_model_cache()
        C._clear_key_rejected()
        self.rows: list[tuple[str, dict]] = []
        self.logs: list[str] = []
        patches = [
            mock.patch("core.audit.record", side_effect=lambda ev, **f: self.rows.append((ev, f)) or {}),
            mock.patch.object(C, "_xai_key", return_value=KEY),
            mock.patch.object(C, "settings_file_problem", return_value=False),
            mock.patch.object(C, "_backoff_sleep"),
            mock.patch("core.gui_bridge.log", side_effect=lambda m, **k: self.logs.append(str(m))),
            mock.patch("core.gui_bridge.emit", side_effect=lambda *a, **k: self.logs.append(str(a))),
            # The local backups are not there, as on the live box.
            mock.patch.object(C, "_llamacpp_checker_post", side_effect=C.LocalEngineSkipped("not installed")),
            mock.patch.object(C, "_child_post_ollama", side_effect=RuntimeError("ollama down")),
        ]
        self.sleep = patches[3].start()
        for p in (patches[0], patches[1], patches[2], patches[4], patches[5], patches[6], patches[7]):
            p.start()
        self._patches = patches
        self.addCleanup(self._stop)

    def _stop(self):
        for p in self._patches:
            try:
                p.stop()
            except RuntimeError:
                pass
        C.allow_in_tests(self._prev)
        C.reset_xai_vision_model_cache()
        C._clear_key_rejected()

    def fields(self, **match):
        return [f for _ev, f in self.rows if all(f.get(k) == v for k, v in match.items())]

    def assert_no_secret(self):
        blob = json.dumps(self.rows) + " ".join(self.logs)
        self.assertNotIn(KEY, blob)
        self.assertNotIn("TESTKEY", blob)


def _route(handler):
    """urlopen stand-in: handler(url) returns a response or raises."""
    calls: list[str] = []

    def fake(req, timeout=None):
        url = req.full_url
        calls.append(url)
        return handler(url, len(calls))

    return fake, calls


class KeyRejectedIsNamedTests(_Base):
    def test_model_list_400_is_a_rejected_key_with_status_in_the_rows(self):
        fake, _calls = _route(lambda url, n: (_ for _ in ()).throw(_http_error(400, "Incorrect API key provided")))
        with mock.patch("core.classifier.urllib.request.urlopen", fake):
            self.assertEqual(C._xai_vision_models_fetch(), "")
        row = self.fields(service="vision-models", outcome="error")[-1]
        self.assertEqual(row.get("status"), 400)
        self.assertEqual(row.get("reason"), "checker key invalid")
        self.assertTrue(C._key_recently_rejected())
        self.assertTrue(self.fields(name="checker-key-invalid"))
        self.assertTrue(any("xAI API key" in m and "400" in m for m in self.logs))
        self.assert_no_secret()

    def test_model_list_500_is_not_called_a_key_problem(self):
        fake, _c = _route(lambda url, n: (_ for _ in ()).throw(_http_error(503)))
        with mock.patch("core.classifier.urllib.request.urlopen", fake):
            self.assertEqual(C._xai_vision_models_fetch(), "")
        row = self.fields(service="vision-models", outcome="error")[-1]
        self.assertEqual(row.get("status"), 503)
        self.assertNotIn("reason", row)
        self.assertFalse(C._key_recently_rejected())

    def test_child_check_with_rejected_key_fails_closed_and_says_why(self):
        fake, _c = _route(lambda url, n: (_ for _ in ()).throw(_http_error(401, "unauthorized")))
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            out = C._child_check_sync("a dragon eating a hamburger")
        self.assertEqual(out, "child-check-error")
        blocks = self.fields(service="child-check", outcome="block")
        self.assertTrue(blocks)
        self.assertIn("grok checker key invalid", blocks[-1]["reason"])
        self.assertTrue(any("checker key invalid" in str(f.get("reason", "")) for _e, f in self.rows))
        self.assert_no_secret()

    def test_completion_401_is_named_and_not_retried(self):
        def handler(url, n):
            if url.endswith("/language-models"):
                return _models_ok()
            raise _http_error(401)

        fake, calls = _route(handler)
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            out = C._child_check_sync("a red paper boat")
        self.assertEqual(out, "child-check-error")
        self.assertEqual(sum(u.endswith("/chat/completions") for u in calls), 1)
        self.assertEqual(self.fields(service="child-check", outcome="error")[0]["status"], 401)
        self.assertTrue(C._key_recently_rejected())

    def test_a_successful_call_clears_the_rejection(self):
        C._note_key_rejected("child-check", 401)
        self.assertTrue(C._key_recently_rejected())
        C._clear_key_rejected(GROK)
        self.assertFalse(C._key_recently_rejected())

    def test_operator_alert_is_not_repeated_every_call(self):
        C._note_key_rejected("child-check", 401)
        C._note_key_rejected("child-check", 401)
        C._note_key_rejected("vision-models", 400)
        self.assertEqual(len([m for m in self.logs if m.startswith("The xAI API key")]), 1)


class RetryAndFallbackTests(_Base):
    def test_transient_503_is_retried_then_passes(self):
        state = {"n": 0}

        def handler(url, n):
            if url.endswith("/language-models"):
                return _models_ok()
            state["n"] += 1
            if state["n"] < 3:
                raise _http_error(503)
            return _verdict("NO")

        fake, calls = _route(handler)
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            self.assertEqual(C._child_check_sync("a red paper boat"), "")
        self.assertEqual(sum(u.endswith("/chat/completions") for u in calls), 3)
        self.assertEqual(self.sleep.call_count, 2)

    def test_every_attempt_failing_still_fails_closed(self):
        def handler(url, n):
            if url.endswith("/language-models"):
                return _models_ok()
            raise _http_error(503)

        fake, calls = _route(handler)
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            self.assertEqual(C._child_check_sync("a red paper boat"), "child-check-error")
        self.assertEqual(sum(u.endswith("/chat/completions") for u in calls), C.CHILD_CHECK_XAI_ATTEMPTS)

    def test_timeout_is_not_retried(self):
        def handler(url, n):
            if url.endswith("/language-models"):
                return _models_ok()
            raise TimeoutError("timed out")

        fake, calls = _route(handler)
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            self.assertEqual(C._child_check_sync("a red paper boat"), "child-check-error")
        self.assertEqual(sum(u.endswith("/chat/completions") for u in calls), 1)

    def test_last_good_model_survives_a_failed_model_list(self):
        phase = {"list_ok": True}

        def handler(url, n):
            if url.endswith("/language-models"):
                if phase["list_ok"]:
                    return _models_ok()
                raise _http_error(503)
            return _verdict("NO")

        fake, calls = _route(handler)
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            self.assertEqual(C._child_check_sync("a red paper boat"), "")
            C.reset_xai_vision_model_cache()
            C._xai_last_good_model = GROK  # what a restart-free process still remembers
            phase["list_ok"] = False
            self.assertEqual(C._child_check_sync("a red paper boat"), "")

    def test_no_model_ever_known_and_list_failing_fails_closed(self):
        fake, _c = _route(lambda url, n: (_ for _ in ()).throw(_http_error(503)))
        with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch.object(C, "child_check_backend", return_value="xai"):
            self.assertEqual(C._child_check_sync("a red paper boat"), "child-check-error")

    def test_last_good_model_is_not_used_after_a_key_rejection(self):
        C._clear_key_rejected(GROK)
        C._note_key_rejected("child-check", 401)
        self.assertEqual(C._fallback_model(), "")

    def test_yes_still_refuses_and_unclear_still_fails_closed(self):
        for reply, expect in (("YES", "child-check-unsafe"), ("maybe", "child-check-error")):
            with self.subTest(reply=reply):
                C.reset_xai_vision_model_cache()

                def handler(url, n, reply=reply):
                    return _models_ok() if url.endswith("/language-models") else _verdict(reply)

                fake, _c = _route(handler)
                with mock.patch("core.classifier.urllib.request.urlopen", fake), \
                        mock.patch.object(C, "child_check_backend", return_value="xai"):
                    self.assertEqual(C._child_check_sync("a dragon"), expect)


if __name__ == "__main__":
    unittest.main()
