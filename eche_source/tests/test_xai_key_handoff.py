# tests/test_xai_key_handoff.py
# The xAI key is cleaned the same way for every xAI caller, and it has one
# source. Under Waerhouse the key Waerhouse hands over (ECHE_HOSTED_XAI_KEY)
# wins over Eche's own xai_api_key, which can be stale and bad. Standalone
# Eche uses its own setting. A masked or placeholder value is never sent.
# Mocks only; every key here is fake.
from __future__ import annotations

import io
import json
import os
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import classifier as C  # noqa: E402
from core import imagine as I  # noqa: E402
from core import secrets as S  # noqa: E402

GOOD = "xai-FAKEKEY0123456789abcdef"
STALE = "xai-STALEBADKEY999999999999"
ENV = S.HOSTED_XAI_ENV


class _Resp:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()
        self.headers = {}
        self.status = 200

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Env(unittest.TestCase):
    def setUp(self):
        os.environ.pop(ENV, None)
        S.reset_hosted_xai_key_for_tests()
        self.addCleanup(self._clean)

    def _clean(self):
        os.environ.pop(ENV, None)
        S.reset_hosted_xai_key_for_tests()

    def host(self, value):
        os.environ[ENV] = value
        S.reset_hosted_xai_key_for_tests()


class CleaningTests(unittest.TestCase):
    def test_whitespace_newlines_quotes_bom_zero_width_and_bearer_are_removed(self):
        for raw in (
            f"  {GOOD}\n",
            f'"{GOOD}"',
            f"'{GOOD}'",
            f"\u201c{GOOD}\u201d",
            f"Bearer {GOOD}",
            f"bearer   {GOOD}\r\n",
            f"\ufeff{GOOD}",
            f"{GOOD[:8]}\u200b{GOOD[8:]}",
            f"{GOOD[:8]} \n {GOOD[8:]}",
            f'Bearer "{GOOD}"',
        ):
            with self.subTest(raw=raw):
                self.assertEqual(S.normalize_api_key(raw), GOOD)
                self.assertEqual(S.usable_api_key(raw), GOOD)
                self.assertEqual(S.bearer_header(raw), "Bearer " + GOOD)

    def test_masked_and_placeholder_values_are_never_a_key(self):
        for raw in (
            "", "   ", None, "set", "Not set", "none", "null", "undefined", "unset", "ollama", "dummy",
            "\u2022\u2022\u2022\u2022\u2022\u2022", "******", "....", "...ab12", "\u2022\u2022\u2022\u2022cdef",
            "Saved\u2014type to replace", "Leave blank to keep the saved key", "Write-only key for this agent",
            "xxxxxxxx", "--------",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(S.usable_api_key(raw), "")
                self.assertEqual(S.bearer_header(raw), "")

    def test_a_real_key_is_not_mistaken_for_a_mask(self):
        for raw in (GOOD, "xai-ABCDEFGHIJKLMNOPQRSTUVWXYZ", "sk-1234567890abcdefghij"):
            self.assertEqual(S.usable_api_key(raw), raw)


class SingleSourceTests(_Env):
    def test_hosted_key_wins_over_a_stale_saved_key(self):
        self.host(f"  {GOOD}\n")
        with mock.patch.object(S, "load_all", return_value={"xai_api_key": STALE}):
            self.assertTrue(S.hosted_xai_mode())
            self.assertEqual(S.xai_key(), GOOD)
            self.assertEqual(S.xai_key_source(), "hosted")
            self.assertEqual(I.api_key(), GOOD)
            from core.providers.registry import key_for
            self.assertEqual(key_for("xai"), GOOD)
            from core.search_grok import xai_key as search_key
            self.assertEqual(search_key(), GOOD)
            self.assertEqual(C._xai_key_real(), GOOD)

    def test_hosted_without_a_key_does_not_fall_back_to_the_stale_one(self):
        self.host(S.HOSTED_NO_KEY)
        with mock.patch.object(S, "load_all", return_value={"xai_api_key": STALE}):
            self.assertTrue(S.hosted_xai_mode())
            self.assertEqual(S.xai_key(), "")
            self.assertEqual(S.xai_key_source(), "")
            self.assertEqual(I.api_key(), "")
            self.assertEqual(C._xai_key_real(), "")

    def test_a_masked_hosted_value_is_no_key(self):
        self.host("\u2022\u2022\u2022\u2022\u2022")
        with mock.patch.object(S, "load_all", return_value={"xai_api_key": STALE}):
            self.assertEqual(S.xai_key(), "")

    def test_standalone_uses_the_saved_key_cleaned(self):
        with mock.patch.object(S, "load_all", return_value={"xai_api_key": f'"Bearer {GOOD}"\n'}):
            self.assertFalse(S.hosted_xai_mode())
            self.assertEqual(S.xai_key(), GOOD)
            self.assertEqual(S.xai_key_source(), "settings")
            self.assertEqual(I.api_key(), GOOD)

    def test_standalone_with_a_masked_saved_value_has_no_key(self):
        with mock.patch.object(S, "load_all", return_value={"xai_api_key": "\u2022\u2022\u2022\u2022"}):
            self.assertEqual(S.xai_key(), "")

    def test_the_handoff_is_removed_from_the_environment(self):
        self.host(GOOD)
        self.assertEqual(S.xai_key(), GOOD)
        self.assertNotIn(ENV, os.environ)
        # still answered after the variable is gone
        self.assertEqual(S.xai_key(), GOOD)

    def test_unreadable_settings_standalone_is_no_key(self):
        with mock.patch.object(S, "load_all", side_effect=OSError("locked")):
            self.assertEqual(S.xai_key(), "")


class HeaderTests(_Env):
    def _capture(self, payload=None):
        seen = []

        def fake(req, timeout=None):
            seen.append(req)
            return _Resp(payload if payload is not None else {"ok": True})

        return fake, seen

    def test_imagine_post_and_get_send_exactly_bearer_key(self):
        fake, seen = self._capture()
        with mock.patch("core.imagine.urllib.request.urlopen", fake):
            I.http_json("POST", "https://api.x.ai/v1/images/generations", f" \n{GOOD}\u200b ", {"prompt": "x"})
            I.http_json("GET", "https://api.x.ai/v1/videos/abc", f"Bearer {GOOD}")
        post, get = seen
        self.assertEqual(post.get_header("Authorization"), "Bearer " + GOOD)
        self.assertEqual(post.get_header("Content-type"), "application/json")
        self.assertEqual(get.get_header("Authorization"), "Bearer " + GOOD)
        self.assertIsNone(get.data)
        self.assertIsNone(get.get_header("Content-type"))

    def test_imagine_refuses_to_send_without_a_real_key(self):
        fake, seen = self._capture()
        for bad in ("", "  ", "\u2022\u2022\u2022\u2022", "Not set"):
            with self.subTest(bad=bad), mock.patch("core.imagine.urllib.request.urlopen", fake):
                with self.assertRaises(I.ImagineError):
                    I.http_json("GET", "https://api.x.ai/v1/videos/abc", bad)
        self.assertEqual(seen, [])

    def test_checker_model_list_get_has_no_body_and_no_content_type(self):
        fake, seen = self._capture({"models": [{"id": "grok-fake", "input_modalities": ["text", "image"],
                                                "output_modalities": ["text"]}]})
        C.reset_xai_vision_model_cache()
        with mock.patch.object(C, "_xai_key", return_value=f"{GOOD}"), \
                mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch("core.audit.record"):
            self.assertEqual(C._xai_vision_models_fetch(), "grok-fake")
        req = seen[0]
        self.assertEqual(req.get_method(), "GET")
        self.assertIsNone(req.data)
        self.assertEqual(req.get_header("Authorization"), "Bearer " + GOOD)
        self.assertIsNone(req.get_header("Content-type"))

    def test_checker_posts_send_exactly_bearer_key(self):
        fake, seen = self._capture({"choices": [{"message": {"content": "NO"}}]})
        C.reset_xai_vision_model_cache()
        with mock.patch.object(C, "_xai_key", return_value=GOOD), \
                mock.patch.object(C, "_xai_vision_model", return_value="grok-fake"), \
                mock.patch("core.classifier.urllib.request.urlopen", fake), \
                mock.patch("core.audit.record"):
            C._child_post_xai([{"role": "user", "content": "hi"}])
        self.assertEqual(seen[0].get_header("Authorization"), "Bearer " + GOOD)

    def test_provider_model_list_get_is_clean(self):
        from core.providers import registry

        calls = []

        class Resp:
            status_code = 200

            def json(self):
                return {"data": [{"id": "grok-fake"}]}

        class Session:
            def get(self, url, **kw):
                calls.append((url, kw))
                return Resp()

        with mock.patch.object(registry, "_on_event_loop_thread", return_value=False), \
                mock.patch.object(registry, "_audit_fetch"):
            ids = registry.fetch_models("xai", f'"{GOOD}"\n', Session())
        self.assertEqual(ids, ["grok-fake"])
        headers = calls[0][1]["headers"]
        self.assertEqual(headers["Authorization"], "Bearer " + GOOD)
        self.assertNotIn("Content-Type", headers)
        self.assertNotIn("data", calls[0][1])
        self.assertNotIn("json", calls[0][1])

    def test_provider_model_list_without_a_real_key_sends_no_authorization(self):
        from core.providers import registry

        calls = []

        class Resp:
            status_code = 401

            def json(self):
                return {}

        class Session:
            def get(self, url, **kw):
                calls.append(kw)
                return Resp()

        with mock.patch.object(registry, "_on_event_loop_thread", return_value=False), \
                mock.patch.object(registry, "_audit_fetch"):
            with self.assertRaises(PermissionError):
                registry.fetch_models("xai", "\u2022\u2022\u2022\u2022", Session())
        self.assertNotIn("Authorization", calls[0]["headers"])


class FailClosedTests(_Env):
    def test_no_usable_key_means_the_checker_has_no_xai_backend(self):
        self.host(S.HOSTED_NO_KEY)
        with mock.patch.object(S, "load_all", return_value={"xai_api_key": STALE}):
            self.assertEqual(C._xai_key_real(), "")
            self.assertEqual(C.child_check_backend(), "ollama")


if __name__ == "__main__":
    unittest.main()
