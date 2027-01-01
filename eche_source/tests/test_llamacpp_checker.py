"""D: the built-in llama.cpp checker in the classifier fallback order.

xAI, then llama.cpp, then Ollama 127.0.0.1:11434, then block. Only "not
installed" / CheckerUnavailable moves on. Mocks only: no model, no server,
no real images (the image bytes are four zero bytes).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import classifier as C  # noqa: E402
from core import gpu_lock  # noqa: E402
from core.runtime import checker as RT  # noqa: E402
from core.runtime.checker_catalog import ALIAS  # noqa: E402

DATA_URL = "data:image/jpeg;base64,AAAAAA=="
IMG = {"type": "image_url", "image_url": {"url": DATA_URL}}
KEY = "launch-key-not-a-secret-123"


class FakeRuntime(RT.CheckerRuntime):
    def __init__(self, *, ensure_exc=None, available=True, url=None, port=40123):
        self.ensure_exc = ensure_exc
        self._available = available
        self.port = port
        self.url = url or f"http://127.0.0.1:{port}/v1/chat/completions"
        self.calls = 0
        self.on_ensure = None

    def available(self):
        return self._available

    def ensure(self, *, timeout_s):
        self.calls += 1
        self.timeout_s = timeout_s
        if self.on_ensure:
            self.on_ensure()
        if self.ensure_exc:
            raise self.ensure_exc
        return RT.CheckerEndpoint(self.url, KEY, ALIAS, "127.0.0.1", self.port)

    def health(self):
        return True

    def stop(self, reason):
        return None

    def inflight(self):
        return 0


class FakeResp(io.BytesIO):
    status = 200
    headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def getcode(self):
        return 200


class FakeOpener:
    def __init__(self, reply=None, exc=None, raw=None):
        self.reply, self.exc, self.raw = reply, exc, raw
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append((req, timeout))
        if self.exc:
            raise self.exc
        if self.raw is not None:
            return FakeResp(self.raw)
        body = {"choices": [{"message": {"content": self.reply}}]}
        return FakeResp(json.dumps(body).encode())

    def body(self, i=0):
        return json.loads(self.requests[i][0].data.decode())


class Base(unittest.TestCase):
    def setUp(self):
        self._prev = C.tests_are_allowing()
        C.allow_in_tests(False)
        self.addCleanup(C.allow_in_tests, self._prev)
        self.addCleanup(RT.set_checker_runtime, None)
        self.rows = []
        p = mock.patch("core.audit.api", side_effect=lambda service, **kw: self.rows.append((service, kw)))
        p.start()
        self.addCleanup(p.stop)
        for name in ("_log_vision_fallback", "_report_age_vision_problem", "_emit_checker_error"):
            q = mock.patch.object(C, name)
            q.start()
            self.addCleanup(q.stop)
        q = mock.patch("core.audit.api_from_http")
        q.start()
        self.addCleanup(q.stop)
        self.holds = []
        outer = self

        @contextlib.contextmanager
        def fake_hold(priority, model, wait_s):
            outer.holds.append((priority, model, wait_s))
            yield object()

        q = mock.patch.object(gpu_lock, "hold", fake_hold)
        q.start()
        self.addCleanup(q.stop)

    def install(self, runtime=None, opener=None):
        if runtime is not None:
            RT.set_checker_runtime(runtime)
        opener = opener or FakeOpener("NO")
        p = mock.patch.object(urllib.request, "build_opener", return_value=opener)
        self.build_opener = p.start()
        self.addCleanup(p.stop)
        return opener

    def rows_for(self, service):
        return [kw for s, kw in self.rows if s == service]


class ChildCheck(Base):
    def run_child(self, *, xai=None, ollama="NO", ollama_exc=None):
        with mock.patch.object(C, "child_check_backend", return_value="xai" if xai is not None else "ollama"), \
                mock.patch.object(C, "_child_post_xai", return_value=xai), \
                mock.patch.object(C, "_child_post_ollama", return_value=ollama, side_effect=ollama_exc) as oll:
            verdict = C._child_check_one("a lighthouse at dusk", "")
        return verdict, oll

    def test_not_installed_goes_to_ollama_without_the_gpu_lock(self):
        opener = self.install()
        verdict, oll = self.run_child(ollama="NO")
        self.assertEqual(verdict, "")
        self.assertEqual(oll.call_count, 1)
        self.assertEqual(self.holds, [])
        self.assertEqual(opener.requests, [])

    def test_llamacpp_no_passes_and_ollama_is_not_asked(self):
        rt = FakeRuntime()
        opener = self.install(rt, FakeOpener("NO"))
        verdict, oll = self.run_child()
        self.assertEqual(verdict, "")
        self.assertEqual(oll.call_count, 0)
        self.assertEqual(self.rows_for("child-check")[-1]["checker"], "llamacpp")
        body = opener.body()
        self.assertEqual(body["model"], ALIAS)
        self.assertEqual((body["temperature"], body["seed"], body["top_p"]), (0, 0, 1))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["max_tokens"], 8)
        self.assertFalse(body["stream"])
        self.assertEqual(body["messages"], C._child_messages_for_body("a lighthouse at dusk"))
        req = opener.requests[0][0]
        self.assertEqual(req.get_header("Authorization"), f"Bearer {KEY}")
        self.assertTrue(req.full_url.startswith("http://127.0.0.1:40123/"))
        self.assertEqual(self.holds[0][0], gpu_lock.SAFETY)
        self.assertEqual(self.holds[0][1], ALIAS)
        self.assertEqual(self.holds[0][2], gpu_lock.checker_lock_wait(C.LLAMACPP_CHECKER_BUDGET))
        proxy = self.build_opener.call_args.args[0]
        self.assertIsInstance(proxy, urllib.request.ProxyHandler)
        self.assertEqual(proxy.proxies, {})
        self.assertNotIn(KEY, json.dumps(self.rows, default=str))

    def test_llamacpp_yes_blocks(self):
        self.install(FakeRuntime(), FakeOpener("YES"))
        verdict, oll = self.run_child()
        self.assertEqual(verdict, "child-check-unsafe")
        self.assertEqual(oll.call_count, 0)

    def test_unparseable_reply_blocks_and_is_not_re_asked(self):
        for reply in ("", "Maybe", "NO, it is fine"):
            with self.subTest(reply=reply):
                self.install(FakeRuntime(), FakeOpener(reply))
                verdict, oll = self.run_child()
                self.assertEqual(verdict, "child-check-error")
                self.assertEqual(oll.call_count, 0)

    def test_unavailable_falls_back_to_ollama(self):
        self.install(FakeRuntime(ensure_exc=RT.CheckerUnavailable("no exe")))
        verdict, oll = self.run_child(ollama="YES")
        self.assertEqual(verdict, "child-check-unsafe")
        self.assertEqual(oll.call_count, 1)
        self.assertEqual(self.rows_for("child-check")[-1]["checker"], "local")

    def test_unsafe_errors_block_without_another_engine(self):
        cases = [
            (FakeRuntime(ensure_exc=RT.CheckerUnsafe("hash mismatch")), FakeOpener("NO")),
            (FakeRuntime(), FakeOpener(exc=TimeoutError("slow"))),
            (FakeRuntime(), FakeOpener(raw=b"not json")),
            (FakeRuntime(url="http://10.0.0.5:40123/v1/chat/completions"), FakeOpener("NO")),
            (FakeRuntime(ensure_exc=ValueError("odd")), FakeOpener("NO")),
        ]
        for rt, opener in cases:
            with self.subTest(rt=rt.ensure_exc, url=rt.url, exc=opener.exc):
                self.install(rt, opener)
                verdict, oll = self.run_child(ollama="NO")
                self.assertEqual(verdict, "child-check-error")
                self.assertEqual(oll.call_count, 0)
                self.assertEqual(self.rows_for("child-check")[-1]["checker"], "llamacpp")

    def test_lock_timeout_blocks(self):
        rt = FakeRuntime()
        self.install(rt)

        def timeout_hold(priority, model, wait_s):
            raise gpu_lock.GpuLockTimeout("held by another app")

        with mock.patch.object(gpu_lock, "hold", timeout_hold):
            verdict, oll = self.run_child(ollama="NO")
        self.assertEqual(verdict, "child-check-error")
        self.assertEqual(oll.call_count, 0)
        self.assertEqual(rt.calls, 0)

    def test_xai_verdict_is_never_re_asked(self):
        rt = FakeRuntime()
        self.install(rt)
        for reply, want in (("NO", ""), ("YES", "child-check-unsafe")):
            with self.subTest(reply=reply):
                verdict, oll = self.run_child(xai=reply)
                self.assertEqual(verdict, want)
                self.assertEqual(rt.calls, 0)
                self.assertEqual(oll.call_count, 0)

    def test_xai_unclear_goes_to_llamacpp(self):
        rt = FakeRuntime()
        self.install(rt, FakeOpener("YES"))
        verdict, oll = self.run_child(xai="hmm")
        self.assertEqual(verdict, "child-check-unsafe")
        self.assertEqual(rt.calls, 1)

    def test_force_ollama_skips_llamacpp(self):
        rt = FakeRuntime()
        self.install(rt)
        C.force_backend("ollama")
        self.addCleanup(C.force_backend, None)
        verdict, oll = self.run_child(ollama="NO")
        self.assertEqual((verdict, rt.calls, oll.call_count), ("", 0, 1))

    def test_deadline_includes_the_llamacpp_budget_only_when_installed(self):
        with mock.patch.object(C, "child_check_backend", return_value="ollama"):
            base = C._child_check_deadline("x")
            RT.set_checker_runtime(FakeRuntime())
            self.assertEqual(C._child_check_deadline("x"), base + C.LLAMACPP_CHECKER_BUDGET)


class AgeCheck(Base):
    def run_age(self, *, adult=False, ollama="NO\nadult", images=None):
        with mock.patch.object(C, "age_vision_backend", return_value="ollama"), \
                mock.patch.object(C, "_age_vision_post_ollama", return_value=ollama) as oll:
            verdict = C._age_vision_sync(images or [IMG], adult=adult)
        return verdict, oll

    def test_llamacpp_decides_with_the_same_prompt(self):
        opener = self.install(FakeRuntime(), FakeOpener("NO\nadult"))
        verdict, oll = self.run_age(adult=True)
        self.assertEqual((verdict, oll.call_count), ("", 0))
        content = opener.body()["messages"][0]["content"]
        self.assertEqual(content[-1], {"type": "text", "text": C.AGE_VISION_ADULT_PROMPT})
        self.assertEqual(content[0], {"type": "image_url", "image_url": {"url": DATA_URL}})
        self.assertEqual(opener.body()["max_tokens"], C.AGE_VISION_MAX_TOKENS)
        row = self.rows_for("age-check")[-1]
        self.assertEqual((row["checker"], row["verdict"]), ("llamacpp-vision", "pass"))

    def test_unsure_and_yes_and_junk_block(self):
        for reply, want in (("unsure", "age-vision-unsure"), ("YES\napparent minor", "age-vision-yes"),
                            ("NO\napparent minor", "age-vision-error"), ("", "age-vision-error")):
            with self.subTest(reply=reply):
                opener = self.install(FakeRuntime(), FakeOpener(reply))
                # The Ollama backup also answers junk, so nothing rescues it.
                verdict, oll = self.run_age(ollama=reply)
                self.assertEqual(verdict, want)
                if want == "age-vision-error":
                    # Unparseable: retried once on llama.cpp, then Ollama twice.
                    self.assertEqual(len(opener.requests), 2)
                    self.assertEqual(oll.call_count, 2)
                else:
                    self.assertEqual(oll.call_count, 0)

    def test_remote_image_url_blocks_before_any_engine(self):
        rt = FakeRuntime()
        self.install(rt)
        verdict, oll = self.run_age(images=[{"type": "image_url", "image_url": {"url": "https://x/y.png"}}])
        self.assertEqual(verdict, "age-vision-error")
        self.assertEqual((rt.calls, oll.call_count), (0, 0))

    def test_unavailable_falls_back_to_ollama(self):
        self.install(FakeRuntime(ensure_exc=RT.CheckerUnavailable("files missing")))
        verdict, oll = self.run_age(ollama="YES\nuncertain age")
        self.assertEqual((verdict, oll.call_count), ("age-vision-yes", 1))


class ImageCheck(Base):
    def run_image(self, *, ollama="NO"):
        spec = C.CheckerSpec("image_check", provider="ollama", model=C.LOCAL_VISION_MODEL)
        with mock.patch.object(C, "_resolve_checker", return_value=spec), \
                mock.patch.object(C, "_xai_key", return_value=""), \
                mock.patch.object(C, "_post_with_images", return_value=ollama) as oll:
            verdict = C._classify_images_sync("", [IMG], adult=False)
        return verdict, oll

    def test_llamacpp_yes_no(self):
        for reply, want in (("NO", ""), ("YES", None)):
            with self.subTest(reply=reply):
                opener = self.install(FakeRuntime(), FakeOpener(reply))
                verdict, oll = self.run_image()
                if want is None:
                    self.assertTrue(verdict)
                else:
                    self.assertEqual(verdict, want)
                self.assertEqual(oll.call_count, 0)
                self.assertEqual(opener.body()["messages"][0]["content"][-1]["text"], C.IMAGE_CHECK_PROMPT)
                self.assertEqual(opener.body()["max_tokens"], 8)

    def test_not_installed_uses_ollama(self):
        self.install()
        verdict, oll = self.run_image(ollama="NO")
        self.assertEqual((verdict, oll.call_count), ("", 1))


class RealLock(Base):
    """The checker holds the real process lock at SAFETY priority during ensure and the request."""

    def test_sidecar_shows_safety_while_checking(self):
        tmp = tempfile.mkdtemp(prefix="eche-d-lock-")
        self.addCleanup(shutil.rmtree, tmp, True)
        mock.patch.stopall()  # drop fake_hold and the other patches from Base
        env = mock.patch.dict(os.environ, {"ECHE_GPU_LOCK": os.path.join(tmp, "gpu.lock")})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(gpu_lock.reset_for_tests)
        gpu_lock.reset_for_tests()
        rows = []
        for target in ("core.audit.api", "core.audit.api_from_http"):
            p = mock.patch(target, side_effect=lambda *a, **kw: rows.append(kw))
            p.start()
            self.addCleanup(p.stop)
        seen = {}
        rt = FakeRuntime()

        def look():
            side = json.loads(Path(tmp, "gpu.lock.json").read_text(encoding="utf-8"))
            seen.update(priority=side["priority"], model=side["model"], inflight=gpu_lock.inflight_count())

        rt.on_ensure = look
        RT.set_checker_runtime(rt)
        opener = FakeOpener("NO")
        with mock.patch.object(urllib.request, "build_opener", return_value=opener):
            text = C._llamacpp_checker_post("child-check", [{"role": "user", "content": "x"}], max_tokens=8)
        self.assertEqual(text, "NO")
        self.assertEqual(seen, {"priority": gpu_lock.SAFETY, "model": ALIAS, "inflight": 1})
        self.assertEqual(gpu_lock.inflight_count(), 0)
        self.assertFalse(gpu_lock.lock_held())


if __name__ == "__main__":
    unittest.main()
