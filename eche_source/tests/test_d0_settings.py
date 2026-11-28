"""D0 settings: retired-key migration, runtime path gate, chat_ctx, backends."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from core import audit, secrets


class _Root(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="eche-d0-")
        os.makedirs(os.path.join(self.root, "config"), exist_ok=True)
        secrets.clear_load_cache()
        self.addCleanup(secrets.clear_load_cache)
        self.addCleanup(shutil.rmtree, self.root, True)

    @property
    def path(self):
        return secrets.settings_path(self.root)

    @property
    def backup(self):
        return os.path.join(os.path.dirname(self.path), "settings.json.pre-retire.bak")

    def write(self, text: str):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def saved(self) -> dict:
        with open(self.path, encoding="utf-8") as fh:
            return json.load(fh)


class Migration(_Root):
    def test_retired_keys_removed_with_backup_and_values_kept(self):
        original = json.dumps({
            "memory_prompt_chars": "1500", "ollama_num_ctx": "16384",
            "local_history_turns": "3", "cloud_model": "x/y", "memory_mask_slurs": "1",
        })
        self.write(original)
        self.assertTrue(secrets.migrate_retired_settings(self.root))
        data = self.saved()
        self.assertEqual(data, {"cloud_model": "x/y", "memory_mask_slurs": "1"})
        with open(self.backup, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), original)
        self.assertFalse(secrets.migrate_retired_settings(self.root))
        leftovers = [n for n in os.listdir(os.path.dirname(self.path)) if n.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_existing_backup_is_never_overwritten(self):
        with open(self.backup, "w", encoding="utf-8") as fh:
            fh.write("first")
        self.write(json.dumps({"ollama_num_ctx": "4096"}))
        self.assertTrue(secrets.migrate_retired_settings(self.root))
        with open(self.backup, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "first")

    def test_corrupt_or_non_object_file_is_left_alone(self):
        for text in ('{"ollama_num_ctx": "4096",', '["ollama_num_ctx"]', "\xff\xfe"):
            with self.subTest(text=text):
                with open(self.path, "wb") as fh:
                    fh.write(text.encode("utf-8", "surrogateescape") if text != "\xff\xfe" else b"\xff\xfe{")
                with open(self.path, "rb") as fh:
                    before = fh.read()
                self.assertFalse(secrets.migrate_retired_settings(self.root))
                with open(self.path, "rb") as fh:
                    self.assertEqual(fh.read(), before)
                self.assertFalse(os.path.exists(self.backup))

    def test_missing_file_is_not_created(self):
        self.assertFalse(secrets.migrate_retired_settings(self.root))
        self.assertFalse(os.path.exists(self.path))

    def test_secrets_file_is_never_touched(self):
        spath = secrets.secrets_path(self.root)
        with open(spath, "w", encoding="utf-8") as fh:
            fh.write('{"memory_prompt_chars": "keep-me"}')
        before = os.stat(spath)
        self.write(json.dumps({"memory_prompt_chars": "1500"}))
        with mock.patch.dict(os.environ, {"ECHE_USER_ROOT": self.root}):
            secrets.load_all(self.root)
        with open(spath, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), '{"memory_prompt_chars": "keep-me"}')
        self.assertEqual(os.stat(spath).st_mtime_ns, before.st_mtime_ns)
        self.assertNotIn("memory_prompt_chars", self.saved())

    def test_load_all_migrates_once(self):
        self.write(json.dumps({"ollama_num_ctx": "4096", "chat_ctx": "6144"}))
        out = secrets.load_all(self.root)
        self.assertEqual(out["chat_ctx"], "6144")
        self.assertNotIn("ollama_num_ctx", self.saved())
        self.assertTrue(os.path.exists(self.backup))


class RuntimePaths(_Root):
    def make_server(self, name="llama-server"):
        folder = os.path.join(self.root, "bin")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, name)
        with open(path, "w") as fh:
            fh.write("")
        return path

    def test_validator(self):
        good = self.make_server()
        self.assertEqual(secrets.valid_runtime_server_path(good), os.path.abspath(good))
        self.assertEqual(secrets.valid_runtime_server_path(self.make_server("llama-server.exe")),
                         os.path.abspath(os.path.join(self.root, "bin", "llama-server.exe")))
        bad = [
            "", "llama-server", "bin/llama-server", os.path.join(self.root, "bin"),
            self.make_server("llama-cli"), self.make_server("llama-server.bat"),
            os.path.join(self.root, "missing", "llama-server"), good + "\x00",
        ]
        for value in bad:
            with self.subTest(value=value):
                self.assertEqual(secrets.valid_runtime_server_path(value), "")

    @unittest.skipIf(os.name == "nt", "symlink rights")
    def test_link_to_another_program_is_refused(self):
        other = self.make_server("python3")
        link = os.path.join(self.root, "bin", "llama-server")
        os.symlink(other, link)
        self.assertEqual(secrets.valid_runtime_server_path(link), "")

    def test_extra_dirs_are_existing_absolute_folders(self):
        a = os.path.join(self.root, "a")
        os.makedirs(a)
        raw = ";".join([a, "relative", os.path.join(self.root, "nope"), a, self.make_server()])
        self.assertEqual(secrets.runtime_extra_dirs_list(raw), [os.path.abspath(a)])

    def test_save_all_keeps_paths_unless_owner_gui(self):
        server = self.make_server()
        secrets.save_all({"runtime_server_path": server}, self.root, allow_runtime_paths=True)
        self.assertEqual(self.saved()["runtime_server_path"], os.path.abspath(server))
        other = self.make_server("llama-server.exe")
        secrets.save_all({"runtime_server_path": other, "runtime_extra_dirs": self.root}, self.root)
        self.assertEqual(self.saved()["runtime_server_path"], os.path.abspath(server))
        self.assertEqual(self.saved().get("runtime_extra_dirs", ""), "")
        secrets.save_all({"runtime_server_path": "C:/evil/llama-server.exe"}, self.root,
                         allow_runtime_paths=True)
        self.assertEqual(self.saved().get("runtime_server_path", ""), "")

    def test_load_all_drops_invalid_stored_path(self):
        self.write(json.dumps({"runtime_server_path": "/tmp/nope/llama-server",
                               "runtime_backend": "cuda"}))
        out = secrets.load_all(self.root)
        self.assertEqual(out["runtime_server_path"], "")
        self.assertEqual(out["runtime_backend"], "")


class ChatCtxAndBackends(_Root):
    def test_chat_ctx_clamp(self):
        self.assertEqual(secrets.CHAT_CTX_DEFAULT, 4096)
        self.assertEqual(secrets.CHAT_CTX_MAX, 8192)
        for raw, want in (("", 4096), ("junk", 4096), ("100", 2048), ("65536", 8192), ("6144", 6144)):
            with self.subTest(raw=raw):
                self.assertEqual(secrets.chat_ctx_value(raw), want)
        secrets.save_all({"chat_ctx": "65536"}, self.root)
        self.assertEqual(self.saved()["chat_ctx"], "8192")
        secrets.save_all({"chat_ctx": "lots"}, self.root)
        self.assertEqual(self.saved().get("chat_ctx", ""), "")

    def test_ollama_num_ctx_reads_chat_ctx(self):
        from core import ollama_thinking as ot

        self.write(json.dumps({"chat_ctx": "6144"}))
        with mock.patch.dict(os.environ, {"ECHE_USER_ROOT": self.root}):
            self.assertEqual(ot.num_ctx(), 6144)
        self.write(json.dumps({}))
        with mock.patch.dict(os.environ, {"ECHE_USER_ROOT": self.root, "OLLAMA_NUM_CTX": "16384"}):
            self.assertEqual(ot.num_ctx(), ot.DEFAULT_NUM_CTX)

    def test_new_backends_keep_their_model(self):
        for backend, key in (("xai", "xai_model"), ("meta", "meta_model"), ("llamacpp", "llamacpp_model")):
            with self.subTest(backend=backend):
                secrets.save_all({"provider_backend": backend, key: "m-1"}, self.root)
                out = secrets.load_all(self.root)
                self.assertEqual(out["provider_backend"], backend)
                self.assertEqual(out["groq_model"], "m-1")

    def test_unknown_backend_is_cloud(self):
        secrets.save_all({"provider_backend": "evil"}, self.root)
        self.assertEqual(secrets.load_all(self.root)["provider_backend"], "cloud")

    def test_meta_key_is_redacted_in_audit(self):
        self.assertIn("meta_api_key", audit._SECRET_KEYS)
        self.assertNotIn("meta_api_key", secrets.PUBLIC_KEYS)


if __name__ == "__main__":
    unittest.main()
