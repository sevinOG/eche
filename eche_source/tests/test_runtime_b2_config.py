"""Config, discovery, and the rule that runtime paths are never taken from chat."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.runtime import catalog, config, gguf
from core.runtime.config import ServerFlags

ROOT = Path(__file__).resolve().parents[1]
OK_HELP = """
usage: llama-server
-fa, --flash-attn [on|off|auto]
-ctk, --cache-type-k TYPE
-ctv, --cache-type-v TYPE
--jinja
--no-webui
--reasoning REASONING
"""


def _exe(folder: Path, name: str = "llama-server.exe") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"not-a-real-server")
    return path


def test_chat_ctx_defaults_and_clamps(monkeypatch):
    seen = {}

    def fake(key):
        return seen.get(key, "")

    monkeypatch.setattr(config, "public_value", fake)
    assert config.chat_ctx() == 4096
    seen["chat_ctx"] = "nope"
    assert config.chat_ctx() == 4096
    seen["chat_ctx"] = "100"
    assert config.chat_ctx() == 2048
    seen["chat_ctx"] = "9000"
    assert config.chat_ctx() == 8192
    seen["chat_ctx"] = "3000"
    assert config.chat_ctx() == 3000
    seen["runtime_backend"] = "hip"
    assert config.RuntimeConfig.load().backend == "hip"
    seen["runtime_backend"] = "nope"
    assert config.RuntimeConfig.load().backend == "auto"


def test_validate_server_path_accepts_only_the_named_exe(tmp_path):
    good = _exe(tmp_path)
    assert config.validate_server_path(str(good)) == good.resolve()
    with pytest.raises(ValueError):
        config.validate_server_path("llama-server.exe")
    with pytest.raises(ValueError):
        config.validate_server_path(str(tmp_path / "missing" / "llama-server.exe"))
    nested = tmp_path / "dir-server"
    nested.mkdir()
    as_dir = nested / "llama-server.exe"
    as_dir.mkdir()
    with pytest.raises(ValueError):
        config.validate_server_path(str(as_dir))
    wrong = _exe(tmp_path / "wrong", "server.bin")
    with pytest.raises(ValueError):
        config.validate_server_path(str(wrong))
    dotted = str(tmp_path / ".." / "llama-server.exe")
    assert ".." in Path(dotted).parts
    with pytest.raises(ValueError):
        config.validate_server_path(dotted)
    target = tmp_path / "other.bin"
    target.write_bytes(b"x")
    link = tmp_path / "linked-llama-server.exe"
    try:
        os.symlink(target, link)
    except OSError:
        return
    with pytest.raises(ValueError):
        config.validate_server_path(str(link))


def test_validate_extra_dirs_ignores_bad_entries(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ECHE_DEBUG", "1")
    good = tmp_path / "models"
    good.mkdir()
    found = config.validate_extra_dirs([str(good), "relative", str(tmp_path / "missing"), str(good)])
    assert found == [good.resolve()]
    assert "ignoring extra dir" in capsys.readouterr().out


def test_find_server_exe_prefers_the_newest_vulkan_build(tmp_path):
    root = tmp_path / "llama.cpp"
    old = _exe(root / "b12620-vulkan")
    newest = _exe(root / "b12628-vulkan")
    hip = _exe(root / "b12630-rocm")
    plain = _exe(root / "b20000")
    assert config.find_server_exe("auto", [root], override="") == newest
    assert config.find_server_exe("vulkan", [root], override="") == newest
    assert config.find_server_exe("hip", [root], override="") == hip
    assert newest != old and newest != plain
    with pytest.raises(RuntimeError, match="llama-server not found"):
        config.find_server_exe("vulkan", [root / "b12630-rocm"], override="")
    assert config.find_server_exe("auto", [root], override=str(hip)) == hip.resolve()


def test_probe_flags_uses_the_import_time_popen_and_caches(tmp_path, monkeypatch):
    exe = _exe(tmp_path)
    calls = []

    class Help:
        def __init__(self, args, **kwargs):
            calls.append(list(args))

        def communicate(self, timeout=None):
            return OK_HELP.encode(), b""

        def kill(self):
            return None

    monkeypatch.setattr(config, "_HELP_POPEN", Help)
    monkeypatch.setattr(config.subprocess, "Popen", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("live popen")))
    config.clear_help_cache()
    first = config.probe_flags(exe)
    second = config.probe_flags(exe)
    assert first == second
    assert len(calls) == 1
    assert calls[0][1] == "--help"
    assert first == ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, no_webui=True, reasoning=True)


def test_reasoning_flag_is_its_own_token():
    only = "--reasoning-format FORMAT\n--reasoning-budget N\n--jinja\n"
    assert config._parse_help(only).reasoning is False
    assert config._parse_help("--reasoning off\n").reasoning is True
    assert config._parse_help("-rea, --reasoning [on|off]\n").reasoning is True
    assert config._parse_help("note --reasoning=off\n").reasoning is True


def test_catalog_is_the_chat_model_not_the_checker():
    model = catalog.chat_model()
    assert model["repo"] == "Qwen/Qwen3-8B-GGUF"
    assert model["filename"] == "Qwen3-8B-Q4_K_M.gguf"
    assert model["size"] == 5027783488
    assert model["sha256"] == "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
    assert model["license"] == "Apache-2.0"
    assert "Qwen3VL" not in model["filename"]


def test_discover_pairs_mmproj_reads_ollama_and_never_raises(tmp_path):
    folder = tmp_path / "gguf"
    folder.mkdir()
    model = folder / "Qwen3-8B-Q4_K_M.gguf"
    model.write_bytes(b"weights")
    beside = folder / "mmproj-Qwen3-8B-F16.gguf"
    beside.write_bytes(b"proj")
    (folder / "skip-00001-of-00002.gguf").write_bytes(b"part")
    found = gguf.discover([folder], include_ollama=False)
    assert len(found) == 2
    by_alias = {item.alias: item for item in found}
    assert by_alias["Qwen3-8B-Q4_K_M"].mmproj == str(beside)
    assert by_alias["Qwen3-8B-Q4_K_M"].source == "folder"
    assert by_alias["Qwen3-8B-Q4_K_M"].read_only is False
    ollama = tmp_path / "ollama"
    blob = ollama / "models" / "blobs" / "sha256-abc"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"blob-bytes")
    proj = ollama / "models" / "blobs" / "sha256-def"
    proj.write_bytes(b"proj")
    manifest = ollama / "models" / "manifests" / "library" / "demo" / "latest"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '{"layers":['
        '{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:abc","size":10},'
        '{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:def","size":4}'
        "]}",
        encoding="utf-8",
    )
    before = manifest.read_bytes()
    entries = gguf.discover([folder], include_ollama=True, ollama_root=ollama)
    aliases = [item.alias for item in entries]
    assert "ollama-demo-latest" in aliases
    ollama_row = next(item for item in entries if item.source == "ollama")
    assert ollama_row.read_only is True
    assert ollama_row.path == str(blob)
    assert ollama_row.mmproj == str(proj)
    assert manifest.read_bytes() == before
    crowded = tmp_path / "many"
    crowded.mkdir()
    for index in range(501):
        (crowded / f"m{index}.gguf").write_bytes(b"x")
    assert len(gguf.discover([crowded], include_ollama=False)) == 500

    class Boom:
        def __fspath__(self):
            raise RuntimeError("nope")

    assert gguf.discover([Boom()]) == []


def test_runtime_paths_are_not_written_from_chat_tools_or_the_bridge():
    needles = ("runtime_server_path", "runtime_extra_dirs")
    banned = []
    cogs = ROOT / "cogs"
    if cogs.is_dir():
        banned.extend(cogs.rglob("*.py"))
    core = ROOT / "core"
    for name in ("gui_bridge.py", "tools.py", "client.py", "builder.py"):
        path = core / name
        if path.is_file():
            banned.append(path)
    banned.extend(core.glob("tools_*.py"))
    banned.extend(path for path in core.rglob("*.py") if "stdin" in path.name.lower())
    for path in banned:
        text = path.read_text(encoding="utf-8")
        for needle in needles:
            assert needle not in text, path
    runtime = (core / "runtime").read_text(encoding="utf-8") if False else ""
    for path in (core / "runtime").rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            for needle in needles:
                if needle in line:
                    assert "public_value" in line or line.lstrip().startswith("#") or "when it validates" in line


def test_import_does_not_spawn_or_fetch():
    code = r"""
import sys, threading
class Bomb:
    def __getattr__(self, name):
        raise RuntimeError("network " + str(name))
sys.modules["requests"] = Bomb()
before = {thread.name for thread in threading.enumerate()}
import core.runtime.config
import core.runtime.gguf
import core.runtime.catalog
import core.runtime.download
import core.runtime.llama_release
import core.runtime.server
import core.runtime.checker_runtime
import core.runtime.chat_client
after = {thread.name for thread in threading.enumerate()}
assert before == after, sorted(after - before)
from core.runtime.checker import CheckerUnavailable, get_checker_runtime, set_checker_runtime
set_checker_runtime(None)
try:
    get_checker_runtime().ensure(timeout_s=1)
except CheckerUnavailable as exc:
    assert "not installed" in str(exc)
else:
    raise SystemExit("stub was replaced")
print("ok")
"""
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ok" in done.stdout
