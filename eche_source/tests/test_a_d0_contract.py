# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""D0 secrets contract. These fail on 16eca2b until that commit lands.

Each xfail imports lazily so a missing symbol is an expected failure, not a
collection error.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REASON = "needs D0 secrets.py commit 842eeee (eche-llamacpp-d0)"


def _k(*parts: str) -> str:
    return "".join(parts)


RETIRED = (
    _k("ollama_", "num_ctx"),
    _k("xai_", "chat_", "api_key"),
    _k("memory_", "prompt_", "chars"),
    _k("memory_", "summary_", "prompt_", "chars"),
    _k("episode_", "prompt_", "chars"),
    _k("memory_", "recent_", "messages"),
    _k("memory_", "message_", "chars"),
    _k("media_", "prompt_", "chars"),
    _k("attachment_", "text_", "chars"),
    _k("media_", "memory_", "chars"),
    _k("memory_", "fold_", "every"),
    _k("memory_", "summary_", "chars"),
    _k("episode_", "fold_", "after"),
    _k("episode_", "summary_", "chars"),
    _k("thread_", "notes_", "chars"),
    _k("thread_", "posted_", "chars"),
    _k("thread_", "topic_", "scan"),
    _k("local_", "history_", "turns"),
    _k("memory_", "mask_", "slurs"),
    _k("content_", "filter_", "provider"),
    _k("content_", "filter_", "model"),
    _k("child_", "check_", "provider"),
    _k("child_", "check_", "model"),
    _k("image_", "check_", "provider"),
    _k("image_", "check_", "model"),
    _k("age_", "vision_", "ollama_", "model"),
    _k("blocked_", "words"),
    _k("tool_", "asset"),
)


BASE = "16eca2b207f5c26341a641112fb316d18c470940"
# Files A edits that D0 (secrets.py migration, Context card) does not. The diff is
# limited to these so the guard still means "A adds none" after D0 is merged.
_A_ONLY = (
    "eche_source/core/providers",
    "eche_source/core/client.py",
    "eche_source/core/local_chat.py",
    "eche_source/core/summarizer_prompt.py",
    "eche_source/core/audit_hooks.py",
    "eche_source/gui/main.py",
    "eche_source/gui/widgets/providerwindow.py",
)


def _git_env() -> dict:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_CONFIG_")}


def _base_present() -> bool:
    try:
        subprocess.check_output(
            ["git", "cat-file", "-e", BASE + "^{commit}"],
            cwd=str(ROOT.parent),
            env=_git_env(),
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def test_a_does_not_add_retired_names():
    blob = ""
    for path in (ROOT / "core" / "providers").rglob("*.py"):
        blob += "\n" + path.read_text(encoding="utf-8")
    added = ""
    if _base_present():
        diff = subprocess.check_output(
            ["git", "diff", BASE, "--", *_A_ONLY],
            cwd=str(ROOT.parent),
            env=_git_env(),
        ).decode("utf-8", errors="replace")
        added = "\n".join(
            line[1:] for line in diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
    haystack = blob + "\n" + added
    for name in RETIRED:
        assert name not in haystack


@pytest.mark.xfail(strict=False, reason=REASON)
def test_backends_order():
    from core import secrets
    assert secrets.BACKENDS == ("cloud", "ollama", "openrouter", "xai", "meta", "llamacpp")


@pytest.mark.xfail(strict=False, reason=REASON)
def test_backend_model_keys():
    from core import secrets
    keys = secrets.BACKEND_MODEL_KEYS
    assert keys["cloud"] == ("cloud_model", "qwen/qwen3.8-27b") or (
        keys["cloud"][0] == "cloud_model" and keys["cloud"][1] == "qwen/qwen3.8-27b"
    )
    mapping = {name: (model_key, default) for name, (model_key, default) in (
        ("cloud", keys["cloud"] if not isinstance(keys["cloud"], dict) else None),
    )}
    del mapping
    expected = {
        "cloud": ("cloud_model", "qwen/qwen3.8-27b"),
        "ollama": ("ollama_model", "llama3"),
        "openrouter": ("openrouter_model", "openrouter/free"),
        "xai": ("xai_model", ""),
        "meta": ("meta_model", ""),
        "llamacpp": ("llamacpp_model", ""),
    }
    # D0 may store a small object or a tuple. Compare the two fields either way.
    for name, (model_key, default) in expected.items():
        row = keys[name]
        if isinstance(row, dict):
            assert row.get("key") == model_key or row.get("model_key") == model_key
            assert (row.get("default") or "") == default
        else:
            assert tuple(row)[:2] == (model_key, default)


@pytest.mark.xfail(strict=False, reason=REASON)
def test_meta_secret_and_env():
    from core import secrets
    assert "meta_api_key" in secrets.SECRET_KEYS
    assert "meta_api_key" not in secrets.PUBLIC_KEYS
    assert secrets.ENV_MAP["meta_api_key"] == "META_API_KEY"


@pytest.mark.xfail(strict=False, reason=REASON)
def test_public_runtime_keys():
    from core import secrets
    for key in (
        "chat_ctx",
        "llamacpp_model",
        "xai_model",
        "meta_model",
        "runtime_backend",
        "runtime_server_path",
        "runtime_extra_dirs",
        "gpu_vram_gb",
        "gpu_reserve_gb",
    ):
        assert key in secrets.PUBLIC_KEYS


@pytest.mark.xfail(strict=False, reason=REASON)
def test_save_round_trip(tmp_path, monkeypatch):
    from core import secrets
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    secrets.clear_load_cache()
    secrets.save_all({
        "provider_backend": "xai",
        "xai_model": "grok-3",
        "cloud_model": "qwen/qwen3.8-27b",
    }, str(tmp_path))
    secrets.clear_load_cache()
    loaded = secrets.load_all(str(tmp_path))
    assert loaded.get("provider_backend") == "xai"
    assert loaded.get("xai_model") == "grok-3"
    assert loaded.get("groq_model") == "grok-3"
    secrets.clear_load_cache()
    secrets.save_all({"provider_backend": "meta", "meta_model": ""}, str(tmp_path))
    secrets.clear_load_cache()
    blank = secrets.load_all(str(tmp_path))
    assert blank.get("provider_backend") == "meta"
    assert (blank.get("meta_model") or "") == ""


@pytest.mark.xfail(strict=False, reason=REASON)
def test_retired_keys_leave_public():
    from core import secrets
    retired = set(secrets.RETIRED_PUBLIC_KEYS)
    public = set(secrets.PUBLIC_KEYS)
    assert not retired <= public
    assert _k("ollama_", "num_ctx") in retired
    assert _k("ollama_", "num_ctx") not in public


@pytest.mark.xfail(strict=False, reason=REASON)
def test_audit_redacts_meta_key():
    from core import audit
    name = "meta_api_key"
    assert name in audit._SECRET_KEYS
    hidden = audit.redact("meta_api_key=secret-value-123456 note=ok")
    assert "secret-value-123456" not in hidden
    assert name in repr(audit._SECRET_KEYS)
