"""Settings contract for the maintainer's D0 secrets.py commit.

D0 landed; these pass. public_value returns the stored text as is: code
that runs llama-server must still call valid_runtime_server_path.
"""

from __future__ import annotations

import json


from core import secrets

# The 16 memory/history caps plus ollama_num_ctx. D0 retires them.
# memory_mask_slurs is not one of them.
RETIRED = (
    "ollama_num_ctx",
    "memory_prompt_chars",
    "memory_summary_prompt_chars",
    "episode_prompt_chars",
    "memory_recent_messages",
    "memory_message_chars",
    "media_prompt_chars",
    "attachment_text_chars",
    "media_memory_chars",
    "memory_fold_every",
    "memory_summary_chars",
    "episode_fold_after",
    "episode_summary_chars",
    "thread_notes_chars",
    "thread_posted_chars",
    "thread_topic_scan",
    "local_history_turns",
)

NEW_PUBLIC = (
    "chat_ctx",
    "runtime_backend",
    "runtime_server_path",
    "runtime_extra_dirs",
)

def _write_settings(root, payload: dict) -> None:
    config = root / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "settings.json").write_text(json.dumps(payload), encoding="utf-8")


def test_d0_new_public_keys_are_recognized():
    for key in NEW_PUBLIC:
        assert key in secrets.PUBLIC_KEYS


def test_d0_public_value_reads_chat_ctx(tmp_path):
    _write_settings(tmp_path, {"chat_ctx": "8192"})
    assert secrets.public_value("chat_ctx", str(tmp_path)) == "8192"


def test_d0_public_value_reads_runtime_settings(tmp_path):
    _write_settings(tmp_path, {
        "runtime_backend": "vulkan",
        "runtime_server_path": r"C:\llama\llama-server.exe",
        "runtime_extra_dirs": r"C:\models",
    })
    root = str(tmp_path)
    assert secrets.public_value("runtime_backend", root) == "vulkan"
    assert secrets.public_value("runtime_server_path", root) == r"C:\llama\llama-server.exe"
    assert secrets.public_value("runtime_extra_dirs", root) == r"C:\models"


def test_d0_meta_api_key_is_a_secret_and_maps_to_env():
    assert "meta_api_key" in secrets.SECRET_KEYS
    assert secrets.ENV_MAP.get("meta_api_key") == "META_API_KEY"
    assert "meta_api_key" not in secrets.PUBLIC_KEYS


def test_d0_retires_memory_caps_and_ollama_num_ctx():
    assert len(RETIRED) == 17
    for key in RETIRED:
        assert key not in secrets.PUBLIC_KEYS
        assert key in secrets.RETIRED_PUBLIC_KEYS


def test_d0_retired_values_are_not_returned(tmp_path):
    _write_settings(tmp_path, {"memory_prompt_chars": "3500", "ollama_num_ctx": "8192"})
    root = str(tmp_path)
    assert secrets.public_value("memory_prompt_chars", root) == ""
    assert secrets.public_value("ollama_num_ctx", root) == ""


def test_d0_keeps_memory_mask_slurs():
    """Safety toggle. D0 must not retire this with the memory caps."""
    assert "memory_mask_slurs" in secrets.PUBLIC_KEYS
    assert "memory_mask_slurs" not in RETIRED
