# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Retired cap names stay in the files that still own them. Call signatures stay put."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

from core import builder, client

ROOT = Path(__file__).resolve().parents[1]

# The sixteen retired settings keys. Tests that assert they are gone may name them.
RETIRED = (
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
OLLAMA = "ollama_num_ctx"

ALLOW = {
    "core/context_caps.py",
    "core/secrets.py",
    "core/ollama_thinking.py",
    "gui/widgets/settingswindow.py",
    "gui/widgets/settings_help.py",
    "tests/test_context_caps.py",
    "tests/test_memory_rework.py",
    "tests/test_provider_regression.py",
    "tests/test_provider_settings_ui.py",
    "tests/test_reasoning.py",
    "tests/test_ctx_budget_no_retired_names.py",
    "tests/test_f_d0_contract.py",
    # D0's own files, present once D0 is merged.
    "tests/test_checker_routing.py",
    "tests/test_d0_contract.py",
    "tests/test_d0_settings.py",
}
ALLOW_OLLAMA = {"core/client.py"}

# inspect.signature on 16eca2b. client.py uses postponed annotations, so
# Python 3.14 quotes those strings. builder.py does not.
SIGNATURES = {
    "build_prompt": (
        "(bot, guild, user_id, username, user_message, media_note: str = '', "
        "image_count: int = 0, server_id=None, channel_id=None)"
    ),
    "call_groq_turn": (
        "(prompt: 'str', user_id: 'int | None' = None, "
        "max_completion_tokens: 'int | None' = None, tools: 'list | None' = None, "
        "extra_system: 'str | None' = None, images: 'list | None' = None, "
        "include_tool_note: 'bool' = True, concise: 'bool' = True, "
        "job: 'str | None' = None) -> 'ModelTurn'"
    ),
    "call_groq": (
        "(prompt: 'str', user_id: 'int | None' = None, "
        "max_completion_tokens: 'int | None' = None, job: 'str' = 'plain')"
    ),
    "call_groq_simple": "(prompt: 'str', max_chars: 'int' = 2000)",
    "call_groq_raw": (
        "(prompt: 'str', model: 'str | None' = None, max_completion_tokens: 'int' = 512, "
        "temperature: 'float | None' = None) -> 'str'"
    ),
}


def _py_files():
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts or ".venv" in path.parts or "venv" in path.parts:
            continue
        yield path


def test_retired_names_only_in_allowed_files():
    bad = []
    for path in _py_files():
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for name in RETIRED:
            if name in text and rel not in ALLOW:
                bad.append(f"{rel}: {name}")
        if OLLAMA in text and rel not in ALLOW and rel not in ALLOW_OLLAMA:
            bad.append(f"{rel}: {OLLAMA}")
        if rel == "core/client.py":
            for name in RETIRED:
                if name in text:
                    bad.append(f"core/client.py must not name {name}")
    assert bad == []


def test_gui_bridge_has_no_retired_key():
    text = (ROOT / "core" / "gui_bridge.py").read_text(encoding="utf-8")
    found = [name for name in RETIRED if name in text]
    assert found == []
    assert OLLAMA not in text


def test_call_signatures_match_16eca2b():
    found = {
        "build_prompt": str(inspect.signature(builder.build_prompt)),
        "call_groq_turn": str(inspect.signature(client.call_groq_turn)),
        "call_groq": str(inspect.signature(client.call_groq)),
        "call_groq_simple": str(inspect.signature(client.call_groq_simple)),
        "call_groq_raw": str(inspect.signature(client.call_groq_raw)),
    }
    assert found == SIGNATURES


def test_new_budget_module_parses():
    tree = ast.parse((ROOT / "core" / "ctx_budget.py").read_text(encoding="utf-8"))
    assert isinstance(tree, ast.Module)
