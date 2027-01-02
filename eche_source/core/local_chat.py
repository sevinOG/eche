from __future__ import annotations

import asyncio
import os
import re
from typing import Any

from core.local_chat_memory import load_turns


def _strip_tags(text: str) -> str:
    original = text or ""
    text = re.sub(r"<[^>]+>", "", original)
    text = re.sub(r"\s+", " ", text)
    text = text.strip().strip("[]")
    if not text and original.strip():
        # A reply written only inside angle brackets is still a reply.
        text = re.sub(r"\s+", " ", original.replace("<", " ").replace(">", " "))
        text = text.strip().strip("[]").strip()
    return text


def _place_line() -> str:
    return "Private desktop chat, not Discord."


def apply_local_provider(cfg: dict | None) -> str:
    """Point this process at the desktop chat backend. Returns the id used.

    xAI, Meta, and llama.cpp keep a blank model blank. They do not copy a
    Groq id, and xAI does not get its own environment key.
    """
    data = cfg or {}
    backend = (data.get("provider_backend") or "cloud").strip().lower()
    if backend == "ollama":
        os.environ["ECHE_PROVIDER"] = "ollama"
        model = (data.get("ollama_model") or data.get("groq_model") or "llama3").strip()
        if model:
            os.environ["GROQ_MODEL"] = model
        if not (os.environ.get("GROQ_API_KEY") or "").strip():
            os.environ["GROQ_API_KEY"] = "ollama"
        return "ollama"
    if backend == "openrouter":
        os.environ["ECHE_PROVIDER"] = "openrouter"
        model = (
            data.get("openrouter_model") or data.get("groq_model") or "openrouter/free"
        ).strip()
        if model:
            os.environ["GROQ_MODEL"] = model
        or_key = (data.get("openrouter_api_key") or "").strip()
        if or_key:
            os.environ["OPENROUTER_API_KEY"] = or_key
        return "openrouter"
    if backend == "gemini":
        os.environ["ECHE_PROVIDER"] = "gemini"
        os.environ["GROQ_MODEL"] = (data.get("gemini_model") or "gemini-helium").strip()
        return "gemini"
    if backend in ("xai", "meta", "llamacpp"):
        os.environ["ECHE_PROVIDER"] = backend
        model_key = {
            "xai": "xai_model",
            "meta": "meta_model",
            "llamacpp": "llamacpp_model",
        }[backend]
        os.environ["GROQ_MODEL"] = (data.get(model_key) or "").strip()
        return backend
    os.environ["ECHE_PROVIDER"] = "cloud"
    model = (data.get("cloud_model") or data.get("groq_model") or "").strip()
    if model:
        os.environ["GROQ_MODEL"] = model
    return "cloud"


async def reply_local(user_text: str) -> str:
    user_text = (user_text or "").strip()
    if not user_text:
        return ""
    # Text-only desktop chat: no safety footer and no keyword filter (owner decision 2026-11-30).

    # Push settings (incl. Ollama mode + key) into this process for client.py
    cfg: dict = {}
    try:
        from core.secrets import apply_to_environ, load_all
        from core.paths import ensure_user_layout
        root = ensure_user_layout()
        apply_to_environ(root, override_existing=True)
        cfg = load_all(root) or {}
    except Exception:
        cfg = {}

    apply_local_provider(cfg)

    try:
        from core.ctx_budget import history_rows

        turns = history_rows(load_turns(limit=100))
    except Exception:
        turns = load_turns(limit=20)
    history_lines = []
    for t in turns:
        role = (t.get("role") or "user").upper()
        content = (t.get("content") or "").strip()
        if content:
            history_lines.append(f"{role}: {content}")

    history = "\n".join(history_lines) if history_lines else "(none)"
    flat = (
        _place_line()
        + "\n\nBackground. Earlier turns of this desktop chat.\n\n"
        + "=== LOCAL HISTORY ===\n"
        + history
        + "\n\n=== MOST RECENT MESSAGE ===\n"
        + "USER:\n"
        + user_text
        + "\n"
    )

    try:
        from core import client as cl
        from core import audit as audit_mod

        audit_mod.bind(user_id="local", channel_id="desktop")
        # Desktop chat gets its own budget, not the Discord channel cap.
        out = await cl.call_groq(
            flat,
            user_id=cl.LOCAL_CHAT_USER,
            max_completion_tokens=cl.local_completion_tokens(),
        )
        if isinstance(out, tuple):
            text = out[0]
        else:
            text = out
        text = _strip_tags(str(text or ""))
        audit_mod.chat(kind="desktop", user_id="local", channel_id="desktop", outcome="success")
        return text or "(empty model reply)"
    except Exception as e:
        return f"(local chat error: {e})"


def reply_local_sync(user_text: str) -> str:
    return asyncio.run(reply_local(user_text))