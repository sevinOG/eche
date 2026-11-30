# core/memory_leaks.py
"""Model planning and quoted safety-footer text never go into memory.

Live 2026-11-30 Inkling wrote its planning as prose ("Keep it short...
Draft: ...") and quoted the old safety footer; the same text could land in
a memory entry, a summary, or an episode. Every memory, summary, and episode
write runs this check first. Fails closed: if the check breaks, the text is
not stored.
"""

from __future__ import annotations

import re

_CONTROL_TOKEN = re.compile(r"<\|[a-z][a-z0-9_]*\|>|</?think>", re.IGNORECASE)


def leaks_into_memory(text) -> bool:
    """True when text is planning prose, quotes the footer, or carries model control tokens."""
    body = str(text or "")
    if not body.strip():
        return False
    try:
        from core.client import planning_prose
        from core.safety import quotes_safety_rules

        return bool(
            _CONTROL_TOKEN.search(body)
            or quotes_safety_rules(body)
            or planning_prose(body)
        )
    except Exception:
        return True


def note_dropped(where: str, text) -> None:
    """One log line with the place and length, never the text."""
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"Kept model planning or quoted rules out of {where} ({len(str(text or ''))} chars)",
                channel="chat")
    except Exception:
        pass
