"""Single source of truth for the bot's configured display/wake name and extra wake names.

Storage:
- ``config/settings.json`` keys ``bot_name`` and ``bot_extra_names`` (via ``core.secrets``).
- Environment overrides: ``ECHE_BOT_NAME`` and ``ECHE_BOT_EXTRA_NAMES``.

Reads are mtime-cached against ``config/settings.json`` so saving Settings takes
effect live without restarting the bot.

When the configured name is ``"Eche"`` (case-insensitive), all Eche-specific
wake spellings, the Whisper pronunciation hint, and ``"Echelon"`` as a wake word
turn on automatically. For any other name, all of those switch off automatically
and only generic name matching plus ``bot_extra_names`` apply.
"""

from __future__ import annotations

import os
import re
from typing import Iterable

DEFAULT_BOT_NAME = "Eche"
DEFAULT_EXTRA_NAMES: tuple[str, ...] = ("bot", "robot")
CLEAR_EXTRA_SENTINEL = "none"
_CLEAR_SENTINELS = frozenset({"none", "off", "-"})

_CACHE: tuple[tuple[str, float | None, str, str | None], tuple[str, tuple[str, ...]]] | None = None


def reset_identity_cache() -> None:
    """Drop the mtime cache (for tests or right after saving settings)."""
    global _CACHE
    _CACHE = None


def _settings_stamp() -> tuple[str, float | None]:
    try:
        from core.secrets import settings_path

        path = settings_path()
    except Exception:
        return "", None
    try:
        return path, os.path.getmtime(path)
    except OSError:
        return path, None


def parse_extra_names(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse a comma/semicolon-separated string or iterable of extra wake names."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() in _CLEAR_SENTINELS:
            return ()
        parts = re.split(r"[,;]+", text)
    else:
        parts = [str(item) for item in raw]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = " ".join(part.strip().split())
        if not cleaned:
            continue
        low = cleaned.lower()
        if low in _CLEAR_SENTINELS or low in seen:
            continue
        seen.add(low)
        out.append(cleaned)
    return tuple(out)


def format_extra_names(names: Iterable[str]) -> str:
    """Format extra wake names for display in the Settings UI."""
    return ", ".join(parse_extra_names(names))


def _load_identity() -> tuple[str, tuple[str, ...]]:
    global _CACHE
    path, mtime = _settings_stamp()
    env_name = (os.environ.get("ECHE_BOT_NAME") or "").strip()
    env_extras = os.environ.get("ECHE_BOT_EXTRA_NAMES")  # None when unset; "" when explicitly cleared
    stamp = (path, mtime, env_name, env_extras)
    if _CACHE is not None and _CACHE[0] == stamp:
        return _CACHE[1]

    raw_name = env_name
    if not raw_name:
        try:
            from core.secrets import public_value

            raw_name = str(public_value("bot_name") or "").strip()
        except Exception:
            raw_name = ""
    bot_name = " ".join(raw_name.split()) or DEFAULT_BOT_NAME

    if env_extras is not None:
        stripped = env_extras.strip()
        if not stripped or stripped.lower() in _CLEAR_SENTINELS:
            extras: tuple[str, ...] = ()
        else:
            extras = parse_extra_names(stripped)
    else:
        try:
            from core.secrets import public_value

            raw_extras = str(public_value("bot_extra_names") or "").strip()
        except Exception:
            raw_extras = ""
        if not raw_extras:
            extras = DEFAULT_EXTRA_NAMES
        elif raw_extras.lower() in _CLEAR_SENTINELS:
            extras = ()
        else:
            extras = parse_extra_names(raw_extras)

    result = (bot_name, extras)
    _CACHE = (stamp, result)
    return result


def get_bot_name() -> str:
    """The configured bot name (default 'Eche')."""
    return _load_identity()[0]


def get_extra_names() -> tuple[str, ...]:
    """Generic extra wake names (default ('bot', 'robot'), clearable to ())."""
    return _load_identity()[1]


def is_default_eche_name(name: str | None = None) -> bool:
    """True when the active (or given) bot name is 'Eche' (case-insensitive)."""
    actual = (get_bot_name() if name is None else str(name or "")).strip() or DEFAULT_BOT_NAME
    return actual.lower() == "eche"


def whisper_initial_prompt(name: str | None = None) -> str:
    """Initial prompt bias for Whisper STT.

    Keeps the pronunciation hint only for Eche; other names pass just the name.
    """
    actual = (get_bot_name() if name is None else str(name or "")).strip() or DEFAULT_BOT_NAME
    if is_default_eche_name(actual):
        return "Eche (pronounced ecchi)"
    return actual


def voice_identity_prompt(
    name: str | None = None,
    extra_names: Iterable[str] | None = None,
) -> str:
    """Identity sentence for the live voice system prompt."""
    actual = (get_bot_name() if name is None else str(name or "")).strip() or DEFAULT_BOT_NAME
    extras = list(get_extra_names() if extra_names is None else parse_extra_names(extra_names))
    if is_default_eche_name(actual):
        if "echelon" not in {e.lower() for e in extras}:
            extras.append("Echelon")
    actual_low = actual.lower()
    alts = [e for e in extras if e.lower() != actual_low]
    if not alts:
        return f"Your name is {actual}. "
    if len(alts) == 1:
        joined = alts[0]
    elif len(alts) == 2:
        joined = f"{alts[0]} or {alts[1]}"
    else:
        joined = ", ".join(alts[:-1]) + f", or {alts[-1]}"
    return (
        f"Your name is {actual}. People may also address you as {joined}; "
        f"those refer to you, but your name remains {actual}. "
    )
