# core/ctx_condense.py
"""Condense memory and history through the summarizer when they do not fit.

Owner 2026-11-30: "We shouldn't drop the context, we should feed it through
the summarizer with the new lower cap so it condenses on message."

When a Discord turn's memory sections are larger than the chat window has
room for, the biggest sections are rewritten shorter by the memory summarizer
(same model, same llama-server, under the same window) before the reply is
asked for. What is never touched:

- everything from "=== MOST RECENT MESSAGE ===" on (the user's message and the
  standing rules that come with it), and the system text, safety footer, and
  tool list, which are not part of this prompt at all;
- the reply budget: the room is computed with the reply tokens already taken.

No Ollama, no second llama-server, no change to Settings. When the summarizer
fails, times out, or returns something unusable, the section stays as it was
and the existing clipping (ctx_budget.fit_user_turn) applies, as before.
Each summarizer reply goes through the same checks as memory folds
(_is_bad_llm_output, scrub_summary) and the summary safety rule.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import OrderedDict

MARKER = "=== MOST RECENT MESSAGE ==="
MAX_CALLS = 4
TIMEOUT_S = 60.0
MIN_BLOCK_TOKENS = 120   # smaller sections are kept word for word
MIN_TARGET_TOKENS = 40
_HEAD_SLACK = 24
_CACHE_MAX = 64
_CACHE: "OrderedDict[str, str]" = OrderedDict()

_INSTRUCTION = (
    "Condense this part of a chat bot's memory to at most about {words} words. "
    "Keep names, facts, preferences, plans, open questions, and anything a new "
    "message might refer back to. Keep short plain lines. Do not add anything. "
    "No intro, no heading.\n\nMemory:\n"
)


def _log(line: str) -> None:
    try:
        from core.debuglog import dprint

        dprint(f"[ctx] {line}")
    except Exception:
        pass
    try:
        from core.gui_bridge import log

        log(line, channel="chat")
    except Exception:
        pass


def split_prompt(prompt: str) -> tuple[str, str]:
    """(head, tail). The tail starts at the most recent message marker; '' head when none."""
    text = str(prompt or "")
    idx = text.rfind(MARKER)
    if idx < 0:
        return "", text
    return text[:idx].rstrip(), text[idx:]


def _blocks(head: str) -> list[str]:
    return [b for b in re.split(r"\n[ \t]*\n", head.strip()) if b.strip()]


def _title_body(block: str) -> tuple[str, str]:
    """A short first line ending in ':' is a section title and is kept as is."""
    first, _, rest = block.partition("\n")
    if rest and len(first) <= 100 and first.rstrip().endswith(":"):
        return first, rest
    return "", block


def _key(text: str, target: int) -> str:
    return hashlib.sha256(f"{target}\0{text}".encode("utf-8", "replace")).hexdigest()


def _cache_get(key: str) -> str | None:
    value = _CACHE.get(key)
    if value is not None:
        _CACHE.move_to_end(key)
    return value


def _cache_put(key: str, value: str) -> None:
    _CACHE[key] = value
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)


def clear_cache() -> None:
    _CACHE.clear()


async def _summarize(text: str, target_tokens: int) -> str | None:
    """One summarizer call. None when the reply is unusable."""
    from core import context_summarizer as cs
    from core.ctx_budget import chars_for_tokens, est_tokens
    from core.wait_clock import side_call

    words = max(20, int(target_tokens * 0.7))
    prompt = _INSTRUCTION.format(words=words) + text
    with side_call():
        raw = await cs._memory_completion(prompt, chars_for_tokens(target_tokens))
    if cs._is_bad_llm_output(raw or ""):
        return None
    out = cs._clean_summary_text(raw or "").strip()
    if not out or cs._is_bad_llm_output(out):
        return None
    if est_tokens(out) >= est_tokens(text):
        return None  # not shorter: no point
    return out


def _input_room(target_tokens: int) -> int:
    """Largest piece of memory one summarizer call can read under the current window."""
    from core.ctx_budget import current_budget, est_tokens, overhead_tokens
    from core.summary_safety import with_summary_rule

    fixed = overhead_tokens("") + est_tokens(with_summary_rule(_INSTRUCTION.format(words=999)))
    return max(0, current_budget(fixed_tokens=fixed, reply_tokens=target_tokens).available_tokens)


def _pieces(body: str, room_tokens: int) -> list[str]:
    """Split on lines so each piece fits one summarizer call."""
    from core.ctx_budget import est_tokens

    if est_tokens(body) <= room_tokens:
        return [body]
    out, cur = [], []
    for line in body.splitlines():
        trial = "\n".join(cur + [line])
        if cur and est_tokens(trial) > room_tokens:
            out.append("\n".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        out.append("\n".join(cur))
    return out


async def _condense_body(body: str, target: int, calls: list[int]) -> str | None:
    from core.ctx_budget import est_tokens

    key = _key(body, target)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    room = _input_room(target)
    if room < 64:
        return None
    pieces = _pieces(body, room)
    if len(pieces) + calls[0] > MAX_CALLS:
        return None
    total = max(1, sum(est_tokens(p) for p in pieces))
    parts = []
    for piece in pieces:
        share = max(MIN_TARGET_TOKENS, (target * est_tokens(piece)) // total)
        calls[0] += 1
        got = await _summarize(piece, share)
        if got is None:
            return None
        parts.append(got)
    joined = "\n".join(parts)
    _cache_put(key, joined)
    return joined


async def condense_to_fit(prompt: str, *, available_tokens: int) -> str:
    """Return the prompt with its biggest memory sections condensed to fit, or unchanged.

    Never raises. Unchanged means the caller's usual clipping still applies.
    """
    try:
        return await asyncio.wait_for(_condense(prompt, int(available_tokens)), TIMEOUT_S)
    except asyncio.TimeoutError:
        _log("Memory did not fit; the summarizer took too long, so older parts were clipped")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log(f"Memory did not fit; condensing failed ({type(exc).__name__}), so older parts were clipped")
    return prompt


async def _condense(prompt: str, available: int) -> str:
    from core.ctx_budget import est_tokens

    head, tail = split_prompt(prompt)
    if not head:
        return prompt
    room = available - est_tokens(tail) - _HEAD_SLACK
    before = est_tokens(head)
    if before <= room or room < MIN_TARGET_TOKENS:
        return prompt
    blocks = _blocks(head)
    sized = [(est_tokens(b), i) for i, b in enumerate(blocks)]
    big = [i for size, i in sorted(sized, reverse=True) if size >= MIN_BLOCK_TOKENS][:MAX_CALLS]
    if not big:
        return prompt
    kept = sum(size for size, i in sized if i not in big)
    room_big = room - kept
    if room_big < MIN_TARGET_TOKENS * len(big):
        return prompt
    big_total = sum(est_tokens(blocks[i]) for i in big)
    calls = [0]
    changed = 0
    new_blocks = list(blocks)
    for i in sorted(big, key=lambda j: -est_tokens(blocks[j])):
        title, body = _title_body(blocks[i])
        target = max(MIN_TARGET_TOKENS, (room_big * est_tokens(blocks[i])) // big_total - est_tokens(title) - 4)
        got = await _condense_body(body, target, calls)
        if got is None:
            continue
        new_blocks[i] = f"{title}\n{got}" if title else got
        changed += 1
    if not changed:
        _log("Memory did not fit and the summarizer gave nothing usable; older parts were clipped")
        return prompt
    new_head = "\n\n".join(new_blocks)
    after = est_tokens(new_head)
    _log(
        f"Memory did not fit the {available}-token room: condensed {changed} section(s) "
        f"from ~{before} to ~{after} tokens with the summarizer"
    )
    return f"{new_head}\n\n{tail}"
