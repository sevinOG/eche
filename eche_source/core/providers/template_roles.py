# core/providers/template_roles.py
"""Shape a message list the way strict chat templates accept it (llama.cpp).

Qwen-family jinja templates raise "System message must be at the beginning"
for any system message that is not the first one, and some templates insist
that user and assistant turns alternate. Live 2026-11-30 the bot posted
"llama.cpp (local) HTTP 500 ... raise_exception('Syste..." to Discord.

Eche's safety layer (core.safety.prepare_llm_messages) sends the footer as a
system message first AND last, with a user-role guard before the last one.
That layer is not changed. Only the wire copy for llama.cpp is reshaped:

- all leading system messages become one system message, in order;
- a later system message keeps its place in the conversation: its text is
  added to the user turn right before it (or the next user turn when an
  assistant turn is in between), so the footer is still both first and last;
- consecutive user turns, and consecutive plain assistant turns, are joined;
  assistant turns with tool_calls and tool results are left as they are;
- a final assistant turn (a prefill) stays last.

No text is dropped. Pictures in multipart content are kept.
"""

from __future__ import annotations

_SEP = "\n\n"


def _text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def _as_parts(content) -> list:
    if content is None:
        return []
    if isinstance(content, list):
        return list(content)
    return [_text_part(str(content))]


def _join(a, b):
    """Join two contents; plain strings stay strings, otherwise parts lists."""
    if b is None or b == "" or b == []:
        return a
    if a is None or a == "" or a == []:
        return b
    if isinstance(a, str) and isinstance(b, str):
        return a + _SEP + b
    return _as_parts(a) + _as_parts(b)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        bits = []
        for item in content:
            if isinstance(item, str):
                bits.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                bits.append(item["text"])
        return "\n".join(b for b in bits if b)
    return str(content)


def _plain(message: dict) -> bool:
    return not message.get("tool_calls") and not message.get("tool_call_id") and not message.get("name")


def normalize(messages) -> list:
    rows = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    lead: list[str] = []
    i = 0
    while i < len(rows) and rows[i].get("role") == "system":
        text = _text_of(rows[i].get("content"))
        if text:
            lead.append(text)
        i += 1
    out: list[dict] = []
    pending: list[str] = []  # later system text waiting for the next user turn
    for row in rows[i:]:
        role = row.get("role")
        if role == "system":
            text = _text_of(row.get("content"))
            if not text:
                continue
            if out and out[-1].get("role") == "user" and _plain(out[-1]):
                out[-1]["content"] = _join(out[-1].get("content"), text)
            else:
                pending.append(text)
            continue
        if role == "user" and pending:
            row["content"] = _join(_SEP.join(pending), row.get("content"))
            pending = []
        prev = out[-1] if out else None
        if (
            prev is not None
            and role in ("user", "assistant")
            and prev.get("role") == role
            and _plain(prev)
            and _plain(row)
        ):
            prev["content"] = _join(prev.get("content"), row.get("content"))
            continue
        out.append(row)
    if pending:
        lead.extend(pending)
    if lead:
        out.insert(0, {"role": "system", "content": _SEP.join(lead)})
    return out


def system_count_ok(messages) -> bool:
    """True when the only system message, if any, is the first one."""
    roles = [m.get("role") for m in messages or [] if isinstance(m, dict)]
    return all(r != "system" for r in roles[1:])
