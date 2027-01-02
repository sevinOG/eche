# core/tools.py
# Chat tools Eche can run when a person asks in conversation.
#
# The model chooses a tool. This module runs it. A tool must not be faked by
# typing a ?command into the channel.
#
# Owner admin tools (mute, timeout, kick, ban) register here with
# access="owner". They are offered only when Admin tools is on and the
# speaker is the Owner ID from Settings (the application owner when that
# field is blank). Their prompt text lives in config/admin_tools.md and is
# injected on that owner's turn. Handlers receive the real Discord message.
# A tool that is only about the speaker must use message.author and ignore
# any user id the model supplies.

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from core.debuglog import dprint

ACCESS_ANYONE = "anyone"
ACCESS_OWNER = "owner"
ACCESS_HOSTED_OWNER = "hosted_owner"

_FENCE_OVERHEAD = 8  # ```\n + \n```

_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_FN_TAG = re.compile(r"<function=([A-Za-z0-9_\-]+)>", re.IGNORECASE)
_TYPED_COMMAND = re.compile(
    r"[?!]?(?:context_raw|contet_raw)(?:\s+\S+)?",
    re.IGNORECASE,
)


@dataclass
class ToolContext:
    """The Discord turn a tool is allowed to act on."""

    bot: object
    message: object


@dataclass
class ToolResult:
    """User-facing result. `text` is shown after the announcement line."""

    text: str = ""
    ran: bool = False
    name: str = ""
    # Context is fenced so a stored mention is not pinged. A lookup answer is not.
    fence: bool = True
    # Debug text for the main-window log. Empty means show `text`.
    detail: str = ""
    # When set, chat gets a model reply written from `text`, not `text` itself.
    for_model: bool = False
    # When set, the channel gets nothing. The tool already posted its result.
    quiet: bool = False
    # Audit outcome for the tool event (success, refusal, error). Empty means success.
    outcome: str = ""
    # A short machine status for the chat model's memory (asset: safety_block,
    # provider_filtered, capped, locked, not_allowed, error). Empty means it worked.
    status: str = ""
    # The tool declined before doing anything (no request in the message).
    # It counts as not run, so the model's own chat reply is used instead.
    declined: bool = False
    # Kept for older callers. execute() posts the usage line at the start.
    announced: bool = False
    # Posted under the chat reply written from `text` (web search: the Google
    # search links for the queries that ran).
    footer: str = ""
    # Native multimodal content parts (e.g. video_url / input_audio) to attach
    # to the follow-up model call when for_model is True.
    media_parts: list = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[[ToolContext, dict], Awaitable[ToolResult]]
    parameters: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    # "anyone" — any speaker. The handler still limits what they can touch.
    # "owner" — bot owner only. Checked again at execute time.
    access: str = ACCESS_ANYONE
    # When set and it returns False, the tool is not offered (web search
    # without a Gemini key). The handler still answers if it is called.
    available: Callable[[], bool] | None = None


_TOOLS: dict[str, Tool] = {}
# Old tool names that still resolve, never offered. duckduckgo -> web_search
# is kept for one release so older memory lines that name it still work.
_ALIASES = {"duckduckgo": "web_search"}


def register(tool: Tool) -> None:
    _TOOLS[tool.name] = tool


def registered_names() -> set[str]:
    return set(_TOOLS)


def default_tools_enabled() -> bool:
    """Thread, lookup, and context stay available unless Default tools is saved off."""
    stored = ""
    try:
        from core.secrets import load_all
        stored = str(load_all().get("default_tools") or "").strip().lower()
    except Exception as e:
        dprint(f"[tools] default tools toggle unreadable: {e}")
        stored = ""
    if not stored:
        return True
    return stored in ("1", "true", "yes", "on")


def _admin_visible(tool: Tool, *, speaker_is_owner: bool, admin_enabled: bool) -> bool:
    if tool.access != ACCESS_OWNER:
        return True
    return bool(speaker_is_owner and admin_enabled)


def prompt_choice(stored, *, default: bool) -> bool:
    """Blank keeps the default. An explicit 0 or 1 wins."""
    text = str(stored if stored is not None else "").strip().lower()
    if not text:
        return default
    return text in ("1", "true", "yes", "on")


PROMPT_TOOLS = (
    ("web_search", "Web search"),
    ("thread", "Thread"),
    ("context_raw", "Own context"),
)
# No Asset box: the asset tool follows the Asset switch (asset_enabled), the
# same switch that decides whether the pictures line tells the model it has it.


def tool_prompt_enabled(name: str) -> bool:
    """One tool's prompt checkbox. Blank stays on. The Default tools switch is separate."""
    try:
        from core.secrets import public_value
        stored = public_value(f"tool_{name}")
        if name == "web_search" and not str(stored or "").strip():
            # The Lookup box saved before web search replaced DuckDuckGo.
            stored = public_value("tool_duckduckgo")
    except Exception as exc:
        dprint(f"[tools] prompt toggle unreadable for {name}: {exc}")
        return True
    return prompt_choice(stored, default=True)


def _offered(
    tool: Tool,
    *,
    public_on: bool,
    speaker_is_owner: bool,
    admin_enabled: bool,
    speaker_is_hosted_owner: bool = False,
) -> bool:
    if tool.access == ACCESS_HOSTED_OWNER:
        if not speaker_is_hosted_owner:
            return False
        if tool.available is not None:
            try:
                if not tool.available():
                    return False
            except Exception:
                return False
        return True
    if tool.access != ACCESS_OWNER and not public_on:
        return False
    if tool.name != "asset" and tool.access != ACCESS_OWNER and not tool_prompt_enabled(tool.name):
        return False
    if tool.available is not None:
        try:
            if not tool.available():
                return False
        except Exception:
            return False
    if tool.name == "asset":
        try:
            from core.asset_safety import asset_enabled
            if not asset_enabled():
                return False
        except Exception:
            return False
    return _admin_visible(tool, speaker_is_owner=speaker_is_owner, admin_enabled=admin_enabled)


def visible_names(
    *,
    speaker_is_owner: bool,
    admin_enabled: bool,
    speaker_is_hosted_owner: bool = False,
) -> set[str]:
    """Tool names the model is allowed to see on this turn."""
    public_on = default_tools_enabled()
    return {
        tool.name
        for tool in _TOOLS.values()
        if _offered(
            tool,
            public_on=public_on,
            speaker_is_owner=speaker_is_owner,
            admin_enabled=admin_enabled,
            speaker_is_hosted_owner=speaker_is_hosted_owner,
        )
    }


def _resolve(name: str) -> Tool | None:
    if name in _TOOLS:
        return _TOOLS[name]
    folded = (name or "").casefold()
    for key, tool in _TOOLS.items():
        if key.casefold() == folded:
            return tool
    alias = _ALIASES.get(folded)
    if alias and alias in _TOOLS:
        return _TOOLS[alias]
    return None


def specs_for(
    *,
    speaker_is_owner: bool,
    admin_enabled: bool = False,
    speaker_is_hosted_owner: bool = False,
) -> list[dict]:
    """OpenAI-style tool list. Admin tools are omitted unless the toggle is on."""
    public_on = default_tools_enabled()
    specs = []
    for tool in _TOOLS.values():
        if not _offered(
            tool,
            public_on=public_on,
            speaker_is_owner=speaker_is_owner,
            admin_enabled=admin_enabled,
            speaker_is_hosted_owner=speaker_is_hosted_owner,
        ):
            continue
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
        )
    specs.sort(key=lambda spec: spec["function"]["name"])
    return specs


def _audit_tool(name: str, outcome: str, ctx: ToolContext | None, **extra) -> None:
    try:
        from core.audit import tool as audit_tool
        message = getattr(ctx, "message", None) if ctx is not None else None
        audit_tool(name or "", outcome, ctx=ctx, message=message, **extra)
    except Exception:
        pass


async def execute(name: str, arguments: dict | None, ctx: ToolContext) -> ToolResult:
    """Run one tool. Unknown tools and owner tools from non-owners do not run."""
    tool = _resolve(name or "")
    if tool is None:
        _audit_tool(name or "", "error", ctx)
        return ToolResult(name=name or "", ran=False)

    if tool.access == ACCESS_ANYONE and not default_tools_enabled():
        _audit_tool(tool.name, "refusal", ctx)
        return ToolResult(name=tool.name, ran=False)
    if tool.access == ACCESS_ANYONE and not tool_prompt_enabled(tool.name):
        _audit_tool(tool.name, "refusal", ctx)
        return ToolResult(name=tool.name, ran=False)

    if tool.access == ACCESS_HOSTED_OWNER:
        allowed = False
        try:
            from core import permissions as _perms

            bot_obj = getattr(ctx, "bot", None) if ctx is not None else None
            msg_obj = getattr(ctx, "message", None) if ctx is not None else None
            author = getattr(msg_obj, "author", None) if msg_obj is not None else None
            if (
                bot_obj is not None
                and msg_obj is not None
                and author is not None
                and not getattr(author, "bot", False)
                and not getattr(msg_obj, "webhook_id", None)
                and _perms.hosted(bot_obj)
                and await _perms.is_owner(bot_obj, author)
            ):
                allowed = True if tool.available is None else bool(tool.available())
        except Exception as e:
            dprint(f"[tools] hosted owner check failed for {tool.name}: {type(e).__name__}")
            allowed = False
        if not allowed:
            _audit_tool(tool.name, "refusal", ctx)
            return ToolResult(name=tool.name, ran=False)

    if tool.access == ACCESS_OWNER:
        try:
            from core.admin_tools import admin_tools_enabled
            if not admin_tools_enabled():
                _audit_tool(tool.name, "refusal", ctx)
                return ToolResult(name=tool.name, ran=False)
        except Exception as e:
            dprint(f"[tools] admin toggle check failed for {tool.name}: {e}")
            _audit_tool(tool.name, "error", ctx)
            return ToolResult(name=tool.name, ran=False)
        allowed = False
        try:
            from core.admin_tools import author_is_owner
            allowed = await author_is_owner(ctx.bot, getattr(ctx.message, "author", None))
        except Exception as e:
            dprint(f"[tools] owner check failed for {tool.name}: {e}")
            allowed = False
        if not allowed:
            _audit_tool(tool.name, "refusal", ctx)
            return ToolResult(name=tool.name, ran=False)

    if tool.name == "watch_video":
        # A picture is not a clip: decline before "Eche used watch_video!" is posted,
        # and the chat model answers from the picture it was shown (live 2026-12-31).
        try:
            from core.tools_watch import picture_only_turn

            picture_only = await picture_only_turn(getattr(ctx, "message", None), arguments)
        except Exception as e:
            dprint(f"[tools] watch picture check failed: {type(e).__name__}")
            picture_only = False
        if picture_only:
            _audit_tool(tool.name, "declined", ctx, status="picture")
            return ToolResult(name=tool.name, ran=False, declined=True, status="picture")

    # Usage line first, before the handler. A failed send never stops the tool.
    announced_posts: list = []
    try:
        from core.announce import announce_tool_use

        await announce_tool_use(ctx=ctx, name=tool.name, sent_out=announced_posts)
    except Exception as e:
        dprint(f"[tools] usage announce failed: {type(e).__name__}")

    try:
        result = await tool.handler(ctx, arguments or {})
    except Exception as e:
        dprint(f"[tools] {tool.name} failed: {e}")
        _audit_tool(tool.name, "error", ctx)
        return ToolResult(name=tool.name, text="I couldn't finish that.", ran=True)

    if result is None:
        result = ToolResult(text="")
    result.name = tool.name
    extra = {"status": result.status} if result.status else {}
    if result.declined:
        _audit_tool(tool.name, "declined", ctx, **extra)
        result.ran = False
        await _retract_unused(tool.name, ctx, announced_posts)
        return result
    if (result.outcome or "") == "refusal" and _refused_before_start(tool.name, ctx):
        # Refused before doing anything (asset blocked or not allowed, search
        # with no key). No tool use happened, so take the usage line back.
        await _retract_unused(tool.name, ctx, announced_posts)
    result.ran = True
    _audit_tool(tool.name, result.outcome or "success", ctx, **extra)
    return result


def _refused_before_start(name: str, ctx) -> bool:
    """A refusal that came before the tool did any work."""
    if name == "asset":
        # The asset handler marks this right before it announces and generates.
        return not bool(getattr(ctx, "_asset_announced", False))
    if name == "watch_video":
        # A watch refusal can come after the clip was looked at.
        return False
    return True


async def _retract_unused(name: str, ctx, posts: list) -> None:
    if not posts:
        return
    try:
        from core.announce import retract_tool_use

        await retract_tool_use(ctx, name, posts)
    except Exception as e:
        dprint(f"[tools] usage retract failed: {type(e).__name__}")


_LOG_CAP = 8000


def log_detail(arguments: dict | None, result: ToolResult) -> str:
    """What the log pane shows under a tool row. Not sent to Discord."""
    args = arguments if isinstance(arguments, dict) else {}
    try:
        shown = json.dumps(args, ensure_ascii=False)
    except Exception:
        shown = str(args)
    if len(shown) > 500:
        shown = shown[:499].rstrip() + "…"
    body = (result.detail or result.text or "").strip() or "(no output)"
    if len(body) > _LOG_CAP:
        body = body[: _LOG_CAP - 1].rstrip() + "…"
    return f"arguments: {shown}\n\n{body}"


def announcement(name: str) -> str:
    """The only tool-use line shown in chat. Not a raw tool trace."""
    from core.announce import tool_line

    return tool_line(name)


def tool_call_note(name: str, arguments: dict | None, body: str = "") -> str:
    """One memory line so a later turn can see this tool call."""
    args = arguments if isinstance(arguments, dict) else {}
    label = (name or "tool").strip() or "tool"
    extra = ""
    if label == "thread":
        title = " ".join(str(args.get("title") or "").split())
        if title:
            extra = f' title "{title[:80]}"'
    elif label in ("web_search", "duckduckgo"):
        query = " ".join(str(args.get("query") or "").split())
        if query:
            extra = f' query "{query[:120]}"'
    head = f"Called tool {label}{extra}."
    text = "" if label == "context_raw" else (body or "").strip()
    if text:
        if len(text) > 400:
            text = text[:399].rstrip() + "…"
        head = f"{head} {text}"
    if len(head) > 700:
        head = head[:699].rstrip() + "…"
    return head


def format_tool_messages(name: str, body: str, *, fence: bool = True, with_line: bool = False) -> list[str]:
    """The tool body only, split to fit Discord.

    "Eche used <tool>!" is never part of these messages: it goes out as its
    own Discord message (core.announce, owner request 2026-11-18), so the
    monospace block holds only the tool output. `with_line` is accepted for
    old callers and ignored. A fenced body is shown verbatim and does not
    ping anyone mentioned inside it. An unfenced body is the answer itself.
    """
    from core.client import REPLY_MAX_CHARS, discord_chunks

    text = (body or "").strip()
    if not text:
        return []
    if not fence:
        return discord_chunks(text)
    text = text.replace("```", "'''")
    room = REPLY_MAX_CHARS - _FENCE_OVERHEAD
    return [f"```\n{piece}\n```" for piece in discord_chunks(text, room)]


def calls_from_model_text(text: str, names: set[str] | None = None) -> list[dict]:
    """
    If the model typed a tool call or the ?context_raw command instead of
    using the tool API, recover the call so it can be executed.

    Ordinary sentences are left alone, including ones that mention context.
    """
    known = names if names is not None else registered_names()
    raw = (text or "").strip()
    if not raw or not known:
        return []

    folded = {n.casefold(): n for n in known}
    blocks = _TOOL_BLOCK.findall(raw)
    found: list[dict] = []
    for block in blocks:
        found.extend(_calls_in_blob(block, folded))
    if found:
        return found

    found = _json_calls_in_text(raw, folded)
    if found:
        return found

    compact = re.sub(r"\s+", " ", raw).strip()
    if _TYPED_COMMAND.fullmatch(compact) and "context_raw" in folded:
        return [{"name": folded["context_raw"], "arguments": {}}]
    return []


def without_tool_calls(text: str, names: set[str] | None = None) -> str:
    """Drop a typed tool call. Words around it stay."""
    known = names if names is not None else registered_names()
    raw = text or ""
    if not raw or not known:
        return raw
    folded = {n.casefold(): n for n in known}
    spans = _tool_json_spans(raw, folded)
    if not spans:
        return raw
    kept = []
    cursor = 0
    for start, end in spans:
        kept.append(raw[cursor:start])
        cursor = end
    kept.append(raw[cursor:])
    return "".join(kept)


def _calls_from_data(data, folded: dict[str, str]) -> list[dict]:
    out: list[dict] = []
    items = data if isinstance(data, list) else [data]
    for item in items:
        if not isinstance(item, dict):
            continue
        # OpenAI shape written as text: {"type": "function", "function": {"name": ...}}.
        if isinstance(item.get("function"), dict) and not (item.get("name") or item.get("tool")):
            item = item["function"]
        # A wrapper written as text: {"tool_calls": [...]}.
        if isinstance(item.get("tool_calls"), list) and not (item.get("name") or item.get("tool")):
            out.extend(_calls_from_data(item["tool_calls"], folded))
            continue
        name = item.get("name") or item.get("tool")
        if not isinstance(name, str):
            continue
        canon = folded.get(name.casefold())
        if not canon:
            continue
        args = item.get("arguments", item.get("args", item.get("parameters", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        out.append({"name": canon, "arguments": args})
    return out


def _tool_json_spans(text: str, folded: dict[str, str]) -> list[tuple[int, int]]:
    """Spans of JSON objects that name a known tool. Other braces stay."""
    spans: list[tuple[int, int]] = []
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            data, end = decoder.raw_decode(text, start)
        except Exception:
            index = start + 1
            continue
        if _calls_from_data(data, folded):
            spans.append((start, end))
        index = end
    return spans


def _json_calls_in_text(text: str, folded: dict[str, str]) -> list[dict]:
    found: list[dict] = []
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            data, end = decoder.raw_decode(text, start)
        except Exception:
            index = start + 1
            continue
        found.extend(_calls_from_data(data, folded))
        index = end
    return found


def _calls_in_blob(blob: str, folded: dict[str, str]) -> list[dict]:
    out: list[dict] = []
    for match in _FN_TAG.finditer(blob or ""):
        canon = folded.get(match.group(1).casefold())
        if canon:
            out.append({"name": canon, "arguments": {}})
    if out:
        return out
    return _json_calls_in_text(blob or "", folded)


_LEFTOVER_MARKS = re.compile(
    r"```(?:json|JSON)?|<\/?tool_call>|<\|tool_call\|>|\[TOOL_CALLS\]",
    re.IGNORECASE,
)


def strip_typed_tool_calls(text: str, names: set[str] | None = None) -> str:
    """Remove typed tool calls for known tools, plus the fences or <tool_call>
    tags that wrapped them. Prose around them stays. Text with no known typed
    call is returned unchanged."""
    raw = text or ""
    known = names if names is not None else registered_names()
    if not raw or not known or not calls_from_model_text(raw, known):
        return raw
    folded = {n.casefold(): n for n in known}
    spans = _tool_json_spans(raw, folded)
    # Arrays of calls: drop the brackets around a removed call too.
    widened = []
    for start, end in spans:
        left = raw[:start].rstrip()
        right = raw[end:].lstrip()
        if left.endswith("[") and right.startswith("]"):
            start = raw.rfind("[", 0, start)
            end = raw.find("]", end) + 1
        widened.append((start, end))
    kept = []
    cursor = 0
    for start, end in widened:
        kept.append(raw[cursor:start])
        cursor = max(cursor, end)
    kept.append(raw[cursor:])
    rest = "".join(kept)
    rest = _LEFTOVER_MARKS.sub("", rest)
    rest = re.sub(r"[ \t]+\n", "\n", rest)
    rest = re.sub(r"\n{3,}", "\n\n", rest)
    return rest.strip()


def looks_like_tool_call_blob(text: str) -> bool:
    """True when the whole reply is only JSON shaped like a tool call
    (an object or list with a name/tool/function and arguments/parameters),
    whatever the name is. Used as a last guard before posting."""
    raw = (text or "").strip()
    if not raw:
        return False
    raw = _LEFTOVER_MARKS.sub("", raw).strip()
    if not raw or raw[0] not in "{[":
        return False
    try:
        data = json.loads(raw)
    except Exception:
        return False
    items = data if isinstance(data, list) else [data]
    if not items:
        return False
    for item in items:
        if not isinstance(item, dict):
            return False
        if isinstance(item.get("tool_calls"), list):
            if not looks_like_tool_call_blob(json.dumps(item["tool_calls"])):
                return False
            continue
        inner = item.get("function") if isinstance(item.get("function"), dict) else item
        name = inner.get("name") or inner.get("tool")
        if not isinstance(name, str) or not name.strip():
            return False
        if not any(k in inner for k in ("arguments", "args", "parameters")):
            return False
    return True
