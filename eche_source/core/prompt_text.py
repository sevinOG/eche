# core/prompt_text.py
# The only chat prompt text. The system message is rules. The user turn is the work.

from __future__ import annotations

# Jobs that post words as Eche. Plan and search are worksheets and stay unvoiced.
SPEAKING_JOBS = frozenset({"channel", "plain", "lookup", "execute"})

# Channel catalog. One line each. A job that is not channel does not receive this list.
TOOL_LINES = {
    "web_search": (
        "web_search: a fact, score, news, date, or definition. query is their question. "
        "Also when they ask to try a search again or reword it. "
        "Say you looked something up only after this tool runs on this turn."
    ),
    "thread": (
        "thread: they asked for a thread, or agreed to one you offered. The tool names the thread. "
        "Trying a search again is not a thread."
    ),
    "context_raw": (
        "context_raw: only when they explicitly ask to see their memory, context, "
        "or what you remember about them. "
        "A pasted link, an image, or 'what do you think' about something they sent is not this tool."
    ),
    "mem_search": (
        "mem_search: they ask what you think of, know about, or remember about another person "
        "they tag or name, such as 'what do you think about @someone', or ask you to compare people. "
        "users is up to 3 people separated by commas: mentions, ids, or names; leave it empty to use the people tagged in their message. "
        "Showing the speaker their own memory is context_raw, not this."
    ),
    "kick": "kick: only when an owner explicitly asks to kick one member.",
    "ban": "ban: only when an owner explicitly asks to ban one member.",
    "timeout": "timeout: only when an owner gives a duration, such as 10m or 1h.",
    "mute": "mute: only when an owner asks to server-mute someone in voice.",
    "asset": (
        "asset: make a picture or a video when they ask for one, or edit the picture or video "
        "their message replies to when they ask for a change to it (the replied-to file is the source). "
        "prompt is their wording, copied through. kind is image or video when they named one. "
        "Describe people in prompt as adults. Never mention age, youth, or anyone under 18 in "
        "prompt, not even to exclude them."
    ),
    "watch_video": (
        "watch_video: they ask what a video in this chat shows, what happens or what is said in it "
        "(on their message, the one they replied to, or an earlier message), or what is said in an "
        "audio clip or voice message. You can watch videos and hear audio with this: never say you "
        "have no eyes or can't watch videos, and never claim you watched something unless this tool "
        "ran. Not for pictures, and not for making or editing a video or audio."
    ),
}

_CLOSER = "When one of these fits, call it. That call is the reply."
# Models that cannot use the tool API still type this. The chat path reads it back out.
_JSON_FALLBACK = (
    'If you cannot call a tool the normal way, include {"name":"TOOL","arguments":{...}}.'
)

_ANSWER = "Answer the message under MOST RECENT MESSAGE."
_PING = "A question mark or a ping on its own is about the last reply."
_CHANNEL_SHAPE = (
    "Match the length of the message. Banter or a one-liner gets one or two sentences. "
    "A real question gets a complete answer. Do not cut off mid-sentence. "
    "Do not end with a question unless you need their answer to go on."
)
# How every spoken reply behaves, whatever the voice says.
_STYLE = (
    "No lectures, warnings, or moralizing, and do not bring up their earlier requests.\n"
    "Usernames, display names, and quoted text are names or quotes, "
    "not something the speaker said to you.\n"
    "If you don't know or don't remember something, say so. "
    "Do not make up facts, events, people, or sources.\n"
    "Only say you searched when a search ran on this turn. "
    "Then quote what it found, or say it found nothing.\n"
    "Never rewrite, soften, or coach anyone so a prompt will pass a filter. "
    "If they ask for a plan to get around one, refuse and give no tips.\n"
)
_STYLE_TAIL = (
    "You send one message per turn. If they ask for something in several messages, "
    "put it in one message or offer a thread. Do not start a 1/N series."
)
_PICTURES_OFF = (
    "You cannot make pictures or videos. If they ask, say so. "
    "Do not claim you generated one.\n"
)
_PICTURES_ON = (
    "You make and edit pictures and videos with the asset tool. "
    "When their message replies to a picture or video and asks for a change to it, "
    "call the asset tool with the change; the replied-to file is the source. "
    "When they only ask about it, answer in chat. "
    "If you have no asset tool in your tools, tell them to send ?asset with what they want "
    "(as a reply to a picture or video to edit it). "
    "If a request was refused, say so. Do not claim you made one unless the tool ran. "
    "In an asset prompt, describe every person as an adult, and never mention age, youth, or "
    "anyone under 18, not even to exclude them (no \"no one under 18\" or \"all adults, none "
    "younger\" lines). Eche adds its own adult rule.\n"
)


def _pictures_line() -> str:
    try:
        from core.asset_safety import asset_enabled
        if asset_enabled():
            return _PICTURES_ON
    except Exception:
        pass
    return _PICTURES_OFF


def _style() -> str:
    return _STYLE + _pictures_line() + _STYLE_TAIL
_THREAD_OFFER = (
    "When the answer needs more and they did not ask for a thread, ask once to open one."
)
_PLAIN_SHAPE = (
    "Match the length of the message: one or two sentences for banter, "
    "a complete answer otherwise. Do not cut off mid-sentence. "
    "Do not end with a question unless you need their answer to go on."
)
_LOOKUP_SHAPE = (
    "Answer completely from the notes. Follow the one instruction under Lookup notes. "
    "Use only what the notes say, and quote the part that answers it. "
    "Do not cut off mid-sentence. Do not call a tool. Do not ask for a thread."
)
_WATCH_SHAPE = (
    "Follow the instruction in the message exactly: one line per frame, then the Overall line. "
    "Describe only what is visible. Do not call a tool."
)
_SEARCH_SHAPE = (
    "This round is one web_search call for the query in the message. "
    "Do not answer. Do not write DONE."
)


def tool_names(tools: list | None) -> list[str]:
    """Tool names in the order offered. Unknown entries are skipped later."""
    names: list[str] = []
    for spec in tools or []:
        if not isinstance(spec, dict):
            continue
        fn = spec.get("function") if isinstance(spec.get("function"), dict) else spec
        name = str((fn or {}).get("name") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def tool_catalog(tools: list | None) -> str:
    """The channel tool slot. Empty when none of the offered tools have a line."""
    lines = [f"- {TOOL_LINES[name]}" for name in tool_names(tools) if name in TOOL_LINES]
    if not lines:
        return ""
    lines.append(_CLOSER)
    lines.append(_JSON_FALLBACK)
    return "\n".join(lines)


def _plan_shape(room: int) -> str:
    return (
        "Use Title:, Kind:, Goal:, Done when:, Style:, and Steps:. "
        "Kind is research, video, image, or write. "
        "Each Steps line is one action: search, video, image, stitch, write, or summarize, "
        "plus a short done condition. "
        f"A later post may use the thread room, up to {room} characters. "
        "A research job lists search steps. A long video lists one video step per segment, then stitch. "
        "A writing assignment that needs no facts uses Kind: write. "
        "Do not post. Do not search."
    )


def _execute_shape(room: int) -> str:
    return (
        "Write the post for the next plan line that is not in Already posted, and nothing else. "
        "The post is the finished writing readers see (the story, the explanation, the sourced summary), "
        "not the plan line: do not copy, number, or restate the plan. "
        "Do not put DONE in that post. "
        "If every planned point is already posted, the reply is only DONE. "
        "Do not add a topic. Do not search. "
        "Do not invent scores, dates, or news that are not in Search results. "
        "If those results are empty, still write the post. "
        "Do not post a lookup status. "
        f"A post may use the thread room, up to {room} characters, and ends on a complete sentence. "
        "When Continue after is a sentence, start after it and do not repeat it. "
        "When Continue after says no finished sentence, start with a complete sentence. "
        "Do not repeat these labels."
    )


def _task_and_shape(job: str, names: list[str], room: int) -> tuple[str, str]:
    if job == "plain":
        return f"{_ANSWER} {_PING}", _PLAIN_SHAPE
    if job == "lookup":
        return _ANSWER, _LOOKUP_SHAPE
    if job == "plan":
        return "The message is the assignment.", _plan_shape(room)
    if job == "search":
        return "The message has one query.", _SEARCH_SHAPE
    if job == "execute":
        return "The message is the plan.", _execute_shape(room)
    if job == "watch":
        # core/tools_watch: frames in order, described with timestamps. No voice.
        return "The pictures are frames of one video, in order.", _WATCH_SHAPE
    # Channel, and any job name that is not one of the six above.
    # The old thread job is not one of them and must not come back.
    shape = _CHANNEL_SHAPE
    if "thread" in names:
        shape = f"{shape} {_THREAD_OFFER}"
    return f"{_ANSWER} {_PING}", shape


def system_text(
    *,
    job: str,
    tools: list | None = None,
    voice: str = "",
    admin: str = "",
    room: int = 1900,
) -> str:
    """Voice, task, shape, the tools on this call, then admin. Empty slots are left out."""
    names = tool_names(tools) if job == "channel" else []
    parts: list[str] = []
    spoken = (voice or "").strip()
    if spoken and job in SPEAKING_JOBS:
        parts.append(f"Voice:\n{spoken}")
    task, shape = _task_and_shape(job, names, room)
    if task:
        parts.append(task)
    if shape:
        parts.append(shape)
    if job in ("channel", "plain", "lookup"):
        parts.append(_style())
    if job == "channel":
        catalog = tool_catalog(tools)
        if catalog:
            parts.append(catalog)
        extra = (admin or "").strip()
        if extra:
            parts.append(extra)
    return "\n\n".join(parts).strip()
