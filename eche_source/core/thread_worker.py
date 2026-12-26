# core/thread_worker.py
# Agentic loop for the thread tool: plan, act with real tools, stop.
#
# The llama.cpp window is 4096 tokens. Each step sees a compact plan/state
# summary and the last trimmed result, never the whole thread. Tool calls go
# through core.tools.execute so "Eche used <tool>!" still posts first.
# Media segments use the asset tool (same safety checks as a single file).
# A block on any segment stops the job and does not stitch.

from __future__ import annotations

import asyncio
import io
import math
import os
import re
import tempfile
from dataclasses import dataclass, field

from core.debuglog import dprint

# Hard caps. A missed DONE cannot run forever.
THREAD_STEPS = 8
THREAD_DEADLINE_S = 150.0
# Video segments wait on Imagine (minutes each). Still a hard stop.
THREAD_VIDEO_DEADLINE_S = 8 * 60 * 4
RESEARCH_SEARCH_CAP = 4
VIDEO_SEGMENT_CAP = 4
VIDEO_SEGMENT_DEFAULT = 3
# Explicit user counts are honored exactly, up to the step budget.
VIDEO_SEGMENT_EXPLICIT_MAX = THREAD_STEPS

# Sized for a 4096-token window: system + user stay well under the window
# after reply tokens and the safety margin.
CTX_TOKENS = 4096
STEP_CHAR_BUDGET = 3600
STEP_TOKEN_BUDGET = 1400
LAST_RESULT_CAP = 500
STATE_CAP = 700
ASSIGNMENT_CAP = 400
FINDING_CAP = 280

# Tests read the prompts the last run built.
STEP_PROMPTS: list[str] = []

_VIDEO_ASK = re.compile(
    r"\b(?:long\s+video|videos?|animate|animation|film|movie|multi-?part)\b",
    re.IGNORECASE,
)
_IMAGE_ASK = re.compile(
    r"\b(?:pictures?|images?|photos?|drawings?)\b",
    re.IGNORECASE,
)
_RESEARCH_ASK = re.compile(
    r"\b(?:research|look(?:ing)?\s+up|search|sources?|deep\s+dive|"
    r"who\s+won|latest|news|according\s+to|what\s+happened)\b",
    re.IGNORECASE,
)
_LONG_ASK = re.compile(r"\b(?:long|longer|full|multi-?part|\d+\s*-?\s*parts?)\b", re.IGNORECASE)
_KIND_LINE = re.compile(r"^kind\s*:\s*(research|video|image|write)\s*$", re.IGNORECASE)
_GOAL_LINE = re.compile(r"^goal\s*:\s*(.*)$", re.IGNORECASE)
_DONE_WHEN = re.compile(r"^done(?:\s+when)?\s*:\s*(.*)$", re.IGNORECASE)
_STYLE_LINE = re.compile(r"^style\s*:\s*(.*)$", re.IGNORECASE)
_STEP_LINE = re.compile(
    r"^(?:\d+[.)]\s+|[-*]\s+)?(?:(search|video|image|stitch|write|summarize)\s*:\s*)?(.*)$",
    re.IGNORECASE,
)
_ENOUGH = re.compile(r"\b(?:enough|done|stop)\b", re.IGNORECASE)
_NEXT_QUERY = re.compile(r"^(?:next|query)\s*:\s*(.+)$", re.IGNORECASE)
_CHAT_ONLY = re.compile(
    r"^(?:sure|okay|ok|alright|let me|i(?:'ll| will)|working on|looking into|"
    r"here(?:'s| is) what i(?:'ll| will)|happy to)\b",
    re.IGNORECASE,
)
_SAFETY_STATUSES = frozenset({
    "safety_block", "provider_filtered", "capped", "not_allowed",
})
_STOP_STATUSES = _SAFETY_STATUSES | frozenset({"error"})
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_EXPLICIT_COUNT = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s*-?\s*(?:parts?|segments?)\b",
    re.IGNORECASE,
)


def clip(text: str, cap: int) -> str:
    words = " ".join((text or "").split())
    if cap <= 0 or len(words) <= cap:
        return words
    return words[: max(0, cap - 1)].rstrip() + "…"


def estimate_tokens(text: str) -> int:
    """Conservative token count for a 4096 window (3 chars/token)."""
    return int(math.ceil(len(text or "") / 3.0))


def prompt_within_budget(text: str) -> bool:
    blob = text or ""
    return len(blob) <= STEP_CHAR_BUDGET and estimate_tokens(blob) <= STEP_TOKEN_BUDGET


def remember_prompt(text: str) -> str:
    STEP_PROMPTS.append(text or "")
    return text or ""


def reset_prompts() -> None:
    STEP_PROMPTS.clear()


def detect_kind(assignment: str, plan: str = "", searches: list[str] | None = None) -> str:
    blob = f"{assignment or ''}\n{plan or ''}"
    if _VIDEO_ASK.search(blob):
        return "video"
    if _IMAGE_ASK.search(blob) and (_LONG_ASK.search(blob) or "thread" in blob.casefold()):
        return "image"
    if searches:
        return "research"
    if _RESEARCH_ASK.search(blob):
        return "research"
    return "write"


def _count_token(token: str) -> int | None:
    raw = (token or "").strip().casefold()
    if raw.isdigit():
        try:
            return int(raw)
        except ValueError:
            return None
    return _NUMBER_WORDS.get(raw)


def explicit_segment_count(assignment: str) -> int | None:
    """User-named segment count, or None when the ask does not name one.

    Digits and number words both count: "3 part", "three parts",
    "3 segments", "5-part series". The plan text is not consulted, so a
    model plan cannot replace the number the user asked for.
    """
    match = _EXPLICIT_COUNT.search(assignment or "")
    if not match:
        return None
    n = _count_token(match.group(1))
    if n is None or n < 1:
        return None
    return min(n, VIDEO_SEGMENT_EXPLICIT_MAX)


def segment_count(assignment: str, plan: str = "") -> int:
    named = explicit_segment_count(assignment)
    if named is not None:
        return named
    blob = f"{assignment or ''} {plan or ''}"
    if _LONG_ASK.search(blob) or _VIDEO_ASK.search(assignment or ""):
        return VIDEO_SEGMENT_DEFAULT
    return 2


def bind_thread_destination(ctx, thread) -> None:
    """Route later announces and progress lines into this thread."""
    if ctx is None or thread is None:
        return
    try:
        ctx.channel = thread
    except Exception:
        pass


def segment_passed(result, asset) -> bool:
    """True only after generation returned a held file and every check passed."""
    status = str(getattr(result, "status", "") or "")
    if status:
        return False
    if not getattr(result, "quiet", False):
        return False
    data = getattr(asset, "data", None) if asset is not None else None
    return bool(data)


@dataclass
class PlanStep:
    action: str
    detail: str
    done_when: str = ""


@dataclass
class ThreadPlan:
    kind: str
    goal: str
    done_when: str
    style: str = ""
    steps: list[PlanStep] = field(default_factory=list)

    def summary(self) -> str:
        rows = [
            f"Kind: {self.kind}",
            f"Goal: {clip(self.goal, 160)}",
            f"Done when: {clip(self.done_when, 120)}",
        ]
        if self.style:
            rows.append(f"Style: {clip(self.style, 120)}")
        for i, step in enumerate(self.steps, 1):
            mark = clip(step.detail, 80)
            done = f" — {clip(step.done_when, 40)}" if step.done_when else ""
            rows.append(f"{i}. {step.action}: {mark}{done}")
        return clip("\n".join(rows), STATE_CAP)


@dataclass
class ThreadState:
    plan: ThreadPlan
    assignment: str
    findings: list[str] = field(default_factory=list)
    last_result: str = ""
    queries: list[str] = field(default_factory=list)
    segments_done: int = 0
    step_index: int = 0
    no_progress: int = 0
    partial: bool = False
    blocked: str = ""

    def summary(self) -> str:
        notes = " | ".join(clip(item, 80) for item in self.findings[-3:]) or "(none)"
        return clip(
            f"Step {self.step_index}. Segments {self.segments_done}. "
            f"Queries: {', '.join(self.queries[-3:]) or '(none)'}. "
            f"Findings: {notes}. Last: {clip(self.last_result, 160)}",
            STATE_CAP,
        )


def fallback_plan(assignment: str, searches: list[str] | None = None) -> ThreadPlan:
    kind = detect_kind(assignment, "", searches)
    goal = clip(assignment, 200) or "Complete the assignment."
    if kind == "research":
        queries = [q for q in (searches or []) if q][:RESEARCH_SEARCH_CAP]
        if not queries:
            queries = [clip(assignment, 80) or "assignment facts"]
        steps = [
            PlanStep("search", query, "notes with a source")
            for query in queries
        ]
        if len(steps) < 2:
            steps.append(PlanStep("search", f"{queries[0]} details", "enough to answer"))
        steps.append(PlanStep("summarize", "sourced summary", "summary posted"))
        return ThreadPlan(
            kind="research",
            goal=goal,
            done_when="a sourced summary is posted",
            steps=steps,
        )
    if kind in ("video", "image"):
        n = segment_count(assignment)
        action = "video" if kind == "video" else "image"
        steps = [
            PlanStep(action, f"segment {i} of {n}", "segment checked")
            for i in range(1, n + 1)
        ]
        if kind == "video" and n >= 2:
            steps.append(PlanStep("stitch", "join segments in order", "one file posted"))
        return ThreadPlan(
            kind=kind,
            goal=goal,
            done_when="every segment is made and the finished file is posted",
            style=clip(assignment, 120),
            steps=steps,
        )
    return ThreadPlan(
        kind="write",
        goal=goal,
        done_when="the finished writing is posted",
        steps=[PlanStep("write", goal, "final writing posted")],
    )


def parse_worker_plan(text: str, assignment: str, searches: list[str] | None = None) -> ThreadPlan:
    kind = ""
    goal = ""
    done_when = ""
    style = ""
    steps: list[PlanStep] = []
    for raw in (text or "").splitlines():
        line = re.sub(r"[*`_]", "", raw).strip()
        if not line:
            continue
        mark = _KIND_LINE.match(line)
        if mark:
            kind = mark.group(1).lower()
            continue
        mark = _GOAL_LINE.match(line)
        if mark:
            goal = mark.group(1).strip()
            continue
        mark = _DONE_WHEN.match(line)
        if mark:
            done_when = mark.group(1).strip()
            continue
        mark = _STYLE_LINE.match(line)
        if mark:
            style = mark.group(1).strip()
            continue
        mark = _STEP_LINE.match(line)
        if mark and (mark.group(1) or re.match(r"^\d+[.)]", raw.strip())):
            action = (mark.group(1) or "").lower()
            detail = (mark.group(2) or "").strip()
            if not detail:
                continue
            if not action:
                action = detect_kind(assignment, text, searches)
                if action == "write":
                    action = "write"
                elif action == "research":
                    action = "search"
            done = ""
            if " — " in detail:
                detail, done = detail.split(" — ", 1)
            steps.append(PlanStep(action or "write", detail.strip(), done.strip()))
    base = fallback_plan(assignment, searches)
    if not kind:
        kind = base.kind
    if not goal:
        goal = base.goal
    if not done_when:
        done_when = base.done_when
    if not steps:
        steps = base.steps
    if kind in ("video", "image"):
        named = explicit_segment_count(assignment)
        if named is not None:
            action = "video" if kind == "video" else "image"
            kept = [step for step in steps if step.action not in ("video", "image", "stitch")]
            shots = [step for step in steps if step.action == action]
            rebuilt = []
            for i in range(1, named + 1):
                if i <= len(shots):
                    rebuilt.append(shots[i - 1])
                else:
                    rebuilt.append(PlanStep(action, f"segment {i} of {named}", "segment checked"))
            steps = kept + rebuilt
            if kind == "video" and named >= 2:
                steps.append(PlanStep("stitch", "join segments in order", "one file posted"))
    elif kind == "video" and not any(step.action == "stitch" for step in steps):
        videos = [step for step in steps if step.action == "video"]
        if len(videos) >= 2:
            steps.append(PlanStep("stitch", "join segments in order", "one file posted"))
    return ThreadPlan(
        kind=kind,
        goal=clip(goal, 200),
        done_when=clip(done_when, 160),
        style=clip(style or (assignment if kind in ("video", "image") else ""), 160),
        steps=steps[:THREAD_STEPS],
    )


def plan_prompt(assignment: str) -> str:
    body = clip(assignment, ASSIGNMENT_CAP) or "(none)"
    return remember_prompt(
        "Assignment:\n"
        f"{body}\n\n"
        "Reply with Kind, Goal, Done when, Style, and numbered Steps.\n"
        "Kind is research, video, image, or write.\n"
        "Each step is search, video, image, stitch, write, or summarize, "
        "plus a done condition. Keep it short."
    )


def step_prompt(state: ThreadState, instruction: str) -> str:
    return remember_prompt(
        "Plan:\n"
        f"{state.plan.summary()}\n\n"
        "State:\n"
        f"{state.summary()}\n\n"
        "Last result:\n"
        f"{clip(state.last_result, LAST_RESULT_CAP) or '(none)'}\n\n"
        f"{clip(instruction, 240)}"
    )


def system_and_user(job: str, user: str) -> str:
    from core.prompt_text import system_text

    system = system_text(job=job)
    return f"{system}\n\n{user}"


def chat_only(text: str) -> bool:
    body = " ".join((text or "").split())
    if not body:
        return True
    if _CHAT_ONLY.match(body) and len(body) < 160:
        return True
    if body.endswith("?") and len(body) < 80:
        return True
    return False


def made_progress(*, tool_text: str = "", finding: str = "", posted: str = "") -> bool:
    return bool((tool_text or "").strip() or (finding or "").strip() or (posted or "").strip())


def next_query(assignment: str, last_notes: str, used: list[str]) -> str:
    base = clip(assignment, 80) or "assignment"
    candidate = f"{base} details"
    if last_notes:
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", last_notes) if w.casefold() not in base.casefold()]
        if words:
            candidate = f"{base} {words[0]}"
    folded = {q.casefold() for q in used}
    if candidate.casefold() in folded:
        candidate = f"{base} {len(used) + 1}"
    return clip(candidate, 120)


def parse_refine(reply: str, assignment: str, last_notes: str, used: list[str]) -> tuple[bool, str]:
    text = (reply or "").strip()
    if _ENOUGH.search(text.splitlines()[0] if text else "") and "next:" not in text.casefold():
        return True, ""
    for line in text.splitlines():
        mark = _NEXT_QUERY.match(line.strip())
        if mark:
            query = clip(mark.group(1), 120)
            if query and query.casefold() not in {q.casefold() for q in used}:
                return False, query
    if chat_only(text):
        return False, next_query(assignment, last_notes, used)
    return False, next_query(assignment, last_notes, used)


def segment_prompt(plan: ThreadPlan, index: int, total: int, detail: str) -> str:
    style = clip(plan.style or plan.goal, 140)
    shot = clip(detail or f"segment {index}", 160)
    return clip(
        f"{style}. Same style, characters, and lighting as the other segments. "
        f"Segment {index} of {total}: {shot}.",
        400,
    )


def _fresh_announce(ctx) -> None:
    """Each nested execute() is its own invocation, so it announces again."""
    try:
        ctx._tool_use_announced_names = set()
    except Exception:
        pass


async def call_tool(ctx, name: str, arguments: dict):
    from core.tools import execute

    _fresh_announce(ctx)
    return await execute(name, arguments, ctx)


async def stitch_segments(blobs: list[bytes], suffix: str = ".mp4") -> bytes:
    """Join checked segment files with ffmpeg concat. Raises on failure."""
    from core.paths import find_ffmpeg

    if len(blobs) < 2:
        raise RuntimeError("need at least two segments to stitch")
    ffmpeg = find_ffmpeg() or ""
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not available")
    with tempfile.TemporaryDirectory(prefix="eche-thread-") as tmp:
        paths = []
        for i, blob in enumerate(blobs):
            path = os.path.join(tmp, f"seg{i}{suffix}")
            with open(path, "wb") as handle:
                handle.write(blob)
            paths.append(path)
        listing = os.path.join(tmp, "concat.txt")
        with open(listing, "w", encoding="utf-8") as handle:
            for path in paths:
                safe = path.replace("'", r"'\''")
                handle.write(f"file '{safe}'\n")
        dest = os.path.join(tmp, f"joined{suffix}")
        proc = await asyncio.create_subprocess_exec(
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", listing,
            "-c", "copy", dest,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _out, err = await proc.communicate()
        if proc.returncode != 0 or not os.path.isfile(dest) or os.path.getsize(dest) <= 0:
            proc = await asyncio.create_subprocess_exec(
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", listing,
                "-c:v", "libx264", "-c:a", "aac", dest,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _out, err = await proc.communicate()
            if proc.returncode != 0 or not os.path.isfile(dest):
                detail = (err or b"").decode("utf-8", "replace")[:200]
                raise RuntimeError(detail or "ffmpeg concat failed")
        with open(dest, "rb") as handle:
            return handle.read()


async def _post(thread, text: str) -> bool:
    body = (text or "").strip()
    if not body:
        return False
    try:
        await thread.send(body)
        return True
    except Exception as exc:
        dprint(f"[tools] thread send failed: {exc}")
        return False


async def _post_file(thread, data: bytes, filename: str, caption: str) -> bool:
    try:
        import discord

        payload = discord.File(io.BytesIO(data), filename=filename)
        await thread.send(content=(caption or "").strip() or None, file=payload)
        return True
    except Exception as exc:
        dprint(f"[tools] thread file send failed: {type(exc).__name__}")
        return False


async def _model(prompt: str, *, job: str, tokens: int, tools=None):
    from core.client import call_groq_turn

    remember_prompt(system_and_user(job, prompt))
    return await call_groq_turn(
        prompt,
        user_id=None,
        max_completion_tokens=tokens,
        tools=tools,
        include_tool_note=False,
        job=job,
    )


def _deadline_for(kind: str) -> float:
    if kind in ("video", "image"):
        return THREAD_VIDEO_DEADLINE_S
    try:
        from core.tools_thread import _thread_deadline_s

        return _thread_deadline_s()
    except Exception:
        return THREAD_DEADLINE_S


async def run_research(ctx, thread, state: ThreadState, late) -> str:
    posted: list[str] = []
    queries = [step.detail for step in state.plan.steps if step.action == "search" and step.detail]
    if not queries:
        queries = [clip(state.assignment, 80) or "assignment facts"]
    used: list[str] = []
    searches = 0
    query = queries[0]
    while searches < RESEARCH_SEARCH_CAP and state.step_index < THREAD_STEPS:
        if late("a search"):
            state.partial = True
            break
        state.step_index += 1
        prompt = step_prompt(state, f"Call web_search for: {query}")
        remember_prompt(system_and_user("search", prompt))
        result = await call_tool(ctx, "web_search", {"query": query})
        if getattr(result, "ran", False) is False and not (getattr(result, "text", "") or "").strip():
            state.no_progress += 1
            state.partial = True
            break
        text = getattr(result, "text", "") or ""
        used.append(query)
        state.queries.append(query)
        searches += 1
        if not made_progress(tool_text=text):
            state.no_progress += 1
            if state.no_progress >= 2:
                state.partial = True
                break
            query = next_query(state.assignment, state.last_result, used)
            continue
        state.no_progress = 0
        note = clip(f"{query}: {text}", FINDING_CAP)
        state.findings.append(note)
        state.last_result = note
        await _post(thread, f"Searched: {clip(query, 80)}")
        posted.append(f"Searched: {clip(query, 80)}")
        if searches >= RESEARCH_SEARCH_CAP or state.step_index >= THREAD_STEPS:
            break
        if late("a refine"):
            state.partial = True
            break
        refine = step_prompt(
            state,
            "If the notes answer the goal, reply ENOUGH. Otherwise reply NEXT: followed by a tighter query.",
        )
        try:
            turn = await _model(refine, job="plan", tokens=64)
            reply = getattr(turn, "reply", "") or ""
        except Exception as exc:
            dprint(f"[tools] thread refine failed: {exc}")
            reply = ""
        if chat_only(reply) and searches >= 2 and state.findings:
            # Chat-only refine is not progress. Force the next planned query or stop.
            if searches >= 2:
                break
        enough, nxt = parse_refine(reply, state.assignment, state.last_result, used)
        if enough and searches >= 2:
            break
        if searches < 2:
            query = nxt or (queries[1] if len(queries) > 1 else next_query(state.assignment, state.last_result, used))
            continue
        if enough:
            break
        query = nxt or next_query(state.assignment, state.last_result, used)
    if late("the summary"):
        state.partial = True
    summary_prompt = step_prompt(
        state,
        "Write the sourced summary from the findings. Quote sources. Do not search.",
    )
    summary = ""
    try:
        from core.client import thread_completion_tokens

        turn = await _model(summary_prompt, job="execute", tokens=thread_completion_tokens())
        summary = (getattr(turn, "reply", "") or "").strip()
    except Exception as exc:
        dprint(f"[tools] thread summary failed: {exc}")
    if not summary or chat_only(summary):
        bits = state.findings or ["No sourced notes were collected."]
        summary = "Summary:\n" + "\n".join(bits)
        if state.partial:
            summary += "\nStopped at the step or time budget with this partial result."
    if state.partial and "partial" not in summary.casefold():
        summary += "\nStopped at the step or time budget with this partial result."
    await _post(thread, summary)
    posted.append(summary)
    return "\n\n".join(posted)


async def run_media(ctx, thread, state: ThreadState, late) -> str:
    posted: list[str] = []
    kind = "video" if state.plan.kind == "video" else "image"
    named = explicit_segment_count(state.assignment)
    shots = [step.detail for step in state.plan.steps if step.action in ("video", "image")]
    if named is not None:
        n = named
        shots = (shots + [f"segment {i} of {n}" for i in range(1, n + 1)])[:n]
        if len(shots) < n:
            shots.extend(f"segment {i} of {n}" for i in range(len(shots) + 1, n + 1))
    elif not shots:
        n = segment_count(state.assignment)
        shots = [f"segment {i} of {n}" for i in range(1, n + 1)]
    else:
        shots = shots[:VIDEO_SEGMENT_CAP]
    total = len(shots)
    held: list[tuple[bytes, str]] = []
    for index, detail in enumerate(shots, 1):
        if late("a segment") or state.step_index >= THREAD_STEPS:
            state.partial = True
            break
        state.step_index += 1
        prompt = segment_prompt(state.plan, index, total, detail)
        media_step = step_prompt(state, f"Make {kind} segment {index} of {total}.")
        remember_prompt(system_and_user("execute", media_step))
        try:
            ctx._thread_held_asset = None
        except Exception:
            pass
        result = await call_tool(
            ctx,
            "asset",
            {"prompt": prompt, "kind": kind, "from_thread": True, "hold": True},
        )
        status = str(getattr(result, "status", "") or "")
        text = getattr(result, "text", "") or ""
        blocked_text = text.strip()
        asset = getattr(ctx, "_thread_held_asset", None)
        # Ready only after a held file and a clean pass. A block, refusal,
        # filter, or error stops here: no ready line, no later segments, no stitch.
        if not segment_passed(result, asset):
            note = text.strip() or "Nope. Not going there."
            if (
                status in _STOP_STATUSES
                or blocked_text in (
                    "Nope. Not going there.",
                    "I can't help get around the filter.",
                )
                or (text and not getattr(result, "quiet", False))
                or status
            ):
                state.blocked = note
                await _post(thread, state.blocked)
                return state.blocked
            state.no_progress += 1
            state.partial = True
            break
        data = getattr(asset, "data", None)
        filename = getattr(asset, "filename", None) or ("segment.mp4" if kind == "video" else "segment.jpg")
        held.append((data, filename))
        state.segments_done = index
        state.last_result = f"segment {index} of {total} ready"
        line = f"Segment {index} of {total} ready."
        await _post(thread, line)
        posted.append(line)
    if state.blocked:
        return state.blocked
    if kind == "video" and len(held) >= 2 and not state.partial:
        if late("the stitch"):
            state.partial = True
        else:
            state.step_index += 1
            try:
                joined = await stitch_segments([item[0] for item in held])
            except Exception as exc:
                dprint(f"[tools] thread stitch failed: {type(exc).__name__}")
                note = "I made the segments, but I couldn't join them into one video."
                if state.partial:
                    note = "Stopped at the step or time budget. " + note
                await _post(thread, note)
                posted.append(note)
                return "\n\n".join(posted)
            caption = clip(state.plan.goal, 120)
            if await _post_file(thread, joined, "thread.mp4", caption):
                posted.append(caption or "Joined video.")
                state.last_result = "stitched video posted"
                return "\n\n".join(posted)
    if held and (kind == "image" or len(held) == 1 or state.partial):
        # Partial video: do not stitch a blocked or unfinished job. Post an honest note.
        if kind == "video" and state.partial:
            note = (
                f"Stopped at the step or time budget after {len(held)} segment"
                f"{'' if len(held) == 1 else 's'}. The segments were not joined."
            )
            await _post(thread, note)
            posted.append(note)
            return "\n\n".join(posted)
        if kind == "image":
            for data, filename in held:
                await _post_file(thread, data, filename, clip(state.plan.goal, 120))
            return "\n\n".join(posted) or clip(state.plan.goal, 120)
        if len(held) == 1:
            data, filename = held[0]
            await _post_file(thread, data, filename, clip(state.plan.goal, 120))
            posted.append(clip(state.plan.goal, 120))
            return "\n\n".join(posted)
    if not posted:
        note = "I couldn't make that."
        await _post(thread, note)
        return note
    return "\n\n".join(posted)


async def run_write(ctx, thread, plan_text: str, searches: list[str], focus: str, late) -> str:
    """Writing assignment: finished posts only, no chat padding."""
    from core.client import discord_chunks, last_sentence, thread_completion_tokens
    from core.tools_thread import (
        _ECHO_NUDGE,
        _PLAN_ECHO_RETRIES,
        _STATUS_LINE,
        _drop_tool_lines,
        _only_tool_reply,
        body_round_prompt,
        echoes_plan,
        finish_thread_part,
        posted_so_far,
    )

    posted: list[str] = []
    notes = ""
    resume_after = ""
    need_sentence = False
    echoes = 0
    nudge = ""
    idle = 0
    for _ in range(THREAD_STEPS):
        if late("a post"):
            break
        already = posted_so_far(posted)
        prompt = body_round_prompt(
            plan_text,
            notes,
            already,
            continue_after=resume_after,
            unfinished=need_sentence and not resume_after,
            nudge=nudge,
        )
        remember_prompt(system_and_user("execute", prompt))
        try:
            turn = await _model_raw(prompt, tokens=thread_completion_tokens())
        except Exception as exc:
            dprint(f"[tools] thread fill failed: {exc}")
            break
        if getattr(turn, "quota", False):
            break
        reply = getattr(turn, "reply", "") or ""
        if getattr(turn, "tool_calls", None) and not reply.strip():
            idle += 1
            if idle >= 2:
                break
            continue
        if _only_tool_reply(reply) or chat_only(reply):
            idle += 1
            dprint("[tools] thread chat-only step; stopping padding")
            if idle >= 1:
                break
            continue
        body, done = finish_thread_part(_drop_tool_lines(reply), getattr(turn, "cut", False))
        if body and echoes_plan(body, plan_text):
            echoes += 1
            dprint(f"[tools] thread post copied the plan ({echoes}); not posted")
            if echoes > _PLAN_ECHO_RETRIES:
                break
            nudge = _ECHO_NUDGE
            continue
        nudge = ""
        if not body or _STATUS_LINE.match(body.strip()):
            need_sentence = bool(getattr(turn, "cut", False)) and not body
            idle += 1
            if done or idle >= 2:
                break
            continue
        idle = 0
        need_sentence = False
        stopped = False
        for chunk in discord_chunks(body):
            try:
                await thread.send(chunk)
            except Exception as exc:
                dprint(f"[tools] thread send failed: {exc}")
                stopped = True
                break
            posted.append(chunk)
        resume_after = last_sentence(body) if getattr(turn, "cut", False) else ""
        if done or stopped:
            break
    if not posted:
        return ""
    return "\n\n".join(posted)


async def _model_raw(prompt: str, *, tokens: int):
    from core.client import call_groq_turn

    return await call_groq_turn(
        prompt,
        user_id=None,
        max_completion_tokens=tokens,
        tools=None,
        include_tool_note=False,
        job="execute",
    )


async def run_worker(ctx, thread, plan_text: str, searches: list[str], focus: str) -> str:
    reset_prompts()
    bind_thread_destination(ctx, thread)
    assignment = focus or plan_text or ""
    plan = parse_worker_plan(plan_text, assignment, searches)
    # A planned search list, or a research assignment, takes the search loop.
    if searches and plan.kind == "write":
        plan = fallback_plan(assignment, searches)
        plan.kind = "research"
    state = ThreadState(plan=plan, assignment=assignment)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _deadline_for(plan.kind)

    def late(stage: str) -> bool:
        if loop.time() < deadline:
            return False
        dprint(f"[tools] thread deadline reached before {stage}; stopping")
        return True

    if plan.kind == "research":
        return await run_research(ctx, thread, state, late)
    if plan.kind in ("video", "image"):
        return await run_media(ctx, thread, state, late)
    return await run_write(ctx, thread, plan_text, searches, focus, late)
