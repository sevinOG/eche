# events/on_message.py

import re
import asyncio
import discord
from discord.ext import commands
import inspect

from core.debuglog import dprint

dprint("[on_message] Loaded from:", inspect.getfile(inspect.currentframe()))

# --- AZBOT INTERNALS ---
from core.context_manager import (
    HOME_SERVER_ID,
    remember_user,
)
from core.builder import build_prompt
from core.message_media import collect_discord_media

# --- REST-BASED GROQ CLIENT ---
from core.client import (
    call_groq_turn,
    channel_completion_tokens,
    settle_cut_reply,
)

# --- CHAT TOOLS ---
import core.tools_context  # noqa: F401  registers context_raw
import core.tools_mem_search  # noqa: F401  registers mem_search
import core.tools_web_search  # noqa: F401  registers web_search (Grok or Gemini, Settings)
import core.tools_thread  # noqa: F401  registers thread
import core.tools_admin  # noqa: F401  registers mute, timeout, kick, ban
import core.tools_asset  # noqa: F401  registers asset
import core.tools_watch  # noqa: F401  registers watch_video
import core.tools_waerhouse  # noqa: F401  registers waerhouse bridge tools
from core.tools_asset import declined_turn_system
from core.tools_waerhouse import WAERHOUSE_TOOLS, waerhouse_injection
from core.admin_tools import admin_injection, admin_tools_enabled, author_is_owner
from core.tools import (
    ToolContext,
    calls_from_model_text,
    execute,
    looks_like_tool_call_blob,
    strip_typed_tool_calls,
    registered_names,
    format_tool_messages,
    specs_for,
    visible_names,
)

# --- SEVIN SELF-MEMORY ---
from core.bot_memory import remember_bot

# --- HARD BLOCK (minors) ---
from core.blocklist import REFUSAL as BLOCK_REFUSAL, block_detail, is_blocked, note as block_note
from core.guardrails import (
    BYPASS_REFUSAL,
    PART_DECLINE,
    asks_to_bypass_filter,
    coaches_bypass,
    is_refusal_text,
    part_count_request,
    part_stub,
)

# --- BOO SYSTEM ---
from core.boo_kaitar import maybe_boo


def _scope(message):
    author = getattr(message, "author", None)
    channel = getattr(message, "channel", None)
    return getattr(author, "id", None), getattr(channel, "id", None)

# One user's pin is read, then written, then maybe folded. A second message
# from that user waits so it cannot append lines after the fold.
_memory_locks: dict[int, asyncio.Lock] = {}


def _memory_lock(user_id: int) -> asyncio.Lock:
    lock = _memory_locks.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        _memory_locks[user_id] = lock
    return lock


_BACKEND_ERROR_PREFIX = "sorry, i hit a backend error"


def _reasoning_leak(message, text: str, *, log: bool = True) -> bool:
    """The model's reasoning written as prose is never posted.

    Its own audit outcome (reasoning-leak), not success and not a plain
    fallback, so a leak shows in the activity log. Only the length goes to
    the log, never the text.
    """
    try:
        from core.client import reasoning_prose

        if not reasoning_prose(text):
            return False
    except Exception:
        return False
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"Reasoning kept out of Discord ({len(text)} chars of the model's own planning)",
                channel="chat")
    except Exception:
        pass
    if log:
        _log_empty_reply(message, EMPTY_REASONING_LEAK, outcome=EMPTY_REASONING_LEAK, chars=len(text))
    return True


def _rules_quote(message, text: str, *, log: bool = True) -> bool:
    """A reply that reads the old safety footer back is never posted.

    Fails closed: if the check itself breaks, the fallback line is posted.
    Only the length goes to the log, never the text.
    """
    try:
        from core.safety import quotes_safety_rules

        if not quotes_safety_rules(text):
            return False
    except Exception:
        pass
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"Reply quoted the safety rules; kept out of Discord ({len(text)} chars)", channel="chat")
    except Exception:
        pass
    if log:
        _log_empty_reply(message, EMPTY_RULES_QUOTE, outcome=EMPTY_RULES_QUOTE, chars=len(text))
    return True


def _public_reply(message, content: str) -> str:
    """Never post provider or HTTP error text to Discord.

    Live 2026-11-30 Eche posted "llama.cpp (local) HTTP 500: ... While
    executing CallExpression ... raise_exception(..." in a channel. The
    details go to the GUI log (secrets redacted) and the audit; the channel
    gets the usual short fallback line.
    """
    text = str(content or "")
    if text.strip() and text != EMPTY_REPLY_FALLBACK and _rules_quote(message, text):
        return EMPTY_REPLY_FALLBACK
    if text.strip() and text != EMPTY_REPLY_FALLBACK and _reasoning_leak(message, text):
        return EMPTY_REPLY_FALLBACK
    if not text.strip().lower().startswith(_BACKEND_ERROR_PREFIX):
        return content
    try:
        import re as _re

        from core.audit import redact
        from core.client import _redact_secrets

        detail = redact(_redact_secrets(text))
        detail = _re.sub(r"(?i)(--api-key[ =]+)\S+", r"\1[redacted]", detail)
        detail = _re.sub(r"\b(?:sk|xai|gsk|key)-[A-Za-z0-9_\-]{8,}", "[redacted]", detail)
        detail = " ".join(detail.split())[:400]
    except Exception:
        detail = "(detail unavailable)"
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"Backend error kept out of Discord: {detail}", channel="chat")
    except Exception:
        pass
    _log_empty_reply(message, EMPTY_BACKEND_ERROR, detail=detail)
    if _GPU_BUSY_MARK in detail.lower() or _GPU_SHARE_MARK in detail.lower():
        return GPU_BUSY_REPLY
    code = ""
    try:
        from core.client import current_error_code

        code = current_error_code()
    except Exception:
        code = ""
    return backend_error_reply(detail, code=code)


async def _send_reply(message, content: str, *, allowed_mentions=None):
    """Reply to the Discord message. Longer text continues in following messages."""
    from core.wait_clock import current as _wait_clock

    clock = _wait_clock()
    if clock is not None:
        clock.posting()  # no new clock; one already there stays until the reply is up
    try:
        return await _post_chunks(message, content, allowed_mentions=allowed_mentions)
    finally:
        if clock is not None:
            # Posted, or the send failed: the clock goes either way. The end of
            # the turn (wait_clock.watching) removes it too on cancel.
            await clock.posted()
        try:
            from core.wait_notice import reply_sent

            await reply_sent()
        except Exception:
            pass



_BROKEN_MENTION = re.compile(
    r"(?:"
    r"\\+(?=<\s*@)"
    r"|[<\uFF1C]\s*[@\uFF20]\s*[!\uFF01]?\s*(\d{15,22})\s*[>\uFF1E]"
    r"|<@[!]?[\u200b\u200c\u200d\u2060\uFEFF]+(\d{15,22})>"
    r")"
)
_CODED_MENTION = re.compile(r"`+(<@!?\d{15,22}>)`+")


def fix_mentions(text: str) -> str:
    """Make user mentions in a reply render as mentions.

    Models sometimes copy a mention escaped (\\<@id>), spaced (<@ id>),
    with a zero-width space (<@\u200bid>, which memory labels use to stop
    pings), in fullwidth characters, or wrapped in backticks. Discord shows
    all of those as raw text. Plain, valid <@id> mentions are left alone.
    """
    raw = str(text or "")
    if "@" not in raw and "\uFF20" not in raw:
        return raw

    def _fix(match):
        uid = match.group(1) or match.group(2)
        if uid:
            return f"<@{uid}>"
        return ""

    raw = _BROKEN_MENTION.sub(_fix, raw)
    raw = _CODED_MENTION.sub(r"\1", raw)
    return raw


async def _post_chunks(message, content: str, *, allowed_mentions=None):
    from core.client import discord_chunks

    content = fix_mentions(_public_reply(message, content))
    chunks = discord_chunks(content)
    if not chunks:
        return None
    if allowed_mentions is not None:
        mentions = allowed_mentions
    else:
        try:
            from core.standing import reply_allowed_mentions
            mentions = reply_allowed_mentions()
        except Exception:
            mentions = discord.AllowedMentions(everyone=False, users=True, roles=False, replied_user=False)
    sent = None
    for index, chunk in enumerate(chunks):
        if index == 0:
            try:
                sent = await message.channel.send(
                    chunk,
                    reference=message.to_reference(fail_if_not_exists=False),
                    allowed_mentions=mentions,
                )
            except discord.HTTPException as exc:
                missing = getattr(exc, "code", None) == 50035 or "unknown message" in str(exc).lower()
                if not missing:
                    raise
                dprint(f"[on_message] reply had no message to reference: {exc}")
                sent = await message.channel.send(chunk, allowed_mentions=mentions)
        else:
            sent = await message.channel.send(chunk, allowed_mentions=mentions)
    return sent


def _flat_arguments(arguments) -> str:
    """Every string in a tool call's arguments, for the block check."""
    if isinstance(arguments, dict):
        return " ".join(_flat_arguments(value) for value in arguments.values())
    if isinstance(arguments, (list, tuple)):
        return " ".join(_flat_arguments(value) for value in arguments)
    return str(arguments) if isinstance(arguments, str) else ""



COMMAND_PREFIXES = ("?",)


def is_prefix_command(bot, message) -> bool:
    """True when any line of the message starts with a registered ?command.

    Matches command names and aliases after the bot's ``?`` prefix, at the
    start of the message or of any later line (leading spaces allowed).
    Unknown words after ``?`` are left to chat.
    """
    from core.command_lines import is_command_message

    try:
        return is_command_message(bot, message)
    except Exception:
        # Fail toward the command: never let chat (and its asset tool) run
        # on a message whose ? check broke.
        content = getattr(message, "content", None) or ""
        return any(line.lstrip().startswith("?") for line in content.splitlines())


# core.client returns "..." for an empty model output. A turn whose only
# content was a tool call that then declined posted that "..." twice and
# looked like Eche had stopped answering (live 2026-11-30 20:50 ET, thread).
_PLACEHOLDER_CHARS = frozenset(".\u2026\u00b7-\u2013\u2014_*~` \t\r\n")


def placeholder_reply(text: str) -> bool:
    """True for a reply with no words at all, such as the "..." empty-output marker."""
    raw = str(text or "")
    if not raw.strip():
        return False
    return all(ch in _PLACEHOLDER_CHARS for ch in raw)


# Tools that decline when the message didn't ask for them. After a decline
# the chat retry is offered neither, so it answers in plain text.
DECLINE_GATED_TOOLS = frozenset({"asset", "thread"})

# Posted when a chat turn ends with no reply at all (owner 2026-11-20: Eche was
# "dropping calls" when a 64-token reply was cut and its repair came back
# empty). The drop itself is logged with its reason; see _log_empty_reply.
# Shown instead of the fallback when the local model could not load because
# another app kept the GPU (core.runtime.messages "no-room" / "gpu-share-timeout").
GPU_BUSY_REPLY = "My brain's offline right now, the GPU is busy with another model. Try again in a bit."
_GPU_BUSY_MARK = "gpu is busy with another model"
_GPU_SHARE_MARK = "kept the gpu busy"

EMPTY_REPLY_FALLBACK = "Sorry, lost my train of thought \u2014 say that again?"
EMPTY_CUT_UNREPAIRED = "cut-unrepaired"
EMPTY_TRACE = "empty-trace"
EMPTY_BACKEND_ERROR = "backend-error"
EMPTY_REASONING_LEAK = "reasoning-leak"
EMPTY_RULES_QUOTE = "rules-quote"
EMPTY_DECLINED_TOOLCALL = "declined-retry-toolcall"
EMPTY_DECLINED_EMPTY = "declined-retry-empty"
EMPTY_TOOL_CALL_BLOB = "tool-call-blob"

# Specific replies instead of the catch-all above (owner 2026-12-24: the catch-all
# was "just an incorrect error"). Safety withholdings (rules quote, reasoning
# leak, and a safety check that broke) still post EMPTY_REPLY_FALLBACK.
IDLE_UNLOAD_MARK = "idle model unload failed (idle-unload-failed)"
MODEL_TOO_BIG_MARK = "model too big (model-too-big):"
BACKEND_ERROR_REPLIES = (
    # (needles, reply): first match wins; matched against the redacted detail, lower case.
    (("did not finish loading", "llama-server failed to start"),
     "My local model didn't finish loading, so I couldn't answer. Try again in a moment."),
    (("does not fit on the gpu", "more gpu memory than eche's budget"),
     "My local model doesn't fit in GPU memory, so it wasn't loaded."),
    (("can't tell what is loaded", "cannot size the model"),
     "I couldn't tell what is loaded on the GPU, so my local model wasn't loaded. Try again shortly."),
    (("already running in eche's other process",),
     "My local chat model is already running in Eche's other process, so I couldn't start it here."),
    (("connection failed", "llama-server was not found", "llama-server not found", "not installed",
      "eche_runtime_url", "eche_local_queue is off"),
     "I can't reach my local model server (llama-server) right now, so I couldn't answer."),
    (("took too long", "timed out", "timeout"),
     "My model took too long to answer. Try again in a moment."),
    (("busy with other work", "queue is busy", "queue is full"),
     "My local model is busy with other work right now. Try again in a minute."),
    (("no model is chosen", "model file for", "was not found. pick another"),
     "No local model is set up for me to use. Pick one in Settings."),
    (("http 401", "http 403", "api key", "auth rejected", "invalid key"),
     "The model provider rejected my API key, so I couldn't answer."),
    (("http 429", "rate limit"),
     "The model provider is rate limiting me. Try again in a minute."),
    (("http 5",),
     "The model server returned an error (HTTP 5xx), so I couldn't answer. Try again in a moment."),
    (("http 4",),
     "The model server rejected the request (HTTP 4xx), so I couldn't answer."),
)
BACKEND_ERROR_GENERIC = "My model backend returned an error, so I couldn't answer. The details are in Eche's log."

EMPTY_REPLY_TEXTS = {
    EMPTY_CUT_UNREPAIRED: "My reply got cut off before it finished, and I couldn't finish it. Say that again?",
    EMPTY_TRACE: "My model sent back an empty reply, so I have nothing to post. Say that again?",
    EMPTY_DECLINED_EMPTY: "I couldn't put together a reply to that. Try asking in a different way?",
    EMPTY_DECLINED_TOOLCALL: "I tried to use a tool for that but couldn't finish the reply. Try asking again?",
}

# Factual history records for non-safety failures so the next turn knows the
# previous reply failed (and answers the user's question from history) instead
# of inventing a story. Safety withholdings (rules quote, reasoning leak) are
# intentionally omitted and never remembered.
EMPTY_HISTORY_NOTES = {
    EMPTY_CUT_UNREPAIRED: "[my previous reply got cut off and failed; I sent an error fallback instead of answering]",
    EMPTY_TRACE: "[my previous reply came back empty; I sent an error fallback instead of answering]",
    EMPTY_DECLINED_EMPTY: "[my previous reply failed after a tool was declined; I sent an error fallback instead of answering]",
    EMPTY_DECLINED_TOOLCALL: "[my previous reply failed because a tool call did not finish; I sent an error fallback instead of answering]",
}

NO_TOOLS_FINAL_SYSTEM = (
    "Answer the user's message directly in plain chat from the conversation "
    "and what you know. Do not call any tools."
)


def backend_error_reply(detail: str, code: str = "") -> str:
    """A specific, fixed sentence for a backend error. Never repeats provider text.

    Prefer the stable error-code enum when the queue or runtime supplied one.
    """
    if str(code or "") in ("cancelled", "cancelled_by_user"):
        return "Stopped."
    if code:
        try:
            from core.error_codes import parse, reply_for

            parsed = parse(code)
            if parsed is not None:
                mapped = reply_for(parsed)
                if mapped:
                    return mapped
        except Exception:
            pass
    low = " ".join(str(detail or "").lower().split())
    if IDLE_UNLOAD_MARK in low:
        # Our own text: names the holder, its model and the memory still held. Already redacted.
        start = low.index(IDLE_UNLOAD_MARK)
        own = " ".join(str(detail or "").split())[start:start + 400]
        return "I couldn't load my local model. " + own
    if MODEL_TOO_BIG_MARK in low:
        # Our own text: names the model, its size and the GPU budget. Already redacted.
        start = low.index(MODEL_TOO_BIG_MARK) + len(MODEL_TOO_BIG_MARK)
        own = " ".join(str(detail or "").split())[start:start + 300].strip()
        if own:
            return own
    from core.bot_identity import get_bot_name
    bot_name = get_bot_name()
    for needles, reply in BACKEND_ERROR_REPLIES:
        if any(n in low for n in needles):
            return reply.replace("Eche's", f"{bot_name}'s") if bot_name != "Eche" else reply
    return BACKEND_ERROR_GENERIC.replace("Eche's", f"{bot_name}'s") if bot_name != "Eche" else BACKEND_ERROR_GENERIC


def empty_reply_text(reason: str) -> str:
    """What to post when a turn has nothing to send. Safety withholdings keep the old fallback."""
    return EMPTY_REPLY_TEXTS.get(str(reason or ""), EMPTY_REPLY_FALLBACK)


def _log_empty_reply(message, reason: str, *, outcome: str = "fallback", **detail) -> None:
    """One GUI line and one audit row for a chat turn that had nothing to send."""
    who = getattr(getattr(message, "author", None), "display_name", None) or "user"
    try:
        # The on_message activity row must not say outcome=success for a fallback.
        from core.audit_hooks import note_outcome

        note_outcome(outcome, reason=reason)
    except Exception:
        pass
    try:
        from core.gui_bridge import log as gui_log

        gui_log(f"No reply to {who}: {reason} (sent fallback)", channel="chat")
    except Exception:
        pass
    try:
        from core.audit import record

        record(
            "chat",
            outcome="empty",
            reason=reason,
            user_id=getattr(getattr(message, "author", None), "id", None),
            guild_id=getattr(getattr(message, "guild", None), "id", None),
            channel_id=getattr(getattr(message, "channel", None), "id", None),
            **detail,
        )
    except Exception:
        pass

TOOL_RETRY_TOKENS = 320
_TOOLISH = ("<tool_call", '"name"', "\"arguments\"", "asset(", "watch_video", "web_search")


def _cut_may_be_a_tool_call(reply: str, text: str, has_images: bool) -> bool:
    """A cut reply that may have been a tool call: tool-shaped text, an empty cut, a request
    to make/edit something, or pictures on the turn."""
    raw = str(reply or "")
    if not raw.strip() or any(mark in raw for mark in _TOOLISH):
        return True
    if has_images:
        return True
    try:
        from core.asset_intent import has_request_wording

        return has_request_wording(text)
    except Exception:
        return False


def _remember_clip(text: str) -> str:
    """One remembered turn, sized from the chat context. A read error keeps 700."""
    body = str(text or "")
    try:
        from core.ctx_budget import message_chars

        cap = int(message_chars())
    except Exception:
        cap = 700
    if cap <= 0 or len(body) <= cap:
        return body
    return body[: max(1, cap - 1)].rstrip() + "…"


def _auto_memory_call(text: str, speaker_is_owner: bool, admin_on: bool) -> dict | None:
    """A context_raw call when they plainly ask to see their own memory and the tool is on."""
    try:
        from core.guardrails import asks_to_see_memory
        from core.tools_context import TOOL_NAME

        if not asks_to_see_memory(text or ""):
            return None
        names = visible_names(speaker_is_owner=speaker_is_owner, admin_enabled=admin_on)
        if TOOL_NAME not in set(names or ()):
            return None
        return {"name": TOOL_NAME, "arguments": {}}
    except Exception:
        return None


class _AutoTurn:
    """Stands in for the first model turn when the clip is watched first."""

    def __init__(self, tool_calls):
        self.reply = ""
        self.tool_calls = list(tool_calls or [])
        self.quota = False
        self.cut = False


AUTO_WATCH_FAILED_SYSTEM = (
    "A video or audio clip came with this message, but watching it didn't work this time. "
    "If they ask about it, say plainly that you couldn't watch it. Do not describe it or guess."
)
AUTO_WATCH_FAILED_REPLY = "I couldn't watch that clip this time."


REPLIED_TO_MAX_CHARS = 2400
REPLIED_TO_EDGE_CHARS = 1150


def _replied_to_block(message, bot) -> str:
    """The earlier message this Discord reply points at, as a prompt block."""
    try:
        ref = getattr(message, "reference", None)
        resolved = (
            getattr(ref, "resolved", None) or getattr(ref, "cached_message", None)
            if ref is not None
            else None
        )
        if resolved is None or not hasattr(resolved, "attachments"):
            return ""
        if getattr(resolved, "id", None) == getattr(message, "id", None):
            return ""
        text = (getattr(resolved, "content", "") or "").strip()
        if not text:
            return ""
        me = getattr(bot, "user", None)
        author = getattr(resolved, "author", None)
        if me is not None and getattr(author, "id", None) == getattr(me, "id", None):
            from core.bot_identity import get_bot_name
            who = f"your earlier message ({get_bot_name()})"
        else:
            who = f"{getattr(author, 'name', None) or 'someone'}'s earlier message"
        if len(text) > REPLIED_TO_MAX_CHARS:
            text = (
                text[:REPLIED_TO_EDGE_CHARS].rstrip()
                + " […] "
                + text[-REPLIED_TO_EDGE_CHARS:].lstrip()
            )
        return (
            f"The message they are replying to, {who}:\n{text}\n"
            "(Their latest message below answers or refers to that message.)"
        )
    except Exception:
        return ""


class OnMessage(commands.Cog):
    def __init__(self, bot):
        self.bot = bot
        dprint("[on_message] Cog initialized")

        # Override flags
        self.bot.next_reply_override = False
        self.bot.override_waiting_for = None

    async def cog_load(self):
        dprint("[on_message] Cog loaded")

    async def _speak_lookup(
        self,
        prompt: str,
        notes: str,
        tool: str = "",
        media_parts: list | None = None,
    ) -> tuple[str, bool]:
        """Answer the same turn from the lookup notes. The notes themselves are not sent.

        watch_video notes get their own prompt: the answer comes from what
        was seen and heard (core/watch_auto). When the active model supports
        native video or audio, media_parts carries those content parts directly."""
        from core.client import (
            call_groq_turn,
            channel_completion_tokens,
            lookup_failed,
            lookup_prompt,
            reset_precleared_images,
            set_precleared_images,
        )
        watched = (tool or "").casefold() == "watch_video"
        memory_notes = (tool or "").casefold() == "mem_search"
        waerhouse_notes = (tool or "").casefold() in WAERHOUSE_TOOLS
        native_parts = list(media_parts or [])
        reply_tokens = channel_completion_tokens()
        if memory_notes:
            # mem_search notes are what Eche remembers about the people asked
            # about; the answer is the speaker's question about them.
            from core.tools_mem_search import follow_prompt

            follow = follow_prompt(prompt, notes)
        elif waerhouse_notes:
            from core.tools_waerhouse import follow_prompt as wh_follow_prompt

            follow = wh_follow_prompt(prompt, notes)
        elif watched:
            from core.watch_auto import grounded_reply, watch_prompt, watch_reply_tokens

            follow = watch_prompt(prompt, notes, has_native_media=bool(native_parts))
            reply_tokens = watch_reply_tokens(reply_tokens)
        else:
            follow = lookup_prompt(prompt, notes)
        token = set_precleared_images(native_parts) if native_parts else None
        try:
            turn = await call_groq_turn(
                follow,
                user_id=None,
                max_completion_tokens=reply_tokens,
                include_tool_note=False,
                images=native_parts or None,
                job="lookup",
            )
        except Exception as exc:
            dprint(f"[on_message] lookup reply failed: {exc}")
            if watched:
                return grounded_reply("", notes), False
            if lookup_failed(notes):
                return (notes or "").strip(), False
            return "I found the notes, but I couldn't answer from them.", False
        finally:
            if token is not None:
                reset_precleared_images(token)
        if turn.quota:
            return turn.reply, True
        if turn.cut:
            token2 = set_precleared_images(native_parts) if native_parts else None
            try:
                turn = await settle_cut_reply(
                    turn,
                    follow,
                    None,
                    images=native_parts or None,
                    job="lookup",
                )
            finally:
                if token2 is not None:
                    reset_precleared_images(token2)
            if turn.quota:
                return turn.reply, True
        spoken = (turn.reply or "").strip()
        if watched:
            # Grounded in the notes: a denial, a stall or a typed
            # "[Watched ...]" record falls back to the notes themselves.
            return grounded_reply(spoken, notes), False
        if not spoken:
            if lookup_failed(notes):
                return (notes or "").strip(), False
            return "I couldn't turn that into an answer.", False
        from core.watch_auto import strip_action_markers

        return strip_action_markers(spoken) or spoken, False

    async def _waerhouse_continue(self, message, prompt: str, notes: str, tool: str, status: str):
        """One more model step, with the Waerhouse tools, after a listing-only result.

        Live 2026-12-28: the owner asked Eche to send into the "waerhouse test
        channel". The model listed rooms with waerhouse_channels, and the reply
        written from those notes had no tools, so it said it had no send tool.
        Returns (spoken, quota) when this step handled the turn, else None so
        the caller writes the reply from the notes as before.
        Only for the hosted owner with the bridge configured; every tool call
        still goes through execute(), which re-checks the owner tier.
        """
        from core.tools_waerhouse import continuation_prompt, listing_only

        if not listing_only(tool, status):
            return None
        try:
            from core import permissions as _perms, waerhouse_bridge as _wh_bridge
            from core.tools import specs_for

            author = getattr(message, "author", None)
            if (
                author is None
                or getattr(author, "bot", False)
                or getattr(message, "webhook_id", None)
                or not _perms.hosted(self.bot)
                or not await _perms.is_owner(self.bot, author)
                or not _wh_bridge.is_configured()
            ):
                return None
            offered = [
                spec for spec in specs_for(
                    speaker_is_owner=False,
                    admin_enabled=False,
                    speaker_is_hosted_owner=True,
                )
                if str(((spec or {}).get("function") or {}).get("name") or "").casefold() in WAERHOUSE_TOOLS
            ]
            if not offered:
                return None
        except Exception as exc:
            dprint(f"[on_message] waerhouse continue gate failed: {type(exc).__name__}")
            return None

        from core.client import call_groq_turn, channel_completion_tokens

        follow = continuation_prompt(prompt, notes)
        try:
            turn = await call_groq_turn(
                follow,
                user_id=getattr(author, "id", None),
                max_completion_tokens=max(TOOL_RETRY_TOKENS, channel_completion_tokens()),
                tools=offered,
                include_tool_note=True,
                job="lookup",
            )
        except Exception as exc:
            dprint(f"[on_message] waerhouse continue failed: {type(exc).__name__}")
            return None
        if turn.quota:
            return None
        names = {
            str(((spec or {}).get("function") or {}).get("name") or "") for spec in offered
        }
        calls = list(turn.tool_calls or []) or calls_from_model_text(turn.reply, names)
        chosen = None
        for call in calls:
            if not isinstance(call, dict):
                continue
            cname = str(call.get("name") or "")
            if cname.casefold() in WAERHOUSE_TOOLS and cname.casefold() in {n.casefold() for n in names}:
                chosen = call
                break
        if chosen is None:
            spoken = (turn.reply or "").strip()
            if not spoken or calls:
                return None
            from core.watch_auto import strip_action_markers

            return strip_action_markers(spoken) or spoken, False

        ctx = ToolContext(bot=self.bot, message=message)
        result = await execute(str(chosen.get("name") or ""), chosen.get("arguments") or {}, ctx)
        if not result.ran:
            return None
        if not result.for_model:
            return (result.text or "").strip(), False
        # Second listing in a row: stop here and answer from those notes.
        return await self._speak_lookup(prompt, result.text, tool=result.name)

    async def _deliver_tool_calls(self, message: discord.Message, calls: list, prompt: str):
        """
        Run the model's tool calls. The visible line is the announcement,
        then the tool body. A lookup body is rewritten by the model first.
        Returns whether a tool ran, the episode lines, the tool names,
        the reply text that was posted, the quota flag, and one first-person
        action note per tool for eche's own memory. A quiet tool posts
        nothing here.
        """
        ctx = ToolContext(bot=self.bot, message=message)
        ran_any = False
        acts: list[str] = []
        tools_used: list[str] = []
        said: list[str] = []
        actions: list[str] = []
        seen: set[str] = set()
        lookup_quota = False
        declined = False
        batch = calls[:3]
        for call_index, call in enumerate(batch):
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or "")
            if not name or name.casefold() in seen:
                continue
            seen.add(name.casefold())
            arguments = (call or {}).get("arguments") or {}
            user_id, channel_id = _scope(message)
            # Only the image tool keeps argument checks. Text tools (lookup,
            # thread, context) are text chat and are not keyword-filtered.
            image_tool = name.casefold() == "asset"
            if image_tool and isinstance(arguments, dict) and arguments.get("prompt"):
                # "goth girls" -> "goth women" unless a youth/school cue is
                # present (then unchanged and blocked as before).
                from core.asset_intent import rewrite_adult_girls, strip_model_exclusions_logged

                # Model-added "no children"-style exclusions are removed so the
                # youth word never reaches the checks or the image model.
                prompt = strip_model_exclusions_logged(
                    str(arguments["prompt"]), where="tool-args",
                    ids={"user_id": user_id, "channel_id": channel_id},
                )
                arguments = {**arguments, "prompt": rewrite_adult_girls(prompt)[0]}
            if image_tool and asks_to_bypass_filter(_flat_arguments(arguments)):
                block_note(f"{name} arguments bypass", rule="bypass", prompt=_flat_arguments(arguments))
                try:
                    await _send_reply(message, BYPASS_REFUSAL)
                except Exception as e:
                    dprint(f"[on_message] refusal send failed: {e}")
                    continue
                said.append(BYPASS_REFUSAL)
                ran_any = True
                break
            if image_tool and is_blocked(_flat_arguments(arguments), user_id=user_id, channel_id=channel_id):
                # The model asked a tool for something on the block list.
                block_note(f"{name} arguments", **block_detail(_flat_arguments(arguments)))
                try:
                    await _send_reply(message, BLOCK_REFUSAL)
                except Exception as e:
                    dprint(f"[on_message] refusal send failed: {e}")
                    continue
                said.append(BLOCK_REFUSAL)
                ran_any = True
                break
            result = await execute(name, arguments, ctx)
            if not result.ran:
                if getattr(result, "declined", False):
                    declined = True
                continue
            tools_used.append(name)
            spoken = result.text
            if result.for_model:
                continued = None
                if (result.name or "").casefold() in WAERHOUSE_TOOLS and not any(
                    isinstance(later, dict)
                    and str(later.get("name") or "").casefold() in WAERHOUSE_TOOLS
                    for later in batch[call_index + 1:]
                ):
                    try:
                        continued = await self._waerhouse_continue(
                            message,
                            prompt,
                            result.text,
                            result.name,
                            getattr(result, "status", "") or "",
                        )
                    except Exception as exc:
                        dprint(f"[on_message] waerhouse continue error: {type(exc).__name__}")
                        continued = None
                if continued is not None:
                    spoken, this_quota = continued
                else:
                    spoken, this_quota = await self._speak_lookup(
                        prompt,
                        result.text,
                        tool=result.name,
                        media_parts=getattr(result, "media_parts", None) or None,
                    )
                if this_quota or (spoken or "").strip().lower().startswith(
                    "sorry, i'm being rate limited"
                ):
                    lookup_quota = True
                footer = (getattr(result, "footer", "") or "").strip()
                if footer and (spoken or "").strip() and not this_quota:
                    spoken = f"{spoken.rstrip()}\n{footer}"
            if image_tool and not result.quiet and is_blocked(spoken, user_id=user_id, channel_id=channel_id):
                block_note(f"{name} reply", **block_detail(spoken))
                spoken = BLOCK_REFUSAL
            elif image_tool and not result.quiet and coaches_bypass(spoken):
                block_note(f"{name} reply bypass")
                spoken = BYPASS_REFUSAL
            # A quiet tool already posted everything. The usage line went out
            # at the start of execute(), before the handler ran.
            shown = "" if result.quiet else spoken
            chunks = format_tool_messages(
                result.name,
                shown,
                fence=False if result.for_model else result.fence,
                with_line=False,
            )
            sent = bool(result.quiet or not chunks)
            if not result.quiet:
                relay_mentions = (
                    discord.AllowedMentions.none()
                    if (result.name or "").casefold() in WAERHOUSE_TOOLS
                    else None
                )
                for index, chunk in enumerate(chunks):
                    try:
                        if index == 0:
                            if relay_mentions is not None:
                                await _send_reply(message, chunk, allowed_mentions=relay_mentions)
                            else:
                                await _send_reply(message, chunk)
                        else:
                            if relay_mentions is not None:
                                await message.channel.send(chunk, allowed_mentions=relay_mentions)
                            else:
                                await message.channel.send(chunk)
                        sent = True
                    except Exception as e:
                        dprint(f"[on_message] tool message failed: {e}")
                        break
            if not sent:
                continue
            if not result.quiet and (spoken or "").strip():
                said.append(spoken.strip())
            try:
                from core.memory_lines import tool_action

                actions.append(
                    tool_action(
                        name,
                        (call or {}).get("arguments") or {},
                        posted=(result.text or "") if result.quiet else "",
                        status=getattr(result, "status", "") or "",
                    )
                )
            except Exception as exc:
                dprint(f"[on_message] tool action note failed: {type(exc).__name__}")
            ran_any = True
            who = getattr(message.author, "name", None) or str(message.author.id)
            try:
                from core.gui_bridge import tool_log
                from core.tools import log_detail
                tool_log(
                    result.name,
                    who,
                    log_detail((call or {}).get("arguments") or {}, result),
                )
            except Exception:
                pass
            try:
                from core.gui_bridge import chat as gui_chat
                gui_chat(f"Bot: {chunks[0]}")
            except Exception:
                pass
            from core.episodic import act_line
            from core.today import today_day
            acts.append(
                act_line(
                    result.name,
                    (call or {}).get("arguments") or {},
                    today_day(),
                )
            )
        return ran_any, acts, tools_used, said, lookup_quota, actions, declined

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        try:
            from core.audit import bind_from_message
            bind_from_message(message)
        except Exception:
            pass

        # This bot's own posts mention it when the dealer wins a hand.
        # A reply to that post would mention it again, so ignore them here.
        # Other bots are still allowed through.
        if self.bot.user and message.author.id == self.bot.user.id:
            return

        # Ignore bang commands. discord.py dispatches those itself.
        if message.content.startswith("!"):
            return

        # A prefix command (?asset and every other registered command) is
        # handled by its command only. It never also starts a chat turn,
        # even when it is a reply to Eche or mentions it.
        if is_prefix_command(self.bot, message):
            return

        # 18+ servers only: a member who says they are a minor is banned
        # (no lecture). Off when 18+ content is disabled. core/minor_claims.
        try:
            from core.minor_claims import enforce as enforce_minor_claim

            if await enforce_minor_claim(self.bot, message):
                return
        except Exception as e:
            dprint(f"[on_message] minor-claim check failed: {type(e).__name__}")

        # ⭐ BOO LOGIC — runs for ALL messages, even without mention ⭐
        if await maybe_boo(message):
            await self._record_server_line(message, (message.content or "").strip())
            return

        # Detect reply or mention
        is_reply = (
            message.reference
            and isinstance(message.reference.resolved, discord.Message)
            and message.reference.resolved.author.id == self.bot.user.id
        )
        is_mention = self.bot.user in message.mentions

        # Messages that are not for Eche still belong in this server's episode.
        if not (is_reply or is_mention):
            await self._record_server_line(message, (message.content or "").strip())
            return

        try:
            from core.audit import chat as audit_chat
            audit_chat(
                kind="reply" if is_reply else "mention",
                user_id=getattr(getattr(message, "author", None), "id", None),
                guild_id=getattr(getattr(message, "guild", None), "id", None),
                channel_id=getattr(getattr(message, "channel", None), "id", None),
            )
        except Exception:
            pass

        # Link embeds show up just after the create event. Attachments and
        # forwards are already on the message.
        try:
            media = await collect_discord_media(message)
        except Exception as e:
            dprint(f"[on_message] media read failed: {e}")
            from core.message_media import DiscordMedia
            media = DiscordMedia(message=message)
        if media.message is not None:
            message = media.message

        # Media Eche only views for this chat reply (own attachments, the
        # replied-to message, forwards, and sampled video/GIF frames) goes to
        # the chat model with no child/age check (owner decision 2026-11-18).
        # ?asset keeps every check, including check_source_media on edits.
        # A safety audit row records what was viewed; if it can't be written,
        # the media is dropped (no missing logs).
        from core.chat_media import prepare_viewed

        prepare_viewed(media, message)

        # Clean message
        cleaned = (
            message.content
            .replace(f"<@{self.bot.user.id}>", "")
            .replace(f"<@!{self.bot.user.id}>", "")
            .strip()
        )
        if not cleaned:
            cleaned = "(no text)" if media.text else "(no content)"
        remembered = _remember_clip(
            cleaned if not media.memory else f"{cleaned}\n{media.memory}"
        )

        guild = self.bot.get_guild(HOME_SERVER_ID)

        # Hold this user's memory lock through the reply and the pin writes.
        # The Discord reply is sent before those writes. The fold, when it
        # runs, is the last write on this turn.
        from core.client import reset_precleared_images, set_precleared_images

        token = set_precleared_images(
            list(getattr(media, "images", None) or [])
            + list(getattr(media, "reply_parts", None) or [])
            + list(getattr(media, "video_parts", None) or [])
        )
        from core.wait_clock import watching

        try:
            # A clock reaction shows only if the reply has not started after a
            # short delay (queue, model load, summarizer). It is always gone when
            # this block ends: reply, error, cancel, or fallback.
            async with watching(message, me=getattr(self.bot, "user", None), bot=self.bot):
                async with _memory_lock(message.author.id):
                    await self._answer_and_remember(message, guild, cleaned, remembered, media)
        finally:
            reset_precleared_images(token)

    async def _answer_and_remember(self, message, guild, cleaned, remembered, media):
        # Hard block before any prompt is built or model is called. Nothing
        # from this message is remembered or added to the episode.
        # Text-only chat has no keyword filter and no safety footer (owner
        # decision 2026-11-30). A message with pictures takes the image path,
        # whose checks stay on and cannot be turned off.
        user_id, channel_id = _scope(message)
        from core.turn_order import before_reply, key_from_message, schedule_summary

        await before_reply(key_from_message(message))
        # Only pictures in the message itself take the image path. Replied-to
        # pictures were already cleared (core/reply_images); the reply text
        # gets no text filter.
        has_images = bool(getattr(media, "images", None))
        all_images = (
            list(getattr(media, "images", None) or [])
            + list(getattr(media, "reply_parts", None) or [])
            + list(getattr(media, "video_parts", None) or [])
        )
        if has_images and (
            asks_to_bypass_filter(cleaned) or asks_to_bypass_filter(getattr(media, "text", "") or "")
        ):
            block_note("chat message bypass")
            try:
                await _send_reply(message, BYPASS_REFUSAL)
            except Exception as e:
                dprint(f"[on_message] refusal send failed: {e}")
            return
        if has_images and is_blocked(
            cleaned, getattr(media, "text", ""), user_id=user_id, channel_id=channel_id
        ):
            block_note("chat message")
            try:
                await _send_reply(message, BLOCK_REFUSAL)
            except Exception as e:
                dprint(f"[on_message] refusal send failed: {e}")
            return

        # Build from older memory first, so this turn appears only once,
        # under MOST RECENT MESSAGE, with its pictures.
        prompt = await build_prompt(
            self.bot,
            guild,
            message.author.id,
            message.author.name,
            cleaned,
            media_note=media.text,
            image_count=len(all_images),
            server_id=getattr(message.guild, "id", None),
            channel_id=getattr(getattr(message, "channel", None), "id", None),
        )
        # A Discord reply points at one earlier message. Put that message
        # right before this one, whole, so "Yeah do a specific one" still
        # sees the question it answers even when older history was trimmed
        # or the stored copy of the reply was shortened.
        quoted = _replied_to_block(message, self.bot)
        if quoted:
            marker = "=== MOST RECENT MESSAGE ==="
            at = prompt.rfind(marker)
            if at >= 0:
                prompt = prompt[:at].rstrip() + "\n\n" + quoted + "\n\n" + prompt[at:]
            else:
                prompt = quoted + "\n\n" + prompt

        # The chat pane is the conversation. The prompt stays off that pane.
        try:
            from core.gui_bridge import chat as gui_chat
            inbound = cleaned if not media.summary else f"{cleaned} [media: {media.summary}]"
            gui_chat(f"{message.author.display_name}: {inbound}")
        except Exception:
            pass

        # 3. Call the model. The token cap is the reply length.
        # Tools ride on this same request. A quota miss does not run them.
        completion_tokens = channel_completion_tokens()
        try:
            speaker_is_owner = await author_is_owner(self.bot, message.author)
        except Exception:
            speaker_is_owner = False
        try:
            from core import permissions as _perms, waerhouse_bridge as _wh_bridge

            speaker_is_hosted_owner = bool(
                _perms.hosted(self.bot)
                and not getattr(message.author, "bot", False)
                and not getattr(message, "webhook_id", None)
                and await _perms.is_owner(self.bot, message.author)
            )
            waerhouse_visible = bool(speaker_is_hosted_owner and _wh_bridge.is_configured())
        except Exception:
            speaker_is_hosted_owner = False
            waerhouse_visible = False
        # Off: admin markdown is not loaded into the prompt, and those tools
        # are left out of the list the model receives.
        admin_on = admin_tools_enabled()
        admin_visible = bool(speaker_is_owner and admin_on)
        turn_extra_system = "\n\n".join(
            part
            for part in (
                admin_injection(enabled=admin_visible),
                waerhouse_injection(enabled=waerhouse_visible),
            )
            if part
        )
        # Every offered tool, context_raw included. A plain "show me my
        # context/memory" runs the dump directly (_auto_memory_call); any
        # other memory question is left to the model.
        offered = specs_for(
            speaker_is_owner=speaker_is_owner,
            admin_enabled=admin_on,
            speaker_is_hosted_owner=speaker_is_hosted_owner,
        )
        # When ?voice is ON for this server, reply to Discord voice messages
        # with a voice message directly (without invoking watch_video).
        _voice_mgr = getattr(self.bot, "voice_manager", None)
        if _voice_mgr is not None and message.guild is not None:
            try:
                if await _voice_mgr.handle_voice_message(message):
                    return
            except Exception as exc:
                dprint(f"[on_message] voice message handler failed: {type(exc).__name__}")

        # A video or audio clip on this message, or on the message it
        # replies to, is watched first; the model does not get to skip it
        # (live 2026-11-25 15:42 ET). Same gates as a model call: the
        # default-tools toggle, the watch_video toggle, ffmpeg.
        from core.watch_auto import TOOL as WATCH_TOOL, plan as plan_watch

        try:
            watch_on = WATCH_TOOL in visible_names(
                speaker_is_owner=speaker_is_owner,
                admin_enabled=admin_on,
                speaker_is_hosted_owner=speaker_is_hosted_owner,
            )
        except Exception:
            watch_on = False
        auto_call = None
        if watch_on:
            try:
                auto_call, auto_reason = await plan_watch(
                    message,
                    cleaned,
                    bot_user_id=getattr(getattr(self.bot, "user", None), "id", None),
                    offered=watch_on,
                    media=media,
                )
            except Exception as exc:
                dprint(f"[on_message] auto watch plan failed: {type(exc).__name__}")
                auto_call, auto_reason = None, "error"
            if auto_call:
                dprint(f"[on_message] auto watch: {auto_reason}")
        memory_call = None if auto_call else _auto_memory_call(cleaned, speaker_is_owner, admin_on)
        if memory_call:
            # "Show me my context": the dump runs every time. Cloud models
            # answered evasively instead of calling the tool (live 2026-11-30).
            dprint("[on_message] auto context dump")
            turn = _AutoTurn(tool_calls=[memory_call])
        elif auto_call:
            turn = _AutoTurn(tool_calls=[auto_call])
        else:
            turn = await call_groq_turn(
                prompt,
                user_id=message.author.id,
                max_completion_tokens=completion_tokens,
                tools=offered,
                extra_system=turn_extra_system,
                images=all_images or None,
            )

        reply = turn.reply or ""
        quota_reply = turn.quota or reply.strip().lower().startswith(
            "sorry, i'm being rate limited"
        )
        calls = [] if quota_reply else list(turn.tool_calls or [])
        names = visible_names(
            speaker_is_owner=speaker_is_owner,
            admin_enabled=admin_on,
            speaker_is_hosted_owner=speaker_is_hosted_owner,
        )
        if not calls and not quota_reply:
            # The model typed a tool call instead of using the API.
            calls = calls_from_model_text(turn.reply, names)
        if not calls and not quota_reply and turn.cut and offered and _cut_may_be_a_tool_call(
            turn.reply, cleaned, bool(all_images)
        ):
            # The channel cap (often ~61 tokens) can stop a tool call halfway, and the
            # repair below has no tools, so "make them badder" on a picture came back as
            # "I can't see an image to work with" (live 2026-11-25 17:42 ET). One retry
            # keeps the tools and the pictures, with room for the call.
            try:
                retry = await call_groq_turn(
                    prompt,
                    user_id=message.author.id,
                    max_completion_tokens=max(TOOL_RETRY_TOKENS, completion_tokens),
                    tools=offered,
                    extra_system=turn_extra_system,
                    images=all_images or None,
                )
                retry_calls = list(retry.tool_calls or []) or calls_from_model_text(retry.reply, names)
                if retry.quota:
                    turn, quota_reply = retry, True
                    reply = retry.reply or ""
                elif retry_calls:
                    calls = retry_calls
                elif (retry.reply or "").strip():
                    turn = retry
                    reply = retry.reply or ""
            except Exception as e:
                dprint(f"[on_message] tool retry after a cut reply failed: {type(e).__name__}")
        was_cut = bool(not calls and not quota_reply and turn.cut)
        empty_reason = ""
        if not calls and not quota_reply and turn.cut:
            turn = await settle_cut_reply(
                turn,
                prompt,
                message.author.id,
                images=all_images or None,
            )
            reply = turn.reply or ""
            quota_reply = turn.quota or reply.strip().lower().startswith(
                "sorry, i'm being rate limited"
            )

        if not calls and not quota_reply and not auto_call and not memory_call:
            # Casual questions that tag other people ("yo what's @x like",
            # "@a @b thoughts?") run mem_search on the message's own mentions,
            # even when the model did not call it (owner 2026-12-25).
            try:
                from core.tools_mem_search import auto_call as plan_mem_search

                mention_call = plan_mem_search(message, self.bot, names)
            except Exception as exc:
                dprint(f"[on_message] auto mem search plan failed: {type(exc).__name__}")
                mention_call = None
            if mention_call:
                dprint("[on_message] auto mem search from mentions")
                calls = [mention_call]

        ran_tools = False
        episode_lines: list[str] = []
        tools_used: list[str] = []
        tool_said: list[str] = []
        tool_actions: list[str] = []
        tool_declined = False
        if calls:
            try:
                (
                    ran_tools,
                    episode_lines,
                    tools_used,
                    tool_said,
                    lookup_quota,
                    tool_actions,
                    tool_declined,
                ) = await self._deliver_tool_calls(
                    message, calls, prompt
                )
                if lookup_quota:
                    quota_reply = True
            except Exception as e:
                dprint(f"[on_message] tool delivery failed: {e}")
                ran_tools = False
        if memory_call and not ran_tools and not quota_reply:
            # The dump did not post (a toggle flipped mid-turn): answer normally.
            try:
                turn = await call_groq_turn(
                    prompt,
                    user_id=message.author.id,
                    max_completion_tokens=completion_tokens,
                    tools=offered,
                    extra_system=turn_extra_system,
                    images=all_images or None,
                )
                reply = turn.reply or ""
                quota_reply = turn.quota or reply.strip().lower().startswith(
                    "sorry, i'm being rate limited"
                )
            except Exception as e:
                dprint(f"[on_message] context dump fallback reply failed: {type(e).__name__}")
        if auto_call and not ran_tools and not quota_reply:
            # The auto watch did not run (a toggle flipped mid-turn, or it
            # failed before posting). Answer normally, without the watch
            # tool, and say plainly it wasn't watched.
            try:
                turn = await call_groq_turn(
                    prompt,
                    user_id=message.author.id,
                    max_completion_tokens=completion_tokens,
                    tools=[
                        spec for spec in (offered or [])
                        if str(((spec or {}).get("function") or {}).get("name") or "") != "watch_video"
                    ] or None,
                    extra_system="\n\n".join(
                        part for part in (turn_extra_system, AUTO_WATCH_FAILED_SYSTEM) if part
                    ),
                    images=all_images or None,
                )
                reply = turn.reply or ""
                quota_reply = turn.quota or reply.strip().lower().startswith(
                    "sorry, i'm being rate limited"
                )
            except Exception as e:
                dprint(f"[on_message] auto watch fallback reply failed: {type(e).__name__}")
                reply = AUTO_WATCH_FAILED_REPLY
            if not reply.strip() and not quota_reply:
                reply = AUTO_WATCH_FAILED_REPLY
        if not ran_tools and not quota_reply and reply.strip() and calls_from_model_text(reply, names):
            # A typed tool call that was recovered above is not a chat reply.
            # Drop it now so a declined tool still gets its chat retry below.
            reply = strip_typed_tool_calls(reply, names)
        if not ran_tools and not quota_reply and placeholder_reply(reply):
            # No words to post. Empty, so a declined tool gets its chat retry
            # and anything else gets the logged fallback instead of "...".
            reply = ""
        if tool_declined and not ran_tools and not reply.strip() and not quota_reply:
            # The asset tool was called on a message that asks for nothing.
            # Answer in chat instead, without offering the asset tool.
            try:
                retry_turn = await call_groq_turn(
                    prompt,
                    user_id=message.author.id,
                    max_completion_tokens=completion_tokens,
                    tools=[
                        spec for spec in (offered or [])
                        if str(((spec or {}).get("function") or {}).get("name") or "").casefold()
                        not in DECLINE_GATED_TOOLS
                        # A declined context_raw (memory named, but not asked
                        # to be shown) is answered in chat, without the tool.
                        and str(((spec or {}).get("function") or {}).get("name") or "").casefold()
                        != "context_raw"
                    ] or None,
                    extra_system=declined_turn_system(turn_extra_system),
                    images=all_images or None,
                )
                if retry_turn.quota:
                    quota_reply = True
                    reply = retry_turn.reply or ""
                elif not list(retry_turn.tool_calls or []):
                    reply = retry_turn.reply or ""
                    if placeholder_reply(reply):
                        reply = ""
                    if not reply.strip():
                        empty_reason = EMPTY_DECLINED_EMPTY
                else:
                    # The retry was offered no gated tool but still asked for
                    # one; fall back to a final no-tools call below.
                    empty_reason = EMPTY_DECLINED_TOOLCALL
            except Exception as e:
                dprint(f"[on_message] declined-tool reply failed: {type(e).__name__}")
                empty_reason = EMPTY_DECLINED_EMPTY
            if not reply.strip() and not quota_reply:
                # One final no-tools call: drops all tool schemas (freeing
                # context budget too) so the model answers directly in chat
                # instead of hitting the canned fallback.
                try:
                    final_turn = await call_groq_turn(
                        prompt,
                        user_id=message.author.id,
                        max_completion_tokens=completion_tokens,
                        tools=None,
                        include_tool_note=False,
                        extra_system="\n\n".join(
                            part
                            for part in (
                                declined_turn_system(turn_extra_system),
                                NO_TOOLS_FINAL_SYSTEM,
                            )
                            if part
                        ),
                        images=all_images or None,
                    )
                    if final_turn.quota:
                        quota_reply = True
                        reply = final_turn.reply or ""
                        empty_reason = ""
                    elif not list(final_turn.tool_calls or []):
                        final_reply = final_turn.reply or ""
                        if placeholder_reply(final_reply):
                            final_reply = ""
                        if final_reply.strip():
                            reply = final_reply
                            empty_reason = ""
                except Exception as e:
                    dprint(f"[on_message] declined-tool final no-tools reply failed: {type(e).__name__}")
        elif (
            calls
            and not ran_tools
            and not reply.strip()
            and not quota_reply
            and not auto_call
            and not memory_call
        ):
            # A tool call errored or finished without posting a reply. Make one
            # final no-tools call to answer directly from what we have.
            try:
                final_turn = await call_groq_turn(
                    prompt,
                    user_id=message.author.id,
                    max_completion_tokens=completion_tokens,
                    tools=None,
                    include_tool_note=False,
                    extra_system="\n\n".join(
                        part for part in (turn_extra_system, NO_TOOLS_FINAL_SYSTEM) if part
                    ),
                    images=all_images or None,
                )
                if final_turn.quota:
                    quota_reply = True
                    reply = final_turn.reply or ""
                elif not list(final_turn.tool_calls or []):
                    final_reply = final_turn.reply or ""
                    if placeholder_reply(final_reply):
                        final_reply = ""
                    if final_reply.strip():
                        reply = final_reply
            except Exception as e:
                dprint(f"[on_message] tool-error final no-tools reply failed: {type(e).__name__}")

        if not ran_tools and not quota_reply and reply.strip() and calls_from_model_text(reply, names):
            # The model typed a tool call as text (live 2027-01-01 21:35 ET,
            # OpenRouter: '{"name": "asset", "arguments": {...}}' was posted).
            # The call was recovered and run above; its JSON must never be the
            # reply, whichever retry produced it. Prose around it stays.
            reply = strip_typed_tool_calls(reply, names)
        if not ran_tools and reply.strip() and not quota_reply:
            # No typed "[Watched ...]" records, no "watching it now" when
            # nothing ran, no "I don't have eyes" while watching is on.
            from core.watch_auto import clean_reply

            reply = clean_reply(reply, watch_on=watch_on, watched=False, pictures=bool(all_images))
        if has_images and not ran_tools and reply.strip() and is_blocked(
            reply, user_id=user_id, channel_id=channel_id
        ):
            # The model's own reply is checked before it is sent.
            block_note("model reply")
            reply = BLOCK_REFUSAL
        elif has_images and not ran_tools and coaches_bypass(reply):
            block_note("model reply bypass")
            reply = BYPASS_REFUSAL
        elif not ran_tools and part_stub(reply):
            block_note("multipart stub")
            reply = PART_DECLINE
        if not ran_tools and reply.strip() and _rules_quote(message, reply, log=False):
            # Never posted and never remembered; the fallback goes out below.
            reply = ""
            empty_reason = EMPTY_RULES_QUOTE
        if not ran_tools and reply.strip() and _reasoning_leak(message, reply, log=False):
            # Sent as the fallback below, logged there with its own outcome.
            reply = ""
            empty_reason = EMPTY_REASONING_LEAK

        if not ran_tools and reply.strip() and looks_like_tool_call_blob(reply)                 and calls_from_model_text(reply, registered_names()):
            # Last guard: a reply that is only a known tool's call JSON is
            # never posted. The logged fallback goes out instead.
            dprint("[on_message] dropped a reply that was only a tool-call JSON blob")
            reply = ""
            empty_reason = empty_reason or EMPTY_TOOL_CALL_BLOB
        if ran_tools:
            if getattr(self.bot, "next_reply_override", False):
                self.bot.next_reply_override = False
                self.bot.override_waiting_for = None
        elif reply.strip():
            try:
                from core.gui_bridge import chat as gui_chat, log as gui_log
                gui_chat(f"Bot: {reply}")
                gui_log(f"Replied to {message.author.display_name}", channel="chat")
            except Exception:
                pass

            # 5. Send reply before any memory write.
            try:
                from core.client import set_error_code

                set_error_code(getattr(turn, "error_code", "") or "")
            except Exception:
                pass
            await _send_reply(message, reply)

            # Reset override after use
            if getattr(self.bot, "next_reply_override", False):
                self.bot.next_reply_override = False
                self.bot.override_waiting_for = None
        elif not quota_reply:
            # Nothing to post: say why in the log, and answer with a short
            # fallback instead of silence. The fallback is not remembered.
            if not empty_reason:
                empty_reason = EMPTY_CUT_UNREPAIRED if was_cut else EMPTY_TRACE
            _log_empty_reply(
                message,
                empty_reason,
                outcome=empty_reason if empty_reason in (EMPTY_REASONING_LEAK, EMPTY_RULES_QUOTE) else "fallback",
                cut=was_cut,
                tool_declined=bool(tool_declined),
                tools=",".join(str((c or {}).get("name") or "") for c in calls if isinstance(c, dict))[:120],
            )
            try:
                await _send_reply(message, empty_reply_text(empty_reason))
            except Exception as e:
                dprint(f"[on_message] fallback send failed: {type(e).__name__}")

        asked = cleaned
        note = " ".join((remembered or "").split())
        if asked in ("(no text)", "(no content)") and note not in ("", "(no text)", "(no content)"):
            asked = note
        said_all = tool_said if ran_tools else ([reply] if reply.strip() else [])
        failed_note = (
            EMPTY_HISTORY_NOTES.get(empty_reason, "")
            if (not ran_tools and not reply.strip() and not quota_reply)
            else ""
        )
        refused_turn = bool(said_all) and all(is_refusal_text(s) for s in said_all)
        key = key_from_message(message)
        said_join = "\n".join(s for s in said_all if s)

        async def _after_reply():
            # Bookkeeping is lower priority than a queued reply for someone else.
            try:
                from core.client import condense_turn_prompt

                await condense_turn_prompt(prompt)
            except Exception as e:
                dprint(f"[on_message] post-reply condense failed: {e}")
            if not quota_reply and not refused_turn:
                # The reply is already on Discord. The last three full messages
                # stay in the local buffer. Every third one updates the long-term pin.
                user_text = asked
                if user_text in ("(no text)", "(no content)"):
                    user_text = "a picture" if media.images else "a message with no text"
                try:
                    await remember_user(
                        self.bot,
                        guild,
                        message.author.id,
                        message.author.name,
                        user_text,
                    )
                except Exception as e:
                    dprint(f"[on_message] user memory store failed: {e}")
                if tools_used or (not ran_tools and reply.strip()) or failed_note:
                    # Eche's own record of this turn: what it did and what it
                    # posted. A tool turn keeps both the action and the words.
                    # A non-safety empty fallback records a factual failure note
                    # (never the canned fallback wording) so the next turn does
                    # not invent an explanation.
                    from core.memory_lines import bot_memory_line, bot_output_record

                    if ran_tools:
                        said = bot_output_record("", tool_said, tool_actions)
                    elif reply.strip():
                        said = reply
                    else:
                        said = failed_note
                    if not str(said or "").strip():
                        said = bot_memory_line("", tools_used)
                    try:
                        await remember_bot(
                            self.bot,
                            message.author.id,
                            message.author.name,
                            said,
                        )
                    except Exception as e:
                        dprint(f"[on_message] bot memory store failed: {e}")
            if not refused_turn:
                await self._record_server_line(
                    message, asked, episode_lines, reply=said_join or failed_note
                )

        if not refused_turn:
            schedule_summary(key, _after_reply)

    async def _record_server_line(
        self, message, text: str, tool_lines: list[str] | None = None, reply: str = ""
    ) -> None:
        """One turn of this channel's episode: the message, Eche's reply, and any tool that ran.

        Other bots' posts (music bots, game bots) are not part of an episode.
        """
        if getattr(getattr(message, "author", None), "bot", False) is True:
            return
        server_id = getattr(getattr(message, "guild", None), "id", None)
        if not server_id:
            return
        body = " ".join((text or "").split())
        if not body and not tool_lines and not getattr(message, "attachments", None):
            return
        try:
            from core.episodic import append_episodic, turn_lines
            from core.today import today_day

            lines = turn_lines(body or "(attachment)", today_day(), tool_lines or [])
            if lines:
                await append_episodic(
                    self.bot,
                    server_id,
                    getattr(message.guild, "name", None),
                    lines,
                    channel_id=getattr(getattr(message, "channel", None), "id", None),
                    author_id=getattr(getattr(message, "author", None), "id", None),
                    text=body or "(attachment)",
                    reply=reply,
                )
        except Exception as e:
            print(f"[episodic] update failed: {e}", flush=True)


async def setup(bot):
    await bot.add_cog(OnMessage(bot))
