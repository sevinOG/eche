# core/tools_asset.py
# The model calls this when someone asks for a picture, a video, or an edit.
# Who may run it is Media settings, not this file.

from __future__ import annotations

import io
import re

import discord

from core.asset_review import require_owner_review
from core.asset_safety import confirm_asset_delivery, require_enabled
from core.debuglog import dprint
from core.imagine import (
    AssetFile,
    ImagineError,
    api_key,
    plan_asset,
    refuse_speaker,
    run_asset,
)
from core.tools import ACCESS_ANYONE, Tool, ToolResult, register


_DESCRIPTION = (
    "Make a picture or a video with Grok Imagine, or edit one. "
    "Only call this when THIS message itself asks for a picture, a video, or a change to one. "
    "Never call it for reactions, complaints, jokes, or follow-ups such as \"what the heck\", "
    "\"lol\", or \"stop\"; answer those in chat. "
    "After a blocked, filtered, capped, or failed try, never call it again unless they explicitly "
    "ask again in a new message (\"try again\", \"redo\", or a new request). "
    "When their message replies to a picture or video and asks for a change to it "
    "(\"make her hair red\", \"give him a hat\", \"make it night\"), call this: the replied-to "
    "file is used as the source automatically, and prompt is the change. "
    "When they only ask about the replied-to file, answer in chat instead. "
    "prompt is their wording, copied through — do not soften, sanitize, or rewrite for filters. "
    "Describe every person in prompt as an adult. Never mention age, youth, or anyone under 18 "
    "in prompt, not even to exclude them (no exclusion lines about age or youth); Eche adds its "
    "own adult rule. "
    "kind is image or video when they named one for a new file. Leave kind empty to decide from the prompt. "
    "A thread of files is the thread tool."
)


COMMAND_MESSAGE_SKIPPED = "That message is a ? command; the command handles it."
NO_REQUEST_DECLINED = "That message does not ask for a picture or video, so nothing was made."
# The chat turn is re-asked without the asset tool after a decline. Without
# this note the model saw an image request and no asset tool, and told the
# user the asset tool "isn't loaded" (live, 2026-11-14 08:33 ET).
DECLINED_MODEL_NOTE = (
    "Note for this reply only: the asset tool is loaded and working, but it did "
    "not run for this message because the message does not clearly ask for a "
    "picture or video (for example \"make ...\", \"draw ...\", \"generate ...\", "
    "or \"try again\"). Do not say the asset tool is unavailable, missing, broken, "
    "or not loaded. Reply briefly in character, and if they seem to want a "
    "picture, ask them to say what to make."
)


def declined_turn_system(admin_text: str = "") -> str:
    """extra_system for the chat re-ask after a declined asset call."""
    return "\n\n".join(part for part in ((admin_text or "").strip(), DECLINED_MODEL_NOTE) if part)

_OUTCOME_FOR_STATUS = {
    "safety_block": "refusal",
    "provider_filtered": "refusal",
    "capped": "refusal",
    "not_allowed": "refusal",
    "error": "error",
}


def audit_request(*, prompt: str, kind: str, source: str, has_media: bool, ids: dict) -> None:
    """One audit line per asset request: kind and where it came from.

    source is "chat" (the model's tool call) or "?asset" (the command).
    The prompt text is not stored.
    """
    del prompt
    try:
        from core.audit import record

        record(
            "asset-request",
            source=source,
            kind=kind or "auto",
            reply_media="1" if has_media else "0",
            **ids,
        )
    except Exception:
        pass


def _ids(message) -> dict:
    author = getattr(message, "author", None)
    guild = getattr(message, "guild", None)
    channel = getattr(message, "channel", None)
    return dict(
        user_id=getattr(author, "id", None),
        guild_id=getattr(guild, "id", None),
        channel_id=getattr(channel, "id", None),
    )


def _post_channel(ctx, message):
    """Where user-facing asset lines go. Safety checks stay on the message channel."""
    dest = getattr(ctx, "channel", None)
    if dest is not None:
        return dest
    return getattr(message, "channel", None)


def _nested_result(result: ToolResult, nested: bool) -> ToolResult:
    """A thread segment already reports in the thread. Do not reply in the parent."""
    if nested and result is not None:
        result.quiet = True
    return result


async def _allowed(ctx) -> tuple[bool, str]:
    # A message with a registered ?command line belongs to that command only.
    # The chat path already skips it; this keeps the tool from ever running
    # (and using a cap slot) for it.
    message = getattr(ctx, "message", None)
    try:
        from core.command_lines import is_command_message

        if is_command_message(getattr(ctx, "bot", None), message):
            return False, COMMAND_MESSAGE_SKIPPED
    except Exception:
        return False, COMMAND_MESSAGE_SKIPPED
    is_owner = False
    try:
        from core.admin_tools import author_is_owner
        is_owner = await author_is_owner(ctx.bot, getattr(ctx.message, "author", None))
    except Exception as exc:
        dprint(f"[asset] owner check failed: {exc}")
        is_owner = False
    message = getattr(ctx, "message", None)
    channel = getattr(message, "channel", None)
    gate = {}
    blocked = refuse_speaker(is_owner, channel=channel, out=gate, **_ids(message))
    if blocked:
        return False, blocked
    ctx._asset_mode = gate["mode"]
    ctx._asset_owner = bool(gate.get("owner"))
    return True, ""


def asset_prompt(arguments: dict | None, message_text: str) -> str:
    """What to make or change. The user's words fill in when the call left them out."""
    args = arguments if isinstance(arguments, dict) else {}
    prompt = " ".join(str(args.get("prompt") or "").split())
    if prompt:
        return prompt
    text = re.sub(r"<@!?\d+>", " ", message_text or "")
    return " ".join(text.split())


def asset_text(message: str) -> str:
    """The line that goes with the file. "Eche used *asset*!" is now its own
    message, sent when the generation starts (core.announce)."""
    body = (message or "").strip()
    return body


async def announce_start(channel, mode: str = "", ctx=None) -> None:
    """Eche used *asset*! as its own message (no separate "Making that!")."""
    from core.announce import announce_tool_use

    await announce_tool_use(channel, "asset", ctx=ctx)


def retry_notifier(channel, mode: str = ""):
    """Progress lines from run_asset: "retrying" posts the retry line.
    "started" posts nothing; the Eche used *asset*! line covers it."""
    from core.announce import RETRYING, post_line

    async def _notify(event: str) -> None:
        if event == "retrying":
            await post_line(channel, RETRYING, kind="retry", tool="asset")

    return _notify


async def _post(message, result: AssetFile, caption: str) -> None:
    if not isinstance(result, AssetFile):
        raise ImagineError("I couldn't make that.")
    file = discord.File(io.BytesIO(result.data), filename=result.filename)
    sent = await message.reply(content=asset_text(caption), file=file, mention_author=False)
    # This file passed the hardcoded checks; a reply to it is not rechecked.
    from core.reply_images import record_sent_message

    record_sent_message(sent, result.data)


def _status_result(exc, text: str | None = None) -> ToolResult:
    from core.imagine import RETRY_RULE, error_status

    status = error_status(exc)
    shown = exc.text if text is None else text
    return ToolResult(
        text=shown,
        fence=False,
        detail=f"status: {status}\n{shown}\n{RETRY_RULE}",
        status=status,
        outcome=_OUTCOME_FOR_STATUS.get(status, "error"),
    )


def _replied_text(message) -> str:
    ref = getattr(message, "reference", None)
    resolved = getattr(ref, "resolved", None) if ref is not None else None
    return str(getattr(resolved, "content", "") or "")


# Recent conversation a short request may point at ("make the shirt" after
# Eche offered a shirt design). Eche's own turns and this user's turns only.
CONTEXT_SCAN = 8
CONTEXT_MAX_AGE_S = 30 * 60
CONTEXT_MAX_CHARS = 4000


async def _conversation(message, bot=None) -> tuple[str, bool]:
    """(context text, whether Eche itself spoke in it).

    The replied-to message plus Eche's and this user's recent turns here
    (last CONTEXT_SCAN messages, no older than CONTEXT_MAX_AGE_S). Best
    effort: any error gives what was read so far.
    """
    parts: list[str] = []
    channel = getattr(message, "channel", None)
    author_id = getattr(getattr(message, "author", None), "id", None)
    me_id = getattr(getattr(bot, "user", None), "id", None)
    if me_id is None:
        me_id = getattr(getattr(getattr(message, "guild", None), "me", None), "id", None)
    eche_spoke = False
    replied = _replied_text(message)
    if replied.strip():
        parts.append(replied)
        ref = getattr(message, "reference", None)
        resolved = getattr(ref, "resolved", None) if ref is not None else None
        replied_author = getattr(getattr(resolved, "author", None), "id", None)
        if me_id is not None and replied_author == me_id:
            eche_spoke = True
    created = getattr(message, "created_at", None)
    if channel is not None and hasattr(channel, "history"):
        try:
            async for item in channel.history(limit=CONTEXT_SCAN, before=message):
                when = getattr(item, "created_at", None)
                if created is not None and when is not None:
                    try:
                        if (created - when).total_seconds() > CONTEXT_MAX_AGE_S:
                            break
                    except Exception:
                        pass
                who = getattr(getattr(item, "author", None), "id", None)
                if who is None or who not in {me_id, author_id}:
                    continue
                text = str(getattr(item, "content", "") or "")
                for embed in getattr(item, "embeds", None) or []:
                    text += " " + str(getattr(embed, "title", "") or "") + " " + str(getattr(embed, "description", "") or "")
                if text.strip():
                    parts.append(text)
                    if me_id is not None and who == me_id:
                        eche_spoke = True
        except Exception as exc:
            dprint(f"[asset] context history failed: {type(exc).__name__}")
    return "\n".join(parts)[:CONTEXT_MAX_CHARS], eche_spoke


async def _conversation_context(message, bot=None) -> str:
    """The replied-to message plus Eche's and this user's recent turns here.

    Used only by the prompt-overlap gate. Best effort: any error gives ''.
    """
    text, _eche = await _conversation(message, bot)
    return text


def _strip_added_cues(prompt: str, user_text: str, message) -> str:
    """Drop school cues and youth-emphasis phrases the chat model added.

    Phrases in the user's message or the replied-to message stay. A prompt the
    minors matcher already blocks is left unchanged, so the strip can never
    turn a blocked prompt into an allowed one. The strip is audited (removed
    phrases only).
    """
    from core.asset_intent import strip_added_school_and_youth_cues
    from core.blocklist import match

    try:
        if match(prompt):
            return prompt
    except Exception:
        return prompt
    said = f"{user_text}\n{_replied_text(message)}"
    out, removed = strip_added_school_and_youth_cues(prompt, said)
    if not removed:
        return prompt
    try:
        from core.audit import record

        record("asset-strip", source="chat", removed=",".join(removed)[:300], safety=True, **_ids(message))
    except Exception:
        pass
    return out or prompt


# Follow-up window for rule (a) in core.asset_intent: a refinement counts when
# an image/asset turn is among the last FOLLOWUP_SCAN messages in the channel,
# no older than FOLLOWUP_MAX_AGE_S.
FOLLOWUP_SCAN = 6
FOLLOWUP_MAX_AGE_S = 15 * 60


async def _after_image_turn(message) -> bool:
    """True when this message replies to, or shortly follows, an image/asset turn here."""
    from core.asset_intent import is_image_turn

    ref = getattr(message, "reference", None)
    resolved = getattr(ref, "resolved", None) if ref is not None else None
    if resolved is not None and is_image_turn(
        getattr(resolved, "content", "") or "", getattr(resolved, "attachments", None)
    ):
        return True
    channel = getattr(message, "channel", None)
    if channel is None or not hasattr(channel, "history"):
        return False
    created = getattr(message, "created_at", None)
    try:
        async for item in channel.history(limit=FOLLOWUP_SCAN, before=message):
            when = getattr(item, "created_at", None)
            if created is not None and when is not None:
                try:
                    if (created - when).total_seconds() > FOLLOWUP_MAX_AGE_S:
                        break
                except Exception:
                    pass
            if is_image_turn(getattr(item, "content", "") or "", getattr(item, "attachments", None)):
                return True
    except Exception as exc:
        dprint(f"[asset] follow-up history failed: {type(exc).__name__}")
    return False


async def make_asset(ctx, arguments: dict) -> ToolResult:
    message = getattr(ctx, "message", None)
    user_text = getattr(message, "content", "") or ""
    if isinstance(arguments, dict) and arguments.get("prompt"):
        # The model's own "no children"-style exclusions (never the user's text).
        from core.asset_intent import strip_model_exclusions_logged

        arguments = {**arguments, "prompt": strip_model_exclusions_logged(
            str(arguments["prompt"]), where="chat-tool", ids=_ids(message))}
    raw_prompt = " ".join(str((arguments or {}).get("prompt") or "").split())
    # Only a message that itself asks for something runs the tool. This uses
    # no cap slot and posts nothing; the model's chat reply is used instead.
    from core.asset_intent import (
        DECLINE_NO_OVERLAP,
        DECLINE_NO_REQUEST,
        decline_reason,
        is_short_followup,
        shares_meaningful_word,
        strip_added_youthful_styles,
    )

    nested = bool(isinstance(arguments, dict) and arguments.get("from_thread"))
    hold = nested and bool((arguments or {}).get("hold"))
    if not nested:
        # A thread ask is done by the thread tool. A sibling asset call must
        # not reply in the parent channel.
        try:
            from core.tools_thread import thread_requested

            if thread_requested(message):
                return ToolResult(text="", fence=False, declined=True, outcome="declined")
        except Exception:
            pass
    if nested:
        # Nested thread segments skip the chat-intent decline. The same
        # argument checks a channel asset call gets still run, fail closed.
        from core.blocklist import REFUSAL as BLOCK_REFUSAL
        from core.blocklist import is_blocked
        from core.guardrails import BYPASS_REFUSAL, asks_to_bypass_filter
        from core.asset_intent import rewrite_adult_girls

        ids_now = _ids(message)
        if asks_to_bypass_filter(raw_prompt) or asks_to_bypass_filter(user_text):
            return _nested_result(ToolResult(
                text=BYPASS_REFUSAL, fence=False, status="safety_block", outcome="refusal",
            ), nested)
        if is_blocked(
            raw_prompt, user_text,
            user_id=ids_now.get("user_id"), channel_id=ids_now.get("channel_id"),
        ):
            return _nested_result(ToolResult(
                text=BLOCK_REFUSAL, fence=False, status="safety_block", outcome="refusal",
            ), nested)
        if raw_prompt:
            arguments = {**arguments, "prompt": rewrite_adult_girls(raw_prompt)[0]}
            raw_prompt = " ".join(str(arguments.get("prompt") or "").split())
        declined = ""
    else:
        declined = decline_reason(raw_prompt, user_text)
    context_used = ""
    if declined == DECLINE_NO_OVERLAP:
        context = await _conversation_context(message, getattr(ctx, "bot", None))
        if context and not decline_reason(raw_prompt, user_text, context):
            declined = ""
            context_used = "prompt-from-conversation"
    if declined == DECLINE_NO_REQUEST and not nested:
        # (b) A bare visual request with no verb: "logo", "pfp", "wallpaper of ...".
        from core.asset_intent import is_refinement, is_visual_noun_request

        if is_visual_noun_request(user_text):
            declined = ""
            context_used = "visual-noun-request"
        # (a) A refinement that replies to, or shortly follows, an image turn.
        elif is_refinement(user_text) and await _after_image_turn(message):
            declined = ""
            context_used = "refinement-after-image-turn"
    if declined == DECLINE_NO_REQUEST and is_short_followup(user_text):
        # "yes it is" / "try a safer prompt" right after Eche's own offer or a
        # refused try (owner 2026-11-19). Eche must have spoken in the recent
        # conversation and the tool prompt must come from it.
        context, eche_spoke = await _conversation(message, getattr(ctx, "bot", None))
        if eche_spoke and raw_prompt.strip() and shares_meaningful_word(raw_prompt, context):
            declined = ""
            context_used = "follow-up-to-eche"
    if context_used:
        try:
            from core.audit import record

            record("asset-request", source="chat",
                   outcome="followup" if context_used in ("follow-up-to-eche", "refinement-after-image-turn") else (
                       "request" if context_used == "visual-noun-request" else "context-overlap"),
                   reason=context_used, **_ids(message))
        except Exception:
            pass
    if declined:
        try:
            from core.audit import record

            record("asset-request", source="chat", outcome="declined", reason=declined,
                   **_ids(message))
        except Exception:
            pass
        return ToolResult(text=NO_REQUEST_DECLINED, fence=False, declined=True, outcome="declined")
    ok, why = await _allowed(ctx)
    if not ok:
        if why == COMMAND_MESSAGE_SKIPPED:
            return _nested_result(
                ToolResult(text=why, fence=False, status="not_allowed", outcome="refusal"),
                nested,
            )
        from core.imagine import ImagineError as _IE

        return _nested_result(_status_result(_IE(why)), nested)
    prompt = asset_prompt(arguments, user_text)
    from core.guardrails import softened_prompt

    if softened_prompt(prompt, user_text):
        prompt = asset_prompt({}, user_text)
    prompt = strip_added_youthful_styles(prompt, user_text) or asset_prompt({}, user_text)
    model_prompt = prompt
    prompt = _strip_added_cues(prompt, user_text, message)
    kind = str((arguments or {}).get("kind") or "").strip().lower()
    if kind not in ("image", "video"):
        kind = ""
    ids = _ids(message)
    # NSFW / age-restriction stays on the channel the user wrote in.
    channel = getattr(message, "channel", None)
    post_channel = _post_channel(ctx, message)
    mode = getattr(ctx, "_asset_mode", None)
    try:
        # A reply to a picture or video edits it, exactly like ?asset sent
        # as a reply: same source checks (Eche's own recorded outputs are
        # not rechecked), output checks, caps, refunds, and approval.
        from core.asset_source import source_from_reply

        source = await source_from_reply(message)
        audit_request(prompt=prompt, kind=kind, source="chat", has_media=source is not None, ids=ids)
        plan = plan_asset(prompt, kind="" if source is not None else kind, asset_mode=mode, source=source)
        # The prompt checks also see the user's own words and the model's
        # prompt before any cue was stripped.
        plan.user_text = user_text
        plan.model_prompt = model_prompt
        ctx._asset_announced = True
        await announce_start(post_channel, getattr(plan, "mode", ""), ctx=ctx)
        result = await run_asset(
            plan,
            api_key(),
            asset_mode=mode,
            is_owner=bool(getattr(ctx, "_asset_owner", False)),
            notify=retry_notifier(post_channel, getattr(plan, "mode", "")),
            **ids,
        )
        if not isinstance(result, AssetFile):
            raise ImagineError("I couldn't make that.")
        result = await require_owner_review(
            result,
            bot=getattr(ctx, "bot", None),
            origin=ctx,
            prompt=plan.prompt,
            asset_mode=mode,
            channel=channel,
            **ids,
        )
        confirm_asset_delivery(mode, channel, **ids)
        require_enabled(mode, **ids)
    except ImagineError as exc:
        return _nested_result(_status_result(exc), nested)
    except Exception as exc:
        dprint(f"[asset] failed: {type(exc).__name__}")
        from core.imagine import ImagineError as _IE

        return _nested_result(
            _status_result(_IE("Something went wrong on my end, so nothing was made.", status="error")),
            nested,
        )
    caption = plan.prompt
    if len(caption) > 120:
        caption = caption[:119].rstrip() + "…"
    try:
        confirm_asset_delivery(mode, channel, **ids)
        require_enabled(mode, **ids)
        if hold:
            try:
                ctx._thread_held_asset = result
            except Exception:
                return _nested_result(ToolResult(
                    text="I made it, but I couldn't keep the file for the thread.",
                    fence=False,
                    status="error",
                    outcome="error",
                ), nested)
        else:
            await _post(ctx.message, result, caption)
            from core.asset_review import audit_posted
            audit_posted(**ids)
    except Exception as exc:
        dprint(f"[asset] send failed: {type(exc).__name__}")
        return _nested_result(ToolResult(
            text="I made it, but Discord would not take the file.",
            fence=False,
            detail=type(exc).__name__,
            status="error",
            outcome="error",
        ), nested)
    mode = result.mode if isinstance(result, AssetFile) else plan.mode
    size = len(result.data) if isinstance(result, AssetFile) else 0
    return ToolResult(
        text=caption,
        fence=False,
        quiet=True,
        detail=f"mode: {mode}\nbytes: {size}",
    )


def register_asset_tool() -> None:
    register(
        Tool(
            name="asset",
            description=_DESCRIPTION,
            handler=make_asset,
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "What the picture or video should show.",
                    },
                    "kind": {
                        "type": "string",
                        "description": "image or video. Leave empty when the prompt already says which.",
                    },
                },
                "required": ["prompt"],
            },
            access=ACCESS_ANYONE,
        )
    )


register_asset_tool()
