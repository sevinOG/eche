"""Owner/admin ?voice commands: on, off, list, set, addressing, bargein, model."""

from __future__ import annotations

from discord.ext import commands

from voice.context_store import VoiceSettings
from voice.session import VoiceManager
from voice.voices import Voice, default_voice_id, list_voices

VALID_ADDRESSING = ("name", "auto", "always")
VALID_BARGE_IN = ("addressed_clear", "never", "always")
VALID_VOICE_MODELS = ("fast", "main")


def match_voice(query: str, catalog: list[Voice]) -> Voice | None:
    """Resolve a user-supplied voice id or friendly name against the catalog."""
    raw = (query or "").strip().lower()
    if not raw:
        return None
    for v in catalog:
        if v.id.lower() == raw:
            return v
    for v in catalog:
        if v.name.lower() == raw:
            return v
    # Short suffix match (e.g. 'heart' -> 'af_heart')
    norm = raw.replace(" ", "_")
    for v in catalog:
        suffix = v.id.lower().split("_", 1)[-1]
        if suffix == norm:
            return v
    for v in catalog:
        if norm in v.id.lower() or raw in v.name.lower():
            return v
    return None


def is_owner_or_guild_admin():
    """Allow the bot owner or a guild member with the Administrator permission.

    Returns False in DMs (ctx.guild is None).
    """

    async def predicate(ctx: commands.Context) -> bool:
        if getattr(ctx, "guild", None) is None:
            return False
        author = getattr(ctx, "author", None)
        if author is None:
            return False
        bot = getattr(ctx, "bot", None)
        if bot is not None and await bot.is_owner(author):
            return True
        perms = getattr(author, "guild_permissions", None)
        return bool(getattr(perms, "administrator", False))

    return commands.check(predicate)


class VoiceChat(commands.Cog):
    """Discord voice-chat commands (?voice on/off/list/set), admin/owner only."""

    def __init__(self, bot, manager: VoiceManager | None = None) -> None:
        self.bot = bot
        self.manager = manager or getattr(bot, "voice_manager", None) or VoiceManager(bot)
        self.bot.voice_manager = self.manager

    @commands.group(name="voice", invoke_without_command=True)
    @is_owner_or_guild_admin()
    async def voice_group(self, ctx: commands.Context) -> None:
        """Show current voice-chat status for this server."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        sess = self.manager.get_session(ctx.guild.id)
        settings = await self.manager.get_guild_settings(ctx.guild.id)
        vid = settings.voice_id or self.manager.resolve_default_voice_id()
        if sess is not None and sess.active:
            ch_name = getattr(sess.voice_channel, "name", "voice")
            in_mode = "native" if sess.caps.native_audio_in else "STT"
            out_mode = "native" if sess.caps.native_audio_out else "TTS"
            await ctx.send(
                f"Voice chat is **ON** in **{ch_name}** "
                f"(voice: `{vid}`, in: {in_mode}, out: {out_mode}, "
                f"addressing: `{settings.addressing}`, barge-in: `{settings.barge_in}`, "
                f"model: `{settings.voice_model}`)."
            )
        else:
            await ctx.send(
                f"Voice chat is **OFF** (voice: `{vid}`, "
                f"addressing: `{settings.addressing}`, barge-in: `{settings.barge_in}`, "
                f"model: `{settings.voice_model}`). "
                "Use `?voice on`, `?voice list`, or `?voice set <id>`."
            )

    @voice_group.command(name="on")
    @is_owner_or_guild_admin()
    async def voice_on(self, ctx: commands.Context) -> None:
        from core.vc_gate import vc_refusal

        refusal = vc_refusal(ctx)
        if refusal:
            await ctx.send(refusal)
            return
        """Join the caller's voice channel and enable voice chat for this server."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        author_voice = getattr(ctx.author, "voice", None)
        channel = getattr(author_voice, "channel", None)
        if channel is None:
            await ctx.send("Join a voice channel first, then run `?voice on`.")
            return
        try:
            res = await self.manager.start_session(ctx, channel)
        except Exception as exc:
            await ctx.send(f"Could not start voice chat: {exc}")
            return

        in_mode = "native audio" if res.caps.native_audio_in else "local STT"
        out_mode = "native audio" if res.caps.native_audio_out else f"TTS (`{res.voice_id}`)"
        extra = f" Note: {res.notes}." if res.notes else ""
        await ctx.send(
            f"Voice chat **ON** in **{res.channel_name}** ({in_mode} / {out_mode}).{extra}"
        )

    @voice_group.command(name="off")
    @is_owner_or_guild_admin()
    async def voice_off(self, ctx: commands.Context) -> None:
        from core.vc_gate import vc_refusal

        refusal = vc_refusal(ctx)
        if refusal:
            await ctx.send(refusal)
            return
        """Leave voice chat and unload lazy voice models if no server is active."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        res = await self.manager.stop_session(ctx.guild.id)
        if not res.was_active:
            await ctx.send("Voice chat is already off.")
            return
        if res.stayed_for_music:
            await ctx.send("Voice chat **OFF** (staying in VC while music plays; use `?stop` to end music).")
            return
        await ctx.send("Voice chat **OFF**.")

    @voice_group.command(name="list")
    @is_owner_or_guild_admin()
    async def voice_list(self, ctx: commands.Context) -> None:
        """List available voices and show this server's current selection."""
        try:
            catalog = list_voices()
        except NotImplementedError:
            await ctx.send("Voice catalog is not available yet.")
            return
        if not catalog:
            await ctx.send("No voices available.")
            return

        current_id = None
        if ctx.guild is not None:
            settings = await self.manager.get_guild_settings(ctx.guild.id)
            current_id = settings.voice_id
        if not current_id:
            try:
                current_id = default_voice_id()
            except NotImplementedError:
                current_id = catalog[0].id

        lines = [f"**Available voices** (current: `{current_id}`):"]
        for v in catalog:
            mark = " *(current)*" if v.id == current_id else ""
            desc = f" — {v.description}" if v.description else ""
            lines.append(f"• `{v.id}` ({v.name}, {v.engine}){desc}{mark}")

        msg = "\n".join(lines)
        if len(msg) > 1900:
            msg = msg[:1890].rsplit("\n", 1)[0] + "\n..."
        await ctx.send(msg)

    @voice_group.command(name="set")
    @is_owner_or_guild_admin()
    async def voice_set(self, ctx: commands.Context, *, voice_query: str = "") -> None:
        """Pick this server's voice by id or friendly name."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        if not voice_query.strip():
            await ctx.send("Usage: `?voice set <id>` (see `?voice list`).")
            return
        try:
            catalog = list_voices()
        except NotImplementedError:
            await ctx.send("Voice catalog is not available yet.")
            return

        chosen = match_voice(voice_query, catalog)
        if chosen is None:
            await ctx.send(f"Unknown voice `{voice_query.strip()}`. Run `?voice list` to see options.")
            return

        current = await self.manager.get_guild_settings(ctx.guild.id)
        updated = VoiceSettings(
            voice_id=chosen.id,
            addressing=current.addressing,
            barge_in=current.barge_in,
            voice_model=current.voice_model,
        )
        await self.manager.update_guild_settings(ctx.guild.id, updated)
        await ctx.send(f"Server voice set to `{chosen.id}` ({chosen.name}).")

    @voice_group.command(name="addressing")
    @is_owner_or_guild_admin()
    async def voice_addressing(self, ctx: commands.Context, mode: str = "") -> None:
        """Set wake/addressing policy: name, auto, or always."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        clean = (mode or "").strip().lower()
        if clean not in VALID_ADDRESSING:
            await ctx.send(f"Valid addressing modes: {', '.join(f'`{m}`' for m in VALID_ADDRESSING)}.")
            return
        current = await self.manager.get_guild_settings(ctx.guild.id)
        updated = VoiceSettings(
            voice_id=current.voice_id,
            addressing=clean,
            barge_in=current.barge_in,
            voice_model=current.voice_model,
        )
        await self.manager.update_guild_settings(ctx.guild.id, updated)
        await ctx.send(f"Voice addressing policy set to `{clean}`.")

    @voice_group.command(name="bargein")
    @is_owner_or_guild_admin()
    async def voice_bargein(self, ctx: commands.Context, mode: str = "") -> None:
        """Set barge-in policy: addressed_clear, never, or always."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        clean = (mode or "").strip().lower()
        if clean not in VALID_BARGE_IN:
            await ctx.send(f"Valid barge-in modes: {', '.join(f'`{m}`' for m in VALID_BARGE_IN)}.")
            return
        current = await self.manager.get_guild_settings(ctx.guild.id)
        updated = VoiceSettings(
            voice_id=current.voice_id,
            addressing=current.addressing,
            barge_in=clean,
            voice_model=current.voice_model,
        )
        await self.manager.update_guild_settings(ctx.guild.id, updated)
        await ctx.send(f"Voice barge-in policy set to `{clean}`.")

    @voice_group.command(name="model")
    @is_owner_or_guild_admin()
    async def voice_model(self, ctx: commands.Context, mode: str = "") -> None:
        """Set voice reply LLM mode: fast (dedicated Gemma 3 4B) or main."""
        if ctx.guild is None:
            await ctx.send("Voice chat only works in a server.")
            return
        current = await self.manager.get_guild_settings(ctx.guild.id)
        clean = (mode or "").strip().lower()
        if not clean:
            status = ""
            try:
                from voice.fast_model import get_fast_voice_server

                status = f" (fast model status: `{get_fast_voice_server().status_summary()}`)"
            except Exception:
                pass
            await ctx.send(
                f"Voice model is `{current.voice_model}`{status}. "
                f"Valid modes: {', '.join(f'`{m}`' for m in VALID_VOICE_MODELS)}."
            )
            return
        if clean not in VALID_VOICE_MODELS:
            await ctx.send(
                f"Valid voice model modes: {', '.join(f'`{m}`' for m in VALID_VOICE_MODELS)}."
            )
            return
        updated = VoiceSettings(
            voice_id=current.voice_id,
            addressing=current.addressing,
            barge_in=current.barge_in,
            voice_model=clean,
        )
        await self.manager.update_guild_settings(ctx.guild.id, updated)
        if clean == "fast":
            await ctx.send(
                "Voice model set to `fast` (dedicated abliterated Gemma 3 4B on GPU; "
                "falls back to main model automatically while downloading or if unavailable)."
            )
        else:
            from core.bot_identity import get_bot_name
            await ctx.send(f"Voice model set to `main` (uses {get_bot_name()}'s main chat model).")


async def setup(bot) -> None:
    await bot.add_cog(VoiceChat(bot))
    try:
        from voice import stt
        stt.start_startup_warmup()
    except Exception:
        pass
