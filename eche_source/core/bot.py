import sys
import os
import multiprocessing
import inspect
import shutil

from core.debuglog import dprint

dprint(">>> BOT.PY IS RUNNING — TOP OF FILE")
dprint(">>> PYTHON EXECUTABLE:", sys.executable)
dprint("FFMPEG PATH:", shutil.which("ffmpeg"))
dprint(os.path.exists("cookies/ytcookies.txt"))
dprint(os.path.abspath("cookies/ytcookies.txt"))

# ---------------------------------------------------------
# VERY EARLY FFMPEG PATH FORCE (before discord import)
# This is critical because discord.player does shutil.which checks at import/load time.
# ---------------------------------------------------------
try:
    from core.paths import find_ffmpeg
except Exception:
    find_ffmpeg = None  # type: ignore

_early_ff = find_ffmpeg() if find_ffmpeg else None
if _early_ff:
    _ff_dir = os.path.dirname(_early_ff)
    if _ff_dir and os.path.isdir(_ff_dir):
        current = os.environ.get("PATH", "")
        # Put at the very front
        if _ff_dir in current:
            parts = [p for p in current.split(os.pathsep) if p != _ff_dir]
            current = os.pathsep.join(parts)
        os.environ["PATH"] = _ff_dir + os.pathsep + current
        dprint(">>> EARLY FORCED FFMPEG DIR TO FRONT OF PATH:", _ff_dir)
        dprint(">>> which(ffmpeg) after early force:", shutil.which("ffmpeg"))

# ---------------------------------------------------------
# OPUS LOAD (works in source + frozen exe)
# ---------------------------------------------------------
import discord

try:
    from core.paths import find_opus_dll, find_ffmpeg
except Exception:
    find_opus_dll = None  # type: ignore
    find_ffmpeg = None  # type: ignore

OPUS_PATH = find_opus_dll() if find_opus_dll else None
if OPUS_PATH:
    dprint(">>> LOADING OPUS FROM:", OPUS_PATH)
    try:
        discord.opus.load_opus(OPUS_PATH)
    except Exception as e:
        dprint(">>> OPUS LOAD FAILED:", e)
else:
    dprint(">>> OPUS DLL NOT FOUND (voice may be unavailable)")
dprint(">>> OPUS LOADED:", discord.opus.is_loaded())

FFMPEG_PATH = find_ffmpeg() if find_ffmpeg else None
dprint(">>> FFMPEG PATH (resolved):", FFMPEG_PATH or shutil.which("ffmpeg"))

# Re-force after full import (belt + suspenders)
if FFMPEG_PATH:
    ff_dir = os.path.dirname(FFMPEG_PATH)
    if ff_dir and os.path.isdir(ff_dir):
        current = os.environ.get("PATH", "")
        if ff_dir in current:
            parts = [p for p in current.split(os.pathsep) if p != ff_dir]
            current = os.pathsep.join(parts)
        os.environ["PATH"] = ff_dir + os.pathsep + current
        dprint(">>> RE-FORCED FFMPEG DIR TO FRONT OF PATH:", ff_dir)
        dprint(">>> which(ffmpeg) after re-force:", shutil.which("ffmpeg"))


# ---------------------------------------------------------
# NORMAL IMPORTS
# ---------------------------------------------------------
from discord.ext import commands
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

# ⭐ NEW IMPORT — entertainer background loop
from cogs.hire.entertainers.entertainer_manager import entertainer_background_loop

# ⭐ NEW IMPORT — bot whitelist
from core.bot_whitelist import is_allowed_bot

# ⭐ NEW IMPORT — LAW MANAGER
from cogs.hire.lawyer.law_manager import LawManager

# ⭐ NEW IMPORT — RAW GROQ CALL
from core.client import call_groq_raw


# Prevent bot from loading inside GUI process
if multiprocessing.current_process().name != "MainProcess":
    raise RuntimeError("Bot attempted to load inside a child process (GUI). Aborting.")

load_dotenv()


def _resolve_home_server_id() -> int:
    """
    Read HOME_SERVER_ID after env/settings are applied.
    Prefer env (GUI injects from settings); fall back to settings.json.
    A Discord icon URL is accepted: the guild id is taken from the link.
    """
    from core.home_id import parse_home_server_id

    raw = (os.getenv("HOME_SERVER_ID") or "").strip()
    if not raw:
        try:
            from core.secrets import load_all
            from core.paths import user_dir
            cfg = load_all(user_dir())
            raw = (cfg.get("home_server_id") or "").strip()
        except Exception:
            raw = ""
    guild_id = parse_home_server_id(raw)
    if guild_id:
        os.environ["HOME_SERVER_ID"] = str(guild_id)
        return guild_id
    # Keep import soft — eche.main validates and reports a friendly error
    return 0


HOME_SERVER_ID = _resolve_home_server_id()

print(">>> USING BOT FILE:", inspect.getfile(inspect.currentframe()))
print(">>> bot.py imported")
print(">>> HOME_SERVER_ID:", HOME_SERVER_ID or "(not set yet)")


# ---------------------------------------------------------
# ⭐ BOT BLACKLIST — prevents bot-to-bot loops
# ---------------------------------------------------------
BOT_BLACKLIST = {
    1486240665951142079  # your bot's ID
}


# ---------------------------------------------------------
# ⭐ CUSTOM PREFIX — ONLY RESPOND TO MESSAGES STARTING WITH '?'
# ---------------------------------------------------------
def strict_prefix(bot, message):
    # A registered ?command at the start of any line (leading spaces or an
    # earlier line such as "how" allowed) runs that command; the chat path
    # skips the same messages (core/command_lines.py). Anything else: no prefix.
    try:
        from core.command_lines import command_prefix_for
        return command_prefix_for(bot, message)
    except Exception:
        content = getattr(message, "content", "") or ""
        return ["?"] if content.startswith("?") else []


class Eche(commands.Bot):
    # A host (Waerhouse) sets this to its owner file path to turn on the Owner
    # tier; see core/permissions.py. None = standalone (Owner is Admin).
    owner_tier_source = None

    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        intents.guilds = True

        print(">>> Eche instance created")

        super().__init__(
            command_prefix=strict_prefix,
            case_insensitive=True,
            intents=intents,
            help_command=None
        )

        # GLOBAL EVENT DEDUPLICATION GUARD
        self._event_registry = set()

        def safe_add_listener(event_name, callback):
            key = (event_name, callback.__module__, callback.__name__)
            if key in self._event_registry:
                print(f"[GLOBAL GUARD] Prevented duplicate listener: {key}")
                return
            self._event_registry.add(key)
            super(Eche, self).add_listener(callback, event_name)

        self.safe_add_listener = safe_add_listener

        # OWNER TIER: remember the host's owner file setting (core/permissions.py)
        try:
            from core.permissions import register_bot
            register_bot(self)
        except Exception as exc:
            print(f"[owner-tier] register failed: {type(exc).__name__}")

        # WAERHOUSE BRIDGE TOOLS: owner-only tools (inactive unless hosted + configured)
        try:
            from core.tools_waerhouse import install as install_waerhouse_tools
            install_waerhouse_tools()
        except Exception as exc:
            dprint(f"[waerhouse-bridge] tool install failed: {type(exc).__name__}")

        # LOAD OPT-IN STATE
        from core.opt_in_manager import load_opted_in
        self.context_opted_in = load_opted_in()

        # TOKEN TRACKING
        self.token_usage = {
            "today_used": 0,
            "daily_limit": 200000,
            "reset_hour": 0
        }

    async def is_owner(self, user):
        """Security → Owner IDs, then the Discord application owner if that field is blank.

        @commands.is_owner() and bot.is_owner() both land here. This does not
        call author_is_owner, which calls back into is_owner when the field is blank.
        """
        from core.admin_tools import owner_decision, owner_setting_raw

        if user is None:
            return False
        decided = owner_decision(getattr(user, "id", None), owner_setting_raw())
        if decided is not None:
            return decided
        return await super().is_owner(user)

    # ---------------------------------------------------------
    # RAW GATEWAY EVENT DIAGNOSTICS
    # ---------------------------------------------------------
    async def _watch_asset_mode(self):
        """Re-read toggles so a GUI save or a hand edit is audited and DM'd."""
        import asyncio
        from core.asset_safety import read_asset_mode

        while True:
            await asyncio.sleep(5)
            try:
                read_asset_mode()
            except Exception:
                pass

    async def on_ready(self):
        print(f">>> BOT READY AS {self.user}")

        # ⭐ Auto-add itself to blacklist
        BOT_BLACKLIST.add(self.user.id)
        print(f">>> Added bot to blacklist: {self.user.id}")

        # Notify GUI (if running under the bridge)
        try:
            from core.gui_bridge import ready
            ready(str(self.user) if self.user else "")
        except Exception:
            pass
        try:
            from core.asset_safety import read_asset_mode
            read_asset_mode()
        except Exception:
            pass

        # Home layout: category "bot memory", channel "bot", thread music-queue.
        # User channels are created when that person is stored.
        try:
            from cogs.music.music_queue_storage import ensure_queue_message
            await ensure_queue_message(self)
        except Exception as exc:
            print(f">>> music queue thread: {exc}")
        try:
            from core.audit import safe_activity
            safe_activity(
                "ready",
                outcome="success",
                user_id=getattr(self.user, "id", None),
            )
        except Exception:
            pass
        try:
            from core.scheduler_client import start_if_configured

            await start_if_configured(self)
        except Exception:
            pass

    async def on_disconnect(self):
        try:
            from core.audit import safe_activity
            safe_activity("disconnect", outcome="success")
        except Exception:
            pass

    async def on_resumed(self):
        try:
            from core.audit import safe_activity
            safe_activity("reconnect", outcome="success")
        except Exception:
            pass

    async def on_guild_join(self, guild):
        try:
            from core.audit import safe_activity
            safe_activity("guild-join", outcome="success", guild_id=getattr(guild, "id", None))
        except Exception:
            pass

    async def on_guild_remove(self, guild):
        try:
            from core.audit import safe_activity
            safe_activity("guild-leave", outcome="success", guild_id=getattr(guild, "id", None))
        except Exception:
            pass

    async def on_voice_state_update(self, member, before, after):
        try:
            me = getattr(self, "user", None)
            if me is not None and getattr(member, "id", None) != getattr(me, "id", None):
                return
            from core.audit import safe_activity
            before_ch = getattr(before, "channel", None)
            after_ch = getattr(after, "channel", None)
            if before_ch == after_ch:
                return
            if after_ch and not before_ch:
                action = "join"
            elif before_ch and not after_ch:
                action = "leave"
            else:
                action = "move"
            safe_activity(
                "voice-state",
                outcome="success",
                action=action,
                user_id=getattr(member, "id", None),
                guild_id=getattr(getattr(member, "guild", None), "id", None),
                channel_id=getattr(after_ch or before_ch, "id", None),
            )
        except Exception:
            pass

    async def close(self):
        try:
            import core.waerhouse_relay as _wh_relay

            _wh_relay.cancel_all_watchers()
        except Exception:
            pass
        try:
            from core.audit import safe_activity, close as close_audit
            safe_activity("shutdown", outcome="success")
            close_audit()
        except Exception:
            pass
        await super().close()

    # ---------------------------------------------------------
    # ⭐ GLOBAL BOT/BOT INTERACTION CHECK
    # ---------------------------------------------------------
    @commands.check
    async def global_bot_check(self, ctx):
        author = ctx.author

        # Block blacklisted bots (including itself)
        if author.id in BOT_BLACKLIST:
            return False

        # Allow humans always
        if not author.bot:
            return True

        # Allow only whitelisted bots
        return is_allowed_bot(author.id)

    # ---------------------------------------------------------
    # ⭐ SAFE on_message — allows bot messages, prevents loops
    # ---------------------------------------------------------
    async def on_message(self, message):
        # Block blacklisted bots (including itself)
        if message.author.id in BOT_BLACKLIST:
            return

        # Process commands normally
        try:
            from core.audit import bind_from_message
            bind_from_message(message)
        except Exception:
            pass
        await self.process_commands(message)

    # ---------------------------------------------------------
    # ⭐ UPDATED ERROR HANDLER — IGNORE UNKNOWN COMMANDS
    # ---------------------------------------------------------
    async def on_command_completion(self, ctx):
        try:
            from core.audit import command_from_ctx
            command_from_ctx(ctx, "success")
        except Exception:
            pass

    async def on_message_edit(self, before, after):
        author = getattr(after, "author", None)
        # Skip bots, this bot's own edits, and embed-only / unchanged content.
        if author is None or getattr(author, "bot", False):
            return
        me = getattr(self, "user", None)
        if me is not None and getattr(author, "id", None) == getattr(me, "id", None):
            return
        if getattr(before, "content", None) == getattr(after, "content", None):
            return
        try:
            from core.audit import bind_from_message, record
            bind_from_message(after)
            record(
                "message_edit",
                user_id=getattr(author, "id", None),
                guild_id=getattr(getattr(after, "guild", None), "id", None),
                channel_id=getattr(getattr(after, "channel", None), "id", None),
            )
        except Exception:
            pass

    async def on_app_command_completion(self, interaction, command):
        try:
            from core.audit import command as audit_command
            user = getattr(interaction, "user", None)
            guild = getattr(interaction, "guild", None)
            channel = getattr(interaction, "channel", None)
            name = getattr(command, "qualified_name", None) or getattr(command, "name", None) or "app"
            audit_command(
                str(name),
                "success",
                user_id=getattr(user, "id", None),
                guild_id=getattr(guild, "id", None),
                channel_id=getattr(channel, "id", None),
            )
        except Exception:
            pass

    async def on_error(self, event_method, *args, **kwargs):
        """Unhandled event or cog listener exception."""
        import traceback
        try:
            from core.audit import error as audit_error
            message = None
            ctx = None
            for item in args:
                if getattr(item, "author", None) is not None and getattr(item, "channel", None) is not None:
                    message = item
                    break
                if getattr(item, "command", None) is not None or getattr(item, "send", None) is not None:
                    ctx = item
                    break
            import sys
            exc = sys.exc_info()[1]
            audit_error(
                str(event_method or "event"),
                error_type=type(exc).__name__ if exc is not None else "unhandled",
                ctx=ctx,
                message=message,
            )
        except Exception:
            pass
        traceback.print_exc()

    async def on_app_command_error(self, interaction, error):
        try:
            from core.audit import command as audit_command, error as audit_error
            user = getattr(interaction, "user", None)
            guild = getattr(interaction, "guild", None)
            channel = getattr(interaction, "channel", None)
            command = getattr(interaction, "command", None)
            name = getattr(command, "qualified_name", None) or getattr(command, "name", None) or "app"
            ids = dict(
                user_id=getattr(user, "id", None),
                guild_id=getattr(guild, "id", None),
                channel_id=getattr(channel, "id", None),
            )
            audit_command(str(name), "error", error_type=type(error).__name__, **ids)
            audit_error("app_command", error_type=type(error).__name__, **ids, name=str(name))
        except Exception:
            pass

    async def on_command_error(self, ctx, error):
        try:
            from core.audit import command_from_ctx, error as audit_error
            if isinstance(error, (commands.NotOwner, commands.CheckFailure, commands.MissingPermissions)):
                command_from_ctx(ctx, "refusal")
            else:
                command_from_ctx(ctx, "error", error_type=type(error).__name__)
            audit_error(
                "command",
                error_type=type(error).__name__,
                ctx=ctx,
                name=getattr(getattr(ctx, 'command', None), 'qualified_name', None) or getattr(getattr(ctx, 'command', None), 'name', None) or getattr(ctx, 'invoked_with', '') or '',
            )
        except Exception:
            pass
        if isinstance(error, commands.CommandNotFound):
            return
        try:
            from core.permissions import NotOwnerTier
        except Exception:
            NotOwnerTier = None
        if NotOwnerTier is not None and isinstance(error, NotOwnerTier):
            try:
                await ctx.send("Only the Owner can use that command.")
            except Exception:
                pass
            return
        if isinstance(error, commands.NotOwner):
            try:
                await ctx.send("Only an owner from Settings → Security can use that command.")
            except Exception:
                pass
            return

        print("COMMAND ERROR:", repr(error))
        print("ARGS:", error.args)
        try:
            from core.client import discord_chunks

            parts = discord_chunks(f"Error: {error}") or ["Error."]
            for part in parts:
                await ctx.send(part)
        except Exception:
            pass

    # ---------------------------------------------------------
    # EXTENSION LOADING
    # ---------------------------------------------------------
    async def setup_hook(self):
        print(">>> setup_hook: loading extensions")
        try:
            # A stalled loop logs once and dumps every thread's stack (core/loop_watchdog).
            import asyncio

            from core.loop_watchdog import start as start_loop_watchdog

            start_loop_watchdog(asyncio.get_running_loop())
        except Exception as e:
            print(f">>> loop watchdog skipped: {type(e).__name__}")
        try:
            # Start every worker thread now and route asyncio.to_thread / the default
            # executor through them, so the loop never starts a thread later
            # (core/worker_pool).
            import asyncio

            from core import worker_pool

            pool = worker_pool.install(asyncio.get_running_loop())
            worker_pool.prestart_known_executors()
            worker_pool.install_ffmpeg_cleanup_offload()
            print(f">>> worker pool: {pool.alive_workers()} threads started")
        except Exception as e:
            print(f">>> worker pool skipped: {type(e).__name__}")
        try:
            self.tree.error(self.on_app_command_error)
        except Exception as e:
            print(f">>> app command error hook skipped: {e}")
        try:
            import asyncio

            from core.classifier import warn_if_unconfigured

            # It asks Ollama whether the backup model is pulled. With Ollama
            # not running, Windows takes ~2 s to refuse the loopback connect,
            # which stalled the loop at every start (loop_stall.txt,
            # 2026-11-30). Same check, same order, on a worker thread.
            await asyncio.to_thread(warn_if_unconfigured)
        except Exception as e:
            print(f">>> classifier startup check skipped: {e}")

        # Attach GUI bridge once the asyncio loop is running
        try:
            from core.gui_bridge import attach, is_enabled
            if is_enabled():
                attach(self)
        except Exception as e:
            print(f">>> gui_bridge attach skipped: {e}")
        try:
            from core.asset_safety import read_asset_mode
            read_asset_mode()
        except Exception as e:
            print(f">>> asset mode snapshot skipped: {e}")
        try:
            self.loop.create_task(self._watch_asset_mode())
        except Exception as e:
            print(f">>> asset mode watch skipped: {e}")

        # Load each extension independently so one missing optional dep
        # (yt_dlp, dateparser, …) cannot abort the whole bot on a flash-drive copy.
        extensions = [
            "cogs.help.help",
            "cogs.debug_commands",
            "cogs.context_debug",
            "cogs.events.on_message",
            "cogs.remind.remind",
            "cogs.music.music",
            "voice.commands",
            "cogs.charoverride",
            "cogs.image_search",
            "cogs.asset",
            "cogs.convert",
            "cogs.hire.lawyer.lawyer",
            "cogs.economy.bank",
            "cogs.economy.bet",
            "cogs.forceoptin",
            "cogs.economy.shops",
            "cogs.hire.hire",
            "cogs.hire.rob",
            "cogs.hire.heckle.heckle",
            "cogs.hire.entertainers.entertainer",
        ]

        loaded = 0
        failed: list[str] = []
        from core.media_scan import module_is_blocked, official_pins_ok
        pin_fail = official_pins_ok()
        if pin_fail:
            print(f">>> official Imagine pins failed: {pin_fail}")
        for ext in extensions:
            blocked = module_is_blocked(ext)
            if blocked:
                failed.append(f"{ext}: {blocked}")
                print(f">>> refused to load {ext}: {blocked}")
                continue
            try:
                await self.load_extension(ext)
                loaded += 1
                print(f">>> loaded: {ext}")
            except Exception as e:
                failed.append(f"{ext}: {e}")
                print(f">>> FAILED to load {ext}: {e}")
                try:
                    from core.gui_bridge import log
                    log(f"Cog load failed (bot continues): {ext} — {e}", channel="bot")
                except Exception:
                    pass

        # Poker registers games via side-effect import (not a Cog extension)
        try:
            import cogs.poker.poker  # noqa: F401
            print(">>> imported: cogs.poker.poker")
        except Exception as e:
            failed.append(f"cogs.poker.poker: {e}")
            print(f">>> FAILED poker import: {e}")

        try:
            from core.safety import log_startup_hash
            log_startup_hash()
        except Exception as exc:
            print(f">>> safety footer hash log skipped: {exc}")

        print(f">>> setup_hook: {loaded}/{len(extensions)} extensions loaded")
        if failed:
            print(f">>> setup_hook: {len(failed)} failed (non-fatal):")
            for line in failed:
                print(f"    - {line}")

        # ⭐ CREATE LAW MANAGER INSTANCE
        self.law_manager = LawManager(self, call_groq_raw)

        # ⭐ START ENTERTAINER BACKGROUND LOOP
        self.loop.create_task(entertainer_background_loop(self))

        # Long-term memory upkeep: idle folds, episode closing, nightly consolidation.
        from core.memory_maintenance import memory_maintenance_loop

        self.loop.create_task(memory_maintenance_loop(self))

        # Hosted Waerhouse <-> Eche reverse bridge (Discord catalog sync + agent outbox).
        try:
            from core.permissions import hosted as is_hosted_by_waerhouse
            import core.waerhouse_relay as _wh_relay

            if is_hosted_by_waerhouse(self):
                self.loop.create_task(_wh_relay.waerhouse_discord_bridge_loop(self))
        except Exception as exc:
            dprint(f"[waerhouse-bridge] relay loop skipped: {type(exc).__name__}")

        try:
            from core.audit_hooks import instrument_bot
            instrument_bot(self)
        except Exception as exc:
            print(f">>> audit hooks skipped: {exc}")


# ---------------------------------------------------------
# BOT ENTRY POINT
# ---------------------------------------------------------
def run_bot():
    # Force voice deps early so frozen builds don't hit "davey library" error
    try:
        import nacl
        import nacl.secret
        import nacl.public
        import discord.voice_client
        import discord.opus
    except Exception:
        pass
    bot = Eche()
    token = (os.getenv("DISCORD_TOKEN") or "").strip().replace("\n", "").replace("\r", "")
    bot.run(token)


if __name__ == "__main__":
    run_bot()
