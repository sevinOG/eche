# tests/test_require_vc_for_play_voice.py
# Owner request 2027-01-01: users who aren't in a voice channel can't use
# ?play or ?voice. ?play, ?skip and ?stop, and ?voice on/off, need the author
# in a voice channel in that server; if Eche is connected to one, it must be
# that same channel. ?queue and the ?voice config/info subcommands stay open.
# Spoken music commands call the music callbacks directly and are not gated.
from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core import vc_gate  # noqa: E402

VC_A = SimpleNamespace(id=10, name="General")
VC_B = SimpleNamespace(id=11, name="Music")


class _VoiceClient:
    def __init__(self, channel):
        self.channel = channel

    def is_connected(self):
        return True


def _guild(bot_channel=None):
    g = SimpleNamespace(id=1, voice_client=_VoiceClient(bot_channel) if bot_channel else None)
    VC_A.guild = g
    VC_B.guild = g
    return g


def _author(channel, *, owner=False, admin=False):
    return SimpleNamespace(
        id=5, bot=False,
        voice=SimpleNamespace(channel=channel) if channel is not None else None,
        guild_permissions=SimpleNamespace(administrator=admin),
    )


def _ctx(author, guild):
    sent = []

    async def send(content=None, **kw):
        sent.append(content)

    bot = SimpleNamespace(get_cog=lambda name: None, voice_manager=None)
    return SimpleNamespace(author=author, guild=guild, bot=bot, send=send, sent=sent)


class GateTests(unittest.TestCase):
    def test_not_in_vc(self):
        self.assertEqual(vc_gate.vc_refusal(_ctx(_author(None), _guild())), "Join the voice channel first.")

    def test_in_vc_bot_not_connected(self):
        self.assertEqual(vc_gate.vc_refusal(_ctx(_author(VC_A), _guild())), "")

    def test_same_channel_as_bot(self):
        self.assertEqual(vc_gate.vc_refusal(_ctx(_author(VC_A), _guild(VC_A))), "")

    def test_other_channel_than_bot(self):
        self.assertEqual(
            vc_gate.vc_refusal(_ctx(_author(VC_B), _guild(VC_A))),
            "You need to be in General to control music.",
        )

    def test_voice_state_without_channel(self):
        author = SimpleNamespace(id=5, voice=SimpleNamespace(channel=None))
        self.assertEqual(vc_gate.vc_refusal(_ctx(author, _guild())), "Join the voice channel first.")

    def test_dm_not_gated(self):
        self.assertEqual(vc_gate.vc_refusal(SimpleNamespace(author=_author(None), guild=None, bot=None)), "")

    def test_bot_channel_from_music_cog_or_voice_session(self):
        guild = _guild()
        music = SimpleNamespace(vc=_VoiceClient(VC_A))
        ctx = _ctx(_author(VC_B), guild)
        ctx.bot = SimpleNamespace(get_cog=lambda name: music if name == "Music" else None, voice_manager=None)
        self.assertEqual(vc_gate.vc_refusal(ctx), "You need to be in General to control music.")
        session = SimpleNamespace(voice_channel=VC_A, active=True)
        ctx.bot = SimpleNamespace(get_cog=lambda name: None,
                                  voice_manager=SimpleNamespace(get_session=lambda gid: session))
        self.assertEqual(vc_gate.vc_refusal(ctx), "You need to be in General to control music.")


def _music_cog():
    from cogs.music import music as M

    cog = M.Music.__new__(M.Music)
    cog.vc = None
    cog.current = None
    cog.playing = False
    cog.queue = []
    return cog, M


class MusicCommandTests(unittest.TestCase):
    def _call(self, name, ctx, **kw):
        cog, M = _music_cog()
        reached = []

        async def ensure_vc(_ctx):
            reached.append("ensure_vc")
            return False

        cog.ensure_vc = ensure_vc
        cmd = getattr(M.Music, name)
        with mock.patch.object(M, "yt_dlp", object()):
            asyncio.run(cmd.callback(cog, ctx, **kw) if name == "play" else cmd.callback(cog, ctx))
        return ctx.sent, reached

    def test_play_not_in_vc_refused(self):
        sent, reached = self._call("play", _ctx(_author(None), _guild()), query="song")
        self.assertEqual(sent, ["Join the voice channel first."])
        self.assertEqual(reached, [])

    def test_play_other_channel_refused(self):
        sent, reached = self._call("play", _ctx(_author(VC_B), _guild(VC_A)), query="song")
        self.assertEqual(sent, ["You need to be in General to control music."])
        self.assertEqual(reached, [])

    def test_play_in_same_channel_proceeds(self):
        sent, reached = self._call("play", _ctx(_author(VC_A), _guild(VC_A)), query="song")
        self.assertEqual(reached, ["ensure_vc"])
        self.assertEqual(sent, [])

    def test_play_owner_not_in_vc_refused(self):
        sent, _ = self._call("play", _ctx(_author(None, owner=True, admin=True), _guild()), query="song")
        self.assertEqual(sent, ["Join the voice channel first."])

    def test_skip_and_stop_gated(self):
        for name in ("skip", "stop"):
            cog, M = _music_cog()
            ctx = _ctx(_author(None), _guild())
            asyncio.run(getattr(M.Music, name).callback(cog, ctx))
            self.assertEqual(ctx.sent, ["Join the voice channel first."], name)
            ctx = _ctx(_author(VC_B), _guild(VC_A))
            asyncio.run(getattr(M.Music, name).callback(cog, ctx))
            self.assertEqual(ctx.sent, ["You need to be in General to control music."], name)

    def test_skip_in_channel_proceeds(self):
        cog, M = _music_cog()
        ctx = _ctx(_author(VC_A), _guild(VC_A))
        asyncio.run(M.Music.skip.callback(cog, ctx))
        self.assertEqual(ctx.sent, ["Nothing is playing."])

    def test_queue_stays_open(self):
        cog, M = _music_cog()

        async def loaded(_ctx):
            return None

        cog.ensure_queue_loaded = loaded
        cog.current = None
        cog.queue = []
        ctx = _ctx(_author(None), _guild())
        asyncio.run(M.Music.queue.callback(cog, ctx))
        self.assertEqual(ctx.sent, ["Queue is empty."])


class VoiceCommandTests(unittest.TestCase):
    def _voice(self):
        from voice import commands as C

        cog = C.VoiceChat.__new__(C.VoiceChat)
        calls = []

        async def start_session(ctx, channel):
            calls.append("start")
            return SimpleNamespace(caps=SimpleNamespace(native_audio_in=False, native_audio_out=False),
                                   channel_name="General", voice_id="v", notes="")

        async def stop_session(gid):
            calls.append("stop")
            return SimpleNamespace(was_active=True, stayed_for_music=False)

        cog.manager = SimpleNamespace(start_session=start_session, stop_session=stop_session,
                                      get_session=lambda gid: None)
        return cog, C, calls

    def test_voice_on_other_channel_refused(self):
        cog, C, calls = self._voice()
        ctx = _ctx(_author(VC_B), _guild(VC_A))
        asyncio.run(C.VoiceChat.voice_on.callback(cog, ctx))
        self.assertEqual(ctx.sent, ["You need to be in General to control music."])
        self.assertEqual(calls, [])

    def test_voice_on_not_in_vc_refused(self):
        cog, C, calls = self._voice()
        ctx = _ctx(_author(None), _guild())
        asyncio.run(C.VoiceChat.voice_on.callback(cog, ctx))
        self.assertEqual(ctx.sent, ["Join the voice channel first."])
        self.assertEqual(calls, [])

    def test_voice_on_in_channel_proceeds(self):
        cog, C, calls = self._voice()
        ctx = _ctx(_author(VC_A), _guild())
        asyncio.run(C.VoiceChat.voice_on.callback(cog, ctx))
        self.assertEqual(calls, ["start"])

    def test_voice_off_gated(self):
        cog, C, calls = self._voice()
        ctx = _ctx(_author(None), _guild(VC_A))
        asyncio.run(C.VoiceChat.voice_off.callback(cog, ctx))
        self.assertEqual(ctx.sent, ["Join the voice channel first."])
        self.assertEqual(calls, [])
        ctx = _ctx(_author(VC_B), _guild(VC_A))
        asyncio.run(C.VoiceChat.voice_off.callback(cog, ctx))
        self.assertEqual(ctx.sent, ["You need to be in General to control music."])
        ctx = _ctx(_author(VC_A), _guild(VC_A))
        asyncio.run(C.VoiceChat.voice_off.callback(cog, ctx))
        self.assertEqual(calls, ["stop"])
        self.assertEqual(ctx.sent, ["Voice chat **OFF**."])

    def test_voice_config_subcommands_not_gated(self):
        from voice import commands as C

        for name in ("voice_group", "voice_list", "voice_set", "voice_addressing", "voice_bargein", "voice_model"):
            src = getattr(C.VoiceChat, name).callback.__code__
            self.assertNotIn("vc_refusal", src.co_names, name)
        for name in ("voice_on", "voice_off"):
            self.assertIn("vc_refusal", getattr(C.VoiceChat, name).callback.__code__.co_names, name)


class SpokenMusicTests(unittest.TestCase):
    def test_spoken_skip_calls_callback_directly(self):
        # voice.voice_music._invoke calls the command callback, not the command,
        # and the gate lives inside the callback, so the speaker must pass it.
        # A speaker in the bot's channel does.
        from voice import voice_music as vm

        cog, M = _music_cog()
        member = _author(VC_A)
        guild = _guild(VC_A)
        ctx = vm._Ctx(author=member, guild=guild, channel=SimpleNamespace(id=3), voice_client=None)
        ctx.bot = SimpleNamespace(get_cog=lambda name: None, voice_manager=None)
        asyncio.run(vm._invoke(M.Music.skip, cog, ctx))
        self.assertEqual(ctx.sent, ["Nothing is playing."])

    def test_spoken_play_with_missing_voice_state_gets_session_channel(self):
        # run_music fills in the session channel when the member has no voice state.
        member = SimpleNamespace(id=5, voice=None)
        guild = _guild(VC_A)
        member.voice = type("V", (), {"channel": VC_A})()
        ctx = _ctx(member, guild)
        self.assertEqual(vc_gate.vc_refusal(ctx), "")


if __name__ == "__main__":
    unittest.main()
