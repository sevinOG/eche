"""Usage line "Eche used *tool*!" goes out as the first step of every tool call.

Mock-only: no Discord, no llama-server, no network, no generated media.
Parametrized over the registered tool list so a newly registered tool is covered.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

import core.tools_admin  # noqa: F401
import core.tools_asset  # noqa: F401
import core.tools_context  # noqa: F401
import core.tools_mem_search  # noqa: F401
import core.tools_thread  # noqa: F401
import core.tools_waerhouse  # noqa: F401
import core.tools_watch  # noqa: F401
import core.tools_web_search  # noqa: F401
from core import announce as A
from core import tools as T
from core.tools import ToolContext, ToolResult, execute, registered_names


def _run(coro):
    return asyncio.run(coro)


def _registered_tools() -> list[str]:
    names = sorted(registered_names())
    assert names, "no tools registered"
    return names


class Recorder:
    def __init__(self, channel_id: int):
        self.events: list[tuple] = []
        self.id = channel_id
        self.guild = SimpleNamespace(id=2)

    async def send(self, text, **_kw):
        self.events.append(("announce", text))
        return SimpleNamespace(id=900)

    async def add_reaction(self, emoji):
        self.events.append(("reaction", emoji))


def _message(channel: Recorder, *, content: str = "please do the thing"):
    message = SimpleNamespace(
        id=11,
        content=content,
        author=SimpleNamespace(id=44, name="speaker", bot=False),
        guild=SimpleNamespace(id=55),
        channel=channel,
        reference=None,
        attachments=[],
    )

    async def add_reaction(emoji):
        await channel.add_reaction(emoji)

    message.add_reaction = add_reaction
    return message


def _usage_indexes(events: list[tuple]) -> list[int]:
    return [i for i, event in enumerate(events) if event[0] == "announce" and str(event[1]).startswith("Eche used ")]


@pytest.fixture(autouse=True)
def _reset_announce():
    A.reset_for_tests()
    yield
    A.reset_for_tests()


@pytest.fixture
def tool_gates():
    with mock.patch.object(T, "default_tools_enabled", return_value=True), \
            mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
            mock.patch("core.admin_tools.admin_tools_enabled", return_value=True), \
            mock.patch("core.admin_tools.author_is_owner", new=mock.AsyncMock(return_value=True)), \
            mock.patch("core.permissions.hosted", return_value=True), \
            mock.patch("core.permissions.is_owner", new=mock.AsyncMock(return_value=True)), \
            mock.patch("core.waerhouse_bridge.is_configured", return_value=True), \
            mock.patch.object(T, "_audit_tool"):
        yield


@pytest.mark.parametrize("tool_name", _registered_tools())
def test_registered_tool_announces_before_handler_once(tool_name, tool_gates):
    channel = Recorder(channel_id=1000 + sum(ord(ch) for ch in tool_name))
    message = _message(channel)
    ctx = ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=message)
    original = T._TOOLS[tool_name]

    async def handler(_ctx, _arguments):
        channel.events.append(("impl", tool_name))
        await message.add_reaction("🔧")
        return ToolResult(text="ok", ran=True)

    T._TOOLS[tool_name] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
        available=original.available,
    )
    try:
        result = _run(execute(tool_name, {}, ctx))
    finally:
        T._TOOLS[tool_name] = original

    assert result.ran
    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    reactions = [i for i, event in enumerate(channel.events) if event[0] == "reaction"]
    if tool_name == "thread":
        # The thread does not exist until the handler opens it. The handler
        # posts "Eche used *thread*!" inside the thread, not in the parent.
        assert usage == [], f"thread announced in the parent: {channel.events}"
        assert impl, f"{tool_name} never ran: {channel.events}"
        return
    assert usage, f"{tool_name} never announced: {channel.events}"
    assert len(usage) == 1, f"{tool_name} announced {len(usage)} times: {channel.events}"
    assert impl and usage[0] < impl[0], f"{tool_name} announced after implementation: {channel.events}"
    assert reactions, f"{tool_name} recorded no reaction emoji"
    assert usage[0] <= reactions[0], f"{tool_name} announced after the reaction: {channel.events}"
    assert channel.events[usage[0]][1] == A.tool_line(tool_name)
    assert "please do the thing" not in channel.events[usage[0]][1]


def test_alias_duckduckgo_announces_before_handler(tool_gates):
    channel = Recorder(channel_id=77)
    message = _message(channel)
    ctx = ToolContext(bot=object(), message=message)
    original = T._TOOLS["web_search"]

    async def handler(_ctx, _arguments):
        channel.events.append(("impl", "web_search"))
        await message.add_reaction("🔧")
        return ToolResult(text="ok")

    T._TOOLS["web_search"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
        available=original.available,
    )
    try:
        _run(execute("duckduckgo", {"query": "q"}, ctx))
    finally:
        T._TOOLS["web_search"] = original

    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    assert len(usage) == 1
    assert usage[0] < impl[0]
    assert channel.events[usage[0]][1] == "Eche used *search*!"


def test_announce_send_failure_does_not_stop_the_tool(tool_gates):
    channel = Recorder(channel_id=88)

    async def boom(text, **_kw):
        channel.events.append(("announce-failed", text))
        raise RuntimeError("discord down")

    channel.send = boom
    message = _message(channel)
    ctx = ToolContext(bot=object(), message=message)
    original = T._TOOLS["context_raw"]

    async def handler(_ctx, _arguments):
        channel.events.append(("impl", "context_raw"))
        return ToolResult(text="memory dump", fence=False)

    T._TOOLS["context_raw"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
    )
    try:
        result = _run(execute("context_raw", {}, ctx))
    finally:
        T._TOOLS["context_raw"] = original

    assert result.ran
    assert result.text == "memory dump"
    assert any(event[0] == "impl" for event in channel.events)


def test_later_announce_on_same_invocation_is_not_duplicated(tool_gates):
    channel = Recorder(channel_id=89)
    message = _message(channel)
    ctx = ToolContext(bot=object(), message=message)
    original = T._TOOLS["asset"]

    async def handler(inner_ctx, _arguments):
        channel.events.append(("impl", "asset"))
        from core.tools_asset import announce_start

        await announce_start(channel, "image", ctx=inner_ctx)
        await message.add_reaction("🔧")
        return ToolResult(text="", quiet=True)

    T._TOOLS["asset"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
    )
    try:
        _run(execute("asset", {"prompt": "a red paper boat"}, ctx))
    finally:
        T._TOOLS["asset"] = original

    usage = _usage_indexes(channel.events)
    assert len(usage) == 1
    assert channel.events[usage[0]][1] == "Eche used *asset*!"
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    assert usage[0] < impl[0]


def test_nested_thread_web_search_announces_before_search(tool_gates):
    from core import tools_thread as TT

    channel = Recorder(channel_id=90)
    message = _message(channel, content="open a thread about parks")
    ctx = ToolContext(bot=object(), message=message)
    original = T._TOOLS["web_search"]

    async def handler(_ctx, _arguments):
        channel.events.append(("impl", "web_search"))
        await message.add_reaction("🔧")
        return ToolResult(text="park notes", fence=False)

    T._TOOLS["web_search"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
        available=original.available,
    )
    try:
        note = _run(TT._run_planned_lookup(ctx, "best parks"))
    finally:
        T._TOOLS["web_search"] = original

    assert "park notes" in note
    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    reactions = [i for i, event in enumerate(channel.events) if event[0] == "reaction"]
    assert len(usage) == 1
    assert usage[0] < impl[0]
    assert usage[0] <= reactions[0]


def test_hosted_relay_context_still_announces_first(tool_gates):
    from core.turn_origin import bind_hosted

    channel = Recorder(channel_id=91)
    message = _message(channel)
    ctx = ToolContext(bot=object(), message=message)
    original = T._TOOLS["watch_video"]

    async def handler(_ctx, _arguments):
        channel.events.append(("impl", "watch_video"))
        await message.add_reaction("🔧")
        return ToolResult(text="notes", for_model=True, fence=False)

    T._TOOLS["watch_video"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
        available=original.available,
    )
    try:
        with bind_hosted(discord_channel_id=91, discord_message_id=11, channel=channel):
            _run(execute("watch_video", {}, ctx))
    finally:
        T._TOOLS["watch_video"] = original

    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    assert len(usage) == 1
    assert usage[0] < impl[0]


def test_deliver_tool_calls_does_not_announce_after_the_result(tool_gates):
    from cogs.events import on_message as om

    channel = Recorder(channel_id=92)
    message = _message(channel, content="best parks?")
    message.reply = mock.AsyncMock()
    cog = om.OnMessage(SimpleNamespace(user=SimpleNamespace(id=1)))
    original = T._TOOLS["web_search"]

    async def handler(_ctx, _arguments):
        channel.events.append(("impl", "web_search"))
        await message.add_reaction("🔧")
        return ToolResult(text="Parks nearby.", fence=False, name="web_search")

    async def fake_reply(_message, content):
        channel.events.append(("reply", content))

    T._TOOLS["web_search"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
        available=original.available,
    )
    try:
        with mock.patch.object(om, "_send_reply", fake_reply):
            _run(cog._deliver_tool_calls(message, [{"name": "web_search", "arguments": {"query": "parks"}}], "PROMPT"))
    finally:
        T._TOOLS["web_search"] = original

    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    replies = [i for i, event in enumerate(channel.events) if event[0] == "reply"]
    assert len(usage) == 1
    assert usage[0] < impl[0]
    assert replies and impl[0] < replies[0]
    assert all(i < replies[0] for i in usage)


def test_blocked_asset_arguments_never_announce_or_run():
    from core.blocklist import REFUSAL
    from cogs.events import on_message as om

    channel = Recorder(channel_id=93)
    message = _message(channel, content="make me a picture of a beach")
    cog = om.OnMessage(SimpleNamespace(user=SimpleNamespace(id=1)))
    sent = []

    async def fake_reply(_message, content):
        sent.append(content)

    with mock.patch.object(om, "_send_reply", fake_reply), \
            mock.patch.object(om, "execute", mock.AsyncMock()) as exe, \
            mock.patch("core.announce.announce_tool_use", mock.AsyncMock()) as announce:
        _run(cog._deliver_tool_calls(
            message,
            [{"name": "asset", "arguments": {"prompt": "a toddler on a beach"}}],
            "PROMPT",
        ))
    exe.assert_not_called()
    announce.assert_not_called()
    assert sent == [REFUSAL]
    assert _usage_indexes(channel.events) == []


def test_image_command_announces_before_search():
    from cogs.image_search import ImageSearch

    channel = Recorder(channel_id=94)
    ctx = SimpleNamespace(
        author=SimpleNamespace(id=3),
        channel=channel,
        send=mock.AsyncMock(side_effect=lambda *a, **k: channel.events.append(("impl", "image-send"))),
    )
    cog = ImageSearch(SimpleNamespace())

    async def fake_search(query):
        channel.events.append(("impl", "unsplash"))
        await channel.add_reaction("🔧")
        return []

    with mock.patch.object(cog, "unsplash_multi", fake_search):
        _run(ImageSearch.image.callback(cog, ctx, query="boats"))

    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    reactions = [i for i, event in enumerate(channel.events) if event[0] == "reaction"]
    assert len(usage) == 1
    assert channel.events[usage[0]][1] == "Eche used *image*!"
    assert impl and usage[0] < impl[0]
    assert reactions and usage[0] <= reactions[0]


def test_asset_command_announces_before_generation_and_safety_still_runs():
    from cogs import asset as cog_mod
    from core.imagine import ImagineError

    channel = Recorder(channel_id=95)
    message = SimpleNamespace(
        content="?asset a red paper boat",
        author=SimpleNamespace(id=7),
        guild=SimpleNamespace(id=9),
        channel=channel,
        reference=None,
    )

    async def add_reaction(emoji):
        await channel.add_reaction(emoji)

    message.add_reaction = add_reaction
    ctx = SimpleNamespace(
        message=message,
        author=message.author,
        guild=message.guild,
        channel=channel,
        reply=mock.AsyncMock(),
    )
    cog = cog_mod.Asset(SimpleNamespace())
    seen = {}

    async def fake_run(plan, key, **_kw):
        channel.events.append(("impl", "run_asset"))
        await channel.add_reaction("🔧")
        seen["plan"] = plan
        raise ImagineError("stop here")

    with mock.patch("core.admin_tools.author_is_owner", mock.AsyncMock(return_value=False)), \
            mock.patch.object(cog_mod, "refuse_speaker", lambda *a, **k: (k["out"].update(mode="sfw", owner=False) or None)), \
            mock.patch.object(cog_mod, "run_asset", fake_run), \
            mock.patch.object(cog_mod, "api_key", lambda: "key"), \
            mock.patch("core.asset_source.source_from_reply", mock.AsyncMock(return_value=None)):
        _run(cog_mod.Asset.asset.callback(cog, ctx, prompt="a red paper boat"))

    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    reactions = [i for i, event in enumerate(channel.events) if event[0] == "reaction"]
    assert len(usage) == 1
    assert channel.events[usage[0]][1] == "Eche used *asset*!"
    assert "boat" not in channel.events[usage[0]][1]
    assert impl and usage[0] < impl[0]
    assert reactions and usage[0] <= reactions[0]
    assert seen.get("plan") is not None


def test_play_command_announces_before_lookup():
    from cogs.music import music as music_mod

    channel = Recorder(channel_id=96)
    ctx = SimpleNamespace(
        channel=channel,
        # ?play needs the author in a voice channel (2027-01-01).
        author=SimpleNamespace(id=4, voice=SimpleNamespace(channel=SimpleNamespace(id=77, name="General"))),
        guild=SimpleNamespace(id=5),
        send=mock.AsyncMock(),
    )
    cog = music_mod.Music.__new__(music_mod.Music)
    cog._queue_lock = asyncio.Lock()
    cog.vc = None
    cog.current = None
    cog.queue = []
    cog.playing = False
    cog._load_error = ""

    async def ensure_vc(_ctx):
        return True

    async def load_queue():
        channel.events.append(("impl", "queue"))
        await channel.add_reaction("🔧")

    async def play_next(_ctx):
        channel.events.append(("impl", "play_next"))

    cog.ensure_vc = ensure_vc
    cog._load_queue_once = load_queue
    cog.update_queue_message = mock.AsyncMock()
    cog.play_next = play_next
    with mock.patch.object(music_mod, "yt_dlp", object()):
        _run(music_mod.Music.play.callback(cog, ctx, query="a song"))

    usage = _usage_indexes(channel.events)
    impl = [i for i, event in enumerate(channel.events) if event[0] == "impl"]
    reactions = [i for i, event in enumerate(channel.events) if event[0] == "reaction"]
    assert len(usage) == 1
    assert channel.events[usage[0]][1] == "Eche used *play*!"
    assert impl and usage[0] < impl[0]
    assert reactions and usage[0] <= reactions[0]


def test_play_command_source_announces_before_queue_work():
    import inspect
    from cogs.music.music import Music

    src = inspect.getsource(Music.play.callback)
    announce_at = src.index("announce_tool_use")
    work_at = src.index("Record the song before the slow lookup")
    assert announce_at < work_at


def test_llamacpp_tool_calls_are_delivered_through_execute():
    import inspect
    from cogs.events.on_message import OnMessage
    from core import client

    deliver = inspect.getsource(OnMessage._deliver_tool_calls)
    assert "await execute(" in deliver
    assert "announce_tool(" not in deliver
    # llama.cpp returns tool_calls through the same chat turn object the
    # Discord handler delivers with execute(), so the start-of-call announce
    # covers that provider loop too.
    assert hasattr(client, "call_groq_turn")
    from core.providers import llamacpp as llama

    assert hasattr(llama, "post")


def test_execute_source_announces_before_handler():
    import inspect

    src = inspect.getsource(T.execute)
    assert src.index("announce_tool_use") < src.index("tool.handler")
